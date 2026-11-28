//! Turns reassigned points into the window's image.
//!
//! Frequency is drawn straight at the window's pixel width from each point's
//! exact frequency, so that axis is never resampled. Time is gathered into one
//! row per hop, since a steady tone lands once per hop and finer rows would
//! break its line into dots. Those rows are then scaled to the window's height
//! with Lanczos-3, in brightness space so that thin lines stay bright and
//! ringing stays small next to them.

use crate::spectrum::{FFT_SIZE, MAX_HZ, Point, ROW_REACH};

/// Rows of history shown.
pub const TIME_FRAMES: usize = 512;
/// Frames kept: the shown rows, plus rows still receiving energy from frames
/// on both sides.
pub const RING: usize = TIME_FRAMES + 4 * ROW_REACH as usize;

pub const DB_MIN: f32 = -100.0;
pub const DB_MAX: f32 = -20.0;

pub struct Raster {
    width: usize,
    height: usize,
    /// Power per pixel, `RING` rows of `width`, indexed by row % RING.
    energy: Vec<f32>,
    /// Brightness 0..1 of `energy`.
    level: Vec<f32>,
    synced: u64,
    /// Lanczos taps from shown rows to window rows: first row, weights.
    taps: Vec<(isize, Vec<f32>)>,
    lut: Vec<[u8; 4]>,
    pub image: Vec<u8>,
    dirty: bool,
}

fn slot(row: i64) -> usize {
    row.rem_euclid(RING as i64) as usize
}

fn level(energy: f32) -> f32 {
    let db = 10.0 * (energy + 1e-30).log10();
    ((db - DB_MIN) / (DB_MAX - DB_MIN)).clamp(0.0, 1.0)
}

fn color(x: f32) -> [u8; 4] {
    let x = x * x;
    let r = 1.0 * x + 2.0 * x * x - 2.0 * x * x * x;
    let g = 0.2 * x + 0.1 * x * x + 0.7 * x * x * x;
    let b = 3.8 * x - 8.9 * x * x + 5.8 * x * x * x;
    let u = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [u(b), u(g), u(r), 255]
}

fn lanczos3(x: f32) -> f32 {
    let x = x.abs();
    if x < 1e-6 {
        return 1.0;
    }
    if x >= 3.0 {
        return 0.0;
    }
    let px = std::f32::consts::PI * x;
    3.0 * px.sin() * (px / 3.0).sin() / (px * px)
}

/// Lanczos-3 weights to resample `src` samples onto `dst`. When shrinking,
/// the kernel widens with the ratio so every source sample is counted.
fn lanczos_taps(src: usize, dst: usize) -> Vec<(isize, Vec<f32>)> {
    let ratio = src as f32 / dst as f32;
    let stretch = ratio.max(1.0);
    let support = 3.0 * stretch;
    (0..dst)
        .map(|i| {
            let center = (i as f32 + 0.5) * ratio - 0.5;
            let first = (center - support).ceil() as isize;
            let last = (center + support).floor() as isize;
            let mut w: Vec<f32> = (first..=last)
                .map(|j| lanczos3((j as f32 - center) / stretch))
                .collect();
            let sum: f32 = w.iter().sum();
            w.iter_mut().for_each(|w| *w /= sum);
            (first, w)
        })
        .collect()
}

impl Raster {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            energy: Vec::new(),
            level: Vec::new(),
            synced: 0,
            taps: Vec::new(),
            lut: (0..1024).map(|i| color(i as f32 / 1023.0)).collect(),
            image: Vec::new(),
            dirty: true,
        }
    }

    fn deposit(&mut self, frame: u64, points: &[Point]) {
        let w = self.width;
        let px_per_hz = w as f32 / MAX_HZ;
        for p in points {
            // Pixel i spans [i, i+1); split energy between the two nearest
            // pixel centers in frequency and the two nearest rows in time.
            let x = p.hz * px_per_hz - 0.5;
            let x0 = x.floor();
            let fx = x - x0;
            let x0 = x0 as isize;
            let y = p.dt as f64;
            let y0 = y.floor();
            let fy = (y - y0) as f32;
            let row0 = frame as i64 + y0 as i64;
            for (row, wy) in [(row0, 1.0 - fy), (row0 + 1, fy)] {
                if row < 0 || wy == 0.0 {
                    continue;
                }
                let base = slot(row) * w;
                for (col, wx) in [(x0, 1.0 - fx), (x0 + 1, fx)] {
                    if col >= 0 && (col as usize) < w {
                        self.energy[base + col as usize] += p.energy * wx * wy;
                    }
                }
            }
        }
    }

    fn update_levels(&mut self, first: i64, last: i64) {
        let w = self.width;
        for row in first.max(0)..=last {
            let s = slot(row) * w;
            for i in s..s + w {
                self.level[i] = level(self.energy[i]);
            }
        }
    }

    /// Brings the raster up to `frame_count` frames at the given pixel size.
    pub fn sync(&mut self, frames: &[Vec<Point>], frame_count: u64, width: usize, height: usize) {
        if height != self.height {
            self.height = height;
            self.taps = lanczos_taps(TIME_FRAMES, height.max(1));
            self.dirty = true;
        }

        let behind = frame_count.saturating_sub(self.synced);
        if width != self.width || behind > (RING / 2) as u64 || frame_count < self.synced {
            // Redraw every kept frame at the new width.
            self.width = width;
            self.energy = vec![0.0; RING * width];
            self.level = vec![0.0; RING * width];
            let first = frame_count.saturating_sub(RING as u64 - 2 * ROW_REACH as u64);
            for f in first..frame_count {
                self.deposit(f, &frames[f as usize % RING]);
            }
            self.update_levels(first as i64 - ROW_REACH, frame_count as i64 + ROW_REACH);
            self.synced = frame_count;
            self.dirty = true;
            return;
        }

        for f in self.synced..frame_count {
            // The farthest row this frame reaches is touched for the first
            // time now; its slot still holds a row that has scrolled away.
            let fresh = slot(f as i64 + ROW_REACH) * width;
            self.energy[fresh..fresh + width].fill(0.0);
            self.deposit(f, &frames[f as usize % RING]);
            self.update_levels(f as i64 - ROW_REACH, f as i64 + ROW_REACH);
            self.dirty = true;
        }
        self.synced = frame_count;
    }

    /// Row shown at the top of the window: the newest frame's center.
    fn newest(&self) -> i64 {
        self.synced as i64 - 1
    }

    /// Absolute row under a window y coordinate.
    pub fn row_at(&self, y: f32) -> i64 {
        let shown = ((y + 0.5) / self.height.max(1) as f32 * TIME_FRAMES as f32) as i64;
        self.newest() - shown.clamp(0, TIME_FRAMES as i64 - 1)
    }

    pub fn db_at(&self, row: i64, x: usize) -> f32 {
        if row < 0 || x >= self.width {
            return f32::NEG_INFINITY;
        }
        10.0 * (self.energy[slot(row) * self.width + x] + 1e-30).log10()
    }

    /// Redraws `image` if anything changed. Returns whether it did.
    pub fn compose(&mut self) -> bool {
        if !self.dirty || self.width == 0 || self.height == 0 {
            return false;
        }
        self.dirty = false;

        let (w, h) = (self.width, self.height);
        self.image.resize(w * h * 4, 0);
        let newest = self.newest();
        let level = &self.level;
        let taps = &self.taps;
        let lut = &self.lut;

        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
        let rows_per = h.div_ceil(threads);
        std::thread::scope(|scope| {
            for (chunk_i, chunk) in self.image.chunks_mut(rows_per * w * 4).enumerate() {
                scope.spawn(move || {
                    let mut acc = vec![0.0f32; w];
                    for (r, out) in chunk.chunks_exact_mut(w * 4).enumerate() {
                        let (first, weights) = &taps[chunk_i * rows_per + r];
                        acc.fill(0.0);
                        for (t, &wt) in weights.iter().enumerate() {
                            // Edge rows repeat; rows before any audio are dark.
                            let shown = (first + t as isize).clamp(0, TIME_FRAMES as isize - 1);
                            let row = newest - shown as i64;
                            if row < 0 {
                                continue;
                            }
                            let src = &level[slot(row) * w..][..w];
                            for (a, &s) in acc.iter_mut().zip(src) {
                                *a += wt * s;
                            }
                        }
                        for (px, &a) in out.chunks_exact_mut(4).zip(&acc) {
                            let i = (a.clamp(0.0, 1.0) * 1023.0 + 0.5) as usize;
                            px.copy_from_slice(&lut[i]);
                        }
                    }
                });
            }
        });
        true
    }
}

/// The line nearest `hz` on `row`, as its energy-weighted frequency and level
/// in dB. Read from the reassigned points, so it is finer than a pixel.
pub fn line_near(
    frames: &[Vec<Point>],
    frame_count: u64,
    row: i64,
    hz: f32,
    radius_hz: f32,
    sample_rate: u32,
) -> Option<(f32, f32)> {
    let mut near: Vec<(f32, f32)> = Vec::new();
    let oldest = frame_count.saturating_sub(RING as u64) as i64;
    for f in (row - ROW_REACH).max(oldest)..=(row + ROW_REACH).min(frame_count as i64 - 1) {
        for p in &frames[f as usize % RING] {
            let off = (f as f32 + p.dt - row as f32).abs();
            if off < 1.0 && (p.hz - hz).abs() <= radius_hz {
                near.push((p.hz, p.energy * (1.0 - off)));
            }
        }
    }
    if near.is_empty() {
        return None;
    }
    near.sort_by(|a, b| a.0.total_cmp(&b.0));

    // A component's points land within a small fraction of a bin; the span
    // holding the most energy is it. Wider spans take in the scattered points
    // between close components and bias the result.
    let span = 0.25 * sample_rate as f32 / FFT_SIZE as f32;
    let (mut best, mut best_energy, mut lo, mut sum) = ((0, 0), 0.0, 0, 0.0);
    for hi in 0..near.len() {
        sum += near[hi].1;
        while near[hi].0 - near[lo].0 > span {
            sum -= near[lo].1;
            lo += 1;
        }
        if sum > best_energy {
            best_energy = sum;
            best = (lo, hi);
        }
    }
    let line = &near[best.0..=best.1];
    let energy: f32 = line.iter().map(|p| p.1).sum();
    let mean = line.iter().map(|p| p.0 * p.1).sum::<f32>() / energy;
    Some((mean, 10.0 * energy.log10()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrum::{Analyzer, HOP_SIZE};
    use std::f32::consts::PI;

    #[test]
    fn readout_picks_the_nearest_of_two_close_tones() {
        let sr = 48000;
        let signal: Vec<f32> = (0..FFT_SIZE + 20 * HOP_SIZE)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.1 * (2.0 * PI * 440.0 * t).sin() + 0.1 * (2.0 * PI * 452.3 * t).sin()
            })
            .collect();
        let mut analyzer = Analyzer::new();
        let mut frames = vec![Vec::new(); RING];
        for f in 0..20 {
            let start = f * HOP_SIZE;
            analyzer.analyze(&signal[start..start + FFT_SIZE], sr, &mut frames[f]);
        }
        let near = |hz| line_near(&frames, 20, 10, hz, 10.0, sr).unwrap();
        let (hz, db) = near(455.0);
        assert!((hz - 452.3).abs() < 0.1, "{hz}");
        assert!((db + 20.0).abs() < 2.0, "{db}");
        let low = near(437.0).0;
        assert!((low - 440.0).abs() < 0.1, "{low}");
    }
}
