//! Reassigned short-time Fourier transform.
//!
//! A plain STFT smears every component over the window's main lobe in
//! frequency and over the whole window length in time. Reassignment uses the
//! phase information the magnitude spectrum throws away: for each bin, the
//! derivative of the phase over time is the component's instantaneous
//! frequency, and the derivative over frequency is its group delay. Moving
//! each bin's energy to that point concentrates tones into sharp lines at
//! their true frequency and onsets onto their true time.
//!
//! Both derivatives come from two extra FFTs with modified windows
//! (Auger & Flandrin, 1995):
//!   f̂ = f - Im(X_dh / X_h) / 2π
//!   t̂ = t + Re(X_th / X_h)

use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::{f32::consts::PI, sync::Arc};

pub const FFT_SIZE: usize = 8192;
pub const HOP_SIZE: usize = FFT_SIZE / 8;
pub const MAX_HZ: f32 = 5000.0;

/// Farthest row, relative to its own frame, that a frame's energy can land
/// on: half a window, plus one row for interpolation between rows.
pub const ROW_REACH: i64 = (FFT_SIZE / 2 / HOP_SIZE) as i64 + 1;

/// Energy below this is never visible, so it is not kept.
const MIN_ENERGY: f32 = 1e-12;

/// Energy at a reassigned time-frequency point.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub hz: f32,
    /// Time relative to the center of its frame, in hops.
    pub dt: f32,
    /// Power where a full-scale sine sums to 1.
    pub energy: f32,
}

pub struct Analyzer {
    fft: Arc<dyn Fft<f32>>,
    h: Vec<f32>,
    th: Vec<f32>,
    dh: Vec<f32>,
    xh: Vec<Complex<f32>>,
    xth: Vec<Complex<f32>>,
    xdh: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    energy_scale: f32,
}

impl Analyzer {
    pub fn new() -> Self {
        let n = FFT_SIZE;
        let center = n as f32 / 2.0;
        let phase = |i: usize| 2.0 * PI * i as f32 / n as f32;
        let h: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * phase(i).cos()).collect();
        let th: Vec<f32> = (0..n).map(|i| (i as f32 - center) * h[i]).collect();
        let dh: Vec<f32> = (0..n).map(|i| PI / n as f32 * phase(i).sin()).collect();

        // A sine of amplitude A puts (A/2)²·N·Σh² into the positive bins.
        let sum_sq: f32 = h.iter().map(|w| w * w).sum();
        let energy_scale = 4.0 / (n as f32 * sum_sq);

        let fft = FftPlanner::new().plan_fft_forward(n);
        let scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        Self {
            fft,
            h,
            th,
            dh,
            xh: vec![Complex::default(); n],
            xth: vec![Complex::default(); n],
            xdh: vec![Complex::default(); n],
            scratch,
            energy_scale,
        }
    }

    /// Reassigns one frame of `FFT_SIZE` samples into `out`.
    pub fn analyze(&mut self, frame: &[f32], sample_rate: u32, out: &mut Vec<Point>) {
        assert_eq!(frame.len(), FFT_SIZE);
        out.clear();

        for (buf, win) in [
            (&mut self.xh, &self.h),
            (&mut self.xth, &self.th),
            (&mut self.xdh, &self.dh),
        ] {
            for ((b, &x), &w) in buf.iter_mut().zip(frame).zip(win.iter()) {
                *b = Complex::new(x * w, 0.0);
            }
            self.fft.process_with_scratch(buf, &mut self.scratch);
        }

        let n = FFT_SIZE as f32;
        let bin_hz = sample_rate as f32 / n;
        // Bins just above the visible range can reassign into it.
        let last_bin = ((MAX_HZ / bin_hz).ceil() as usize + 3).min(FFT_SIZE / 2 - 1);

        for k in 1..=last_bin {
            let xh = self.xh[k];
            let power = xh.norm_sqr();
            let energy = power * self.energy_scale;
            if energy < MIN_ENERGY {
                continue;
            }
            let conj = xh.conj();
            let dk = -(self.xdh[k] * conj).im / power * n / (2.0 * PI);
            let dt = (self.xth[k] * conj).re / power;

            // A real component reassigns within its window's main lobe and
            // within the window's span. Farther moves come from interference
            // between components and would only scatter noise.
            if dk.abs() > 2.0 || dt.abs() > n / 2.0 {
                continue;
            }
            let hz = (k as f32 + dk) * bin_hz;
            if !(0.0..=MAX_HZ).contains(&hz) {
                continue;
            }
            out.push(Point {
                hz,
                dt: dt / HOP_SIZE as f32,
                energy,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strongest(points: &[Point]) -> Point {
        *points
            .iter()
            .max_by(|a, b| a.energy.total_cmp(&b.energy))
            .unwrap()
    }

    #[test]
    fn tone_lands_on_its_frequency() {
        let sr = 48000;
        let hz = 440.37;
        let frame: Vec<f32> = (0..FFT_SIZE)
            .map(|i| 0.5 * (2.0 * PI * hz * i as f32 / sr as f32).sin())
            .collect();
        let mut out = Vec::new();
        Analyzer::new().analyze(&frame, sr, &mut out);

        let near: Vec<&Point> = out.iter().filter(|p| (p.hz - hz).abs() < 20.0).collect();
        let total: f32 = near.iter().map(|p| p.energy).sum();
        let mean = near.iter().map(|p| p.hz * p.energy).sum::<f32>() / total;
        assert!((mean - hz).abs() < 0.05, "mean {mean}");
        assert!((strongest(&out).hz - hz).abs() < 0.05);
        assert!((total - 0.25).abs() < 0.01, "energy {total}");
        assert!(strongest(&out).dt.abs() < 0.01);
    }

    #[test]
    fn click_lands_on_its_time() {
        let offset = 1500;
        let mut frame = vec![0.0; FFT_SIZE];
        frame[FFT_SIZE / 2 + offset] = 1.0;
        let mut out = Vec::new();
        Analyzer::new().analyze(&frame, 48000, &mut out);

        let expected = offset as f32 / HOP_SIZE as f32;
        assert!(!out.is_empty());
        assert!(out.iter().all(|p| (p.dt - expected).abs() < 0.01));
    }
}
