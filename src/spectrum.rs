//! Reassigned short-time Fourier transform with multiple tapers.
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
//!
//! The windows are Hermite functions: the Gaussian and its orthogonal
//! siblings. The Gaussian is the window with the least combined spread in time
//! and frequency, and reassigns pure tones, clicks and linear glides exactly.
//! Each sibling sees the same sound through a differently shaped window. Real
//! components reassign to the same point under all of them; where several
//! components overlap, or in noise, each reassigns somewhere else. Averaging
//! them (Xiao & Flandrin, 2007) keeps lines sharp and dissolves the scatter.
//!
//! How far the tapers' answers spread for a bin says how sure the point is.
//! Each point keeps that spread and is drawn as wide as it: tones, glides and
//! clicks, where the tapers agree, stay sharp lines; noise, where they
//! disagree, becomes an even haze instead of a scatter of worms.

use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::{f32::consts::PI, ops::Range, sync::Arc};

/// Hermite tapers averaged per frame. Each further taper is wider in time and
/// frequency: a second one removes most scatter while fast pitch wobbles
/// such as vibrato stay crisp; a third blurs them more than it cleans.
pub const TAPERS: usize = 2;
/// Window length in Gaussian standard deviations; the highest taper is
/// negligible beyond it.
pub const WINDOW_SIGMAS: f32 = 9.0;

/// Spread of the tapers' answers, in window deviations, at which a point's
/// frequency is trusted about half: a pure tone, glide or click spreads near
/// zero, noise and overlapping sounds around one.
pub const AGREEMENT: f32 = 0.3;

/// Energy below this is never visible, so it is not kept.
const MIN_ENERGY: f32 = 1e-13;

/// Energy at a reassigned time-frequency point.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub hz: f32,
    /// Time relative to the center of its frame, in samples.
    pub dt: f32,
    /// Power where a full-scale sine sums to 1.
    pub energy: f32,
    /// How far the tapers' answers spread, in window deviations of
    /// frequency and of time.
    pub spread_f: f32,
    pub spread_t: f32,
}

/// Window tables for one window length. Shared by all threads.
pub struct Windows {
    pub n: usize,
    fft: Arc<dyn Fft<f32>>,
    /// Per taper: window, time-weighted window, derivative of the window.
    tapers: Vec<[Vec<f32>; 3]>,
    /// Per taper: scale so a full-scale sine sums to 1, divided among tapers.
    scales: Vec<f32>,
}

/// Hermite functions ψ0..ψ(count-1) and their derivatives at u.
fn hermite(u: f32, count: usize) -> (Vec<f32>, Vec<f32>) {
    let mut psi = vec![0.0f32; count + 1];
    psi[0] = PI.powf(-0.25) * (-0.5 * u * u).exp();
    if count >= 1 {
        psi[1] = 2f32.sqrt() * u * psi[0];
    }
    for k in 1..count {
        psi[k + 1] = (2.0 / (k + 1) as f32).sqrt() * u * psi[k]
            - (k as f32 / (k + 1) as f32).sqrt() * psi[k - 1];
    }
    let d = (0..count)
        .map(|k| {
            let down = if k > 0 { (k as f32 / 2.0).sqrt() * psi[k - 1] } else { 0.0 };
            down - ((k + 1) as f32 / 2.0).sqrt() * psi[k + 1]
        })
        .collect();
    psi.truncate(count);
    (psi, d)
}

impl Windows {
    pub fn new(n: usize, planner: &mut FftPlanner<f32>) -> Self {
        let sigma = n as f32 / WINDOW_SIGMAS;
        let center = n as f32 / 2.0;
        let mut tapers: Vec<[Vec<f32>; 3]> = (0..TAPERS)
            .map(|_| [vec![0.0; n], vec![0.0; n], vec![0.0; n]])
            .collect();
        for i in 0..n {
            let t = i as f32 - center;
            let (psi, d) = hermite(t / sigma, TAPERS);
            for k in 0..TAPERS {
                tapers[k][0][i] = psi[k];
                tapers[k][1][i] = t * psi[k];
                tapers[k][2][i] = d[k] / sigma;
            }
        }
        // A sine of amplitude A puts (A/2)²·N·Σh² into the positive bins.
        let scales = tapers
            .iter()
            .map(|[h, _, _]| {
                let sum_sq: f32 = h.iter().map(|w| w * w).sum();
                4.0 / (n as f32 * sum_sq) / TAPERS as f32
            })
            .collect();
        Self {
            n,
            fft: planner.plan_fft_forward(n),
            tapers,
            scales,
        }
    }

    /// How far, in bins, taper `k`'s energy can genuinely be moved.
    fn reach_bins(&self, k: usize) -> f32 {
        let sigma_bins = WINDOW_SIGMAS / (2.0 * PI);
        4.0 * sigma_bins * ((2 * k + 1) as f32).sqrt()
    }
}

/// Per-thread buffers for analyzing frames.
pub struct Workspace {
    z: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    /// Spectra over the requested bins: per taper, h, th, dh.
    spectra: Vec<Complex<f32>>,
}

impl Workspace {
    pub fn new() -> Self {
        Self {
            z: Vec::new(),
            scratch: Vec::new(),
            spectra: Vec::new(),
        }
    }
}

/// Reassigns one frame of `win.n` samples over `bins` into `out`.
pub fn analyze(
    win: &Windows,
    ws: &mut Workspace,
    frame: &[f32],
    sample_rate: f32,
    bins: Range<usize>,
    out: &mut Vec<Point>,
) {
    let n = win.n;
    assert_eq!(frame.len(), n);
    let bins = bins.start.max(1)..bins.end.min(n / 2);
    if bins.is_empty() {
        return;
    }
    let count = bins.len();
    ws.z.resize(n, Complex::default());
    ws.scratch
        .resize(win.fft.get_inplace_scratch_len(), Complex::default());
    ws.spectra.resize(TAPERS * 3 * count, Complex::default());

    // Two real signals go through one complex FFT: a + ib. Their spectra
    // separate by symmetry, halving the work.
    let window = |w: usize| &win.tapers[w / 3][w % 3];
    let count_windows = TAPERS * 3;
    for pair in (0..count_windows).step_by(2) {
        let a = &window(pair)[..n];
        let b = (pair + 1 < count_windows).then(|| &window(pair + 1)[..n]);
        let frame = &frame[..n];
        match b {
            Some(b) => {
                for (((z, &x), &wa), &wb) in ws.z.iter_mut().zip(frame).zip(a).zip(b) {
                    *z = Complex::new(x * wa, x * wb);
                }
            }
            None => {
                for ((z, &x), &wa) in ws.z.iter_mut().zip(frame).zip(a) {
                    *z = Complex::new(x * wa, 0.0);
                }
            }
        }
        win.fft.process_with_scratch(&mut ws.z, &mut ws.scratch);
        for (j, k) in bins.clone().enumerate() {
            let zk = ws.z[k];
            let zm = ws.z[n - k].conj();
            ws.spectra[pair * count + j] = (zk + zm) * 0.5;
            if b.is_some() {
                ws.spectra[(pair + 1) * count + j] = (zk - zm) * Complex::new(0.0, -0.5);
            }
        }
    }

    let nf = n as f32;
    let bin_hz = sample_rate / nf;
    let nyquist = sample_rate / 2.0;
    let sigma = nf / WINDOW_SIGMAS;
    let sigma_bins = WINDOW_SIGMAS / (2.0 * PI);
    for (j, k) in bins.clone().enumerate() {
        let mut answers = [(0.0f32, 0.0f32, 0.0f32); TAPERS];
        let mut total = 0.0;
        let mut valid = true;
        for t in 0..TAPERS {
            let base = t * 3 * count;
            let xh = ws.spectra[base + j];
            let power = xh.norm_sqr();
            let energy = power * win.scales[t];
            total += energy;
            if power <= 0.0 {
                continue;
            }
            let conj = xh.conj();
            let dt = (ws.spectra[base + count + j] * conj).re / power;
            let dk = -(ws.spectra[base + 2 * count + j] * conj).im / power * nf / (2.0 * PI);
            // A real component reassigns within its window's spread in
            // frequency and within the window's span in time.
            if dk.abs() > win.reach_bins(t) || dt.abs() > nf / 2.0 {
                valid = false;
            }
            answers[t] = (energy, dk, dt);
        }
        // An answer outside the window's reach is a sound the window only
        // grazes with its edge, which leaks. Frames that hold that sound
        // measure it properly, so this one leaves it out.
        if total < MIN_ENERGY || !valid {
            continue;
        }
        let (mut mk, mut mt, mut sf, mut st) = (0.0, 0.0, 1.0, 1.0);
        if valid {
            for &(e, dk, dt) in &answers {
                mk += e * dk / total;
                mt += e * dt / total;
            }
            let var = |f: &dyn Fn(f32, f32) -> f32| {
                answers.iter().map(|&(e, dk, dt)| e * f(dk, dt)).sum::<f32>() / total
            };
            sf = var(&|dk, _| ((dk - mk) / sigma_bins).powi(2)).sqrt().min(1.0);
            st = var(&|_, dt| ((dt - mt) / sigma).powi(2)).sqrt().min(1.0);
        }
        let mut hz = (k as f32 + mk) * bin_hz;
        if !(0.0..=nyquist).contains(&hz) {
            (hz, mt, sf, st) = (k as f32 * bin_hz, 0.0, 1.0, 1.0);
        }
        out.push(Point { hz, dt: mt, energy: total, spread_f: sf, spread_t: st });
    }
}

/// Window lengths that FFT quickly: products of 2, 3 and 5, even.
pub fn fast_sizes(min: usize, max: usize) -> Vec<usize> {
    let mut sizes = Vec::new();
    let mut p2 = 2;
    while p2 <= max {
        let mut p3 = p2;
        while p3 <= max {
            let mut p5 = p3;
            while p5 <= max {
                if p5 >= min {
                    sizes.push(p5);
                }
                p5 *= 5;
            }
            p3 *= 3;
        }
        p2 *= 2;
    }
    sizes.sort();
    sizes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(frame: &[f32], sr: u32) -> Vec<Point> {
        let win = Windows::new(frame.len(), &mut FftPlanner::new());
        let mut out = Vec::new();
        analyze(&win, &mut Workspace::new(), frame, sr as f32, 0..frame.len() / 2, &mut out);
        let strong = out.iter().max_by(|a, b| a.energy.total_cmp(&b.energy)).unwrap();
        assert!(strong.spread_f < 0.05 && strong.spread_t < 0.05, "clean signal is sure: {strong:?}");
        out
    }

    #[test]
    fn tone_lands_on_its_frequency() {
        let sr = 48000;
        let hz = 440.37;
        let frame: Vec<f32> = (0..8192)
            .map(|i| 0.5 * (2.0 * PI * hz * i as f32 / sr as f32).sin())
            .collect();
        let out = run(&frame, sr);
        let near: Vec<&Point> = out.iter().filter(|p| (p.hz - hz).abs() < 30.0).collect();
        let total: f32 = near.iter().map(|p| p.energy).sum();
        let mean = near.iter().map(|p| p.hz * p.energy).sum::<f32>() / total;
        assert!((mean - hz).abs() < 0.05, "mean {mean}");
        assert!((total - 0.25).abs() < 0.01, "energy {total}");
        let strongest = near.iter().max_by(|a, b| a.energy.total_cmp(&b.energy)).unwrap();
        assert!((strongest.hz - hz).abs() < 0.05);
        assert!(strongest.dt.abs() < 2.0);
    }

    #[test]
    fn click_lands_on_its_time() {
        let offset = 700.0;
        let mut frame = vec![0.0; 8192];
        frame[4096 + offset as usize] = 1.0;
        let out = run(&frame, 48000);
        assert!(!out.is_empty());
        let total: f32 = out.iter().map(|p| p.energy).sum();
        let mean = out.iter().map(|p| p.dt * p.energy).sum::<f32>() / total;
        assert!((mean - offset).abs() < 1.0, "mean {mean}");
    }

    #[test]
    fn sizes_are_smooth() {
        let s = fast_sizes(100, 1000);
        assert!(s.contains(&128) && s.contains(&360) && s.contains(&1000));
        assert!(!s.contains(&(7 * 16)));
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    #[test]
    #[ignore]
    fn analyze_speed() {
        let n = 10000;
        let t = std::time::Instant::now();
        let win = Windows::new(n, &mut FftPlanner::new());
        eprintln!("windows {:?}", t.elapsed());
        let frame: Vec<f32> = (0..n).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let mut ws = Workspace::new();
        let mut out = Vec::new();
        let t = std::time::Instant::now();
        for _ in 0..100 {
            out.clear();
            analyze(&win, &mut ws, &frame, 48000.0, 0..1100, &mut out);
        }
        eprintln!("analyze {:?} per frame, {} points", t.elapsed() / 100, out.len());
        eprintln!("avx planner: {}", rustfft::FftPlannerAvx::<f32>::new().is_ok());
        for size in [8192usize, 9216, 10000] {
            let fft = FftPlanner::<f32>::new().plan_fft_forward(size);
            let buf0 = vec![Complex::new(0.5f32, 0.1); size];
            let mut buf = buf0.clone();
            let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
            let t = std::time::Instant::now();
            for _ in 0..100 {
                buf.copy_from_slice(&buf0);
                fft.process_with_scratch(&mut buf, &mut scratch);
            }
            eprintln!("fft {size}: {:?}", t.elapsed() / 100);
        }
    }
}
