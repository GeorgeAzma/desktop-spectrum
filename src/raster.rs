//! Analysis of the audio, drawn one pixel per row and column.
//!
//! Every window trades time detail for frequency detail: its blur in time
//! times its blur in frequency is fixed. The trade here depends only on the
//! frequency, never on the view, so zooming magnifies what was measured
//! instead of measuring something else. A short window keeps changes in
//! pitch sharp; it only grows where it could no longer tell neighbouring
//! semitones apart, which is in the bass.
//!
//! Where the length changes across the screen, nearby lengths are analyzed
//! and blended by frequency. Each pixel row is a fixed slice of time and each
//! column a slice of the axis, so the image is never resampled.

use crate::spectrum::{self, AGREEMENT, Point, WINDOW_SIGMAS, Windows, Workspace, fast_sizes};
use rustfft::FftPlanner;
use std::{
    collections::{HashMap, VecDeque},
    f32::consts::PI,
    ops::Range,
    sync::Arc,
    time::{Duration, Instant},
};

pub const DB_MIN: f32 = -100.0;
pub const DB_MAX: f32 = -20.0;
/// Below this even a silent 24-bit signal's rounding noise is black.
const FLOOR_LOWEST: f32 = -150.0;

/// Raw audio kept for re-analysis, in samples.
pub const AUDIO_LEN: usize = 1 << 22;

/// Lowest frequency on a log axis. Below it is barely audible, yet each
/// octave there would take as much width as any other.
const LOG_FLOOR_HZ: f32 = 20.0;
const MIN_SPAN_HZ: f32 = 2.0;
const DEFAULT_SECONDS: f32 = 5.0;
const MIN_SECONDS: f32 = 0.25;
const MAX_SECONDS: f32 = 30.0;

/// Window deviation in seconds where it needn't grow: short enough that
/// pitch glides, vibrato and speech stay sharp in time. Reassignment keeps
/// lines sharp in frequency anyway; the window only has to keep neighbouring
/// harmonics apart.
const STEADY_SIGMA: f32 = 0.016;
/// Furthest, in bins, reassignment moves a piece: four deviations of the
/// widest taper.
const MOVE_BINS: f32 = 4.0 * WINDOW_SIGMAS / (2.0 * PI) * 1.732_050_8;
/// Window deviation of the stand-in, which fills the newest moments before
/// the real windows have heard enough. Blurrier, but there within a few
/// milliseconds.
const STANDIN_SIGMA: f32 = 0.005;

const MIN_WINDOW: usize = 64;
const MAX_WINDOW: usize = 65536;
/// Neighbouring window lengths differ by about this ratio.
const BAND_STEP: f32 = 1.41;
/// Halvings of the sample rate available to low bands.
const LEVELS: usize = 11;
/// Highest frequency, as a fraction of a level's sample rate, that its
/// anti-alias filter leaves untouched.
const USABLE: f32 = 0.32;
/// Analysis time per paint, so the window stays responsive while a new view
/// is analyzed; the newest audio is done first.
/// Short, so painting keeps pace with the display while a new view fills.
const BUDGET: Duration = Duration::from_millis(4);
/// Furthest the shown moment may trail the newest audio, in seconds. The
/// grid keeps that much more history than the screen shows, so a picture
/// that trails is still whole at the bottom.
pub const MAX_LAG: f32 = 0.15;

/// What part of the spectrum is on screen. Zooming and panning work in the
/// axis's own units, so on a log axis every step is the same musical size.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct View {
    pub lo: f32,
    pub hi: f32,
    pub log: bool,
    /// History shown, top to bottom.
    pub seconds: f32,
    /// Level in dB that shows as black; how quiet a sound can be and still
    /// show. It stays where it is put so a color always means one level.
    pub floor: f32,
    /// Window length in half octaves from the usual: shorter is sharper in
    /// time, longer sharper in frequency.
    pub window_step: i32,
}

/// Furthest the window length goes from the usual, in half octaves.
const WINDOW_STEPS: i32 = 4;

impl View {
    pub fn new(log: bool, nyquist: f32) -> Self {
        let (lo, hi) = if log {
            (LOG_FLOOR_HZ, 20000.0f32.min(nyquist))
        } else {
            (0.0, 5000.0f32.min(nyquist))
        };
        Self {
            lo,
            hi,
            log,
            seconds: DEFAULT_SECONDS,
            floor: DB_MIN,
            window_step: 0,
        }
    }

    fn warp(&self, hz: f32) -> f32 {
        if self.log { hz.max(1e-6).ln() } else { hz }
    }

    fn unwarp(&self, u: f32) -> f32 {
        if self.log { u.exp() } else { u }
    }

    pub fn x_of(&self, hz: f32, width: f32) -> f32 {
        let (a, b) = (self.warp(self.lo), self.warp(self.hi));
        (self.warp(hz) - a) / (b - a) * width
    }

    pub fn hz_at(&self, x: f32, width: f32) -> f32 {
        let (a, b) = (self.warp(self.lo), self.warp(self.hi));
        self.unwarp(a + x / width * (b - a))
    }

    /// Sets the range in axis units, kept within what was analyzed.
    fn set(&mut self, a: f32, b: f32, nyquist: f32) {
        let floor = if self.log { LOG_FLOOR_HZ } else { 0.0 };
        let (min, max) = (self.warp(floor), self.warp(nyquist));
        let span = (b - a).min(max - min);
        let a = a.clamp(min, max - span);
        let (lo, hi) = (self.unwarp(a), self.unwarp(a + span));
        if hi - lo >= MIN_SPAN_HZ {
            self.lo = lo;
            self.hi = hi;
        }
    }

    /// Scales the range by `factor` around the point at `x_frac` of the width,
    /// so whatever is under the cursor stays under it.
    pub fn zoom(&mut self, x_frac: f32, factor: f32, nyquist: f32) {
        let (a, b) = (self.warp(self.lo), self.warp(self.hi));
        let c = a + x_frac * (b - a);
        self.set(c - (c - a) * factor, c + (b - c) * factor, nyquist);
    }

    /// Moves the range by `frac` of its width.
    pub fn pan(&mut self, frac: f32, nyquist: f32) {
        let (a, b) = (self.warp(self.lo), self.warp(self.hi));
        let d = frac * (b - a);
        self.set(a + d, b + d, nyquist);
    }

    /// Switches the axis, keeping the same frequencies on screen.
    pub fn set_log(&mut self, log: bool, nyquist: f32) {
        let lo = if log { self.lo.max(LOG_FLOOR_HZ) } else { self.lo };
        let hi = self.hi;
        self.log = log;
        self.set(self.warp(lo), self.warp(hi), nyquist);
    }

    pub fn shift_window(&mut self, steps: i32) {
        self.window_step = (self.window_step + steps).clamp(-WINDOW_STEPS, WINDOW_STEPS);
    }

    /// Time and frequency deviation of the window above the bass, in
    /// milliseconds and hertz: how far apart two clicks or two tones must
    /// be to show apart. Their product is fixed; the keys trade one for the
    /// other.
    pub fn window_spread(&self) -> (f32, f32) {
        let sigma = STEADY_SIGMA * 2f32.powf(self.window_step as f32 / 2.0);
        (sigma * 1000.0, 1.0 / (2.0 * PI * sigma))
    }

    pub fn shift_floor(&mut self, db: f32) {
        self.floor = (self.floor + db).clamp(FLOOR_LOWEST, DB_MAX - 10.0);
    }

    /// Level a line needs to be clearly visible, so the readout can trust it.
    pub fn visible_db(&self) -> f32 {
        self.floor + 0.35 * (DB_MAX - self.floor)
    }

    pub fn zoom_time(&mut self, factor: f32) {
        self.seconds = (self.seconds * factor).clamp(MIN_SECONDS, MAX_SECONDS);
    }

    /// Fewest decimals that still tell apart frequencies a pixel or so apart.
    pub fn decimals(&self) -> usize {
        match self.hi - self.lo {
            s if s < 20.0 => 2,
            s if s < 200.0 => 1,
            _ => 0,
        }
    }
}

/// Everything the picture depends on besides the audio. The analysis does
/// not depend on it, so a change only draws the kept analysis again.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    width: usize,
    height: usize,
    lo: f32,
    hi: f32,
    log: bool,
    seconds: f32,
}

/// Energy stored in 16 bits: the top half of an f32, 0.4% precision.
fn pack(e: f32) -> u16 {
    (e.to_bits().saturating_add(0x8000) >> 16) as u16
}

fn unpack(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

/// Energy at a reassigned point, with how sure that point is.
#[derive(Clone, Copy)]
struct Piece {
    hz: f32,
    /// Time from the frame's center, in the band's samples.
    dt: i16,
    energy: u16,
    /// Spread of the tapers' answers in frequency and time, in 64ths of a
    /// window deviation.
    spread_f: u8,
    spread_t: u8,
}

/// One analyzed frame of a band, kept so the view can change without
/// analyzing again.
struct Frame {
    center: i64,
    pieces: Vec<Piece>,
}

/// One window length, used for the frequencies where it fits.
struct Band {
    /// Window length in original samples.
    n: usize,
    /// Audio is analyzed at the sample rate divided by this.
    decim: usize,
    /// Windows at the reduced rate.
    win: Arc<Windows>,
    /// Samples between frame centers.
    hop: i64,
    bins: Range<usize>,
    bin_hz: f32,
    /// log2 of this length and its shorter and longer neighbours.
    l: f32,
    l_short: f32,
    l_long: f32,
    /// Highest frequency where this band draws a share.
    share_top: f32,
    /// A short window drawn only where longer ones haven't heard enough yet.
    standin: bool,
    /// Analyzed frames, oldest first.
    frames: VecDeque<Frame>,
    /// Frame j is centered on sample j·hop. Next frame to analyze as audio
    /// arrives, and the oldest analyzed or queued.
    next_j: i64,
    back_j: i64,
}

/// Share of a point with ideal window log2 length `l` that a band of length
/// `at`, between neighbours `short` and `long`, draws; shares sum to 1.
fn share(l: f32, at: f32, short: f32, long: f32) -> f32 {
    if l <= at {
        if short.is_finite() {
            ((l - short) / (at - short)).max(0.0)
        } else {
            1.0
        }
    } else if long.is_finite() {
        ((long - l) / (long - at)).max(0.0)
    } else {
        1.0
    }
}

impl Band {
    fn weight(&self, l: f32) -> f32 {
        if self.standin { 0.0 } else { share(l, self.l, self.l_short, self.l_long) }
    }

    /// Time up to which this band has heard enough to draw.
    fn covered(&self) -> i64 {
        self.frames.back().map_or(i64::MIN, |f| f.center + self.hop / 2)
    }

    fn insert(&mut self, frame: Frame) {
        if self.frames.back().is_none_or(|b| frame.center > b.center) {
            self.frames.push_back(frame);
            return;
        }
        let i = self.frames.partition_point(|f| f.center < frame.center);
        if self.frames.get(i).is_some_and(|f| f.center == frame.center) {
            return;
        }
        self.frames.insert(i, frame);
    }
}

/// log2 of the window length used at `hz`.
///
/// A Gaussian of deviation σ seconds separates tones about 2 deviations of
/// its spectrum apart, 1/(πσ) Hz. Neighbouring semitones are 5.9% apart, so
/// below the frequency where that equals 1/(πσ) the window grows as 1/f to
/// keep them apart. The view plays no part: zooming magnifies.
///
/// `shift` lengthens it by that many octaves.
fn window_log2(hz: f32, sample_rate: f32, shift: f32) -> f32 {
    const SEMITONE: f32 = 0.059_463_1;
    let sigma = STEADY_SIGMA.max(1.0 / (PI * SEMITONE * hz.max(1.0))) * sample_rate;
    (fast_log2(WINDOW_SIGMAS * sigma) + shift)
        .clamp((MIN_WINDOW as f32).log2(), (MAX_WINDOW as f32).log2())
}

/// Audio at one sample rate: sample i at data[i - start].
#[derive(Default)]
struct Level {
    start: i64,
    data: Vec<f32>,
}

impl Level {
    fn end(&self) -> i64 {
        self.start + self.data.len() as i64
    }

    fn get(&self, i: i64) -> f32 {
        if i < self.start {
            return 0.0;
        }
        self.data.get((i - self.start) as usize).copied().unwrap_or(0.0)
    }

    /// Extends this level from its parent at twice the rate: low-pass, then
    /// every other sample. The filter is centered, so times line up.
    fn extend_from(&mut self, parent: &Level, fir: &[f32]) {
        let half = (fir.len() / 2) as i64;
        loop {
            let i = self.end();
            if 2 * i + half >= parent.end() {
                break;
            }
            let base = 2 * i - half;
            let acc: f32 = if base >= parent.start {
                let from = (base - parent.start) as usize;
                fir.iter().zip(&parent.data[from..from + fir.len()]).map(|(c, x)| c * x).sum()
            } else {
                fir.iter().enumerate().map(|(k, c)| c * parent.get(base + k as i64)).sum()
            };
            self.data.push(acc);
        }
    }
}

/// Low-pass for halving the sample rate: windowed sinc cut just below the new
/// Nyquist, flat up to `USABLE` of the new rate.
fn halving_filter() -> Vec<f32> {
    let taps = 47;
    let cutoff = 0.23;
    let mid = (taps / 2) as f32;
    let mut h: Vec<f32> = (0..taps)
        .map(|k| {
            let x = k as f32 - mid;
            let sinc = if x == 0.0 { 2.0 * cutoff } else { (2.0 * PI * cutoff * x).sin() / (PI * x) };
            let a = 2.0 * PI * k as f32 / (taps - 1) as f32;
            sinc * (0.42 - 0.5 * a.cos() + 0.08 * (2.0 * a).cos())
        })
        .collect();
    let sum: f32 = h.iter().sum();
    h.iter_mut().for_each(|c| *c /= sum);
    h
}

/// The grid and the view's geometry, shareable across threads that draw
/// disjoint rows.
struct Canvas {
    view: View,
    /// The view's axis start and pixels per axis unit, so mapping a
    /// frequency costs at most one logarithm.
    axis_start: f32,
    axis_scale: f32,
    width: usize,
    height: usize,
    row_samples: f64,
    now_row: i64,
    energy: *mut f32,
    sharp: *mut f32,
    hz_sum: *mut f32,
}

unsafe impl Send for Canvas {}
unsafe impl Sync for Canvas {}

impl Canvas {
    fn x_of(&self, hz: f32) -> f32 {
        let u = if self.view.log { fast_ln(hz.max(1e-6)) } else { hz };
        (u - self.axis_start) * self.axis_scale
    }

    /// Pixels between `hz - reach` and `hz + reach`, halved.
    fn half_width(&self, hz: f32, reach: f32) -> f32 {
        if self.view.log {
            let lo = (hz - reach).max(1e-6);
            fast_ln((hz + reach) / lo) * self.axis_scale / 2.0
        } else {
            reach * self.axis_scale
        }
    }

    fn slot(&self, row: i64) -> usize {
        row.rem_euclid(self.height as i64) as usize * self.width
    }

    /// Tent weights over rows centered at sample time `t` with half-width
    /// `half` rows (at least one), limited to `rows`.
    fn tent_rows(&self, t: f64, half: f64, rows: &Range<i64>, out: &mut Vec<(i64, f32)>) {
        let center = t / self.row_samples - 0.5;
        tent(center, half, rows.start, rows.end, out);
    }

    /// Adds energy to pixel (row, col). `sure` is how much of it has a
    /// trusted frequency, which is what the readout averages.
    fn add(&self, row: i64, col: i64, e: f32, sure: f32, hz: f32) {
        let i = self.slot(row) + col as usize;
        // SAFETY: i is inside the grid, and threads draw disjoint rows.
        unsafe {
            *self.energy.add(i) += e;
            *self.sharp.add(i) += e * sure;
            *self.hz_sum.add(i) += e * sure * hz;
        }
    }

    /// Draws a frame into `rows` (shown rows only). Each piece is a tent as
    /// wide as its uncertainty: about 2.45 deviations, the half-width of a
    /// tent with that deviation, and never under a pixel or the gap between
    /// frames.
    ///
    /// `weight` gives each piece's share by frequency and sample time.
    fn draw(
        &self,
        band: &Band,
        frame: &Frame,
        rows: &Range<i64>,
        upto: f32,
        weight: &dyn Fn(f32, f64) -> f32,
        ty: &mut Vec<(i64, f32)>,
        tx: &mut Vec<(i64, f32)>,
    ) {
        let w = self.width as f32;
        let per_row = (band.hop as f64 / self.row_samples) as f32;
        let gap = (band.hop as f64 / self.row_samples).max(1.0);
        let d = band.decim as f64;
        let sigma_t = band.n as f64 / WINDOW_SIGMAS as f64 / self.row_samples;
        let sigma_hz = band.bin_hz * WINDOW_SIGMAS / (2.0 * PI);
        let tent_of = 6f32.sqrt();
        // Pieces come in bin order and move less than `MOVE_BINS` from
        // their bin, so everything up to `upto` lies before the first piece
        // past it by twice that.
        let end = if upto.is_finite() {
            let margin = 2.0 * MOVE_BINS * band.bin_hz;
            frame.pieces.partition_point(|p| p.hz <= upto + margin)
        } else {
            frame.pieces.len()
        };
        for p in &frame.pieces[..end] {
            let sf = p.spread_f as f32 / 64.0;
            let st = p.spread_t as f32 / 64.0;
            let x = self.x_of(p.hz);
            let half_x = self.half_width(p.hz, tent_of * sf * sigma_hz).max(1.0);
            if x + half_x < 0.0 || x - half_x > w {
                continue;
            }
            let t = frame.center as f64 + p.dt as f64 * d;
            let share = weight(p.hz, t);
            if share <= 0.0 {
                continue;
            }
            let half_y = (tent_of as f64 * st as f64 * sigma_t).max(gap);
            let center_y = t / self.row_samples - 0.5;
            if (center_y + half_y) < rows.start as f64 || (center_y - half_y) >= rows.end as f64 {
                continue;
            }
            offsets(center_y, half_y, ty);
            offsets((x - 0.5) as f64, half_x as f64, tx);
            // A smooth round bump: no corners, so overlapping pieces never
            // add up to boxes.
            let mut full = 0.0;
            for &(_, u) in ty.iter() {
                for &(_, v) in tx.iter() {
                    let b = (1.0 - u - v).max(0.0);
                    full += b * b;
                }
            }
            let e = unpack(p.energy) * per_row * share / full;
            let sure = SURE[p.spread_f as usize] * SURE[p.spread_t as usize];
            // Columns inside the grid; rows inside `rows`.
            let c0 = tx.partition_point(|&(c, _)| c < 0);
            let c1 = tx.partition_point(|&(c, _)| c < self.width as i64);
            let cols = &tx[c0..c1];
            let r0 = ty.partition_point(|&(r, _)| r < rows.start);
            let r1 = ty.partition_point(|&(r, _)| r < rows.end);
            let (Some(&(first_col, _)), false) = (cols.first(), r0 >= r1) else {
                continue;
            };
            // Energy nobody trusts the frequency of only adds brightness.
            let trusted = sure > 1e-4;
            let (sure_e, hz_e) = (e * sure, e * sure * p.hz);
            for &(r, u) in &ty[r0..r1] {
                // SAFETY: the columns are inside the grid, so these spans are
                // inside row r, which only this thread draws.
                let i = self.slot(r) + first_col as usize;
                let n = cols.len();
                let energy = unsafe { std::slice::from_raw_parts_mut(self.energy.add(i), n) };
                if trusted {
                    let sharp = unsafe { std::slice::from_raw_parts_mut(self.sharp.add(i), n) };
                    let hz_sum = unsafe { std::slice::from_raw_parts_mut(self.hz_sum.add(i), n) };
                    for (k, &(_, v)) in cols.iter().enumerate() {
                        let b = (1.0 - u - v).max(0.0);
                        let bb = b * b;
                        energy[k] += e * bb;
                        sharp[k] += sure_e * bb;
                        hz_sum[k] += hz_e * bb;
                    }
                } else {
                    for (k, &(_, v)) in cols.iter().enumerate() {
                        let b = (1.0 - u - v).max(0.0);
                        energy[k] += e * b * b;
                    }
                }
            }
        }
    }
}

/// How much a piece's frequency is trusted, by one of its spreads in 64ths
/// of a deviation; a piece's trust is the product over both.
static SURE: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|q| {
        let s = q as f32 / 64.0;
        (-(s * s) / (2.0 * AGREEMENT * AGREEMENT)).exp()
    })
});

/// Positions within `half` (at least one) of `center`, each with its squared
/// distance in halves.
fn offsets(center: f64, half: f64, out: &mut Vec<(i64, f32)>) {
    out.clear();
    let half = half.max(1.0);
    for i in (center - half).ceil() as i64..=(center + half).floor() as i64 {
        let u = (i as f64 - center) / half;
        if u * u < 1.0 {
            out.push((i, (u * u) as f32));
        }
    }
}

/// Weights of a tent centered at `center` with half-width `half` (at least
/// one) over integer positions in `lo..hi`, normalized over the whole tent.
fn tent(center: f64, half: f64, lo: i64, hi: i64, out: &mut Vec<(i64, f32)>) {
    out.clear();
    let half = half.max(1.0);
    let first = (center - half).ceil() as i64;
    let last = (center + half).floor() as i64;
    let mut full = 0.0;
    for i in first..=last {
        let w = 1.0 - ((i as f64 - center) / half).abs();
        if w <= 0.0 {
            continue;
        }
        full += w;
        if (lo..hi).contains(&i) {
            out.push((i, w as f32));
        }
    }
    if full > 0.0 {
        out.iter_mut().for_each(|w| w.1 /= full as f32);
    }
}

pub struct Engine {
    planner: FftPlanner<f32>,
    windows: HashMap<usize, Arc<Windows>>,
    /// Sample rate the bands were laid out for; 0 before any audio.
    sample_rate: u32,
    /// Octaves the windows are longer than usual, from the view.
    window_shift: f32,
    bands: Vec<Band>,
    /// Frames to analyze, newest first: band, frame index.
    jobs: VecDeque<(usize, i64)>,
    /// Recent audio at the full rate and at successive halvings of it.
    levels: Vec<Level>,
    fir: Vec<f32>,
    /// Sample where the current capture session began; audio before it
    /// belongs to another source.
    stream_start: u64,
    samples: i64,

    key: Option<Key>,
    view: View,
    width: usize,
    height: usize,
    row_samples: i64,
    /// Per pixel, `height` rows indexed by row % height: power, the part of
    /// it that is sharp, sharp power times its frequency, and brightness 0..1.
    energy: Vec<f32>,
    sharp: Vec<f32>,
    hz_sum: Vec<f32>,
    /// The same for stand-ins, kept apart so they can be replaced as the
    /// real windows catch up; only `standin_rows` are used.
    standin_energy: Vec<f32>,
    standin_sharp: Vec<f32>,
    standin_hz_sum: Vec<f32>,
    standin_rows: Range<i64>,
    level: Vec<f32>,
    /// Row holding the newest sample; shown at the top.
    now_row: i64,
    lut: Vec<[u8; 4]>,
    /// Rows on screen; `height` adds rows for the shown moment to trail by.
    visible: usize,
    /// Newest row on screen, if not the newest analyzed.
    shown_top: Option<i64>,
    /// The picture, BGRA, its rows in the same ring order as the grid:
    /// `top_slot` is the newest row.
    pub image: Vec<u8>,
    /// Whether every row of `image` must be drawn again, or else which rows.
    full: bool,
    dirty_rows: Range<i64>,
}

/// log2 of a positive normal `x`, within 2e-5: the exponent from the bits,
/// the mantissa's from the atanh series. Unlike the library call it
/// vectorizes, and leveling runs it on every pixel of every new row.
fn fast_log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    // Mantissa in [1, 2), moved to [0.75, 1.5) so the series stays short.
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let mut e = exponent as f32;
    if m > 1.5 {
        m *= 0.5;
        e += 1.0;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let ln = 2.0 * z * (1.0 + z2 * (1.0 / 3.0 + z2 * (1.0 / 5.0 + z2 * (1.0 / 7.0))));
    e + ln * std::f32::consts::LOG2_E
}

fn fast_ln(x: f32) -> f32 {
    fast_log2(x) * std::f32::consts::LN_2
}

fn level(energy: f32, floor: f32) -> f32 {
    // 10·log10(x) = 10·log10(2)·log2(x)
    let db = 3.010_299_9 * fast_log2(energy + 1e-30);
    ((db - floor) / (DB_MAX - floor)).clamp(0.0, 1.0)
}

fn color(x: f32) -> [u8; 4] {
    let x = x * x;
    let r = 1.0 * x + 2.0 * x * x - 2.0 * x * x * x;
    let g = 0.2 * x + 0.1 * x * x + 0.7 * x * x * x;
    let b = 3.8 * x - 8.9 * x * x + 5.8 * x * x * x;
    let u = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [u(b), u(g), u(r), 255]
}

impl Engine {
    pub fn new() -> Self {
        Self {
            planner: FftPlanner::new(),
            windows: HashMap::new(),
            sample_rate: 0,
            bands: Vec::new(),
            jobs: VecDeque::new(),
            levels: (0..LEVELS).map(|_| Level::default()).collect(),
            fir: halving_filter(),
            stream_start: 0,
            samples: 0,
            key: None,
            view: View::new(false, 24000.0),
            width: 0,
            height: 0,
            row_samples: 1,
            energy: Vec::new(),
            sharp: Vec::new(),
            hz_sum: Vec::new(),
            standin_energy: Vec::new(),
            standin_sharp: Vec::new(),
            standin_hz_sum: Vec::new(),
            standin_rows: 0..0,
            level: Vec::new(),
            now_row: -1,
            lut: (0..1024).map(|i| color(i as f32 / 1023.0)).collect(),
            image: Vec::new(),
            visible: 0,
            shown_top: None,
            full: true,
            dirty_rows: 0..0,
            window_shift: 0.0,
        }
    }

    fn slot(&self, row: i64) -> usize {
        row.rem_euclid(self.height as i64) as usize * self.width
    }

    fn row_shown(&self, row: i64) -> bool {
        row <= self.now_row && row > self.now_row - self.height as i64 && row >= 0
    }

    fn shown_rows(&self) -> Range<i64> {
        (self.now_row - self.height as i64 + 1).max(0)..self.now_row + 1
    }

    fn canvas(&mut self) -> Canvas {
        let (a, b) = (self.view.warp(self.view.lo), self.view.warp(self.view.hi));
        Canvas {
            view: self.view,
            axis_start: a,
            axis_scale: self.width as f32 / (b - a),
            width: self.width,
            height: self.height,
            row_samples: self.row_samples as f64,
            now_row: self.now_row,
            energy: self.energy.as_mut_ptr(),
            sharp: self.sharp.as_mut_ptr(),
            hz_sum: self.hz_sum.as_mut_ptr(),
        }
    }

    fn standin_canvas(&mut self) -> Canvas {
        Canvas {
            energy: self.standin_energy.as_mut_ptr(),
            sharp: self.standin_sharp.as_mut_ptr(),
            hz_sum: self.standin_hz_sum.as_mut_ptr(),
            ..self.canvas()
        }
    }

    /// Redraws the stand-ins: for each moment and frequency whose window
    /// hasn't heard enough yet, the longest shorter window that has.
    fn draw_standins(&mut self) {
        if self.width == 0 {
            return;
        }
        let w = self.width;
        let shown = self.shown_rows();
        let covered: Vec<i64> = self.bands.iter().map(|b| b.covered()).collect();
        // Highest frequency each band measures fully.
        let reach = MOVE_BINS;
        let holds: Vec<f32> = self.bands.iter().map(|b| (b.bins.end as f32 - reach) * b.bin_hz).collect();
        let first_missing = self
            .bands
            .iter()
            .zip(&covered)
            .filter(|(b, _)| !b.standin)
            .map(|(_, &c)| c)
            .min()
            .unwrap_or(i64::MAX);
        let from_row = (first_missing.max(shown.start * self.row_samples) / self.row_samples - 2).max(shown.start);
        let rows = from_row..shown.end;
        let old = self.standin_rows.clone();
        for row in old.start.min(rows.start)..old.end.max(rows.end) {
            if self.row_shown(row) {
                let s = self.slot(row);
                self.standin_energy[s..s + w].fill(0.0);
                self.standin_sharp[s..s + w].fill(0.0);
                self.standin_hz_sum[s..s + w].fill(0.0);
            }
        }
        self.standin_rows = rows.clone();
        let canvas = self.standin_canvas();
        let sr = self.sample_rate as f32;
        let shift = self.window_shift;
        let bands = &self.bands;
        let (mut ty, mut tx) = (Vec::new(), Vec::new());
        let t_from = rows.start * self.row_samples;
        for (b, band) in bands.iter().enumerate() {
            // Frequencies any longer band might need this one for.
            let top = bands[b + 1..].iter().map(|x| x.share_top).fold(0.0, f32::max);
            if top <= 0.0 {
                continue;
            }
            let weight = |hz: f32, t: f64| -> f32 {
                let t = t as i64;
                let l = window_log2(hz, sr, shift);
                let mut w = 0.0;
                for (b2, longer) in bands.iter().enumerate().skip(b + 1) {
                    if longer.standin || t <= covered[b2] {
                        continue;
                    }
                    let share = longer.weight(l);
                    if share <= 0.0 {
                        continue;
                    }
                    let fallback = (0..b2).rev().find(|&x| covered[x] >= t && holds[x] >= hz);
                    if fallback == Some(b) {
                        w += share;
                    }
                }
                w
            };
            // Longer bands this one may stand in for: how far each has
            // heard, and the highest frequency it draws.
            let longer: Vec<(i64, f32)> = bands[b + 1..]
                .iter()
                .zip(&covered[b + 1..])
                .filter(|(x, _)| !x.standin)
                .map(|(x, &c)| (c, x.share_top))
                .collect();
            let i0 = band.frames.partition_point(|f| f.center < t_from - band.n as i64 / 2 - band.hop);
            for frame in band.frames.range(i0..) {
                // A piece lies within half a window of its frame, and only
                // bands that haven't heard that far draw through it, so
                // nothing above their frequencies needs looking at.
                let latest = frame.center + band.n as i64 / 2;
                let reach = longer.iter().filter(|&&(c, _)| c < latest).map(|&(_, top)| top).fold(0.0, f32::max);
                let upto = top.min(reach) * 1.2;
                if upto <= 0.0 {
                    continue;
                }
                canvas.draw(band, frame, &rows, upto, &|hz, t| if hz > upto { 0.0 } else { weight(hz, t) }, &mut ty, &mut tx);
            }
        }
        self.relevel(old.start.min(rows.start), self.now_row);
    }

    /// Takes new audio from the shared ring and notices view changes. Call
    /// while holding the lock; the analysis itself runs in `update`.
    pub fn pull(
        &mut self,
        ring: &[f32],
        total: u64,
        stream_start: u64,
        sample_rate: u32,
        width: usize,
        height: usize,
        view: View,
    ) {
        let total = total as i64;

        // A new source starts a new history; what came before is silence.
        let oldest_in_ring = total - AUDIO_LEN as i64;
        let have = self.levels[0].end();
        let restart = stream_start != self.stream_start || sample_rate != self.sample_rate;
        if restart || have > total || have < oldest_in_ring {
            let from = (total - (MAX_SECONDS * sample_rate as f32) as i64).max(stream_start as i64);
            for (k, level) in self.levels.iter_mut().enumerate() {
                level.data.clear();
                level.start = from >> k;
            }
        }
        for i in self.levels[0].end()..total {
            let s = if i < 0 || i < oldest_in_ring { 0.0 } else { ring[i as usize % AUDIO_LEN] };
            self.levels[0].data.push(s);
        }
        for k in 1..LEVELS {
            let (parents, rest) = self.levels.split_at_mut(k);
            rest[0].extend_from(&parents[k - 1], &self.fir);
        }
        // Keep enough audio to analyze the longest history again.
        let keep_from =
            (total - (MAX_SECONDS * sample_rate as f32) as i64 - 2 * MAX_WINDOW as i64).max(0);
        if keep_from - self.levels[0].start > (AUDIO_LEN / 4) as i64 {
            for (k, level) in self.levels.iter_mut().enumerate() {
                let excess = ((keep_from >> k) - level.start).clamp(0, level.data.len() as i64);
                level.data.drain(..excess as usize);
                level.start += excess;
            }
        }
        self.samples = total;
        let shift = view.window_step as f32 / 2.0;
        if restart || shift != self.window_shift {
            // A new window length analyzes the kept audio again.
            self.stream_start = stream_start;
            self.sample_rate = sample_rate;
            self.window_shift = shift;
            self.plan_bands();
            self.key = None;
        }

        let key = Key {
            width,
            height,
            lo: view.lo,
            hi: view.hi,
            log: view.log,
            seconds: view.seconds,
        };
        let floor_changed = view.floor != self.view.floor;
        self.view = view;
        if self.key != Some(key) {
            self.key = Some(key);
            self.width = width;
            self.visible = height.max(1);
            self.redraw();
        } else {
            self.advance();
            if floor_changed {
                let rows = self.shown_rows();
                self.relevel(rows.start, self.now_row);
            }
        }
        self.queue_jobs();
    }

    /// Lays out bands over the whole spectrum for the sample rate, after a
    /// short stand-in.
    fn plan_bands(&mut self) {
        self.bands.clear();
        self.jobs.clear();
        let sr = self.sample_rate as f32;
        let nyquist = sr / 2.0;
        let sizes = fast_sizes(MIN_WINDOW, MAX_WINDOW);
        let n = *sizes.iter().find(|&&s| s as f32 >= WINDOW_SIGMAS * STANDIN_SIGMA * sr).unwrap_or(&MIN_WINDOW);
        let hop = ((n as f32 / WINDOW_SIGMAS / 2.0) as i64).max(1);
        let j = (self.samples - n as i64 / 2).div_euclid(hop) + 1;
        let win = self
            .windows
            .entry(n)
            .or_insert_with(|| Arc::new(Windows::new(n, &mut self.planner)))
            .clone();
        self.bands.push(Band {
            n,
            decim: 1,
            win,
            hop,
            bins: 1..n / 2,
            bin_hz: sr / n as f32,
            l: (n as f32).log2(),
            l_short: f32::NEG_INFINITY,
            l_long: f32::NEG_INFINITY,
            share_top: 0.0,
            standin: true,
            frames: VecDeque::new(),
            next_j: j,
            back_j: j,
        });
        let grid: Vec<f32> = (0..=512).map(|i| 10.0 * (nyquist / 10.0).powf(i as f32 / 512.0)).collect();
        let shift = self.window_shift;
        let ideal: Vec<f32> = grid.iter().map(|&hz| window_log2(hz, sr, shift)).collect();
        let lmin = ideal.iter().copied().fold(f32::INFINITY, f32::min);
        let lmax = ideal.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let nearest = |l: f32| {
            *sizes
                .iter()
                .min_by(|a, b| ((**a as f32).log2() - l).abs().total_cmp(&((**b as f32).log2() - l).abs()))
                .unwrap()
        };
        // The shortest band is at least as long as asked, so it alone covers
        // everything above the bass.
        let mut n = *sizes.iter().find(|&&s| (s as f32).log2() >= lmin - 1e-4).unwrap_or(&MAX_WINDOW);
        let mut lengths = vec![n];
        while (n as f32).log2() < lmax - 0.01 && n < MAX_WINDOW {
            n = nearest((n as f32 * BAND_STEP).log2()).max(n + 2).min(MAX_WINDOW);
            lengths.push(n);
        }
        let ls: Vec<f32> = lengths.iter().map(|&n| (n as f32).log2()).collect();
        let bin_reach = 4.0 * WINDOW_SIGMAS / (2.0 * PI) * ((2 * spectrum::TAPERS - 1) as f32).sqrt();

        for (i, &n) in lengths.iter().enumerate() {
            let l = ls[i];
            let l_short = if i > 0 { ls[i - 1] } else { f32::NEG_INFINITY };
            let l_long = ls.get(i + 1).copied().unwrap_or(f32::INFINITY);
            let used: Vec<usize> = (0..grid.len()).filter(|&g| share(ideal[g], l, l_short, l_long) > 0.0).collect();
            let (Some(&first), Some(&last)) = (used.first(), used.last()) else {
                continue;
            };
            let f0 = if first == 0 { 0.0 } else { grid[first - 1] };
            let f1 = if last + 1 >= grid.len() { nyquist } else { grid[last + 1] };
            let bin_hz = sr / n as f32;
            // Every band also keeps everything below its own range, to stand
            // in for longer windows there until they have heard enough.
            let _ = f0;
            let lo_bin = 1;
            let hi_bin = (f1 / bin_hz + bin_reach).ceil() as usize + 1;

            // Analyze at the lowest sample rate that still holds the band:
            // the same window in seconds, a fraction of the work.
            let top_hz = hi_bin as f32 * bin_hz;
            let mut decim = 1;
            while decim * 2 < 1 << LEVELS
                && n / (decim * 2) >= MIN_WINDOW
                && n % (decim * 4) == 0
                && top_hz <= USABLE * sr / (decim * 2) as f32
            {
                decim *= 2;
            }
            let nd = n / decim;
            let win = self
                .windows
                .entry(nd)
                .or_insert_with(|| Arc::new(Windows::new(nd, &mut self.planner)))
                .clone();

            // Frames half a deviation apart sample the window's own time
            // detail; finer would add nothing, coarser would miss onsets.
            let hop = ((n as f32 / WINDOW_SIGMAS / 2.0) as i64 / decim as i64).max(1) * decim as i64;
            let j = (self.samples - n as i64 / 2).div_euclid(hop) + 1;
            self.bands.push(Band {
                n,
                decim,
                win,
                hop,
                bins: lo_bin..hi_bin.min(nd / 2),
                bin_hz,
                l,
                l_short,
                l_long,
                share_top: f1,
                standin: false,
                frames: VecDeque::new(),
                next_j: j,
                back_j: j,
            });
        }

        // Between the first stand-in and the shortest real window, more
        // stand-ins half an octave apart, so the newest bass sharpens step
        // by step instead of jumping from stripes to lines. Only the bass
        // waits that long, so they hold only the bass, at a low rate.
        let bass_top = self.bands.get(2).map_or(0.0, |b| b.share_top) * 1.25;
        let shortest_real = self.bands.get(1).map_or(0, |b| b.n);
        let mut extra = Vec::new();
        let mut n = self.bands[0].n;
        loop {
            n = nearest((n as f32 * BAND_STEP).log2()).max(n + 2);
            if bass_top <= 0.0 || n as f32 * 1.2 >= shortest_real as f32 {
                break;
            }
            let bin_hz = sr / n as f32;
            let hi_bin = (bass_top / bin_hz + bin_reach).ceil() as usize + 1;
            let top_hz = hi_bin as f32 * bin_hz;
            let mut decim = 1;
            while decim * 2 < 1 << LEVELS
                && n / (decim * 2) >= MIN_WINDOW
                && n % (decim * 4) == 0
                && top_hz <= USABLE * sr / (decim * 2) as f32
            {
                decim *= 2;
            }
            let nd = n / decim;
            let win = self
                .windows
                .entry(nd)
                .or_insert_with(|| Arc::new(Windows::new(nd, &mut self.planner)))
                .clone();
            let hop = ((n as f32 / WINDOW_SIGMAS / 2.0) as i64 / decim as i64).max(1) * decim as i64;
            let j = (self.samples - n as i64 / 2).div_euclid(hop) + 1;
            extra.push(Band {
                n,
                decim,
                win,
                hop,
                bins: 1..hi_bin.min(nd / 2),
                bin_hz,
                l: (n as f32).log2(),
                l_short: f32::NEG_INFINITY,
                l_long: f32::NEG_INFINITY,
                share_top: 0.0,
                standin: true,
                frames: VecDeque::new(),
                next_j: j,
                back_j: j,
            });
        }
        let real = self.bands.split_off(1);
        self.bands.extend(extra);
        self.bands.extend(real);
    }

    /// Queues frames whose audio has arrived, newest first, then older ones
    /// the shown history still lacks; drops frames scrolled out of it.
    fn queue_jobs(&mut self) {
        if self.key.is_none() {
            return;
        }
        let oldest_time = self.shown_rows().start * self.row_samples;
        let audio_from = self.levels[0].start;
        // Stand-ins are needed only past what the real bands cover.
        let real_covered = self
            .bands
            .iter()
            .filter(|b| !b.standin)
            .map(|b| b.covered())
            .min()
            .unwrap_or(i64::MIN);
        for (b, band) in self.bands.iter_mut().enumerate() {
            let half = band.n as i64 / 2;
            let level = &self.levels[band.decim.trailing_zeros() as usize];
            let ready = self.samples.min(level.end() * band.decim as i64);
            while band.next_j * band.hop + half <= ready {
                self.jobs.push_front((b, band.next_j));
                band.next_j += 1;
            }
            // Oldest center whose energy can still reach a shown row.
            let mut needed = oldest_time - half - band.hop;
            if band.standin {
                needed = needed.max(real_covered.saturating_sub(half + band.hop));
            }
            let min_center = needed.max(audio_from - half);
            while (band.back_j - 1) * band.hop >= min_center {
                band.back_j -= 1;
                self.jobs.push_back((b, band.back_j));
            }
            while band.frames.front().is_some_and(|f| f.center < needed - band.hop) {
                band.frames.pop_front();
            }
            if let Some(front) = band.frames.front() {
                band.back_j = band.back_j.max(front.center / band.hop).min(band.next_j);
            }
        }
    }

    /// Scrolls to the newest sample, clearing rows that come into view.
    fn advance(&mut self) {
        let new_now = (self.samples - 1).div_euclid(self.row_samples);
        if new_now == self.now_row {
            return;
        }
        let w = self.width;
        for row in (self.now_row + 1).max(new_now - self.height as i64 + 1)..=new_now {
            let s = self.slot(row);
            self.energy[s..s + w].fill(0.0);
            self.sharp[s..s + w].fill(0.0);
            self.hz_sum[s..s + w].fill(0.0);
            self.standin_energy[s..s + w].fill(0.0);
            self.standin_sharp[s..s + w].fill(0.0);
            self.standin_hz_sum[s..s + w].fill(0.0);
            self.level[s..s + w].fill(0.0);
        }
        let from = (self.now_row + 1).max(new_now - self.height as i64 + 1);
        self.mark(from, new_now);
        self.now_row = new_now;
    }

    /// Rows `first..=last` of the picture need drawing again.
    fn mark(&mut self, first: i64, last: i64) {
        if first > last {
            return;
        }
        self.dirty_rows = if self.dirty_rows.is_empty() {
            first..last + 1
        } else {
            self.dirty_rows.start.min(first)..self.dirty_rows.end.max(last + 1)
        };
    }

    /// Draws every kept frame for the current view.
    fn redraw(&mut self) {
        let sr = self.sample_rate.max(1) as f32;
        self.row_samples = ((self.view.seconds * sr / self.visible.max(1) as f32).round() as i64).max(1);
        let margin = (MAX_LAG * sr / self.row_samples as f32).ceil() as usize + 2;
        self.height = self.visible.max(1) + margin;
        let (w, h) = (self.width, self.height);
        self.energy = vec![0.0; w * h];
        self.sharp = vec![0.0; w * h];
        self.hz_sum = vec![0.0; w * h];
        self.standin_energy = vec![0.0; w * h];
        self.standin_sharp = vec![0.0; w * h];
        self.standin_hz_sum = vec![0.0; w * h];
        self.standin_rows = 0..0;
        self.level = vec![0.0; w * h];
        self.image = vec![0; w * h * 4];
        self.full = true;
        self.now_row = (self.samples - 1).div_euclid(self.row_samples);
        if w == 0 {
            return;
        }
        let canvas = self.canvas();
        let rows = self.shown_rows();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let per = ((rows.end - rows.start) as usize).div_ceil(threads).max(1) as i64;
        let bands = &self.bands;
        let row_samples = self.row_samples;
        let sr = self.sample_rate as f32;
        let shift = self.window_shift;
        std::thread::scope(|scope| {
            for t in 0..threads as i64 {
                let stripe = (rows.start + t * per)..(rows.start + (t + 1) * per).min(rows.end);
                if stripe.is_empty() {
                    continue;
                }
                let canvas = &canvas;
                scope.spawn(move || {
                    let (mut ty, mut tx) = (Vec::new(), Vec::new());
                    for band in bands.iter().filter(|b| !b.standin) {
                        let weight = |hz: f32, _: f64| band.weight(window_log2(hz, sr, shift));
                        let reach = band.n as i64 / 2 + band.hop;
                        let t0 = stripe.start * row_samples - reach;
                        let t1 = stripe.end * row_samples + reach;
                        let i0 = band.frames.partition_point(|f| f.center < t0);
                        let i1 = band.frames.partition_point(|f| f.center <= t1);
                        for frame in band.frames.range(i0..i1) {
                            canvas.draw(band, frame, &stripe, f32::INFINITY, &weight, &mut ty, &mut tx);
                        }
                    }
                });
            }
        });
        self.relevel(rows.start, self.now_row);
        self.draw_standins();
    }

    pub fn busy(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// Analyzes queued frames for up to the time budget, drawing and keeping
    /// each.
    pub fn update(&mut self) {
        let started = Instant::now();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut first_row = i64::MAX;
        let (mut ty, mut tx) = (Vec::new(), Vec::new());
        let sr = self.sample_rate as f32;
        let shift = self.window_shift;
        let mut any = false;
        while !self.jobs.is_empty() && started.elapsed() < BUDGET {
            any = true;
            let take = self.jobs.len().min(threads * 4);
            let batch: Vec<(usize, i64)> = self.jobs.drain(..take).collect();
            let frames = self.analyze_batch(&batch, threads);
            if self.width > 0 {
                let canvas = self.canvas();
                let rows = self.shown_rows();
                for (b, frame) in &frames {
                    let band = &self.bands[*b];
                    if band.standin {
                        continue;
                    }
                    let weight = |hz: f32, _: f64| band.weight(window_log2(hz, sr, shift));
                    canvas.draw(band, frame, &rows, f32::INFINITY, &weight, &mut ty, &mut tx);
                    let reach = (self.bands[*b].n as i64 / 2 + self.bands[*b].hop) / self.row_samples + 1;
                    first_row = first_row.min(frame.center / self.row_samples - reach);
                }
            }
            for (b, frame) in frames {
                self.bands[b].insert(frame);
            }
        }
        if first_row != i64::MAX {
            self.relevel(first_row, self.now_row);
        }
        if any {
            self.draw_standins();
        }
    }

    fn analyze_batch(&self, batch: &[(usize, i64)], threads: usize) -> Vec<(usize, Frame)> {
        let sr = self.sample_rate as f32;
        let bands = &self.bands;
        let levels = &self.levels;
        let work = |tid: usize, step: usize| {
            let mut ws = Workspace::new();
            let mut points: Vec<Point> = Vec::new();
            let mut samples = Vec::new();
            let mut out = Vec::new();
            for &(b, j) in batch.iter().skip(tid).step_by(step) {
                let band = &bands[b];
                let d = band.decim as i64;
                let center = j * band.hop;
                let s0 = (center - band.n as i64 / 2) / d;
                let level = &levels[band.decim.trailing_zeros() as usize];
                samples.clear();
                samples.extend((0..band.win.n as i64).map(|i| level.get(s0 + i)));
                points.clear();
                spectrum::analyze(&band.win, &mut ws, &samples, sr / d as f32, band.bins.clone(), &mut points);
                let q = |v: f32| (v * 64.0).round().clamp(0.0, 255.0) as u8;
                let mut frame = Frame { center, pieces: Vec::with_capacity(points.len()) };
                for p in &points {
                    let e = p.energy;
                    if e > 0.0 {
                        frame.pieces.push(Piece {
                            hz: p.hz,
                            dt: p.dt.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16,
                            energy: pack(e),
                            spread_f: q(p.spread_f),
                            spread_t: q(p.spread_t),
                        });
                    }
                }
                out.push((b, frame));
            }
            out
        };
        // Starting threads costs about as much as a few short frames, so
        // small batches, as live audio brings, run here.
        let work_samples: usize = batch.iter().map(|&(b, _)| bands[b].win.n).sum();
        if batch.len() < 4 || threads == 1 || work_samples < 1 << 15 {
            return work(0, 1);
        }
        let step = threads.min(batch.len());
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..step).map(|t| scope.spawn(move || work(t, step))).collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    }

    fn relevel(&mut self, first: i64, last: i64) {
        if self.width == 0 {
            return;
        }
        let w = self.width;
        let floor = self.view.floor;
        let first = first.max(self.shown_rows().start);
        for row in first..=last {
            let s = self.slot(row);
            let (energy, standin) = (&self.energy[s..s + w], &self.standin_energy[s..s + w]);
            for ((l, &e), &se) in self.level[s..s + w].iter_mut().zip(energy).zip(standin) {
                *l = level(e + se, floor);
            }
        }
        self.mark(first, last);
    }

    /// Shows the picture up to sample `at`, as close as the kept rows allow.
    pub fn show(&mut self, at: i64) {
        self.shown_top = Some((at - 1).div_euclid(self.row_samples));
    }

    /// Newest row on screen.
    fn top_row(&self) -> i64 {
        let lowest = self.now_row - (self.height - self.visible.min(self.height)) as i64;
        self.shown_top.map_or(self.now_row, |r| r.clamp(lowest, self.now_row))
    }

    /// Rows of the grid on screen.
    pub fn visible_rows(&self) -> usize {
        self.visible.min(self.height)
    }

    fn row_at(&self, y: f32) -> i64 {
        self.top_row() - (y.max(0.0) as i64).min(self.visible_rows() as i64 - 1)
    }

    /// Level in dB of the pixel at (x, y).
    pub fn db_at(&self, x: f32, y: f32) -> f32 {
        let row = self.row_at(y);
        if !self.row_shown(row) || x < 0.0 || x as usize >= self.width {
            return f32::NEG_INFINITY;
        }
        let i = self.slot(row) + x as usize;
        10.0 * (self.energy[i] + self.standin_energy[i] + 1e-30).log10()
    }

    /// The strongest line between columns `x0` and `x1` at row `y`, as its
    /// exact frequency and level in dB. Each pixel keeps the power-weighted
    /// frequency of the sharp energy in it, so this is finer than a pixel.
    pub fn line_near(&self, y: f32, x0: f32, x1: f32) -> Option<(f32, f32)> {
        if self.width == 0 {
            return None;
        }
        let row = self.row_at(y);
        let rows: Vec<i64> = (row - 1..=row + 1).filter(|&r| self.row_shown(r)).collect();
        if rows.is_empty() {
            return None;
        }
        let c0 = (x0.floor().max(0.0) as usize).min(self.width - 1);
        let c1 = (x1.ceil().max(0.0) as usize).min(self.width - 1);
        let column = |c: usize| -> (f32, f32, f32) {
            rows.iter().fold((0.0, 0.0, 0.0), |(e, sh, h), &r| {
                let i = self.slot(r) + c;
                (
                    e + self.energy[i] + self.standin_energy[i],
                    sh + self.sharp[i] + self.standin_sharp[i],
                    h + self.hz_sum[i] + self.standin_hz_sum[i],
                )
            })
        };
        let peak = (c0..=c1).max_by(|&a, &b| column(a).1.total_cmp(&column(b).1))?;
        let (mut e, mut sh, mut h) = (0.0, 0.0, 0.0);
        for c in peak.saturating_sub(1)..=(peak + 1).min(self.width - 1) {
            let (ce, csh, ch) = column(c);
            e += ce;
            sh += csh;
            h += ch;
        }
        if sh <= 0.0 {
            return None;
        }
        Some((h / sh, 10.0 * (e / rows.len() as f32).log10()))
    }

    /// Ring row of `image` shown at the top.
    pub fn top_slot(&self) -> usize {
        if self.height == 0 || self.width == 0 { 0 } else { self.slot(self.top_row()) / self.width }
    }

    /// Colors one row of the grid into `image`.
    fn compose_row(&mut self, row: i64) {
        let w = self.width;
        let s = self.slot(row);
        let shown = self.row_shown(row);
        let out = &mut self.image[s * 4..(s + w) * 4];
        if !shown {
            out.fill(0);
            return;
        }
        for (px, &l) in out.chunks_exact_mut(4).zip(&self.level[s..s + w]) {
            px.copy_from_slice(&self.lut[(l * 1023.0 + 0.5) as usize]);
        }
    }

    /// Draws again the rows of `image` that changed, and returns them as
    /// ring row ranges; empty if none did.
    pub fn compose(&mut self) -> Vec<Range<usize>> {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let hi = h as i64;
        let rows = if self.full {
            self.now_row - hi + 1..self.now_row + 1
        } else {
            let shown = self.shown_rows();
            self.dirty_rows.start.max(shown.start)..self.dirty_rows.end.min(shown.end)
        };
        self.full = false;
        self.dirty_rows = 0..0;
        if rows.is_empty() {
            return Vec::new();
        }
        for row in rows.clone() {
            self.compose_row(row);
        }
        let a = rows.start.rem_euclid(hi) as usize;
        let n = (rows.end - rows.start) as usize;
        if a + n <= h { vec![a..a + n] } else { vec![a..h, 0..a + n - h] }
    }

    /// The picture as shown: `visible_rows` rows, newest at the top.
    pub fn display_image(&self) -> Vec<u8> {
        let stride = self.width * 4;
        let mut out = Vec::with_capacity(self.image.len());
        let top = self.top_row();
        for y in 0..self.visible_rows() {
            let s = self.slot(top - y as i64) * 4;
            out.extend_from_slice(&self.image[s..s + stride]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `signal` through the engine at the given view until analyzed.
    pub fn render(signal: &[f32], sr: u32, w: usize, h: usize, view: View) -> Engine {
        let mut ring = vec![0.0; AUDIO_LEN];
        for (i, &s) in signal.iter().enumerate() {
            ring[i % AUDIO_LEN] = s;
        }
        let mut engine = Engine::new();
        engine.pull(&ring, signal.len() as u64, 0, sr, w, h, view);
        while engine.busy() {
            engine.update();
        }
        engine.compose();
        engine
    }

    /// Times a window resize over ten seconds of SPECTRUM_RAW.
    #[test]
    #[ignore]
    fn bench_resize() {
        let raw = std::fs::read(std::env::var("SPECTRUM_RAW").unwrap()).unwrap();
        let clip: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let sr = 48000;
        let signal: Vec<f32> = (0..sr as usize * 10).map(|i| clip[i % clip.len()]).collect();
        crate::run_unthrottled();
        let view = View::new(true, 24000.0);
        let mut e = render(&signal, sr, 1600, 1000, view);
        let mut ring = vec![0.0; AUDIO_LEN];
        for (i, &s) in signal.iter().enumerate() {
            ring[i % AUDIO_LEN] = s;
        }
        let pieces: usize = e.bands.iter().map(|b| b.frames.iter().map(|f| f.pieces.len()).sum::<usize>()).sum();
        for k in 0..5 {
            let t = Instant::now();
            e.pull(&ring, signal.len() as u64, 0, sr, 1600 + k * 7, 1000 + k * 5, view);
            let pulled = t.elapsed();
            e.update();
            e.compose();
            eprintln!("resize: pull {pulled:?}, total {:?}, pieces {pieces}", t.elapsed());
        }
    }

    /// Music-like test audio: gliding harmonics, a bass line, clicks and
    /// noise.
    fn busy_signal(sr: u32, seconds: f32) -> Vec<f32> {
        let mut seed = 1u32;
        let mut phase = [0.0f32; 4];
        (0..(sr as f32 * seconds) as usize)
            .map(|i| {
                let t = i as f32 / sr as f32;
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 9) as f32 / (1u32 << 23) as f32 - 0.5;
                let f0 = 220.0 * 2f32.powf((t * 0.7).sin() + 0.02 * (t * 37.0).sin());
                let mut s = 0.0;
                for (k, p) in phase.iter_mut().enumerate() {
                    *p += 2.0 * PI * f0 * (k + 1) as f32 / sr as f32;
                    s += 0.1 / (k + 1) as f32 * p.sin();
                }
                let bass = 0.1 * (2.0 * PI * 55.0 * (1.0 + (t * 0.5).floor() % 3.0) * t).sin();
                let click = if i % (sr as usize / 4) < 8 { 0.5 } else { 0.0 };
                s + bass + click + 0.01 * noise
            })
            .collect()
    }

    /// Times live operation: 10 ms packets, each pulled, analyzed and
    /// composed, as the window does.
    #[test]
    #[ignore]
    fn bench_live() {
        let sr = 48000;
        let signal = busy_signal(sr, 12.0);
        crate::run_unthrottled();
        let (w, h) = (1600, 1000);
        let view = View::new(true, 24000.0);
        let mut ring = vec![0.0; AUDIO_LEN];
        let mut engine = Engine::new();
        let mut total = 0usize;
        let (mut pull, mut update, mut compose) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        let mut packets = 0;
        while total + 480 <= signal.len() {
            for _ in 0..480 {
                ring[total % AUDIO_LEN] = signal[total];
                total += 1;
            }
            let t0 = Instant::now();
            engine.pull(&ring, total as u64, 0, sr, w, h, view);
            let t1 = Instant::now();
            engine.update();
            let t2 = Instant::now();
            engine.compose();
            let t3 = Instant::now();
            // The first seconds fill the history; time the steady state.
            if total > 7 * sr as usize {
                pull += t1 - t0;
                update += t2 - t1;
                compose += t3 - t2;
                packets += 1;
            }
        }
        let per = |d: Duration| d / packets;
        eprintln!(
            "per 10 ms packet: pull {:?}, update {:?}, compose {:?}, busy {}",
            per(pull),
            per(update),
            per(compose),
            engine.busy()
        );
        let t = Instant::now();
        engine.pull(&ring, total as u64, 0, sr, w + 7, h + 5, view);
        while engine.busy() {
            engine.update();
        }
        engine.compose();
        eprintln!("redraw at a new size {:?}", t.elapsed());
    }

    /// A longer window analyzes the kept audio again and still shows the
    /// tone where it is.
    #[test]
    fn window_change_reanalyzes() {
        let sr = 48000;
        let signal: Vec<f32> = (0..sr as usize * 3)
            .map(|i| 0.1 * (2.0 * PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let view = View { seconds: 2.0, ..View::new(false, 24000.0) };
        let mut e = render(&signal, sr, 1000, 300, view);
        let mut ring = vec![0.0; AUDIO_LEN];
        ring[..signal.len()].copy_from_slice(&signal);
        for step in [2, -2] {
            let longer = View { window_step: step, ..view };
            e.pull(&ring, signal.len() as u64, 0, sr, 1000, 300, longer);
            while e.busy() {
                e.update();
            }
            let n = e.bands.iter().find(|b| !b.standin).unwrap().n;
            let (hz, _) = e.line_near(150.0, 0.0, 1000.0).expect("tone shows");
            assert!((hz - 440.0).abs() < 1.0, "step {step}: {hz} Hz, shortest window {n}");
        }
    }

    #[test]
    fn readout_tells_neighbouring_semitones_apart() {
        let sr = 48000;
        let signal: Vec<f32> = (0..sr as usize * 3)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.1 * (2.0 * PI * 440.0 * t).sin() + 0.1 * (2.0 * PI * 466.16 * t).sin()
            })
            .collect();
        let view = View { seconds: 4.0, ..View::new(false, 24000.0) };
        let (w, h) = (1024, 400);
        let e = render(&signal, sr, w, h, view);
        let x = |hz: f32| view.x_of(hz, w as f32);
        let y = 200.0;
        let (hz, db) = e.line_near(y, x(466.16) - 3.0, x(466.16) + 3.0).unwrap();
        // A neighbour a semitone away pulls a little: within 2 cents.
        assert!((hz - 466.16).abs() < 0.5, "{hz}");
        assert!((db + 20.0).abs() < 2.0, "{db}");
        let (low, _) = e.line_near(y, x(440.0) - 3.0, x(440.0) + 3.0).unwrap();
        assert!((low - 440.0).abs() < 0.5, "{low}");
    }

    #[test]
    fn live_packets_draw() {
        let sr = 48000;
        let mut ring = vec![0.0; AUDIO_LEN];
        let mut engine = Engine::new();
        let view = View::new(false, 24000.0);
        let mut total = 0usize;
        for _ in 0..300 {
            for _ in 0..480 {
                ring[total % AUDIO_LEN] = 0.1 * (2.0 * PI * 440.0 * total as f32 / sr as f32).sin();
                total += 1;
            }
            engine.pull(&ring, total as u64, 0, sr, 400, 300, view);
            engine.update();
        }
        engine.compose();
        let lit = engine.energy.iter().filter(|&&e| e > 1e-6).count();
        assert!(lit > 100, "lit pixels {lit}, frames {:?}", engine.bands.iter().map(|b| (b.frames.len(), b.next_j, b.back_j)).collect::<Vec<_>>());
    }

    /// A bass tone shows at the newest moment, before its long window has
    /// heard enough, through a shorter stand-in.
    #[test]
    fn bass_shows_at_once() {
        let sr = 48000;
        let mut ring = vec![0.0; AUDIO_LEN];
        let mut engine = Engine::new();
        let view = View::new(true, 24000.0);
        let mut total = 0usize;
        for _ in 0..300 {
            for _ in 0..480 {
                ring[total % AUDIO_LEN] = 0.1 * (2.0 * PI * 55.0 * total as f32 / sr as f32).sin();
                total += 1;
            }
            engine.pull(&ring, total as u64, 0, sr, 400, 300, view);
            while engine.busy() {
                engine.update();
            }
        }
        engine.compose();
        let x = engine.view.x_of(55.0, 400.0) as i64;
        for back in 0..4 {
            let y = back;
            let peak = (x - 3..=x + 3).map(|x| engine.db_at(x as f32, y as f32)).fold(f32::MIN, f32::max);
            let far = engine.db_at(engine.view.x_of(2000.0, 400.0), y as f32);
            assert!(peak > far + 20.0, "row {back} from the top: {peak} dB at 55 Hz vs {far} far away");
        }
    }

    /// Renders the f32 mono 48 kHz file in SPECTRUM_RAW to SPECTRUM_OUT as
    /// PPM. SPECTRUM_LOG=1 for a log axis, SPECTRUM_HI for the top Hz.
    #[test]
    #[ignore]
    fn render_file() {
        let raw = std::fs::read(std::env::var("SPECTRUM_RAW").unwrap()).unwrap();
        let signal: Vec<f32> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let sr = 48000;
        let log = std::env::var("SPECTRUM_LOG").is_ok();
        let mut view = View::new(log, sr as f32 / 2.0);
        if let Ok(hi) = std::env::var("SPECTRUM_HI") {
            view.hi = hi.parse().unwrap();
        }
        if let Ok(lo) = std::env::var("SPECTRUM_LO") {
            view.lo = lo.parse().unwrap();
        }
        view.seconds = signal.len() as f32 / sr as f32;
        let (w, h) = (1024, 600);
        crate::run_unthrottled();
        let started = Instant::now();
        let e = render(&signal, sr, w, h, view);
        eprintln!(
            "bands {:?} in {:?}",
            e.bands.iter().map(|b| (b.n, b.decim, b.hop, b.frames.iter().map(|f| f.pieces.len()).sum::<usize>())).collect::<Vec<_>>(),
            started.elapsed()
        );
        let mut ppm = format!("P6 {w} {h} 255\n").into_bytes();
        for px in e.display_image().chunks_exact(4) {
            ppm.extend([px[2], px[1], px[0]]);
        }
        std::fs::write(std::env::var("SPECTRUM_OUT").unwrap(), ppm).unwrap();
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;

    /// Plays the f32 mono 48 kHz file in SPECTRUM_RAW as live audio, 10 ms at
    /// a time with one paint each, stopping after SPECTRUM_STOP seconds, and
    /// writes what the screen shows to SPECTRUM_OUT as PPM. Log axis, 2 s.
    #[test]
    #[ignore]
    fn render_live() {
        let raw = std::fs::read(std::env::var("SPECTRUM_RAW").unwrap()).unwrap();
        let signal: Vec<f32> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let sr = 48000;
        let stop: f32 = std::env::var("SPECTRUM_STOP").map_or(3.0, |v| v.parse().unwrap());
        let mut view = View::new(true, sr as f32 / 2.0);
        view.seconds = 2.0;
        let (w, h) = (800, 600);
        let mut ring = vec![0.0; AUDIO_LEN];
        let mut engine = Engine::new();
        let mut total = 0usize;
        crate::run_unthrottled();
        while (total as f32) < stop * sr as f32 {
            for _ in 0..480 {
                ring[total % AUDIO_LEN] = signal[total % signal.len()];
                total += 1;
            }
            engine.pull(&ring, total as u64, 0, sr, w, h, view);
            engine.update();
        }
        engine.compose();
        let mut ppm = format!("P6 {w} {h} 255
").into_bytes();
        for px in engine.display_image().chunks_exact(4) {
            ppm.extend([px[2], px[1], px[0]]);
        }
        std::fs::write(std::env::var("SPECTRUM_OUT").unwrap(), ppm).unwrap();
    }
}

#[cfg(test)]
mod view_tests {
    use super::*;

    #[test]
    fn log_zoom_keeps_cursor_and_round_trips() {
        let start = View::new(true, 24000.0);
        let mut v = start;
        let w = 1000.0;
        let under = v.hz_at(300.0, w);
        for _ in 0..6 {
            v.zoom(0.3, 0.85, 24000.0);
            assert!((v.hz_at(300.0, w) / under - 1.0).abs() < 1e-3, "{} vs {under}", v.hz_at(300.0, w));
        }
        for _ in 0..6 {
            v.zoom(0.3, 1.0 / 0.85, 24000.0);
        }
        assert!((v.lo / start.lo - 1.0).abs() < 1e-3 && (v.hi / start.hi - 1.0).abs() < 1e-3, "{v:?}");
        v.zoom(0.5, 0.5, 24000.0);
        let span = (v.hi / v.lo).ln();
        v.pan(0.25, 24000.0);
        assert!(((v.hi / v.lo).ln() / span - 1.0).abs() < 1e-3, "pan kept span {v:?}");
    }
}
