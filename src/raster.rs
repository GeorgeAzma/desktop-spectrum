//! Analysis matched to the view, drawn one pixel per row and column.
//!
//! Every window trades time detail for frequency detail: its blur in time
//! times its blur in frequency is fixed. The useful trade depends on what is
//! on screen. The window here is chosen so its blur covers the same number of
//! pixels across as down, at every frequency on screen. Zooming into
//! frequencies lengthens it to separate closer tones; zooming into time
//! shortens it to separate closer events. On a log axis a pixel spans more Hz
//! the higher it is, so high frequencies get short windows and react fast,
//! while low ones get the long windows they need.
//!
//! Where the ideal length changes across the screen, nearby lengths are
//! analyzed and blended by frequency. Each pixel row is a fixed slice of time
//! and each column a slice of the axis, so the image is never resampled.

use crate::spectrum::{self, Point, WINDOW_SIGMAS, Windows, Workspace, fast_sizes};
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
const DEFAULT_SECONDS: f32 = 10.0;
const MIN_SECONDS: f32 = 0.25;
const MAX_SECONDS: f32 = 60.0;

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
const BUDGET: Duration = Duration::from_millis(10);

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
}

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

    /// Hz one pixel spans at `hz`.
    fn hz_per_px(&self, hz: f32, width: f32) -> f32 {
        if self.log {
            hz * (self.hi / self.lo).ln() / width
        } else {
            (self.hi - self.lo) / width
        }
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

/// Everything the analysis depends on; a change means analyzing again.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    sample_rate: u32,
    width: usize,
    height: usize,
    lo: f32,
    hi: f32,
    log: bool,
    seconds: f32,
}

/// One window length, used for the frequencies where it fits the view.
struct Band {
    /// Window length in original samples.
    n: usize,
    /// Audio is analyzed at the sample rate divided by this.
    decim: usize,
    /// Windows at the reduced rate.
    win: Arc<Windows>,
    hop: i64,
    next_start: i64,
    bins: Range<usize>,
    /// log2 of this length and its shorter and longer neighbours.
    l: f32,
    l_short: f32,
    l_long: f32,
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
        share(l, self.l, self.l_short, self.l_long)
    }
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

/// Read-only state the analysis threads share.
struct Ctx<'a> {
    view: View,
    width: f32,
    sample_rate: u32,
    row_samples: f64,
    bands: &'a [Band],
    l_range: (f32, f32),
}

impl Ctx<'_> {
    /// log2 of the window length whose blur covers as many pixels across as
    /// down at `hz`.
    ///
    /// A Gaussian of deviation σ seconds blurs time by σ/√2 and frequency by
    /// 1/(2√2·πσ). Equal pixel counts give σ² = row seconds / (2π·Hz per px).
    fn window_log2(&self, hz: f32) -> f32 {
        let sr = self.sample_rate as f32;
        let row = self.row_samples as f32 / sr;
        let per_px = self.view.hz_per_px(hz.max(1.0), self.width).max(1e-6);
        let sigma = (row / (2.0 * PI * per_px)).sqrt() * sr;
        (WINDOW_SIGMAS * sigma)
            .log2()
            .clamp(self.l_range.0, self.l_range.1)
    }
}

/// Energy moved onto the grid.
struct Deposit {
    /// Row coordinate: row r spans [r, r+1).
    y: f64,
    x: f32,
    /// Half-width in rows of the time spread.
    spread: f32,
    energy: f32,
    hz: f32,
}

pub struct Engine {
    planner: FftPlanner<f32>,
    windows: HashMap<usize, Arc<Windows>>,
    key: Option<Key>,
    view: View,
    width: usize,
    height: usize,
    row_samples: i64,
    bands: Vec<Band>,
    /// Frames to analyze, newest first: band, first sample.
    jobs: VecDeque<(usize, i64)>,
    /// Per pixel, `height` rows indexed by row % height: power, power-weighted
    /// frequency, and brightness 0..1.
    energy: Vec<f32>,
    hz_sum: Vec<f32>,
    level: Vec<f32>,
    /// Row holding the newest sample; shown at the top.
    now_row: i64,
    samples: i64,
    /// Recent audio at the full rate and at successive halvings of it.
    levels: Vec<Level>,
    fir: Vec<f32>,
    /// Which capture session the audio came from.
    stream: u64,
    lut: Vec<[u8; 4]>,
    pub image: Vec<u8>,
    dirty: bool,
}

fn level(energy: f32, floor: f32) -> f32 {
    let db = 10.0 * (energy + 1e-30).log10();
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
            key: None,
            view: View::new(false, 24000.0),
            width: 0,
            height: 0,
            row_samples: 1,
            bands: Vec::new(),
            jobs: VecDeque::new(),
            energy: Vec::new(),
            hz_sum: Vec::new(),
            level: Vec::new(),
            now_row: -1,
            samples: 0,
            levels: (0..LEVELS).map(|_| Level::default()).collect(),
            fir: halving_filter(),
            stream: 0,
            lut: (0..1024).map(|i| color(i as f32 / 1023.0)).collect(),
            image: Vec::new(),
            dirty: true,
        }
    }

    fn slot(&self, row: i64) -> usize {
        row.rem_euclid(self.height as i64) as usize * self.width
    }

    fn row_shown(&self, row: i64) -> bool {
        row <= self.now_row && row > self.now_row - self.height as i64 && row >= 0
    }

    fn ctx(&self, sample_rate: u32) -> Ctx<'_> {
        let ls = (MIN_WINDOW as f32).log2();
        let ll = (MAX_WINDOW as f32).log2();
        Ctx {
            view: self.view,
            width: self.width as f32,
            sample_rate,
            row_samples: self.row_samples as f64,
            bands: &self.bands,
            l_range: (ls, ll),
        }
    }

    /// Takes new audio from the shared ring and notices view changes. Call
    /// while holding the lock; the analysis itself runs in `update`.
    pub fn pull(
        &mut self,
        ring: &[f32],
        total: u64,
        stream: u64,
        sample_rate: u32,
        width: usize,
        height: usize,
        view: View,
    ) {
        let key = Key {
            sample_rate,
            width,
            height,
            lo: view.lo,
            hi: view.hi,
            log: view.log,
            seconds: view.seconds,
        };
        let floor_changed = view.floor != self.view.floor;
        self.view = view;
        let total = total as i64;

        // A new source starts a new history; what came before is silence.
        if stream != self.stream {
            self.stream = stream;
            self.key = None;
            for (k, level) in self.levels.iter_mut().enumerate() {
                level.data.clear();
                level.start = total >> k;
            }
        }

        if self.key != Some(key) {
            self.key = Some(key);
            self.width = width;
            self.height = height.max(1);
            self.samples = total;
            self.plan(sample_rate);
        } else if floor_changed {
            self.relevel(self.now_row - self.height as i64 + 1, self.now_row);
        }

        // Keep enough audio to analyze the longest history again.
        let keep_from =
            (total - (MAX_SECONDS * sample_rate as f32) as i64 - 2 * MAX_WINDOW as i64).max(0);
        let oldest_in_ring = total - AUDIO_LEN as i64;
        let have = self.levels[0].end();
        if have > total || have < oldest_in_ring {
            for (k, level) in self.levels.iter_mut().enumerate() {
                level.data.clear();
                level.start = keep_from >> k;
            }
        }
        for i in self.levels[0].end()..total {
            let s = if i < 0 || i < oldest_in_ring {
                0.0
            } else {
                ring[i as usize % AUDIO_LEN]
            };
            self.levels[0].data.push(s);
        }
        for k in 1..LEVELS {
            let (parents, rest) = self.levels.split_at_mut(k);
            rest[0].extend_from(&parents[k - 1], &self.fir);
        }
        if keep_from - self.levels[0].start > (AUDIO_LEN / 4) as i64 {
            for (k, level) in self.levels.iter_mut().enumerate() {
                let excess = ((keep_from >> k) - level.start).clamp(0, level.data.len() as i64);
                level.data.drain(..excess as usize);
                level.start += excess;
            }
        }

        self.advance(total);
    }

    /// Lays out bands for the current view and queues the whole history.
    fn plan(&mut self, sample_rate: u32) {
        let (w, h) = (self.width, self.height);
        self.energy = vec![0.0; w * h];
        self.hz_sum = vec![0.0; w * h];
        self.level = vec![0.0; w * h];
        self.jobs.clear();
        self.bands.clear();
        self.dirty = true;
        self.row_samples = ((self.view.seconds * sample_rate as f32 / h as f32).round() as i64).max(1);
        self.now_row = (self.samples - 1).div_euclid(self.row_samples);
        if w == 0 {
            return;
        }

        // Ideal window length at every column.
        let ideal: Vec<f32> = {
            let ctx = self.ctx(sample_rate);
            (0..w)
                .map(|x| ctx.window_log2(self.view.hz_at(x as f32 + 0.5, w as f32)))
                .collect()
        };
        let lmin = ideal.iter().copied().fold(f32::INFINITY, f32::min);
        let lmax = ideal.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let sizes = fast_sizes(MIN_WINDOW, MAX_WINDOW);
        let nearest = |l: f32| {
            *sizes
                .iter()
                .min_by(|a, b| {
                    ((**a as f32).log2() - l)
                        .abs()
                        .total_cmp(&((**b as f32).log2() - l).abs())
                })
                .unwrap()
        };
        let mut lengths = Vec::new();
        if lmax - lmin < 0.05 {
            lengths.push(nearest((lmin + lmax) / 2.0));
        } else {
            let mut n = *sizes
                .iter()
                .rev()
                .find(|&&s| (s as f32).log2() <= lmin)
                .unwrap_or(&sizes[0]);
            lengths.push(n);
            while ((n as f32).log2()) < lmax && n < MAX_WINDOW {
                let next = nearest((n as f32 * BAND_STEP).log2()).max(n + 2);
                n = next.min(MAX_WINDOW);
                lengths.push(n);
            }
        }
        let ls: Vec<f32> = lengths.iter().map(|&n| (n as f32).log2()).collect();

        let bin_reach = 4.0 * WINDOW_SIGMAS / (2.0 * PI) * ((2 * spectrum::TAPERS - 1) as f32).sqrt();
        let oldest_row = self.now_row - h as i64 + 1;
        for (i, &n) in lengths.iter().enumerate() {
            let l = ls[i];
            let l_short = if i > 0 { ls[i - 1] } else { f32::NEG_INFINITY };
            let l_long = ls.get(i + 1).copied().unwrap_or(f32::INFINITY);
            // Frequencies where this band counts, widened by a pixel.
            let used: Vec<usize> = (0..w).filter(|&x| share(ideal[x], l, l_short, l_long) > 0.0).collect();
            let (Some(&first), Some(&last)) = (used.first(), used.last()) else {
                continue;
            };
            let sr = sample_rate as f32;
            let bin_hz = sr / n as f32;
            let f0 = self.view.hz_at(first as f32 - 1.0, w as f32).max(0.0);
            let f1 = self.view.hz_at(last as f32 + 2.0, w as f32);
            let lo_bin = (f0 / bin_hz - bin_reach).floor().max(1.0) as usize;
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

            // A frame per row keeps steady tones unbroken and puts each onset
            // in its own row; frames at most 1.5 deviations apart leave no
            // audio unseen.
            let sigma = n as f32 / WINDOW_SIGMAS;
            let hop = (self.row_samples as f32).min(1.5 * sigma) as i64;
            let hop = (hop / decim as i64).max(1) * decim as i64;

            // Frames whose energy can reach the oldest shown row.
            let half = n as i64 / 2;
            let oldest_time = oldest_row * self.row_samples;
            let j0 = (oldest_time - half).div_euclid(hop);
            self.bands.push(Band {
                n,
                decim,
                win,
                hop,
                next_start: j0 * hop - half,
                bins: lo_bin..hi_bin.min(nd / 2),
                l,
                l_short,
                l_long,
            });
        }
        self.queue_new_frames();
    }

    /// Queues frames whose audio has fully arrived, newest at the front.
    fn queue_new_frames(&mut self) {
        for (b, band) in self.bands.iter_mut().enumerate() {
            let n = band.n as i64;
            let level = &self.levels[band.decim.trailing_zeros() as usize];
            let ready = self.samples.min(level.end() * band.decim as i64);
            while band.next_start + n <= ready {
                self.jobs.push_front((b, band.next_start));
                band.next_start += band.hop;
            }
        }
    }

    /// Scrolls to `total` samples, clearing rows that come into view.
    fn advance(&mut self, total: i64) {
        if total == self.samples && self.bands.iter().all(|b| b.next_start + (b.n as i64) > total) {
            return;
        }
        self.samples = total;
        let new_now = (total - 1).div_euclid(self.row_samples);
        let h = self.height as i64;
        for row in (self.now_row + 1).max(new_now - h + 1)..=new_now {
            let s = self.slot(row);
            let w = self.width;
            self.energy[s..s + w].fill(0.0);
            self.hz_sum[s..s + w].fill(0.0);
            self.level[s..s + w].fill(0.0);
        }
        if new_now != self.now_row {
            self.dirty = true;
        }
        self.now_row = new_now;
        self.queue_new_frames();
    }

    pub fn busy(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// Analyzes queued frames for up to the time budget.
    pub fn update(&mut self, sample_rate: u32) {
        let started = Instant::now();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut first_row = i64::MAX;
        while !self.jobs.is_empty() && started.elapsed() < BUDGET {
            let take = self.jobs.len().min(threads * 4);
            let batch: Vec<(usize, i64)> = self.jobs.drain(..take).collect();
            let deposits = self.analyze_batch(&batch, sample_rate, threads);
            first_row = first_row.min(self.deposit(&deposits));
        }
        if first_row != i64::MAX {
            self.relevel(first_row, self.now_row);
        }
    }

    fn analyze_batch(&self, batch: &[(usize, i64)], sample_rate: u32, threads: usize) -> Vec<Deposit> {
        let ctx = self.ctx(sample_rate);
        let levels = &self.levels;
        let work = |tid: usize, step: usize| {
            let mut ws = Workspace::new();
            let mut points: Vec<Point> = Vec::new();
            let mut frame = Vec::new();
            let mut out = Vec::new();
            for &(b, start) in batch.iter().skip(tid).step_by(step) {
                let band = &ctx.bands[b];
                let n = band.n;
                let d = band.decim as i64;
                let level = &levels[band.decim.trailing_zeros() as usize];
                let s0 = start / d;
                frame.clear();
                frame.extend((0..band.win.n as i64).map(|i| level.get(s0 + i)));
                points.clear();
                let rate = sample_rate as f32 / band.decim as f32;
                spectrum::analyze(&band.win, &mut ws, &frame, rate, band.bins.clone(), &mut points);
                let center = (start + n as i64 / 2) as f64;
                let per_row = band.hop as f32 / ctx.row_samples as f32;
                let spread = per_row.max(1.0);
                for p in &points {
                    let share = band.weight(ctx.window_log2(p.hz));
                    if share <= 0.0 {
                        continue;
                    }
                    let x = ctx.view.x_of(p.hz, ctx.width) - 0.5;
                    if !(-1.0..ctx.width).contains(&x) {
                        continue;
                    }
                    out.push(Deposit {
                        y: (center + p.dt as f64 * d as f64) / ctx.row_samples,
                        x,
                        spread,
                        energy: p.energy * share * per_row,
                        hz: p.hz,
                    });
                }
            }
            out
        };
        if batch.len() < 4 || threads == 1 {
            return work(0, 1);
        }
        let step = threads.min(batch.len());
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..step).map(|t| scope.spawn(move || work(t, step))).collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    }

    /// Adds deposits to the grid; returns the oldest row touched.
    fn deposit(&mut self, deposits: &[Deposit]) -> i64 {
        let w = self.width;
        let mut first_row = i64::MAX;
        for d in deposits {
            // Tent over rows: one row wide at least, wider when frames are
            // further apart than rows, so steady tones stay unbroken.
            let center = d.y - 0.5;
            let hw = d.spread as f64;
            let r0 = (center - hw).ceil() as i64;
            let r1 = (center + hw).floor() as i64;
            let mut total = 0.0;
            for r in r0..=r1 {
                total += 1.0 - ((r as f64 - center) / hw).abs();
            }
            if total <= 0.0 {
                continue;
            }
            let x0 = d.x.floor();
            let fx = d.x - x0;
            let x0 = x0 as isize;
            for r in r0..=r1 {
                if !self.row_shown(r) {
                    continue;
                }
                let wy = ((1.0 - ((r as f64 - center) / hw).abs()) / total) as f32;
                if wy <= 0.0 {
                    continue;
                }
                first_row = first_row.min(r);
                let s = self.slot(r);
                for (col, wx) in [(x0, 1.0 - fx), (x0 + 1, fx)] {
                    if col >= 0 && (col as usize) < w {
                        let e = d.energy * wx * wy;
                        self.energy[s + col as usize] += e;
                        self.hz_sum[s + col as usize] += e * d.hz;
                    }
                }
            }
        }
        first_row
    }

    fn relevel(&mut self, first: i64, last: i64) {
        let w = self.width;
        let floor = self.view.floor;
        for row in first.max(self.now_row - self.height as i64 + 1)..=last {
            let s = self.slot(row);
            for i in s..s + w {
                self.level[i] = level(self.energy[i], floor);
            }
        }
        self.dirty = true;
    }

    fn row_at(&self, y: f32) -> i64 {
        self.now_row - (y.max(0.0) as i64).min(self.height as i64 - 1)
    }

    /// Level in dB of the pixel at (x, y).
    pub fn db_at(&self, x: f32, y: f32) -> f32 {
        let row = self.row_at(y);
        if !self.row_shown(row) || x < 0.0 || x as usize >= self.width {
            return f32::NEG_INFINITY;
        }
        10.0 * (self.energy[self.slot(row) + x as usize] + 1e-30).log10()
    }

    /// The strongest line between columns `x0` and `x1` at row `y`, as its
    /// exact frequency and level in dB. Each pixel keeps the power-weighted
    /// mean frequency of what landed in it, so this is finer than a pixel.
    pub fn line_near(&self, y: f32, x0: f32, x1: f32) -> Option<(f32, f32)> {
        let row = self.row_at(y);
        let rows: Vec<i64> = (row - 1..=row + 1).filter(|&r| self.row_shown(r)).collect();
        if rows.is_empty() {
            return None;
        }
        let c0 = (x0.floor().max(0.0) as usize).min(self.width - 1);
        let c1 = (x1.ceil().max(0.0) as usize).min(self.width - 1);
        let column = |c: usize| -> (f32, f32) {
            rows.iter().fold((0.0, 0.0), |(e, h), &r| {
                let i = self.slot(r) + c;
                (e + self.energy[i], h + self.hz_sum[i])
            })
        };
        let peak = (c0..=c1).max_by(|&a, &b| column(a).0.total_cmp(&column(b).0))?;
        let (mut e, mut h) = (0.0, 0.0);
        for c in peak.saturating_sub(1)..=(peak + 1).min(self.width - 1) {
            let (ce, ch) = column(c);
            e += ce;
            h += ch;
        }
        if e <= 0.0 {
            return None;
        }
        Some((h / e, 10.0 * (e / rows.len() as f32).log10()))
    }

    /// Redraws `image` if anything changed. Returns whether it did.
    pub fn compose(&mut self) -> bool {
        if !self.dirty || self.width == 0 || self.height == 0 {
            return false;
        }
        self.dirty = false;
        let (w, h) = (self.width, self.height);
        self.image.resize(w * h * 4, 0);
        for y in 0..h {
            let row = self.now_row - y as i64;
            let shown = self.row_shown(row);
            let s = self.slot(row);
            let out = &mut self.image[y * w * 4..(y + 1) * w * 4];
            if !shown {
                out.fill(0);
                continue;
            }
            for (px, &l) in out.chunks_exact_mut(4).zip(&self.level[s..s + w]) {
                px.copy_from_slice(&self.lut[(l * 1023.0 + 0.5) as usize]);
            }
        }
        true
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
            engine.update(sr);
        }
        engine.compose();
        engine
    }

    #[test]
    fn readout_picks_the_nearest_of_two_close_tones() {
        let sr = 48000;
        let signal: Vec<f32> = (0..sr as usize * 3)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.1 * (2.0 * PI * 440.0 * t).sin() + 0.1 * (2.0 * PI * 452.3 * t).sin()
            })
            .collect();
        // Zoomed in, as one would to read two tones this close.
        let view = View { lo: 400.0, hi: 500.0, seconds: 4.0, ..View::new(false, 24000.0) };
        let (w, h) = (1024, 400);
        let e = render(&signal, sr, w, h, view);
        let x = |hz: f32| view.x_of(hz, w as f32);
        let y = 200.0;
        let (hz, db) = e.line_near(y, x(452.3) - 3.0, x(452.3) + 3.0).unwrap();
        assert!((hz - 452.3).abs() < 0.2, "{hz}");
        assert!((db + 20.0).abs() < 2.0, "{db}");
        let (low, _) = e.line_near(y, x(440.0) - 3.0, x(440.0) + 3.0).unwrap();
        assert!((low - 440.0).abs() < 0.2, "{low}");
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
            e.bands.iter().map(|b| (b.n, b.decim, b.hop)).collect::<Vec<_>>(),
            started.elapsed()
        );
        let mut ppm = format!("P6 {w} {h} 255\n").into_bytes();
        for px in e.image.chunks_exact(4) {
            ppm.extend([px[2], px[1], px[0]]);
        }
        std::fs::write(std::env::var("SPECTRUM_OUT").unwrap(), ppm).unwrap();
    }
}
