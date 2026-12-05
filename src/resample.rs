//! Lanczos-3 image resampling, for showing the picture at a new size until
//! it is drawn again at that size.

use std::f32::consts::PI;

fn lanczos3(x: f32) -> f32 {
    if x == 0.0 {
        1.0
    } else if x.abs() < 3.0 {
        let px = PI * x;
        3.0 * px.sin() * (px / 3.0).sin() / (px * px)
    } else {
        0.0
    }
}

/// For each output position, the first input position and the weights from
/// there, normalized. Shrinking widens the kernel so it still filters.
fn taps(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = from as f32 / to as f32;
    let support = 3.0 * scale.max(1.0);
    let stretch = scale.max(1.0);
    (0..to)
        .map(|o| {
            let center = (o as f32 + 0.5) * scale - 0.5;
            let first = ((center - support).ceil() as i64).max(0) as usize;
            let last = ((center + support).floor() as i64).min(from as i64 - 1).max(first as i64) as usize;
            let mut w: Vec<f32> = (first..=last).map(|i| lanczos3((i as f32 - center) / stretch)).collect();
            let sum: f32 = w.iter().sum();
            if sum != 0.0 {
                w.iter_mut().for_each(|v| *v /= sum);
            }
            (first, w)
        })
        .collect()
}

/// Resamples a BGRA image of `sw`×`sh` to `dw`×`dh`.
pub fn resize(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 4];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    let xt = taps(sw, dw);
    let yt = taps(sh, dh);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = dh.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk, rows) in out.chunks_mut(per * dw * 4).enumerate() {
            let (xt, yt) = (&xt, &yt);
            scope.spawn(move || {
                let mut line = vec![0.0f32; sw * 4];
                for (k, row) in rows.chunks_mut(dw * 4).enumerate() {
                    // Columns first: blend the source rows this row needs.
                    let (first, w) = &yt[chunk * per + k];
                    line.fill(0.0);
                    for (j, &wy) in w.iter().enumerate() {
                        let src_row = &src[(first + j) * sw * 4..(first + j + 1) * sw * 4];
                        for (acc, &v) in line.iter_mut().zip(src_row) {
                            *acc += wy * v as f32;
                        }
                    }
                    for (x, px) in row.chunks_exact_mut(4).enumerate() {
                        let (first, w) = &xt[x];
                        let mut acc = [0.0f32; 4];
                        for (j, &wx) in w.iter().enumerate() {
                            let s = &line[(first + j) * 4..(first + j) * 4 + 4];
                            for c in 0..4 {
                                acc[c] += wx * s[c];
                            }
                        }
                        for c in 0..4 {
                            px[c] = acc[c].round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_stays_flat_and_size_is_right() {
        let src = vec![100u8; 37 * 23 * 4];
        for (dw, dh) in [(80, 50), (12, 9), (37, 23)] {
            let out = resize(&src, 37, 23, dw, dh);
            assert_eq!(out.len(), dw * dh * 4);
            assert!(out.iter().all(|&v| v == 100));
        }
    }
}
