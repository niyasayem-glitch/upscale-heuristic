//! Separable image resize kernels (pure Rust, std only).
//!
//! Pixel convention: row-major `f32`, channels-last, values in `0..=255`.
//! Length of a buffer is `width * height * channels`.
//!
//! Resize is separable: a vertical weighted sum produces an intermediate
//! row at source width, then a horizontal weighted sum produces each
//! output row. [`resize_rows`] computes only rows `y0..y1` so a worker
//! pool can parallelise by row bands; [`resize`] is `resize_rows(0..dh)`.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Bilinear,
    Bicubic,
    Lanczos,
}

/// Full resize of `src` (`sw` x `sh`, `c` channels) to `dw` x `dh`.
pub fn resize(
    src: &[f32],
    sw: usize,
    sh: usize,
    c: usize,
    dw: usize,
    dh: usize,
    k: Kernel,
) -> Vec<f32> {
    resize_rows(src, sw, sh, c, dw, dh, 0, dh, k)
}

/// Resize computing only output rows `y0..y1` (clamped to `0..dh`).
///
/// Per output row: vertical weighted sum over source rows, then
/// horizontal resize of the resulting row from `sw` to `dw`.
/// The result has length `(y1 - y0) * dw * c` for the clamped band.
#[allow(clippy::too_many_arguments)] // contracted flat pixel-buffer API
pub fn resize_rows(
    src: &[f32],
    sw: usize,
    sh: usize,
    c: usize,
    dw: usize,
    dh: usize,
    y0: usize,
    y1: usize,
    k: Kernel,
) -> Vec<f32> {
    if sw == 0 || sh == 0 || c == 0 || dw == 0 || dh == 0 {
        return Vec::new();
    }
    let y0 = y0.min(dh);
    let y1 = y1.min(dh);
    if y1 <= y0 {
        return Vec::new();
    }
    // Identity: return the band verbatim (exact, all kernels).
    if sw == dw && sh == dh {
        let start = y0 * sw * c;
        let end = y1 * sw * c;
        let end = end.min(src.len());
        return src.get(start..end).map(<[f32]>::to_vec).unwrap_or_default();
    }

    let h_weights: Vec<Vec<(usize, f32)>> = (0..dw).map(|x| axis_weights(x, sw, dw, k)).collect();

    let mut out = vec![0.0f32; (y1 - y0) * dw * c];
    let mut tmp_row = vec![0.0f32; sw * c];

    for (row_idx, dy) in (y0..y1).enumerate() {
        let v_weights = axis_weights(dy, sh, dh, k);

        // Vertical pass: weighted sum of source rows -> width sw.
        for v in tmp_row.iter_mut() {
            *v = 0.0;
        }
        for &(sy, w) in &v_weights {
            let src_row = &src[sy * sw * c..(sy + 1) * sw * c];
            for (t, &s) in tmp_row.iter_mut().zip(src_row.iter()) {
                *t += w * s;
            }
        }

        // Horizontal pass: tmp_row (sw) -> out row (dw).
        let out_row = &mut out[row_idx * dw * c..(row_idx + 1) * dw * c];
        for (dx, weights) in h_weights.iter().enumerate() {
            for ch in 0..c {
                let mut acc = 0.0f32;
                for &(sx, w) in weights {
                    acc += w * tmp_row[sx * c + ch];
                }
                out_row[dx * c + ch] = acc;
            }
        }
    }
    out
}

fn support(k: Kernel) -> f32 {
    match k {
        Kernel::Bilinear => 1.0,
        Kernel::Bicubic => 2.0,
        Kernel::Lanczos => 3.0,
    }
}

/// Kernel evaluated at normalised distance `x` (0 at centre).
fn kernel_weight(k: Kernel, x: f32) -> f32 {
    let ax = x.abs();
    match k {
        Kernel::Bilinear => {
            if ax < 1.0 {
                1.0 - ax
            } else {
                0.0
            }
        }
        Kernel::Bicubic => {
            // Catmull-Rom, a = -0.5.
            const A: f32 = -0.5;
            if ax < 1.0 {
                (A + 2.0) * ax * ax * ax - (A + 3.0) * ax * ax + 1.0
            } else if ax < 2.0 {
                A * ax * ax * ax - 5.0 * A * ax * ax + 8.0 * A * ax - 4.0 * A
            } else {
                0.0
            }
        }
        Kernel::Lanczos => {
            const A: f32 = 3.0;
            if ax >= A {
                0.0
            } else if x == 0.0 {
                1.0
            } else {
                let sinc = |t: f32| {
                    let p = std::f32::consts::PI * t;
                    p.sin() / p
                };
                sinc(x) * sinc(x / A)
            }
        }
    }
}

/// Weights `(source_index, weight)` for one destination index along an axis.
///
/// Centre mapping `(dst + 0.5) * scale - 0.5`; support widened by
/// `filter_scale = max(1, scale)` when downscaling; out-of-range taps are
/// clamped to the edge (their weight accumulates onto the edge pixel);
/// weights are renormalised to sum to 1. When `src_len == dst_len` the
/// kernels are exactly one-hot (all their integer-offset taps are zero),
/// returned directly so identity axes are bit-exact.
fn axis_weights(dst: usize, src_len: usize, dst_len: usize, k: Kernel) -> Vec<(usize, f32)> {
    if src_len == dst_len {
        return vec![(dst.min(src_len - 1), 1.0)];
    }
    let scale = src_len as f32 / dst_len as f32;
    let filter_scale = scale.max(1.0);
    let center = (dst as f32 + 0.5) * scale - 0.5;
    let radius = support(k) * filter_scale;
    let start = (center - radius).floor() as i32;
    let end = (center + radius).ceil() as i32;

    let mut weights: Vec<(usize, f32)> = Vec::new();
    for i in start..=end {
        let d = (i as f32 - center) / filter_scale;
        let w = kernel_weight(k, d);
        if w == 0.0 {
            continue;
        }
        let clamped = i.clamp(0, src_len as i32 - 1) as usize;
        match weights.last_mut() {
            Some((idx, acc)) if *idx == clamped => *acc += w,
            _ => weights.push((clamped, w)),
        }
    }

    let sum: f32 = weights.iter().map(|&(_, w)| w).sum();
    if sum == 0.0 || weights.is_empty() {
        // Defensive fallback (nearest); unreachable for supported kernels
        // except degenerate geometry.
        let nearest = center.round().clamp(0.0, (src_len - 1) as f32) as usize;
        return vec![(nearest, 1.0)];
    }
    for &mut (_, ref mut w) in &mut weights {
        *w /= sum;
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG producing values in `0..=255` (no rand crate).
    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Lcg(seed)
        }
        fn next_f32(&mut self) -> f32 {
            // Knuth MMIX constants.
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (self.0 >> 40) as u32; // top bits
            (v % 256) as f32
        }
        fn fill(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next_f32()).collect()
        }
    }

    const KERNELS: [Kernel; 3] = [Kernel::Bilinear, Kernel::Bicubic, Kernel::Lanczos];

    #[test]
    fn identity_returns_input_exactly() {
        let mut lcg = Lcg::new(42);
        for &c in &[1usize, 3, 4] {
            let src = lcg.fill(7 * 5 * c);
            for &k in &KERNELS {
                let out = resize(&src, 7, 5, c, 7, 5, k);
                assert_eq!(out, src, "kernel {:?} c={}", k, c);
                // Band identity too.
                let band = resize_rows(&src, 7, 5, c, 7, 5, 1, 3, k);
                assert_eq!(&band[..], &src[7 * c..3 * 7 * c]);
            }
        }
    }

    #[test]
    fn constant_image_stays_constant() {
        for &k in &KERNELS {
            for &(dw, dh) in &[(96usize, 72usize), (8usize, 6usize)] {
                // 3x up (32x24 -> 96x72) and 0.5x down via the pair below.
                let src = vec![128.0f32; 32 * 24 * 3];
                let (sw, sh) = if dw > 32 { (32, 24) } else { (16, 12) };
                let src = if dw > 32 {
                    src
                } else {
                    vec![128.0f32; sw * sh * 3]
                };
                let out = resize(&src, sw, sh, 3, dw, dh, k);
                assert_eq!(out.len(), dw * dh * 3);
                for &v in &out {
                    assert!(
                        (v - 128.0).abs() < 1e-3,
                        "kernel {:?} -> {}x{} value {}",
                        k,
                        dw,
                        dh,
                        v
                    );
                }
            }
            // Single channel, 1-pixel source also stays constant.
            let out = resize(&[77.0], 1, 1, 1, 5, 5, k);
            assert!(out.iter().all(|&v| (v - 77.0).abs() < 1e-3), "{:?}", k);
        }
    }

    #[test]
    fn bilinear_2x2_to_4x4_corners() {
        // Row-major, c=1: [0, 100; 200, 255]
        let src = vec![0.0f32, 100.0, 200.0, 255.0];
        let out = resize(&src, 2, 2, 1, 4, 4, Kernel::Bilinear);
        assert_eq!(out.len(), 16);
        let at = |x: usize, y: usize| out[y * 4 + x];
        assert!((at(0, 0) - 0.0).abs() < 1e-4, "TL {}", at(0, 0));
        assert!((at(3, 0) - 100.0).abs() < 1e-4, "TR {}", at(3, 0));
        assert!((at(0, 3) - 200.0).abs() < 1e-4, "BL {}", at(0, 3));
        assert!((at(3, 3) - 255.0).abs() < 1e-4, "BR {}", at(3, 3));
        // Interior bilinear spot checks: dst(1,1) centre (0.25,0.25)
        // = .75*.75*0 + .25*.75*100 + .75*.25*200 + .25*.25*255 = 72.1875
        assert!((at(1, 1) - 72.1875).abs() < 1e-4, "inner {}", at(1, 1));
    }

    #[test]
    fn resize_rows_band_matches_full() {
        let mut lcg = Lcg::new(0x1234_5678);
        let (sw, sh, c) = (17usize, 13usize, 3usize);
        let src = lcg.fill(sw * sh * c);
        for &k in &KERNELS {
            for &(dw, dh) in &[(31usize, 23usize), (9usize, 7usize)] {
                let full = resize(&src, sw, sh, c, dw, dh, k);
                for &(y0, y1) in &[(0usize, 5usize), (5, dh), (3, 4), (0, dh)] {
                    let band = resize_rows(&src, sw, sh, c, dw, dh, y0, y1, k);
                    let expected = &full[y0 * dw * c..y1 * dw * c];
                    assert_eq!(band.len(), expected.len());
                    for (i, (&b, &e)) in band.iter().zip(expected.iter()).enumerate() {
                        assert!(
                            (b - e).abs() < 1e-4,
                            "kernel {:?} {}x{} band {}..{} at {}: {} vs {}",
                            k,
                            dw,
                            dh,
                            y0,
                            y1,
                            i,
                            b,
                            e
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn downscale_then_upscale_gradient_within_tolerance() {
        let (sw, sh) = (32usize, 32usize);
        let mut src = vec![0.0f32; sw * sh];
        for y in 0..sh {
            for x in 0..sw {
                // Smooth ramp in 0..~255.
                src[y * sw + x] = (x as f32 * 4.0 + y as f32 * 4.0).min(255.0);
            }
        }
        for &k in &KERNELS {
            let small = resize(&src, sw, sh, 1, 16, 16, k);
            let back = resize(&small, 16, 16, 1, sw, sh, k);
            let mut max_err = 0.0f32;
            for (i, (&b, &orig)) in back.iter().zip(src.iter()).enumerate() {
                let x = i % sw;
                let y = i / sw;
                // Exclude 2px border where edge clamp biases the ramp.
                if x >= 2 && x < sw - 2 && y >= 2 && y < sh - 2 {
                    max_err = max_err.max((b - orig).abs());
                }
            }
            assert!(
                max_err < 12.0,
                "kernel {:?} max interior error {}",
                k,
                max_err
            );
        }
    }

    #[test]
    fn one_pixel_and_single_row_dims() {
        for &k in &KERNELS {
            // 1x1 -> 5x3 constant.
            let out = resize(&[200.0], 1, 1, 1, 5, 3, k);
            assert_eq!(out.len(), 15);
            assert!(out.iter().all(|&v| (v - 200.0).abs() < 1e-3));

            // 4x1 -> 8x3 (constant along rows).
            let row = vec![0.0f32, 85.0, 170.0, 255.0];
            let out = resize(&row, 4, 1, 1, 8, 3, k);
            assert_eq!(out.len(), 24);
            for y in 0..3 {
                for x in 0..8 {
                    assert!((out[y * 8 + x] - out[x]).abs() < 1e-4);
                }
            }
            // 1x4 -> 3x8 (constant along columns).
            let col = vec![0.0f32, 85.0, 170.0, 255.0];
            let out = resize(&col, 1, 4, 1, 3, 8, k);
            assert_eq!(out.len(), 24);
            for y in 0..8 {
                assert!((out[y * 3] - out[y * 3 + 2]).abs() < 1e-4);
            }
        }
    }
}
