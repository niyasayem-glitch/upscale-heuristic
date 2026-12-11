//! Enhancement operations for a pure-Rust image upscaler: sharpening,
//! deconvolution and edge-preserving denoise.
//!
//! Pixel convention throughout: row-major, channels-last `f32` values in
//! `0..=255`. Every function returns a freshly allocated `Vec<f32>` clamped
//! to `0..=255`, except [`edge_mask`] which returns `w*h` values in `0..=1`.

use crate::workers;
use std::sync::Mutex;

/// Run `f(y0, y1, band)` for row bands of `0..h`, dispatching thousands of
/// row tasks across the worker pool. `band` is the `(y1-y0)*row_len` slice
/// of output rows. Per-row math is identical to the serial loops.
fn par_rows<F>(h: usize, row_len: usize, f: F) -> Vec<f32>
where
    F: Fn(usize, usize, &mut [f32]) + Sync + Send,
{
    if h == 0 || row_len == 0 {
        return Vec::new();
    }
    if h == 1 {
        let mut out = vec![0.0f32; row_len];
        f(0, 1, &mut out);
        return out;
    }
    let shared = Mutex::new(vec![0.0f32; h * row_len]);
    workers::run_parallel(h, workers::choose_threads(0), |y0, y1| {
        let mut local = vec![0.0f32; (y1 - y0) * row_len];
        f(y0, y1, &mut local);
        let mut g = shared.lock().unwrap();
        g[y0 * row_len..y1 * row_len].copy_from_slice(&local);
    });
    shared.into_inner().unwrap()
}

fn clamp255(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 255.0)
    }
}

fn clamp01(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

/// Normalise `src` to exactly `w*h*c` samples (zero-padded / truncated).
fn normalized(src: &[f32], w: usize, h: usize, c: usize) -> Vec<f32> {
    let Some(n) = w.checked_mul(h).and_then(|v| v.checked_mul(c)) else {
        return Vec::new();
    };
    let mut out = vec![0.0f32; n];
    let m = src.len().min(n);
    out[..m].copy_from_slice(&src[..m]);
    out
}

#[inline]
fn idx(x: usize, y: usize, ch: usize, w: usize, c: usize) -> usize {
    (y * w + x) * c + ch
}

/// Binomial kernel of the given radius: coefficients of `(1+z)^(2r)`,
/// normalised to sum to 1. Radius 0 -> `[1]`, 1 -> `[1,2,1]/4`, etc.
/// Built by repeated `[1,1]/2` convolution so entries stay probabilities
/// (no overflow for larger radii).
fn binomial_kernel(radius: usize) -> Vec<f64> {
    let mut kernel = vec![1.0f64];
    for _ in 0..(2 * radius) {
        let mut next = vec![0.0f64; kernel.len() + 1];
        for (i, slot) in next.iter_mut().enumerate() {
            let a = if i < kernel.len() { kernel[i] } else { 0.0 };
            let b = if i > 0 { kernel[i - 1] } else { 0.0 };
            *slot = 0.5 * (a + b);
        }
        kernel = next;
    }
    kernel
}

/// Separable blur with edge-clamp handling, *without* range clamping.
/// Accumulation is in `f64`, which makes a constant field round-trip
/// exactly (binomial weights are dyadic rationals summing to 1).
fn blur_raw(src: &[f32], w: usize, h: usize, c: usize, radius: usize) -> Vec<f32> {
    if w == 0 || h == 0 || c == 0 {
        return Vec::new();
    }
    let data = normalized(src, w, h, c);
    if radius == 0 {
        return data;
    }
    let kernel = binomial_kernel(radius);
    let r = radius as i64;
    let (wi, hi) = (w as i64, h as i64);

    // Horizontal pass (row-parallel).
    let tmp = par_rows(h, w * c, |y0, y1, band| {
        for y in y0..y1 {
            for x in 0..w {
                for ch in 0..c {
                    let mut acc = 0.0f64;
                    for (ki, &kw) in kernel.iter().enumerate() {
                        let sx = (x as i64 + ki as i64 - r).clamp(0, wi - 1) as usize;
                        acc += kw * data[idx(sx, y, ch, w, c)] as f64;
                    }
                    band[((y - y0) * w + x) * c + ch] = acc as f32;
                }
            }
        }
    });
    // Vertical pass (row-parallel).
    par_rows(h, w * c, |y0, y1, band| {
        for y in y0..y1 {
            for x in 0..w {
                for ch in 0..c {
                    let mut acc = 0.0f64;
                    for (ki, &kw) in kernel.iter().enumerate() {
                        let sy = (y as i64 + ki as i64 - r).clamp(0, hi - 1) as usize;
                        acc += kw * tmp[idx(x, sy, ch, w, c)] as f64;
                    }
                    band[((y - y0) * w + x) * c + ch] = acc as f32;
                }
            }
        }
    })
}

/// Per-pixel mean over channels.
fn gray_image(src: &[f32], w: usize, h: usize, c: usize) -> Vec<f32> {
    if w == 0 || h == 0 || c == 0 {
        return Vec::new();
    }
    let data = normalized(src, w, h, c);
    let mut gray = vec![0.0f32; w * h];
    for p in 0..(w * h) {
        let mut acc = 0.0f64;
        for ch in 0..c {
            acc += data[p * c + ch] as f64;
        }
        gray[p] = (acc / c as f64) as f32;
    }
    gray
}

/// Sobel gradient at `(x, y)` on a single-channel image, edge-clamped.
/// Unnormalised kernels: `-1 0 1; -2 0 1; -1 0 1` and its transpose,
/// so a step of height `d` per pixel gives magnitude `4d` along its normal.
fn sobel_at(gray: &[f32], w: usize, h: usize, x: usize, y: usize) -> (f64, f64) {
    let get = |xx: i64, yy: i64| -> f64 {
        let cx = xx.clamp(0, w as i64 - 1) as usize;
        let cy = yy.clamp(0, h as i64 - 1) as usize;
        gray[cy * w + cx] as f64
    };
    let (x, y) = (x as i64, y as i64);
    let tl = get(x - 1, y - 1);
    let tc = get(x, y - 1);
    let tr = get(x + 1, y - 1);
    let ml = get(x - 1, y);
    let mr = get(x + 1, y);
    let bl = get(x - 1, y + 1);
    let bc = get(x, y + 1);
    let br = get(x + 1, y + 1);
    let gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
    let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    (gx, gy)
}

/// Bilinear sample of channel `ch` at fractional `(xf, yf)`, coordinates
/// clamped to the image extent. Interpolation in `f64`.
fn bilinear_sample(data: &[f32], w: usize, h: usize, c: usize, xf: f64, yf: f64, ch: usize) -> f64 {
    let xf = xf.clamp(0.0, (w - 1) as f64);
    let yf = yf.clamp(0.0, (h - 1) as f64);
    let x0 = xf.floor() as usize;
    let y0 = yf.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = xf - x0 as f64;
    let fy = yf - y0 as f64;
    let v00 = data[idx(x0, y0, ch, w, c)] as f64;
    let v10 = data[idx(x1, y0, ch, w, c)] as f64;
    let v01 = data[idx(x0, y1, ch, w, c)] as f64;
    let v11 = data[idx(x1, y1, ch, w, c)] as f64;
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

/// Separable binomial blur of the given radius, edge-clamp handling.
pub fn gaussian_blur(src: &[f32], w: usize, h: usize, c: usize, radius: usize) -> Vec<f32> {
    blur_raw(src, w, h, c, radius)
        .into_iter()
        .map(clamp255)
        .collect()
}

/// Edge strength in `0..=1` per pixel (`w*h` values): Sobel gradient
/// magnitude on the grayscale image, `clamp(grad/40, 0, 1)`, then blurred
/// with radius 1, twice.
pub fn edge_mask(src: &[f32], w: usize, h: usize, c: usize) -> Vec<f32> {
    if w == 0 || h == 0 || c == 0 {
        return Vec::new();
    }
    let gray = gray_image(src, w, h, c);
    let mask = par_rows(h, w, |y0, y1, band| {
        for y in y0..y1 {
            for x in 0..w {
                let (gx, gy) = sobel_at(&gray, w, h, x, y);
                let mag = gx.hypot(gy);
                band[(y - y0) * w + x] = clamp01((mag / 40.0) as f32);
            }
        }
    });
    let mask = blur_raw(&mask, w, h, 1, 1);
    let mask = blur_raw(&mask, w, h, 1, 1);
    mask.into_iter().map(clamp01).collect()
}

/// Directional sharpening: steepen edges along their normal only.
///
/// For each pixel the Sobel gradient direction of the grayscale image is
/// computed; each channel is sampled (bilinearly) at `p +/- d` along the
/// normalised gradient direction with `d = 1.0` px. The directional detail
/// `2*p - p(+d) - p(-d)` is added scaled by `strength` and by a weight
/// `clamp(|grad|/40, 0, 1)` that is zero in flat areas.
pub fn directional_sharpen(src: &[f32], w: usize, h: usize, c: usize, strength: f32) -> Vec<f32> {
    if w == 0 || h == 0 || c == 0 {
        return Vec::new();
    }
    let data = normalized(src, w, h, c);
    let gray = gray_image(src, w, h, c);
    par_rows(h, w * c, |y0, y1, band| {
        for y in y0..y1 {
            for x in 0..w {
                let (gx, gy) = sobel_at(&gray, w, h, x, y);
                let mag = gx.hypot(gy);
                let weight = (mag / 40.0).clamp(0.0, 1.0);
                if weight == 0.0 || mag == 0.0 {
                    for ch in 0..c {
                        band[((y - y0) * w + x) * c + ch] = clamp255(data[idx(x, y, ch, w, c)]);
                    }
                    continue;
                }
                let (nx, ny) = (gx / mag, gy / mag);
                for ch in 0..c {
                    let p = data[idx(x, y, ch, w, c)] as f64;
                    let plus = bilinear_sample(&data, w, h, c, x as f64 + nx, y as f64 + ny, ch);
                    let minus = bilinear_sample(&data, w, h, c, x as f64 - nx, y as f64 - ny, ch);
                    let detail = 2.0 * p - plus - minus;
                    let v = p + strength as f64 * weight * detail;
                    band[((y - y0) * w + x) * c + ch] = clamp255(v as f32);
                }
            }
        }
    })
}

/// Adaptive unsharp masking: `p + strength * edge_mask * (p - blur(p, 1))`.
/// Detail is only boosted near edges.
pub fn adaptive_unsharp(src: &[f32], w: usize, h: usize, c: usize, strength: f32) -> Vec<f32> {
    if w == 0 || h == 0 || c == 0 {
        return Vec::new();
    }
    let data = normalized(src, w, h, c);
    let edge = edge_mask(src, w, h, c);
    let blurred = gaussian_blur(src, w, h, c, 1);
    par_rows(h, w * c, |y0, y1, band| {
        for y in y0..y1 {
            for x in 0..w {
                let e = edge[y * w + x];
                for ch in 0..c {
                    let i = idx(x, y, ch, w, c);
                    let p = data[i];
                    band[((y - y0) * w + x) * c + ch] =
                        clamp255(p + strength * e * (p - blurred[i]));
                }
            }
        }
    })
}

/// Richardson-Lucy deconvolution (lite) with a radius-1 binomial PSF.
///
/// `estimate` starts at `src`; each iteration computes
/// `ratio = src / max(blur(estimate), eps)`, back-projects it with the
/// (symmetric) PSF, and multiplies it into the estimate. The result is
/// blended back toward the input: `src + strength * (estimate - src)`,
/// clamped to `0..=255`.
pub fn deconvolve_rl(
    src: &[f32],
    w: usize,
    h: usize,
    c: usize,
    iters: usize,
    strength: f32,
) -> Vec<f32> {
    if w == 0 || h == 0 || c == 0 {
        return Vec::new();
    }
    const EPS: f32 = 1e-6;
    let data = normalized(src, w, h, c);
    if iters == 0 || strength == 0.0 {
        return data.into_iter().map(clamp255).collect();
    }
    let mut estimate = data.clone();
    for _ in 0..iters {
        let blurred = blur_raw(&estimate, w, h, c, 1);
        let ratio: Vec<f32> = data
            .iter()
            .zip(blurred.iter())
            .map(|(&s, &b)| s / b.max(EPS))
            .collect();
        // PSF is symmetric, so back-projection is the same blur.
        let correction = blur_raw(&ratio, w, h, c, 1);
        for (e, &corr) in estimate.iter_mut().zip(correction.iter()) {
            *e *= corr;
        }
    }
    data.iter()
        .zip(estimate.iter())
        .map(|(&s, &e)| clamp255(s + strength * (e - s)))
        .collect()
}

/// Edge-preserving bilateral denoise over a 5x5 window. Spatial sigma is
/// fixed at 1.5 px; `sigma_r` is the range sigma in gray levels. Weights are
/// computed per channel from that channel's intensity differences.
pub fn denoise_bilateral(src: &[f32], w: usize, h: usize, c: usize, sigma_r: f32) -> Vec<f32> {
    if w == 0 || h == 0 || c == 0 {
        return Vec::new();
    }
    const SIGMA_S: f64 = 1.5;
    let data = normalized(src, w, h, c);
    let sr = sigma_r as f64;
    par_rows(h, w * c, |y0, y1, band| {
        for y in y0..y1 {
            for x in 0..w {
                for ch in 0..c {
                    let centre = data[idx(x, y, ch, w, c)] as f64;
                    let mut acc = 0.0f64;
                    let mut wsum = 0.0f64;
                    for dy in -2i64..=2 {
                        for dx in -2i64..=2 {
                            let sx = (x as i64 + dx).clamp(0, w as i64 - 1) as usize;
                            let sy = (y as i64 + dy).clamp(0, h as i64 - 1) as usize;
                            let q = data[idx(sx, sy, ch, w, c)] as f64;
                            let spatial =
                                (-((dx * dx + dy * dy) as f64) / (2.0 * SIGMA_S * SIGMA_S)).exp();
                            let diff = centre - q;
                            let range = if sr > 0.0 && sr.is_finite() {
                                (-(diff * diff) / (2.0 * sr * sr)).exp()
                            } else if diff == 0.0 {
                                1.0
                            } else {
                                0.0
                            };
                            let weight = spatial * range;
                            acc += weight * q;
                            wsum += weight;
                        }
                    }
                    let v = if wsum > 0.0 { acc / wsum } else { centre };
                    band[((y - y0) * w + x) * c + ch] = clamp255(v as f32);
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn const_img(w: usize, h: usize, c: usize, v: f32) -> Vec<f32> {
        vec![v; w * h * c]
    }

    /// Deterministic LCG noise in `[-30, 30]`.
    fn lcg_noise(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*state >> 8) % 61) as f32 - 30.0
    }

    /// Smooth (smoothstep) vertical step, exact flat plateaus at both ends.
    /// `c` channels all replicate the same profile.
    fn smooth_step(w: usize, h: usize, c: usize) -> Vec<f32> {
        let mut img = vec![0.0f32; w * h * c];
        for x in 0..w {
            let u = ((x as f32 - 11.0) / 8.0).clamp(0.0, 1.0);
            let s = u * u * (3.0 - 2.0 * u);
            let v = 255.0 * s;
            for y in 0..h {
                for ch in 0..c {
                    img[idx(x, y, ch, w, c)] = v;
                }
            }
        }
        img
    }

    /// Hard vertical step 0 -> 255 at the middle column.
    fn hard_step(w: usize, h: usize, c: usize) -> Vec<f32> {
        let mut img = vec![0.0f32; w * h * c];
        for x in 0..w {
            let v = if x >= w / 2 { 255.0 } else { 0.0 };
            for y in 0..h {
                for ch in 0..c {
                    img[idx(x, y, ch, w, c)] = v;
                }
            }
        }
        img
    }

    /// Largest absolute horizontal neighbour difference (channel 0).
    fn max_h_slope(img: &[f32], w: usize, h: usize, c: usize) -> f32 {
        let mut best = 0.0f32;
        for y in 0..h {
            for x in 0..(w - 1) {
                let d = (img[idx(x + 1, y, 0, w, c)] - img[idx(x, y, 0, w, c)]).abs();
                best = best.max(d);
            }
        }
        best
    }

    /// Horizontal neighbour difference across the centre of a vertical edge.
    fn centre_slope(img: &[f32], w: usize, h: usize, c: usize) -> f32 {
        let x = w / 2;
        let y = h / 2;
        (img[idx(x, y, 0, w, c)] - img[idx(x - 1, y, 0, w, c)]).abs()
    }

    fn mean_and_std(img: &[f32]) -> (f32, f32) {
        let n = img.len() as f32;
        let mean = img.iter().sum::<f32>() / n;
        let var = img.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        (mean, var.sqrt())
    }

    fn laplacian_variance(img: &[f32], w: usize, h: usize) -> f32 {
        let mut vals = Vec::new();
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let lap = img[idx(x - 1, y, 0, w, 1)]
                    + img[idx(x + 1, y, 0, w, 1)]
                    + img[idx(x, y - 1, 0, w, 1)]
                    + img[idx(x, y + 1, 0, w, 1)]
                    - 4.0 * img[idx(x, y, 0, w, 1)];
                vals.push(lap);
            }
        }
        let (_, std) = mean_and_std(&vals);
        std * std
    }

    #[test]
    fn constant_image_unchanged_by_all_exact() {
        for &v in &[0.0f32, 42.0, 128.5, 255.0] {
            let (w, h, c) = (17usize, 13usize, 3usize);
            let img = const_img(w, h, c, v);

            assert_eq!(gaussian_blur(&img, w, h, c, 0), img, "blur r0 v={v}");
            assert_eq!(gaussian_blur(&img, w, h, c, 1), img, "blur r1 v={v}");
            assert_eq!(gaussian_blur(&img, w, h, c, 3), img, "blur r3 v={v}");
            assert_eq!(
                directional_sharpen(&img, w, h, c, 1.5),
                img,
                "directional v={v}"
            );
            assert_eq!(adaptive_unsharp(&img, w, h, c, 1.2), img, "unsharp v={v}");
            assert_eq!(deconvolve_rl(&img, w, h, c, 5, 1.0), img, "rl v={v}");
            assert_eq!(deconvolve_rl(&img, w, h, c, 0, 1.0), img, "rl0 v={v}");
            assert_eq!(
                denoise_bilateral(&img, w, h, c, 20.0),
                img,
                "bilateral v={v}"
            );
        }
    }

    #[test]
    fn edge_mask_zero_on_constant_and_strong_at_step() {
        let (w, h, c) = (32usize, 16usize, 1usize);
        let flat = const_img(w, h, c, 99.0);
        let mask = edge_mask(&flat, w, h, c);
        assert_eq!(mask.len(), w * h);
        assert!(mask.iter().all(|&m| m == 0.0), "constant mask must be 0");

        let step = hard_step(w, h, c);
        let mask = edge_mask(&step, w, h, c);
        let peak = mask.iter().copied().fold(0.0f32, f32::max);
        assert!(
            (0.6..=1.0).contains(&peak),
            "strong edge mask peak should be ~1 (after 2x blur >=0.6), got {peak}"
        );
        // Peak sits at the edge columns, zero far away.
        let y = h / 2;
        assert!(mask[y * w + w / 2 - 1] > 0.5);
        assert!(mask[y * w + w / 2] > 0.5);
        assert_eq!(mask[y * w + 1], 0.0);
        assert_eq!(mask[y * w + w - 2], 0.0);
        assert!(mask.iter().all(|&m| (0.0..=1.0).contains(&m)));
    }

    #[test]
    fn directional_sharpen_steepens_smooth_step_and_preserves_flat() {
        let (w, h, c) = (32usize, 9usize, 3usize);
        let img = smooth_step(w, h, c);
        let out = directional_sharpen(&img, w, h, c, 1.0);
        let in_slope = max_h_slope(&img, w, h, c);
        let out_slope = max_h_slope(&out, w, h, c);
        assert!(
            out_slope > in_slope,
            "edge slope should rise: in {in_slope} out {out_slope}"
        );
        // Far flat plateaus have zero gradient and must be untouched exactly.
        for y in 0..h {
            for x in 0..=9usize {
                for ch in 0..c {
                    assert_eq!(
                        out[idx(x, y, ch, w, c)],
                        img[idx(x, y, ch, w, c)],
                        "far-left flat changed at ({x},{y},{ch})"
                    );
                }
            }
            for x in 23..w {
                for ch in 0..c {
                    assert_eq!(
                        out[idx(x, y, ch, w, c)],
                        img[idx(x, y, ch, w, c)],
                        "far-right flat changed at ({x},{y},{ch})"
                    );
                }
            }
        }
    }

    #[test]
    fn adaptive_unsharp_increases_laplacian_variance_on_texture() {
        let (w, h, c) = (32usize, 32usize, 1usize);
        let mut state = 0x1234_5678u32;
        let mut img = vec![0.0f32; w * h];
        for v in img.iter_mut() {
            // Strong deterministic texture in 20..=220.
            *v = 120.0 + lcg_noise(&mut state) * 3.0;
        }
        let before = laplacian_variance(&img, w, h);
        let out = adaptive_unsharp(&img, w, h, c, 1.0);
        let after = laplacian_variance(&out, w, h);
        assert!(
            after > before,
            "Laplacian variance should rise: before {before} after {after}"
        );
    }

    #[test]
    fn rl_deconvolution_steepens_blurred_step() {
        let (w, h, c) = (32usize, 9usize, 1usize);
        let hard = hard_step(w, h, c);
        let blurred = gaussian_blur(&hard, w, h, c, 1);
        let in_slope = centre_slope(&blurred, w, h, c);
        let out = deconvolve_rl(&blurred, w, h, c, 30, 1.0);
        let out_slope = centre_slope(&out, w, h, c);
        assert!(
            out_slope > in_slope,
            "RL should steepen blurred step: blurred {in_slope} rl {out_slope}"
        );
        // And it should not exceed the hard-step slope by much (no blow-up).
        assert!(
            out_slope <= 255.0,
            "RL centre slope out of range: {out_slope}"
        );
    }

    #[test]
    fn bilateral_reduces_noise_and_preserves_step_better_than_blur() {
        // Noise on a flat patch.
        let (w, h, c) = (32usize, 32usize, 1usize);
        let mut state = 0x9e37_79b9u32;
        let mut noisy = vec![0.0f32; w * h];
        for v in noisy.iter_mut() {
            *v = 128.0 + lcg_noise(&mut state);
        }
        let (_, in_std) = mean_and_std(&noisy);
        let denoised = denoise_bilateral(&noisy, w, h, c, 20.0);
        let (_, out_std) = mean_and_std(&denoised);
        assert!(
            out_std < 0.7 * in_std,
            "noise std should drop clearly: in {in_std} out {out_std}"
        );

        // Step preservation: bilateral keeps the edge slope; blur halves it.
        let step = hard_step(w, h, c);
        let bilat = denoise_bilateral(&step, w, h, c, 25.0);
        let blurred = gaussian_blur(&step, w, h, c, 1);
        let bilat_slope = centre_slope(&bilat, w, h, c);
        let blur_slope = centre_slope(&blurred, w, h, c);
        assert!(
            bilat_slope > 1.5 * blur_slope,
            "bilateral slope {bilat_slope} should beat blur slope {blur_slope}"
        );
        assert!(
            bilat_slope > 0.9 * 255.0,
            "bilateral should (nearly) preserve the hard step, got {bilat_slope}"
        );
    }

    #[test]
    fn gaussian_blur_softens_step() {
        let (w, h, c) = (32usize, 9usize, 1usize);
        let hard = hard_step(w, h, c);
        let blurred = gaussian_blur(&hard, w, h, c, 2);
        assert!(max_h_slope(&blurred, w, h, c) < max_h_slope(&hard, w, h, c));
        assert!(blurred.iter().all(|&v| (0.0..=255.0).contains(&v)));
    }

    #[test]
    fn outputs_have_expected_shape_and_range() {
        let (w, h, c) = (21usize, 17usize, 3usize);
        let mut state = 0x5555_aaaa_u32;
        let mut img = vec![0.0f32; w * h * c];
        for v in img.iter_mut() {
            *v = 120.0 + lcg_noise(&mut state) * 3.0;
        }
        let outputs = [
            gaussian_blur(&img, w, h, c, 2),
            directional_sharpen(&img, w, h, c, 1.0),
            adaptive_unsharp(&img, w, h, c, 1.0),
            deconvolve_rl(&img, w, h, c, 3, 1.0),
            denoise_bilateral(&img, w, h, c, 25.0),
        ];
        for out in &outputs {
            assert_eq!(out.len(), w * h * c);
            assert!(out
                .iter()
                .all(|&v| v.is_finite() && (0.0..=255.0).contains(&v)));
        }
        let mask = edge_mask(&img, w, h, c);
        assert_eq!(mask.len(), w * h);
        assert!(mask.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
}
