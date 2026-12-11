//! Synthetic ground-truth generators + PSNR/sharpness metrics, so the
//! looped upscaler can be benchmarked against single-shot Lanczos with
//! no external fixtures or crates.

use crate::pipeline::{upscale, Mode, PipelineOpts};
use crate::resize::{resize, Kernel};

pub struct Lcg(pub u64);
impl Lcg {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let t = (self.next_u64() % 10000) as f32 / 10000.0;
        lo + t * (hi - lo)
    }
}

/// Photo-like GT: smooth gradients + checker + stripes + shapes + noise.
pub fn photo_gt(size: usize, seed: u64) -> (Vec<f32>, usize, usize) {
    let mut rng = Lcg(seed);
    let mut px = vec![0f32; size * size * 3];
    for y in 0..size {
        for x in 0..size {
            let (xf, yf) = (x as f32, y as f32);
            let i = (y * size + x) * 3;
            px[i] = 110.0 + 60.0 * (xf / 38.0).sin() + 30.0 * (yf / 61.0).cos();
            px[i + 1] = 100.0 + 55.0 * (xf / 47.0 + yf / 83.0).cos();
            px[i + 2] = 130.0 + 50.0 * ((xf + yf) / 55.0).sin();
        }
    }
    let s = size as f32;
    for y in 0..size {
        for x in 0..size {
            let (xf, yf) = (x as f32, y as f32);
            let i = (y * size + x) * 3;
            if xf > 0.08 * s && xf < 0.34 * s && yf > 0.08 * s && yf < 0.34 * s {
                let v = if ((x + y) / 8) % 2 == 0 { 200.0 } else { 60.0 };
                px[i] = v;
                px[i + 1] = v;
                px[i + 2] = v;
            }
            if xf > 0.12 * s && xf < 0.44 * s && yf > 0.65 * s && yf < 0.92 * s {
                let v = if (xf / 3.0).sin() > 0.0 { 215.0 } else { 45.0 };
                px[i] = v;
                px[i + 1] = v;
                px[i + 2] = v;
            }
            let dx = xf - 0.75 * s;
            let dy = yf - 0.24 * s;
            if dx * dx + dy * dy < (0.14 * s).powi(2) {
                px[i] = 230.0;
                px[i + 1] = 90.0;
                px[i + 2] = 170.0;
            }
            let ring = ((xf - 0.73 * s).powi(2) + (yf - 0.70 * s).powi(2)).sqrt();
            if (ring - 0.12 * s).abs() < 0.014 * s {
                px[i] = 40.0;
                px[i + 1] = 220.0;
                px[i + 2] = 240.0;
            }
            for c in 0..3 {
                px[i + c] = (px[i + c] + rng.range(-6.0, 6.0)).clamp(0.0, 255.0);
            }
        }
    }
    (px, size, size)
}

/// Flat-graphic GT: few colours, hard shapes (logo/diagram-like).
pub fn flat_gt(size: usize) -> (Vec<f32>, usize, usize) {
    let mut px = vec![0f32; size * size * 3];
    for y in 0..size {
        for x in 0..size {
            let i = (y * size + x) * 3;
            let (r, g, b) = if (x as f32 - size as f32 / 2.0).powi(2)
                + (y as f32 - size as f32 / 2.0).powi(2)
                < (size as f32 * 0.33).powi(2)
            {
                (30.0, 110.0, 220.0)
            } else {
                (245.0, 245.0, 245.0)
            };
            px[i] = r;
            px[i + 1] = g;
            px[i + 2] = b;
        }
    }
    (px, size, size)
}

pub fn psnr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = *x as f64 - *y as f64;
            d * d
        })
        .sum::<f64>()
        / a.len().max(1) as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64.powi(2) / mse).log10()
    }
}

pub fn laplacian_variance(px: &[f32], w: usize, h: usize, c: usize) -> f32 {
    let gray: Vec<f32> = (0..w * h)
        .map(|i| {
            let b = i * c;
            if c < 3 {
                px[b]
            } else {
                0.299 * px[b] + 0.587 * px[b + 1] + 0.114 * px[b + 2]
            }
        })
        .collect();
    let at = |x: i64, y: i64| {
        gray[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize]
    };
    let mut laps = Vec::with_capacity(w * h);
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            laps.push(at(x, y - 1) + at(x, y + 1) + at(x - 1, y) + at(x + 1, y) - 4.0 * at(x, y));
        }
    }
    let m = laps.iter().sum::<f32>() / laps.len().max(1) as f32;
    laps.iter().map(|v| (v - m).powi(2)).sum::<f32>() / laps.len().max(1) as f32
}

/// (single-shot Lanczos PSNR, looped-Quality PSNR) for lr -> gt scale.
#[allow(dead_code)]
pub fn compare(
    lr: &[f32],
    lw: usize,
    lh: usize,
    c: usize,
    gt: &[f32],
    gw: usize,
    gh: usize,
) -> (f64, f64) {
    let single = resize(lr, lw, lh, c, gw, gh, Kernel::Lanczos);
    let scale = gw as f32 / lw as f32;
    let (looped, _, _, _) = upscale(
        lr,
        lw,
        lh,
        c,
        &PipelineOpts {
            scale,
            mode: Mode::Quality,
            auto_scale: false,
            max_seconds: None,
            threads: 0,
            linear_light: false,
        },
    );
    (psnr(&single, gt), psnr(&looped, gt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_metrics() {
        let (a, _, _) = photo_gt(64, 7);
        let (b, _, _) = photo_gt(64, 7);
        assert_eq!(a, b);
        assert!(psnr(&a, &a).is_infinite());
        let noisy: Vec<f32> = a.iter().map(|v| v + 3.0).collect();
        assert!(psnr(&noisy, &a) < 60.0);
        assert_eq!(laplacian_variance(&vec![5f32; 8 * 8 * 3], 8, 8, 3), 0.0);
    }

    #[test]
    fn flat_gt_few_colours() {
        let (px, _, _) = flat_gt(64);
        let mut colours: Vec<(u32, u32, u32)> = px
            .chunks(3)
            .map(|p| (p[0] as u32, p[1] as u32, p[2] as u32))
            .collect();
        colours.sort();
        colours.dedup();
        assert!(colours.len() < 20, "unique={}", colours.len());
    }
}
