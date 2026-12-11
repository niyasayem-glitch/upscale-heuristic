//! Tile analysis: the heuristic's eyes.
//!
//! Per stage we measure gradient / Laplacian / noise statistics, classify
//! each tile (FLAT, SMOOTH, EDGE, TEXTURE, NOISY), and derive an
//! "information ceiling" — the largest scale worth pushing this content to.

pub const FLAT: u8 = 0;
pub const SMOOTH: u8 = 1;
pub const EDGE: u8 = 2;
pub const TEXTURE: u8 = 3;
pub const NOISY: u8 = 4;

/// Tile-class fields are part of the analysis API (used by tests and
/// available to drivers); the current pipeline consumes the summary
/// statistics. Marked allow(dead_code) for the binary crate.
#[allow(dead_code)]
pub struct Analysis {
    pub tile_class: Vec<u8>,
    pub tile_cols: usize,
    pub tile_rows: usize,
    pub tile_size: usize,
    pub flat_fraction: f32,
    pub flat_pixel_fraction: f32,
    pub texture_fraction: f32,
    pub edge_density: f32,
    pub sharpness: f32,
    pub noise_sigma: f32,
    pub recommended_max_scale: f32,
}

fn gray_at(px: &[f32], idx: usize, c: usize) -> f32 {
    let b = idx * c;
    if c <= 2 {
        px[b]
    } else {
        0.299 * px[b] + 0.587 * px[b + 1] + 0.114 * px[b + 2]
    }
}

pub fn analyze(px: &[f32], w: usize, h: usize, c: usize) -> Analysis {
    assert!(w > 0 && h > 0 && c >= 1 && px.len() >= w * h * c);
    let gray: Vec<f32> = (0..w * h).map(|i| gray_at(px, i, c)).collect();
    let at = |x: i64, y: i64| -> f32 {
        let xi = x.clamp(0, w as i64 - 1) as usize;
        let yi = y.clamp(0, h as i64 - 1) as usize;
        gray[yi * w + xi]
    };

    let mut grad = vec![0f32; w * h];
    let mut lap = vec![0f32; w * h];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let gx = (at(x + 1, y - 1) - at(x - 1, y - 1)
                + 2.0 * (at(x + 1, y) - at(x - 1, y))
                + 2.0 * (at(x + 1, y + 1) - at(x - 1, y + 1)))
                * 0.125;
            let gy = (at(x - 1, y + 1) - at(x - 1, y - 1)
                + 2.0 * (at(x, y + 1) - at(x, y - 1))
                + 2.0 * (at(x + 1, y + 1) - at(x + 1, y - 1)))
                * 0.125;
            let i = y as usize * w + x as usize;
            grad[i] = (gx * gx + gy * gy).sqrt();
            lap[i] = at(x, y - 1) + at(x, y + 1) + at(x - 1, y) + at(x + 1, y) - 4.0 * at(x, y);
        }
    }

    let mean_lap = lap.iter().sum::<f32>() / lap.len() as f32;
    let sharpness = lap.iter().map(|v| (v - mean_lap).powi(2)).sum::<f32>() / lap.len() as f32;
    let edge_density = grad.iter().filter(|&&g| g > 20.0).count() as f32 / (w * h) as f32;
    let flat_pixel_fraction = (0..w * h)
        .filter(|&i| grad[i] < 2.0 && lap[i].abs() < 3.0)
        .count() as f32
        / (w * h) as f32;

    // Noise: Laplacian in near-flat pixels is ~pure noise.
    let mut flat_laps: Vec<f32> = (0..w * h)
        .filter(|&i| grad[i] < 5.0)
        .map(|i| lap[i].abs())
        .collect();
    let noise_sigma = if flat_laps.len() > 64 {
        flat_laps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        flat_laps[flat_laps.len() / 2] / 3.02
    } else {
        0.0
    };

    let m = w.min(h);
    let tile = if m < 64 {
        8
    } else if m < 256 {
        16
    } else {
        32
    };
    let tile_cols = w.div_ceil(tile);
    let tile_rows = h.div_ceil(tile);
    let mut tile_class = vec![SMOOTH; tile_cols * tile_rows];
    for ty in 0..tile_rows {
        for tx in 0..tile_cols {
            let x0 = tx * tile;
            let y0 = ty * tile;
            let x1 = (x0 + tile).min(w);
            let y1 = (y0 + tile).min(h);
            let n = ((x1 - x0) * (y1 - y0)) as f32;
            let mut sg = 0.0f32;
            let mut sl = 0.0f32;
            let mut sl2 = 0.0f32;
            let mut sy = 0.0f32;
            let mut sy2 = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    sg += grad[i];
                    sl += lap[i];
                    sl2 += lap[i] * lap[i];
                    sy += gray[i];
                    sy2 += gray[i] * gray[i];
                }
            }
            let gmean = sg / n;
            let lmean = sl / n;
            let lvar = (sl2 / n - lmean * lmean).max(0.0);
            let ymean = sy / n;
            let std = (sy2 / n - ymean * ymean).max(0.0).sqrt();
            let mut cls = SMOOTH;
            if gmean > 12.0 {
                cls = EDGE;
            }
            if lvar > 400.0 && gmean > 8.0 {
                cls = TEXTURE;
            }
            if gmean < 2.0 && std < 3.0 {
                cls = FLAT;
            } else if noise_sigma > 5.0 && gmean < 15.0 && (3.0..25.0).contains(&std) {
                cls = NOISY;
            }
            tile_class[ty * tile_cols + tx] = cls;
        }
    }

    let total = tile_class.len() as f32;
    let flat_fraction = tile_class.iter().filter(|&&t| t == FLAT).count() as f32 / total;
    let texture_fraction = tile_class.iter().filter(|&&t| t == TEXTURE).count() as f32 / total;

    let recommended_max_scale = if flat_fraction > 0.90 || flat_pixel_fraction > 0.80 {
        32.0
    } else {
        let mut rec = 8.0 + 24.0 * (edge_density * 2.0).min(1.0);
        if noise_sigma > 8.0 {
            rec = rec.min(8.0);
        }
        rec.clamp(2.0, 32.0)
    };

    Analysis {
        tile_class,
        tile_cols,
        tile_rows,
        tile_size: tile,
        flat_fraction,
        flat_pixel_fraction,
        texture_fraction,
        edge_density,
        sharpness,
        noise_sigma,
        recommended_max_scale,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }

    fn const_img(v: f32, w: usize, h: usize) -> Vec<f32> {
        vec![v; w * h * 3]
    }

    #[test]
    fn constant_is_flat_rec32() {
        let a = analyze(&const_img(128.0, 64, 64), 64, 64, 3);
        assert_eq!(a.flat_fraction, 1.0);
        assert_eq!(a.recommended_max_scale, 32.0);
        assert!(a.noise_sigma < 0.1);
    }

    #[test]
    fn step_edge_has_edge_tiles() {
        let (w, h) = (64, 64);
        let mut px = vec![0f32; w * h * 3];
        for y in 0..h {
            for x in w / 2..w {
                for c in 0..3 {
                    px[(y * w + x) * 3 + c] = 255.0;
                }
            }
        }
        let a = analyze(&px, w, h, 3);
        assert!(a.edge_density > 0.0);
        // Hard step tiles have huge Laplacian variance, so TEXTURE
        // (which overrides EDGE) is the expected winning class there.
        assert!(a.tile_class.contains(&EDGE) || a.tile_class.contains(&TEXTURE));
    }

    #[test]
    fn checkerboard_is_texture() {
        let (w, h) = (64, 64);
        let mut px = vec![0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = if ((x / 4) + (y / 4)) % 2 == 0 {
                    220.0
                } else {
                    30.0
                };
                for c in 0..3 {
                    px[(y * w + x) * 3 + c] = v;
                }
            }
        }
        let a = analyze(&px, w, h, 3);
        assert!(
            a.tile_class.contains(&TEXTURE),
            "classes: {:?}",
            a.tile_class
        );
    }

    #[test]
    fn noisy_flat_detected() {
        let (w, h) = (128, 128);
        let mut rng = Lcg(42);
        let mut px = vec![0f32; w * h * 3];
        for p in px.iter_mut() {
            *p = 128.0 + ((rng.next() % 41) as f32 - 20.0);
        }
        let a = analyze(&px, w, h, 3);
        assert!(a.noise_sigma > 3.0, "sigma={}", a.noise_sigma);
        assert!(a.tile_class.contains(&NOISY));
    }

    #[test]
    fn tiny_image_no_panic() {
        let a = analyze(&const_img(10.0, 8, 8), 8, 8, 3);
        assert_eq!(a.tile_cols * a.tile_rows, a.tile_class.len());
        assert_eq!(a.tile_size, 8);
    }

    #[test]
    fn sine_gradient_mostly_smooth_or_edge() {
        let (w, h) = (128, 128);
        let mut px = vec![0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = 128.0 + 40.0 * ((x as f32) / 20.0).sin();
                for c in 0..3 {
                    px[(y * w + x) * 3 + c] = v;
                }
            }
        }
        let a = analyze(&px, w, h, 3);
        let frac = |cls: u8| {
            a.tile_class.iter().filter(|&&t| t == cls).count() as f32 / a.tile_class.len() as f32
        };
        assert!(
            frac(SMOOTH) + frac(EDGE) > 0.9,
            "flat={:.2} tex={:.2}",
            frac(FLAT),
            frac(TEXTURE)
        );
    }
}
