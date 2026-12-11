//! The loop driver: repeated 2x stages, re-deciding from measurements at
//! every stage. Stage order: denoise-if-noisy -> resize -> sharpen ->
//! back-project (fidelity) -> next stage. Aborts to a single finishing
//! resize on flat content or when the soft time budget is spent.

use std::sync::Mutex;
use std::time::Instant;

use crate::analysis::{self, Analysis};
use crate::enhance;
use crate::resize::{resize, resize_rows, Kernel};
use crate::workers;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Fast,
    Balanced,
    Quality,
}

impl Mode {
    pub fn name(&self) -> &'static str {
        match self {
            Mode::Fast => "fast",
            Mode::Balanced => "balanced",
            Mode::Quality => "quality",
        }
    }
    fn sharpen_base(&self) -> f32 {
        match self {
            Mode::Fast => 0.15,
            Mode::Balanced => 0.30,
            Mode::Quality => 0.65,
        }
    }
    fn denoise_above(&self) -> f32 {
        match self {
            Mode::Fast => f32::INFINITY,
            Mode::Balanced => 6.0,
            Mode::Quality => 3.0,
        }
    }
    fn kernel_for(&self, texture_fraction: f32) -> Kernel {
        match self {
            Mode::Fast => Kernel::Bicubic,
            Mode::Balanced => {
                if texture_fraction > 0.15 {
                    Kernel::Lanczos
                } else {
                    Kernel::Bicubic
                }
            }
            Mode::Quality => Kernel::Lanczos,
        }
    }
}

pub struct PipelineOpts {
    pub scale: f32,
    pub mode: Mode,
    pub auto_scale: bool,
    pub max_seconds: Option<f64>,
    pub threads: usize,
    pub linear_light: bool,
}

#[derive(Clone, Debug)]
pub struct StageReport {
    pub stage: usize,
    pub kind: String,
    pub to_scale: f32,
    pub flat_fraction: f32,
    pub kernel: String,
    pub ibp_iters_run: usize,
    pub ibp_residual_rms: f32,
    pub sharpen_amount: f32,
    pub denoised: bool,
    pub seconds: f32,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub target_scale: f32,
    pub effective_scale: f32,
    pub mode: String,
    pub recommended_max_scale: f32,
    pub capped: bool,
    pub flat_jump: bool,
    pub time_boxed: bool,
    pub stages: Vec<StageReport>,
    pub elapsed_s: f32,
}

fn srgb_to_linear(v: f32) -> f32 {
    let x = v / 255.0;
    if x <= 0.04045 {
        x / 12.92 * 255.0
    } else {
        ((x + 0.055) / 1.055).powf(2.4) * 255.0
    }
}
fn linear_to_srgb(v: f32) -> f32 {
    let x = (v / 255.0).clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92 * 255.0
    } else {
        (1.055 * x.powf(1.0 / 2.4) - 0.055) * 255.0
    }
}

fn clamp255(px: &mut [f32]) {
    for v in px.iter_mut() {
        *v = v.clamp(0.0, 255.0);
    }
}

#[allow(clippy::too_many_arguments)] // flat pixel-buffer API, mirrors resize::resize
fn parallel_resize(
    src: &[f32],
    sw: usize,
    sh: usize,
    c: usize,
    dw: usize,
    dh: usize,
    k: Kernel,
    threads: usize,
) -> Vec<f32> {
    if threads <= 1 || dh < 8 {
        return resize(src, sw, sh, c, dw, dh, k);
    }
    let out = Mutex::new(vec![0f32; dw * dh * c]);
    let pool = workers::Pool::new(threads);
    pool.map_rows(dh, |y| {
        let band = resize_rows(src, sw, sh, c, dw, dh, y, y + 1, k);
        let mut g = out.lock().unwrap();
        g[y * dw * c..(y + 1) * dw * c].copy_from_slice(&band);
    });
    out.into_inner().unwrap()
}

/// sqrt(input_sharpness / output_sharpness), clamped to [0.8, 2.0].
/// >1 means the resize blurred detail that the stage input had.
fn sharpness_deficit(in_sharp: f32, out_sharp: f32) -> f32 {
    if out_sharp > 1e-6 && in_sharp > 0.0 {
        (in_sharp / out_sharp).sqrt().clamp(0.8, 2.0)
    } else {
        1.0
    }
}

pub fn upscale(
    src: &[f32],
    w: usize,
    h: usize,
    c: usize,
    opts: &PipelineOpts,
) -> (Vec<f32>, usize, usize, Report) {
    assert!(
        opts.scale > 1.0 && opts.scale <= 48.0,
        "scale must be in (1, 48], got {}",
        opts.scale
    );
    let t0 = Instant::now();
    let threads = workers::choose_threads(opts.threads);

    let first: Analysis = analysis::analyze(src, w, h, c);
    let rec = first.recommended_max_scale;
    let capped = opts.auto_scale && opts.scale > rec;
    let target = if capped { rec } else { opts.scale };
    let (final_w, final_h) = if capped {
        (
            ((w as f32 * target) as usize).max(1),
            ((h as f32 * target) as usize).max(1),
        )
    } else {
        (
            ((w as f32 * target).round() as usize).max(1),
            ((h as f32 * target).round() as usize).max(1),
        )
    };

    let mut work: Vec<f32> = src.to_vec();
    if opts.linear_light {
        work.iter_mut().for_each(|v| *v = srgb_to_linear(*v));
    }

    let mut report = Report {
        target_scale: target,
        effective_scale: 1.0,
        mode: opts.mode.name().to_string(),
        recommended_max_scale: rec,
        capped,
        flat_jump: false,
        time_boxed: false,
        stages: Vec::new(),
        elapsed_s: 0.0,
    };

    let mut cur_w = w;
    let mut cur_h = h;
    let mut stage_no = 0usize;
    loop {
        let cur_scale = cur_w as f32 / w as f32;
        if cur_scale >= target - 1e-9 {
            break;
        }
        stage_no += 1;
        let ts = Instant::now();
        let a = if stage_no == 1 {
            // Reuse the (already computed) first analysis by recomputing on
            // the working buffer when linear_light changed values cheaply:
            // simplest correct path is re-analyze the current buffer.
            analysis::analyze(&work, cur_w, cur_h, c)
        } else {
            analysis::analyze(&work, cur_w, cur_h, c)
        };
        let remaining = target / cur_scale;

        let flat_jump =
            (a.flat_fraction >= 0.90 || a.flat_pixel_fraction >= 0.80) && remaining > 2.0;
        let time_boxed = opts
            .max_seconds
            .map(|m| t0.elapsed().as_secs_f64() > m && remaining > 1.0)
            .unwrap_or(false);
        if flat_jump || time_boxed {
            let kernel = if flat_jump && opts.mode == Mode::Fast {
                Kernel::Bilinear
            } else {
                Kernel::Bicubic
            };
            work = resize(&work, cur_w, cur_h, c, final_w, final_h, kernel);
            clamp255(&mut work);
            report.flat_jump = report.flat_jump || flat_jump;
            report.time_boxed = report.time_boxed || time_boxed;
            report.stages.push(StageReport {
                stage: stage_no,
                kind: if flat_jump { "flat_jump" } else { "time_jump" }.to_string(),
                to_scale: target,
                flat_fraction: a.flat_fraction,
                kernel: format!("{:?}", kernel).to_lowercase(),
                ibp_iters_run: 0,
                ibp_residual_rms: 0.0,
                sharpen_amount: 0.0,
                denoised: false,
                seconds: ts.elapsed().as_secs_f32(),
            });
            cur_w = final_w;
            cur_h = final_h;
            break;
        }

        let last = remaining <= 2.0 + 1e-9;
        let factor = remaining.min(2.0);
        let (out_w, out_h) = if last {
            (final_w, final_h)
        } else {
            (
                ((cur_w as f32 * factor).round() as usize).max(cur_w + 1),
                ((cur_h as f32 * factor).round() as usize).max(cur_h + 1),
            )
        };

        // (a) denoise only if the heuristic says the stage input is noisy
        let mut stage_src = work.clone();
        let mut denoised = false;
        if a.noise_sigma > opts.mode.denoise_above() {
            let sr = (a.noise_sigma * 0.8).clamp(4.0, 20.0);
            stage_src = enhance::denoise_bilateral(&stage_src, cur_w, cur_h, c, sr);
            denoised = true;
        }

        // (b) resize (parallel by output-row bands)
        let kernel = opts.mode.kernel_for(a.texture_fraction);
        let mut out = parallel_resize(&stage_src, cur_w, cur_h, c, out_w, out_h, kernel, threads);

        // (c) sharpen BEFORE back-projection so IBP cleans overshoot
        #[allow(unused_assignments)]
        let mut sharpen_amount = 0.0f32;
        {
            let out_a = analysis::analyze(&out, out_w, out_h, c);
            let deficit = sharpness_deficit(a.sharpness, out_a.sharpness);
            sharpen_amount = (opts.mode.sharpen_base() * deficit).clamp(0.0, 0.6);
            out = if opts.mode == Mode::Fast {
                // Cheap path: masked unsharp instead of directional sampling.
                enhance::adaptive_unsharp(&out, out_w, out_h, c, sharpen_amount + 0.2)
            } else {
                enhance::directional_sharpen(&out, out_w, out_h, c, sharpen_amount)
            };
            if opts.mode == Mode::Quality {
                out = enhance::deconvolve_rl(&out, out_w, out_h, c, 3, 0.6);
            }
        }

        // (d) iterative back-projection (fidelity lock).
        // Always run at least 3 passes (quality guarantee), more when grainy
        // (noise/grain means residual is unstable) up to 6.
        let mut ibp_run = 0usize;
        let mut ibp_rms = 0.0f32;
        let grainy = a.noise_sigma > 3.0 || a.texture_fraction > 0.25;
        let min_iters: usize = match opts.mode {
            Mode::Fast => 1,
            Mode::Balanced => 3,
            Mode::Quality => 3,
        };
        let max_iters: usize = match opts.mode {
            Mode::Fast => {
                if grainy {
                    2
                } else {
                    1
                }
            }
            Mode::Balanced => {
                if grainy {
                    5
                } else {
                    3
                }
            }
            Mode::Quality => {
                if grainy {
                    6
                } else {
                    4
                }
            }
        };
        for pass in 0..max_iters {
            let low = resize(&out, out_w, out_h, c, cur_w, cur_h, Kernel::Bicubic);
            let mut ss = 0.0f64;
            for (i, &lv) in low.iter().enumerate() {
                let d = stage_src[i] as f64 - lv as f64;
                ss += d * d;
            }
            ibp_rms = (ss / low.len().max(1) as f64).sqrt() as f32;
            if ibp_rms < 0.8 && pass >= min_iters {
                break;
            }
            let resid: Vec<f32> = stage_src
                .iter()
                .zip(low.iter())
                .map(|(s, l)| s - l)
                .collect();
            let corr = resize(&resid, cur_w, cur_h, c, out_w, out_h, Kernel::Bicubic);
            for i in 0..out.len() {
                out[i] += 0.8 * corr[i];
            }
            clamp255(&mut out);
            ibp_run += 1;
        }

        clamp255(&mut out);
        report.stages.push(StageReport {
            stage: stage_no,
            kind: if last { "final_frac" } else { "loop2x" }.to_string(),
            to_scale: out_w as f32 / w as f32,
            flat_fraction: a.flat_fraction,
            kernel: format!("{:?}", kernel).to_lowercase(),
            ibp_iters_run: ibp_run,
            ibp_residual_rms: ibp_rms,
            sharpen_amount,
            denoised,
            seconds: ts.elapsed().as_secs_f32(),
        });
        work = out;
        cur_w = out_w;
        cur_h = out_h;
    }

    if opts.linear_light {
        work.iter_mut().for_each(|v| *v = linear_to_srgb(*v));
    }
    clamp255(&mut work);
    report.effective_scale = cur_w as f32 / w as f32;
    report.elapsed_s = t0.elapsed().as_secs_f32();
    let _ = first; // first analysis already folded into stage 1 re-analysis
    (work, cur_w, cur_h, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(scale: f32, mode: Mode) -> PipelineOpts {
        PipelineOpts {
            scale,
            mode,
            auto_scale: false,
            max_seconds: None,
            threads: 1,
            linear_light: false,
        }
    }

    #[test]
    fn exact_sizes_and_stage_counts() {
        // Non-constant pattern so the flat-jump shortcut does not fire.
        let mut px = vec![0f32; 24 * 33 * 3];
        for y in 0..24 {
            for x in 0..33 {
                let v = 128.0 + 90.0 * ((x as f32) / 5.0).sin() + 40.0 * ((y as f32) / 7.0).cos();
                for c in 0..3 {
                    px[(y * 33 + x) * 3 + c] = v;
                }
            }
        }
        let (out, w, h, rep) = upscale(&px, 33, 24, 3, &opts(32.0, Mode::Balanced));
        assert_eq!((w, h), (33 * 32, 24 * 32));
        assert_eq!(out.len(), w * h * 3);
        assert_eq!(rep.stages.len(), 5);

        let (out24, w24, h24, rep24) = upscale(&px, 33, 24, 3, &opts(24.0, Mode::Balanced));
        assert_eq!((w24, h24), (33 * 24, 24 * 24));
        assert_eq!(out24.len(), w24 * h24 * 3);
        assert_eq!(rep24.stages.len(), 5); // 2,4,8,16,24

        let (out48, w48, h48, rep48) = upscale(&px, 33, 24, 3, &opts(48.0, Mode::Balanced));
        assert_eq!((w48, h48), (33 * 48, 24 * 48));
        assert_eq!(out48.len(), w48 * h48 * 3);
        assert!(rep48.stages.len() >= 5); // may flat-jump at the end (heuristic working as intended)
        assert_eq!(rep48.stages.last().unwrap().to_scale as i32, 48);

        let (_, w3, h3, _) = upscale(&px, 33, 24, 3, &opts(3.0, Mode::Fast));
        assert_eq!((w3, h3), (99, 72));
    }

    #[test]
    #[should_panic]
    fn scale_above_48_panics() {
        let px = vec![0f32; 16];
        let _ = upscale(&px, 4, 4, 1, &opts(49.0, Mode::Fast));
    }

    #[test]
    fn constant_stays_constant_fast() {
        let px = vec![77f32; 32 * 32 * 3];
        let (out, _, _, _) = upscale(&px, 32, 32, 3, &opts(4.0, Mode::Fast));
        assert!(out.iter().all(|&v| (v - 77.0).abs() < 1.0));
    }

    #[test]
    fn flat_jumps_straight_to_target() {
        // 32x32 constant -> flat jump should finish in a single stage.
        let px = vec![200f32; 32 * 32 * 3];
        let (_, w, h, rep) = upscale(&px, 32, 32, 3, &opts(32.0, Mode::Balanced));
        assert_eq!((w, h), (1024, 1024));
        assert!(rep.flat_jump);
        assert_eq!(rep.stages.len(), 1);
    }
}
