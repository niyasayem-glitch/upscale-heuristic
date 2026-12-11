//! LoopHeuSR CLI: looped heuristic image upscaler (up to 48x).
//! Pure Rust, zero dependencies. See README.md.

mod analysis;
mod bench;
mod enhance;
mod io;
mod pipeline;
mod png;
mod resize;
mod workers;

use pipeline::{Mode, PipelineOpts};
use std::process::ExitCode;

const USAGE: &str = "LoopHeuSR - looped heuristic image upscaler (up to 48x)

USAGE:
  upscale-heuristic <INPUT> -o <OUTPUT> [OPTIONS]

INPUT   PNG / PPM (P6/P5) / BMP image
OUTPUT  path; format chosen by extension (.png, .ppm/.pgm, .bmp; default .png)

OPTIONS:
  --scale <f32>        target scale in (1, 48] (default 4)
  --mode <MODE>        fast | balanced | quality (default balanced)
  --auto-scale         cap scale at the content's recommended maximum
  --linear-light       resize in linear RGB
  --no-linear-light    resize in sRGB space (default)
  --max-seconds <f64>  soft wall-clock budget (finish with 1 resize if spent)
  --threads <usize>    worker threads, 0 = auto (default)
  --report <PATH>      write JSON report
  --bench              run built-in synthetic benchmark and exit
  -h, --help           show this help";

#[derive(Debug, Clone)]
struct Args {
    input: String,
    output: String,
    scale: f32,
    mode: Mode,
    auto_scale: bool,
    linear_light: bool,
    max_seconds: Option<f64>,
    threads: usize,
    report: Option<String>,
    bench: bool,
}

fn parse_args(argv: &[String]) -> Result<Option<Args>, String> {
    let mut a = Args {
        input: String::new(),
        output: String::new(),
        scale: 4.0,
        mode: Mode::Balanced,
        auto_scale: false,
        linear_light: false,
        max_seconds: None,
        threads: 0,
        report: None,
        bench: false,
    };
    let mut i = 0;
    let need = |i: &mut usize, argv: &[String], flag: &str| -> Result<String, String> {
        *i += 1;
        argv.get(*i)
            .cloned()
            .ok_or_else(|| format!("{flag} requires a value"))
    };
    while i < argv.len() {
        let arg = argv[i].as_str();
        match arg {
            "-h" | "--help" => return Ok(None),
            "-o" | "--output" => a.output = need(&mut i, argv, arg)?,
            "--scale" => {
                a.scale = need(&mut i, argv, arg)?
                    .parse()
                    .map_err(|_| "--scale needs a number".to_string())?
            }
            "--mode" => {
                a.mode = match need(&mut i, argv, arg)?.as_str() {
                    "fast" => Mode::Fast,
                    "balanced" => Mode::Balanced,
                    "quality" => Mode::Quality,
                    other => return Err(format!("unknown mode {other:?} (fast|balanced|quality)")),
                }
            }
            "--auto-scale" => a.auto_scale = true,
            "--linear-light" => a.linear_light = true,
            "--no-linear-light" => a.linear_light = false,
            "--max-seconds" => {
                a.max_seconds = Some(
                    need(&mut i, argv, arg)?
                        .parse()
                        .map_err(|_| "--max-seconds needs a number".to_string())?,
                )
            }
            "--threads" => {
                a.threads = need(&mut i, argv, arg)?
                    .parse()
                    .map_err(|_| "--threads needs a number".to_string())?
            }
            "--report" => a.report = Some(need(&mut i, argv, arg)?),
            "--bench" => a.bench = true,
            other if other.starts_with('-') => return Err(format!("unknown option {other:?}")),
            other => {
                if a.input.is_empty() {
                    a.input = other.to_string();
                } else {
                    return Err(format!("unexpected extra argument {other:?}"));
                }
            }
        }
        i += 1;
    }
    if a.bench {
        return Ok(Some(a));
    }
    if a.input.is_empty() {
        return Err("missing INPUT".to_string());
    }
    if a.output.is_empty() {
        return Err("missing -o/--output".to_string());
    }
    if !(a.scale > 1.0 && a.scale <= 48.0) {
        return Err(format!("--scale must be in (1, 48], got {}", a.scale));
    }
    Ok(Some(a))
}

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

fn report_json(r: &pipeline::Report) -> String {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"target_scale\": {},\n", r.target_scale));
    s.push_str(&format!("  \"effective_scale\": {},\n", r.effective_scale));
    s.push_str(&format!("  \"mode\": \"{}\",\n", json_escape(&r.mode)));
    s.push_str(&format!(
        "  \"recommended_max_scale\": {},\n",
        r.recommended_max_scale
    ));
    s.push_str(&format!("  \"capped_to_recommended\": {},\n", r.capped));
    s.push_str(&format!("  \"flat_jump_used\": {},\n", r.flat_jump));
    s.push_str(&format!("  \"time_boxed\": {},\n", r.time_boxed));
    s.push_str(&format!("  \"elapsed_s\": {},\n", r.elapsed_s));
    s.push_str("  \"stages\": [\n");
    for (i, st) in r.stages.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"stage\": {}, \"kind\": \"{}\", \"to_scale\": {}, \"flat_fraction\": {}, \"kernel\": \"{}\", \"ibp_iters_run\": {}, \"ibp_residual_rms\": {}, \"sharpen_amount\": {}, \"denoised\": {}, \"seconds\": {}}}{}\n",
            st.stage,
            json_escape(&st.kind),
            st.to_scale,
            st.flat_fraction,
            json_escape(&st.kernel),
            st.ibp_iters_run,
            st.ibp_residual_rms,
            st.sharpen_amount,
            st.denoised,
            st.seconds,
            if i + 1 < r.stages.len() { "," } else { "" }
        ));
    }
    s.push_str("  ]\n}\n");
    s
}

fn run(args: &Args) -> Result<(), String> {
    let bytes =
        std::fs::read(&args.input).map_err(|e| format!("cannot read {}: {e}", args.input))?;
    let img = if bytes.starts_with(&[137u8, 80, 78, 71]) {
        let d = png::read_png(&bytes)?;
        io::ImageU8 {
            w: d.w,
            h: d.h,
            c: d.c,
            data: d.data,
        }
    } else if bytes.starts_with(b"BM") {
        io::read_bmp(&bytes)?
    } else {
        io::read_ppm(&bytes)?
    };
    let src: Vec<f32> = img.data.iter().map(|&b| b as f32).collect();
    let (out, ow, oh, report) = pipeline::upscale(
        &src,
        img.w,
        img.h,
        img.c,
        &PipelineOpts {
            scale: args.scale,
            mode: args.mode,
            auto_scale: args.auto_scale,
            max_seconds: args.max_seconds,
            threads: args.threads,
            linear_light: args.linear_light,
        },
    );
    let data: Vec<u8> = out
        .iter()
        .map(|&v| v.round().clamp(0.0, 255.0) as u8)
        .collect();
    let out_img = io::ImageU8 {
        w: ow,
        h: oh,
        c: img.c,
        data,
    };
    let ext = args
        .output
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    let encoded = match ext.as_str() {
        "ppm" | "pgm" => io::write_ppm(&out_img),
        "bmp" => io::write_bmp(&out_img),
        _ => io::write_png(&out_img),
    };
    std::fs::write(&args.output, &encoded)
        .map_err(|e| format!("cannot write {}: {e}", args.output))?;

    println!(
        "{} -> {}  {}x{} -> {}x{}  effective {:.2}x  mode={}  recommended_max={:.2}x  {:.3}s  stages={}",
        args.input,
        args.output,
        img.w,
        img.h,
        ow,
        oh,
        report.effective_scale,
        report.mode,
        report.recommended_max_scale,
        report.elapsed_s,
        report.stages.len()
    );
    if report.capped {
        println!("note: scale capped to the recommended maximum (--auto-scale)");
    }
    for st in &report.stages {
        println!(
            "  stage {}: {} to {:.2}x flat={:.2} kernel={} ibp={} sharpen={:.2} {:.4}s",
            st.stage,
            st.kind,
            st.to_scale,
            st.flat_fraction,
            st.kernel,
            st.ibp_iters_run,
            st.sharpen_amount,
            st.seconds
        );
    }
    if let Some(path) = &args.report {
        std::fs::write(path, report_json(&report))
            .map_err(|e| format!("cannot write report {path}: {e}"))?;
    }
    Ok(())
}

fn run_bench(threads: usize) -> Result<(), String> {
    use resize::{resize as rsz, Kernel};
    println!("LoopHeuSR built-in benchmark (synthetic GT, photo-like)");
    println!("factor | single-shot Lanczos PSNR | looped Quality PSNR | delta | looped time | sharpness ours/single");
    for factor in [4usize, 8, 24, 32, 48] {
        // Keep memory sane: output side capped around 512px.
        let out_side: usize = match factor {
            4 => 256,
            8 => 256,
            24 => 384,
            32 => 384,
            48 => 384,
            _ => 256,
        };
        let (lw, lh) = (out_side / factor, out_side / factor);
        // build GT at the output size
        let (g, _, _) = bench::photo_gt(out_side, 7);
        let (gt, gw, gh) = (g, out_side, out_side);
        let lr = rsz(&gt, gw, gh, 3, lw, lh, Kernel::Lanczos);
        let t0 = std::time::Instant::now();
        let (looped, ow, oh, _) = pipeline::upscale(
            &lr,
            lw,
            lh,
            3,
            &PipelineOpts {
                scale: factor as f32,
                mode: Mode::Quality,
                auto_scale: false,
                max_seconds: None,
                threads,
                linear_light: false,
            },
        );
        let dt = t0.elapsed().as_secs_f64();
        assert_eq!((ow, oh), (gw, gh));
        let single = rsz(&lr, lw, lh, 3, gw, gh, Kernel::Lanczos);
        let p_single = bench::psnr(&single, &gt);
        let p_loop = bench::psnr(&looped, &gt);
        let sharp = bench::laplacian_variance(&looped, gw, gh, 3);
        let sharp_single = bench::laplacian_variance(&single, gw, gh, 3);
        println!(
            "{factor:>6}x | {p_single:>6.2} dB | {p_loop:>6.2} dB | {:+.2} dB | {dt:.3}s | {:.2}x",
            p_loop - p_single,
            sharp / sharp_single.max(1e-6)
        );
    }
    // Flat-graphic case: logo-like GT downscaled 48x, looped vs single-shot.
    let (fw, fh) = (384usize, 384usize);
    let (fgt, _, _) = bench::flat_gt(fw);
    let flr = rsz(&fgt, fw, fh, 3, fw / 48, fh / 48, Kernel::Lanczos);
    let single = rsz(&flr, fw / 48, fh / 48, 3, fw, fh, Kernel::Lanczos);
    let (looped, ow, oh, rep) = pipeline::upscale(
        &flr,
        fw / 48,
        fh / 48,
        3,
        &PipelineOpts {
            scale: 48.0,
            mode: Mode::Balanced,
            auto_scale: false,
            max_seconds: None,
            threads,
            linear_light: false,
        },
    );
    assert_eq!((ow, oh), (fw, fh));
    let fp_single = bench::psnr(&single, &fgt);
    let fp_loop = bench::psnr(&looped, &fgt);
    println!(
        "flat 48x | {fp_single:>6.2} dB | {fp_loop:>6.2} dB | {:+.2} dB (flat-jump, {} stage)",
        fp_loop - fp_single,
        rep.stages.len()
    );
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&argv) {
        Ok(None) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(args)) if args.bench => match run_bench(args.threads) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        },
        Ok(Some(args)) => match run(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        },
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ok_and_errors() {
        let a = parse_args(&[
            "in.png".into(),
            "-o".into(),
            "out.png".into(),
            "--scale".into(),
            "8".into(),
            "--mode".into(),
            "quality".into(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(a.scale, 8.0);
        assert_eq!(a.mode, Mode::Quality);
        assert!(parse_args(&["in.png".into()]).is_err()); // missing -o
        assert!(parse_args(&[
            "in.png".into(),
            "-o".into(),
            "o.png".into(),
            "--scale".into(),
            "60".into()
        ])
        .is_err());
        assert!(parse_args(&["--help".into()]).unwrap().is_none());
        let j = json_escape("a\"b\\c\nd");
        assert_eq!(j, "a\\\"b\\\\c\\nd");
    }
}
