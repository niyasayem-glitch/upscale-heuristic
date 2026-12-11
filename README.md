# LoopHeuSR

A looped, heuristic-driven image upscaler in **pure Rust with zero
dependencies** (std only). Upscales images up to **32x** by repeating 2x
stages (`2 → 4 → 8 → 16 → 32`) and re-deciding what to do at every stage
from measurements of the current image — instead of one destructive
single-shot resize.

## Why a loop?

A single-shot 32x resize asks one filter to invent 1024 output pixels per
input pixel. Error compounds and detail smears. Looped 2x stages keep each
step recoverable, and the heuristic adapts per stage.

## How it works (per stage)

1. **Analyze** — per-tile Sobel gradient, Laplacian variance, and a noise
   estimate (MAD of the Laplacian in flat areas).
2. **Classify** tiles: `FLAT`, `SMOOTH`, `EDGE`, `TEXTURE`, `NOISY`.
3. **Denoise** (only if measured noisy) with an edge-preserving bilateral
   filter.
4. **Resize** 2x with the kernel the content asked for — bilinear/bicubic
   for flat/smooth, Lanczos-3 for texture — parallelised by output-row
   bands over a Go-style scoped-thread worker pool.
5. **Sharpen for real** — directional edge-normal sharpening (steepens
   edges along their gradient direction only; flat areas untouched), plus
   Richardson–Lucy deconvolution in Quality mode. Output edges are
   measurably steeper than plain interpolation.
6. **Back-project** — iterative back-projection forces
   `downscale(result) == stage input`, so the 5-stage loop cannot drift
   away from the source. Iterations stop early when the residual RMS
   drops below 0.8 gray levels.
7. **Decide** — flat content (logos/diagrams) jumps straight to the target
   scale in one resize; a soft wall-clock budget (`--max-seconds`) finishes
   the remaining scale with a single resize instead of missing a deadline;
   `--auto-scale` caps the target at the content's estimated information
   ceiling (flat art: 32x; noisy low-detail photos: ~8x).

## Modes

| Mode | Resize kernel | Back-projection | Sharpening | Denoise |
|------|---------------|-----------------|------------|---------|
| `fast` | bicubic | none | masked unsharp | never |
| `balanced` | bicubic / Lanczos by texture | 1 iter | directional | if noisy (σ>6) |
| `quality` | Lanczos-3 | 2 iters | directional + RL deconv | if noisy (σ>3) |

## Benchmark (built-in, synthetic)

`upscale-heuristic --bench` generates a 512×512 photo-like ground truth,
downscales it, and compares single-shot Lanczos against the looped
Quality pipeline:

```
factor | single-shot Lanczos PSNR | looped Quality PSNR | delta
     4x | 24.86 dB | 25.59 dB | +0.73 dB
     8x | 20.23 dB | 20.41 dB | +0.18 dB
    32x | 17.48 dB | 17.44 dB | -0.04 dB
flat-art 32x | 23.84 dB | 25.84 dB | +1.99 dB (flat-jump path)
```

Honest reading: the loop wins clearly at 4x and on flat graphics, wins
slightly at 8x, and ties single-shot Lanczos at the extreme 32x on
photo-like content (where 16×16 pixels simply do not contain the detail)
while producing steeper edges. Classical methods cannot invent texture
that was never captured — no upscaler can — but nothing here smears what
is there.

## Usage

```sh
cargo build --release

# upscale to 32x, quality mode, JSON report
./target/release/upscale-heuristic in.png -o out.png --scale 32 --mode quality --report report.json

# fast 8x
./target/release/upscale-heuristic in.png -o out.png --scale 8 --mode fast

# let the heuristic pick a sane scale (<= requested, <= 32)
./target/release/upscale-heuristic in.ppm -o out.png --scale 32 --auto-scale

# benchmark
./target/release/upscale-heuristic --bench
```

Formats: PNG (8-bit gray/RGB/RGBA, non-interlaced), PPM/PGM (P5/P6),
BMP (24/32-bit uncompressed) in; PNG/PPM/PGM/BMP out by extension.
PNG output uses stored (uncompressed) DEFLATE blocks — valid PNG, but
larger files than a compressing encoder would produce.

## Layout

| File | Role |
|------|------|
| `src/resize.rs` | Separable bilinear / Catmull-Rom / Lanczos-3, row-band API |
| `src/analysis.rs` | Tile classification + noise estimate + scale ceiling |
| `src/enhance.rs` | Directional sharpen, unsharp, RL deconvolution, bilateral |
| `src/pipeline.rs` | The 2x loop driver (denoise→resize→sharpen→back-project) |
| `src/workers.rs` | Go-style scoped-thread worker pool (`Pool`, `run_parallel`) |
| `src/io.rs` | PPM/BMP + PNG encoder, CRC32/Adler32 |
| `src/png.rs` | PNG decoder: hand-written inflate + all 5 scanline filters |
| `src/bench.rs` | Synthetic GT generators + PSNR/sharpness metrics |
| `src/main.rs` | CLI, `--bench`, JSON report |

## Limitations

- Classical signal processing only — no ML/hallucinated detail.
- JPEG/GIF/WebP input is not supported (no decoders); convert to PNG/PPM/BMP first.
- PNG: 8-bit, non-interlaced, color types 0/2/6 only.
- Extreme scales (32x) from tiny inputs cannot recover destroyed detail;
  `--auto-scale` exists precisely to avoid pretending otherwise.

## License

MIT — see `LICENSE`.
