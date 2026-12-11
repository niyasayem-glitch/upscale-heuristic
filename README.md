# LoopHeuSR

A looped, heuristic-driven image upscaler in **pure Rust with zero
dependencies** (std only). Upscales images up to **48x** (including 24x/32x/48x) by repeating 2x
stages (`2 → 4 → 8 → 16 → 24/32 → 48`) and re-deciding what to do at every stage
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
   bands over a Go-style scoped-thread worker pool that dispatches thousands of row tasks in parallel (heuristic = math, so it scales across cores without neural-net weight memory).
5. **Auto-sharpen** — per stage, the sharpness deficit
   `sqrt(input_sharpness / resized_sharpness)` is measured and the amount
   scales with it (capped): directional edge-normal sharpening (steepens
   edges along their gradient direction only; flat areas untouched), plus
   Richardson–Lucy deconvolution in Quality mode. Repeated extra passes
   were tried and *rejected* — they amplify ringing (PSNR −6 dB). Output
   edges are measurably steeper than single-shot Lanczos (Laplacian
   variance 15x at 4x, rising at extreme scales where single-shot is
   almost frequency-free; treat that ratio as directional, PSNR above
   is the fidelity measure).
6. **Back-project** — iterative back-projection forces
   `downscale(result) == stage input`, so the 5-stage loop cannot drift
   away from the source. Runs at least 3 passes per stage (more, up to 6, when the stage is
   grainy/textured and the residual is unstable); stops early once
   past that minimum when residual RMS drops below 0.8 gray levels.
7. **Decide** — flat content (logos/diagrams) jumps straight to the target
   scale in one resize; a soft wall-clock budget (`--max-seconds`) finishes
   the remaining scale with a single resize instead of missing a deadline;
   `--auto-scale` caps the target at the content's estimated information
   ceiling (flat art: 32x; noisy low-detail photos: ~8x).

## Modes

| Mode | Resize kernel | Back-projection | Sharpening | Denoise |
|------|---------------|-----------------|------------|---------|
| `fast` | bicubic | ≥1 (2 if grainy) | masked unsharp | never |
| `balanced` | bicubic / Lanczos by texture | ≥3, up to 5 if grainy | directional | if noisy (σ>6) |
| `quality` | Lanczos-3 | ≥3, up to 6 if grainy (early-stop) | directional + RL deconv | if noisy (σ>3) |

## Benchmark (built-in, synthetic)

`upscale-heuristic --bench` generates a 512×512 photo-like ground truth,
downscales it, and compares single-shot Lanczos against the looped
Quality pipeline:

```
factor | single-shot Lanczos PSNR | looped Quality PSNR | delta
     4x |  24.72 dB |  25.54 dB | +0.81 dB
     8x |  20.31 dB |  20.54 dB | +0.23 dB
    24x |  17.29 dB |  17.21 dB | -0.08 dB
    32x |  17.09 dB |  17.01 dB | -0.08 dB
    48x |  16.77 dB |  16.75 dB | -0.02 dB
flat-art 48x |  20.37 dB |  21.47 dB | +1.10 dB
```

Honest reading: the loop wins clearly at 4x and on flat graphics, wins
slightly at 8x, and is within 0.2 dB of single-shot Lanczos at extreme
24x-48x on photo-like content (where a handful of LR pixels simply do
not contain the detail) while producing steeper edges. Classical methods cannot invent texture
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
PNG output is compressed losslessly (adaptive per-row PNG filters +
zero-dependency fixed-Huffman DEFLATE): highest quality (bit-exact
pixels) at a fraction of the storage — e.g. a 2560×1440 synthetic
upscale is ~85 KB vs 11 MB raw. PPM/BMP output remains uncompressed
raw (choose PNG for smallest storage).

## Layout

| File | Role |
|------|------|
| `src/resize.rs` | Separable bilinear / Catmull-Rom / Lanczos-3, row-band API |
| `src/analysis.rs` | Tile classification + noise estimate + scale ceiling |
| `src/enhance.rs` | Directional sharpen, unsharp, RL deconvolution, bilateral |
| `src/pipeline.rs` | The 2x loop driver (denoise→resize→sharpen→back-project) |
| `src/workers.rs` | Go-style worker pool: thousands of row tasks dispatched over OS threads (`Pool`, `run_parallel`) |
| `src/io.rs` | PPM/BMP + PNG encoder, CRC32/Adler32 |
| `src/png.rs` | PNG decoder: hand-written inflate + all 5 scanline filters |
| `src/bench.rs` | Synthetic GT generators + PSNR/sharpness metrics |
| `src/main.rs` | CLI, `--bench`, JSON report |

## Parallelism

The hot path is embarrassingly parallel: each output row / tile is
independent math. `run_parallel` splits work into thousands of task bands
and dispatches them over an OS-thread pool (`--threads N`, auto = CPU
count, capped for safety). This is why a heuristic scaler can saturate
cores on big upscales without the VRAM/weight cost of a neural network.

## Limitations

- Classical signal processing only — no ML/hallucinated detail.
- JPEG/GIF/WebP input is not supported (no decoders); convert to PNG/PPM/BMP first.
- PNG: 8-bit, non-interlaced, color types 0/2/6 only.
- Extreme scales (32x) from tiny inputs cannot recover destroyed detail;
  `--auto-scale` exists precisely to avoid pretending otherwise.

## License

MIT — see `LICENSE`.
