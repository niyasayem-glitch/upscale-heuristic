# LoopHeuSR RAM / speed measurements

Binary: `/home/ubuntu/upscale-heuristic-rust/target/release/upscale-heuristic`  threads: auto

| Output | Scale | Mode | Out dims | Wall (s) | Peak RSS (MB) | Status |
|--------|-------|------|----------|----------|---------------|--------|
| HD | 4x | fast | 1280x720 | 0.05 | 21 | ok |
| HD | 4x | balanced | 1280x720 | 0.05 | 20 | ok |
| HD | 4x | quality | 1280x720 | 0.07 | 21 | ok |
| HD | 8x | fast | 1280x720 | 0.07 | 20 | ok |
| HD | 8x | balanced | 1280x720 | 0.07 | 20 | ok |
| HD | 8x | quality | 1280x720 | 0.10 | 20 | ok |
| HD | 48x | fast | 1296x720 | 0.06 | 20 | ok |
| HD | 48x | balanced | 1296x720 | 0.11 | 21 | ok |
| HD | 48x | quality | 1296x720 | 0.26 | 22 | ok |
| 4K | 4x | fast | 3840x2160 | 0.38 | 164 | ok |
| 4K | 4x | balanced | 3840x2160 | 0.43 | 164 | ok |
| 4K | 4x | quality | 3840x2160 | 0.54 | 164 | ok |
| 4K | 8x | fast | 3840x2160 | 0.33 | 149 | ok |
| 4K | 8x | balanced | 3840x2160 | 0.40 | 149 | ok |
| 4K | 8x | quality | 3840x2160 | 0.39 | 149 | ok |
| 4K | 48x | fast | 3840x2160 | 0.36 | 147 | ok |
| 4K | 48x | balanced | 3840x2160 | 0.40 | 147 | ok |
| 4K | 48x | quality | 3840x2160 | 0.48 | 147 | ok |
| 8K | 4x | fast | 7680x4320 | 1.56 | 643 | ok |
| 8K | 4x | balanced | 7680x4320 | 1.93 | 643 | ok |
| 8K | 4x | quality | 7680x4320 | 1.99 | 643 | ok |
| 8K | 8x | fast | 7680x4320 | 1.39 | 591 | ok |
| 8K | 8x | balanced | 7680x4320 | 1.65 | 591 | ok |
| 8K | 8x | quality | 7680x4320 | 1.57 | 591 | ok |
| 8K | 48x | fast | 7680x4320 | 1.32 | 575 | ok |
| 8K | 48x | balanced | 7680x4320 | 1.68 | 575 | ok |
| 8K | 48x | quality | 7680x4320 | 2.41 | 574 | ok |

**Peak RSS observed across matrix: 643 MB**

## Notes

- Machine: 2 CPU cores, 7 GB RAM. Wall times scale down with more cores
  (`--threads 0` = auto = logical CPUs); peak RSS was 575 MB (1 thread) vs
  576 MB (256 threads) on the worst case (8K 48x quality) — thread count
  does not materially change memory use.
- Peak RSS ≈ 1.6x one f32 RGB frame of the *output* (~20 MB per megapixel):
  HD ~21 MB, 4K ~150-165 MB, 8K ~575-645 MB, regardless of mode/scale.
  Process floor dominates at HD (~20 MB minimum).
- No OOM observed at any combination on a 4 GB-available machine.
- Regenerate: `python3 scripts/measure_ram_speed.py --out RAM_SPEED.md`
