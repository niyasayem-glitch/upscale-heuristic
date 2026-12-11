#!/usr/bin/env python3
"""Measure peak RAM + wall time of LoopHeuSR across modes/scales/output sizes.

Outputs: HD (1280x720), 4K (3840x2160), 8K (7680x4320)
Scales: 4x, 8x, 48x   Modes: fast, balanced, quality
Peak RSS via /usr/bin/time -v. Writes a markdown table to stdout and,
if --out PATH is given, to that file.
Usage: python3 scripts/measure_ram_speed.py [--out results.md] [--binary PATH]
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

TARGETS = [("HD", 1280, 720), ("4K", 3840, 2160), ("8K", 7680, 4320)]
SCALES = [4, 8, 48]
MODES = ["fast", "balanced", "quality"]


def gen_ppm(path, w, h):
    try:
        import numpy as np

        yy, xx = np.mgrid[0:h, 0:w]
        img = np.empty((h, w, 3), dtype=np.uint8)
        img[..., 0] = (xx * 255 // max(w - 1, 1)).astype(np.uint8)
        img[..., 1] = (yy * 255 // max(h - 1, 1)).astype(np.uint8)
        img[..., 2] = 128
        img[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = [220, 60, 60]
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            f.write(img.tobytes())
        return
    except ImportError:
        pass
    # Pure-python fallback (slower, same pattern).
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        row = bytearray(w * 3)
        for y in range(h):
            g = y * 255 // max(h - 1, 1)
            for x in range(w):
                i = x * 3
                if w // 4 <= x < 3 * w // 4 and h // 4 <= y < 3 * h // 4:
                    row[i:i + 3] = b"\xdc\x3c\x3c"
                else:
                    row[i] = x * 255 // max(w - 1, 1)
                    row[i + 1] = g
                    row[i + 2] = 128
            f.write(row)


def run_one(binary, inp, outp, scale, mode, threads):
    cmd = ["/usr/bin/time", "-v", binary, inp, "-o", outp,
           "--scale", str(scale), "--mode", mode, "--threads", str(threads)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return {"ok": False, "err": "timeout600s", "wall": time.time() - t0, "rss_mb": None, "dims": ""}
    wall = time.time() - t0
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", p.stderr)
    rss_mb = int(m.group(1)) / 1024.0 if m else None
    dims = ""
    m2 = re.search(r"(\d+x\d+) -> (\d+x\d+)", p.stdout)
    if m2:
        dims = m2.group(2)
    return {"ok": p.returncode == 0, "err": (p.stderr.strip().splitlines() or ["rc=%s" % p.returncode])[-1][:120] if p.returncode else "",
            "wall": wall, "rss_mb": rss_mb, "dims": dims}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./target/release/upscale-heuristic")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=0, help="0 = auto (default)")
    args = ap.parse_args()
    binary = os.path.abspath(args.binary)
    if not os.path.exists(binary):
        print(f"binary not found: {binary} (build with cargo build --release)", file=sys.stderr)
        return 1

    tmp = tempfile.mkdtemp(prefix="ram_bench_")
    lines = []
    lines.append("# LoopHeuSR RAM / speed measurements")
    lines.append("")
    lines.append(f"Binary: `{binary}`  threads: {'auto' if args.threads == 0 else args.threads}")
    lines.append("")
    lines.append("| Output | Scale | Mode | Out dims | Wall (s) | Peak RSS (MB) | Status |")
    lines.append("|--------|-------|------|----------|----------|---------------|--------|")
    peak_all = 0.0
    for label, tw, th in TARGETS:
        for scale in SCALES:
            iw = max(1, round(tw / scale))
            ih = max(1, round(th / scale))
            inp = os.path.join(tmp, f"in_{label}_{scale}.ppm")
            gen_ppm(inp, iw, ih)
            for mode in MODES:
                outp = os.path.join(tmp, "out.ppm")
                r = run_one(binary, inp, outp, scale, mode, args.threads)
                if os.path.exists(outp):
                    os.remove(outp)
                if r["rss_mb"] is not None:
                    peak_all = max(peak_all, r["rss_mb"])
                rss = f"{r['rss_mb']:.0f}" if r["rss_mb"] is not None else "—"
                status = "ok" if r["ok"] else f"FAIL {r['err']}"
                line = f"| {label} | {scale}x | {mode} | {r['dims']} | {r['wall']:.2f} | {rss} | {status} |"
                print(line, flush=True)
                lines.append(line)
    lines.append("")
    lines.append(f"**Peak RSS observed across matrix: {peak_all:.0f} MB**")
    print(f"\nPeak RSS observed: {peak_all:.0f} MB")
    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
