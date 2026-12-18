"""tools/calibrate_thresholds.py - Derive detection thresholds from clean synthetic noise.

For each feature, the threshold is the 99.9th percentile over N clean 1 ms
blocks, so a single feature has a 0.1 % false-alarm rate on white noise.
The combined false-alarm rate is then measured on N *new* clean blocks.
It also measures the fastest chirp that is still classified as a chirp.

Usage: python tools/calibrate_thresholds.py [--n 2000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gnss_interference_report as g  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    args = parser.parse_args()
    n = int(g.FS * g.BLOCK_S)

    feats = [g.features(g.make_noise(n, seed=s), g.FS) for s in range(args.n)]
    th = dict(g.THRESHOLDS)
    for key in ("peak_db", "occupancy"):
        th[key] = float(np.percentile([f[key] for f in feats], 99.9))
        print(f"{key:10s} 99.9th percentile = {th[key]:.4f}")

    fresh = [g.classify(g.features(g.make_noise(n, seed=10**6 + s), g.FS), th)
             for s in range(args.n)]
    false_alarms = sum(c != "clean" for c in fresh)
    print(f"combined false alarms on {args.n} new clean blocks: {false_alarms} "
          f"({100 * false_alarms / args.n:.2f} %)")

    print("noise-only sweep feature: max", max(f["sweep"] for f in feats))
    print("chirp period -> class (20 dB INR, 4 ms):")
    for period_us in (10, 15, 20, 25, 30, 40, 80, 200):
        x = g.make_noise(4 * n, 7) + g.make_interference("chirp", 4 * n, 20.0,
                                                          chirp_period=period_us * 1e-6)
        blocks = [g.classify(g.features(x[i:i + n], g.FS), th) for i in range(0, 4 * n, n)]
        print(f"  {period_us:4d} us: {blocks}")


if __name__ == "__main__":
    main()
