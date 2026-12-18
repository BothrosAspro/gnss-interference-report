"""tools/evaluate_swinney.py - One-time evaluation on the Swinney TEST split.

Protocol (frozen in git before the first run):
  * files: every .mat under Raw_IQ_Dataset/Testing/ (250 per class, 1500 total);
    their SHA-256 are listed in results/swinney_test_manifest.sha256
  * class mapping: MAPPING below; DME is pulsed, out of scope, shown but not scored
  * thresholds: THRESHOLDS in gnss_interference_report.py, unchanged
  * run once; if a bug is found later it is published as an erratum

Usage:
  python tools/evaluate_swinney.py --download     # fetch test files + write manifest
  python tools/evaluate_swinney.py --run          # classify, write results/*.md
"""
import argparse
import hashlib
import io
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gnss_interference_report as g  # noqa: E402

URL = "https://zenodo.org/records/4629685/files/Raw_IQ_Dataset.zip?download=1"
CACHE = Path(".cache/swinney_test")
MANIFEST = Path("results/swinney_test_manifest.sha256")
MAPPING = {"NoJam": "clean", "NB": "narrowband", "SingleAM": "narrowband",
           "SingleFM": "narrowband", "SingleChirp": "chirp", "DME": "out of scope"}
COLUMNS = ["clean", "weak", "narrowband", "wideband", "chirp"]


def download():
    from remotezip import RemoteZip
    CACHE.mkdir(parents=True, exist_ok=True)
    lines = []
    with RemoteZip(URL) as zf:
        names = sorted(n for n in zf.namelist()
                       if n.startswith("Raw_IQ_Dataset/Testing/") and n.endswith(".mat"))
        for i, name in enumerate(names):
            raw = zf.read(name)
            (CACHE / name.replace("/", "__")).write_bytes(raw)
            lines.append(f"{hashlib.sha256(raw).hexdigest()}  {name}")
            if i % 100 == 0:
                print(f"{i}/{len(names)}")
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} files, manifest written to {MANIFEST}")


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for k successes out of n, in percent."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (100 * (centre - half), 100 * (centre + half))


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} % ({k}/{n}; 95 % CI {lo:.1f}-{hi:.1f})"


def table(counts):
    rows = ["| True class | Expected | " + " | ".join(COLUMNS) + " |",
            "|---|---|" + "---|" * len(COLUMNS)]
    for cls in MAPPING:
        rows.append(f"| {cls} | {MAPPING[cls]} | "
                    + " | ".join(str(counts[cls][c]) for c in COLUMNS) + " |")
    return "\n".join(rows)


def run():
    expected = {line.split("  ", 1)[1]: line.split("  ", 1)[0]
                for line in MANIFEST.read_text().splitlines()}
    normal, forced = defaultdict(Counter), defaultdict(Counter)
    for name, digest in expected.items():
        raw = (CACHE / name.replace("/", "__")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"hash mismatch: {name}")
        x = np.asarray(scipy.io.loadmat(io.BytesIO(raw))["GNSS_plus_Jammer_awgn"]).ravel()
        cls = name.split("/")[2]
        feat = g.features(x, g.FS)                     # files are exactly one 1 ms block
        normal[cls][g.classify(feat)] += 1
        forced[cls][g.classify(feat, force=True)] += 1

    scored = [c for c in MAPPING if MAPPING[c] != "out of scope"]
    jam = [c for c in scored if c != "NoJam"]
    n_jam = sum(sum(normal[c].values()) for c in jam)
    detected = sum(sum(normal[c].values()) - normal[c]["clean"] for c in jam)
    n_clean = sum(normal["NoJam"].values())
    false_alarm = n_clean - normal["NoJam"]["clean"]
    n_scored = sum(sum(normal[c].values()) for c in scored)
    classified = sum(sum(normal[c].values()) - normal[c]["weak"] for c in scored)
    correct = sum(normal[c][MAPPING[c]] for c in scored)
    correct_forced = sum(forced[c][MAPPING[c]] for c in scored)

    out = [
        "# Swinney test split: one-time evaluation", "",
        f"Files: {sum(sum(v.values()) for v in normal.values())} (manifest: `{MANIFEST}`). "
        "DME is shown but not scored.", "",
        "## Summary", "",
        f"- Detection (jammed files not called clean): {pct(detected, n_jam)}",
        f"- False alarms (NoJam files not called clean): {pct(false_alarm, n_clean)}",
        f"- Coverage (scored files that got a class, not \"weak\"): {pct(classified, n_scored)}",
        f"- Accuracy among classified files: {pct(correct, classified)}",
        f"- Accuracy with forced class (no \"weak\"): {pct(correct_forced, n_scored)}", "",
        "## Confusion matrix (with \"weak\" = not classified)", "", table(normal), "",
        "## Confusion matrix, forced class (classify_db ignored)", "", table(forced), "",
        "Per-class recall: " + ", ".join(
            f"{c} {pct(normal[c][MAPPING[c]], sum(normal[c].values()))}" for c in scored), "",
    ]
    Path("results/swinney_test_results.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    if args.run:
        run()
