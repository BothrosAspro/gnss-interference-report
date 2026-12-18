"""gnss_interference_report.py - Detect and classify interference in a SigMF IQ recording.

Detection only: this script never transmits or plays any signal.

  --make-demo DIR       write synthetic test recordings (SigMF) into DIR
  --input FILE          analyze one recording (.sigmf-meta)
  --reference FILE      optional clean recording: adds power rise / INR
  --out DIR             where report.md and plot.png go (default: output)
  --selftest            run the known-answer checks
"""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                        # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import sigmf
from sigmf import SigMFFile, sigmffile

FS = 16.368e6          # sample rate, Hz (16 x GPS chip rate 1.023 MHz)
FC = 1575.42e6         # GPS L1 center frequency, Hz
BLOCK_S = 1e-3         # the recording is analyzed in 1 ms blocks

# Example thresholds. peak_db and occupancy are the 99.9th percentile of clean
# synthetic noise (tools/calibrate_thresholds.py); sweep and narrow_max are choices.
THRESHOLDS = {
    "peak_db": 2.17,       # strongest PSD bin above the floor, dB
    "occupancy": 0.0,      # fraction of the band more than 3 dB above the floor
    "sweep": 0.30,         # net fraction of time steps where the peak moves one way
    "classify_db": 6.0,    # weaker than this: detected, but too weak to classify
    "narrow_max": 0.30,    # below this occupancy the interferer is "narrowband"
    "rise_db": 1.0,        # with --reference: total power rise that counts
}


# ---------------------------------------------------------------- synthetic data
def make_noise(n, seed):
    """Complex white Gaussian noise with average power 1 (= 0 dB)."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def band_noise(n, seed, center, width):
    """White noise kept only inside [center - width/2, center + width/2]."""
    spec = np.fft.fft(make_noise(n, seed + 100))
    f = np.fft.fftfreq(n, 1 / FS)
    spec[np.abs(f - center) > width / 2] = 0
    return np.fft.ifft(spec)


def make_interference(kind, n, inr_db, seed=0, chirp_period=80e-6):
    """One interferer with power inr_db relative to the noise (power 1)."""
    t = np.arange(n) / FS
    if kind == "cw":                       # pure tone at +1 MHz
        x = np.exp(2j * np.pi * 1e6 * t)
    elif kind == "narrowband":             # noise limited to 1 MHz around -2 MHz
        x = band_noise(n, seed, -2e6, 1e6)
    elif kind == "wideband":               # noise limited to 10 MHz
        x = band_noise(n, seed, 0.0, 10e6)
    elif kind == "chirp":                  # saw-tooth sweep -6..+6 MHz
        f0, f1 = -6e6, 6e6
        k = (f1 - f0) / chirp_period       # sweep rate, Hz/s
        tau = t % chirp_period             # time inside the current sweep
        x = np.exp(2j * np.pi * (f0 * tau + 0.5 * k * tau**2))
    else:
        raise ValueError(kind)
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))          # normalize to power 1
    return x * 10 ** (inr_db / 20)                    # then scale to inr_db


def write_sigmf(x, path, description):
    """Save complex samples as a SigMF pair: .sigmf-data + .sigmf-meta."""
    data_file = Path(path).with_suffix(".sigmf-data")
    x.astype(np.complex64).tofile(data_file)          # cf32_le on x86/ARM
    meta = SigMFFile(data_file=str(data_file), global_info={
        sigmf.DATATYPE_KEY: "cf32_le",
        sigmf.SAMPLE_RATE_KEY: FS,
        sigmf.DESCRIPTION_KEY: description,
        sigmf.LICENSE_KEY: "https://opensource.org/licenses/MIT",
    })
    meta.add_capture(0, metadata={sigmf.FREQUENCY_KEY: FC})
    meta.tofile(str(Path(path).with_suffix(".sigmf-meta")), overwrite=True)


def make_demo(folder, ms=4, inr_db=20.0):
    """Write a clean reference and one recording per interference type."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n = int(FS * ms / 1000)
    write_sigmf(make_noise(n, seed=1), folder / "reference_clean", "clean noise (reference)")
    write_sigmf(make_noise(n, seed=2), folder / "clean", "clean noise")
    for i, kind in enumerate(["cw", "narrowband", "wideband", "chirp"]):
        x = make_noise(n, seed=10 + i) + make_interference(kind, n, inr_db, seed=i)
        write_sigmf(x, folder / kind, f"synthetic {kind} interference, INR {inr_db:g} dB")
    print(f"Synthetic recordings written to {folder}")


# ---------------------------------------------------------------- analysis
def load_sigmf(path):
    """Read samples, sample rate and center frequency from a SigMF recording."""
    rec = sigmffile.fromfile(str(path))
    fs = rec.get_global_field(sigmf.SAMPLE_RATE_KEY)
    fc = rec.get_captures()[0].get(sigmf.FREQUENCY_KEY, 0.0)
    return rec.read_samples(), fs, fc


def psd_db(x, fs):
    """Welch PSD in dB, frequencies -fs/2..+fs/2, DC bin and its neighbours removed."""
    f, p = signal.welch(x, fs, nperseg=256, return_onesided=False)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    keep = np.abs(f) > 1.5 * fs / 256          # receivers often notch or spike DC
    return f[keep], 10 * np.log10(p[keep])


def features(x, fs):
    """Scale-free features of one block: everything is relative to its own floor."""
    _, p = psd_db(x, fs)
    floor = np.percentile(p, 10)               # low percentile: robust to wide jammers
    feat = {
        "peak_db": float(p.max() - floor),
        "occupancy": float(np.mean(p > floor + 3.0)),
    }
    # Spectrogram: where is the strongest frequency in each 128-sample slice?
    f, t, s = signal.spectrogram(x, fs, nperseg=128, noverlap=0, return_onesided=False)
    peak_f = f[s.argmax(axis=0)]
    strong = s.max(axis=0) / np.median(s, axis=0) > 10 ** 1.3   # peak 13 dB over slice median
    step = np.diff(peak_f)
    pairs = strong[1:] & strong[:-1]                              # both slices have a real peak
    moving = pairs & (np.abs(step) > 1.5 * fs / 128)              # moved more than one bin
    ups, downs = np.sum(moving & (step > 0)), np.sum(moving & (step < 0))
    feat["sweep"] = float(abs(ups - downs) / max(len(step), 1))   # random wander cancels out
    same_dir = step[moving & ((step > 0) if ups >= downs else (step < 0))]
    feat["sweep_rate_mhz_us"] = float(np.median(np.abs(same_dir)) / (t[1] - t[0]) / 1e12
                                      if len(same_dir) else 0.0)
    return feat


def classify(feat, th=THRESHOLDS, force=False):
    """Rules, in order: clean -> weak -> chirp -> narrowband -> wideband.

    force=True skips the "weak" rule (used only to show what forcing a class costs).
    """
    if feat["peak_db"] <= th["peak_db"] and feat["occupancy"] <= th["occupancy"]:
        return "clean"
    if feat["peak_db"] < th["classify_db"] and not force:
        return "weak"
    if feat["sweep"] > th["sweep"]:
        return "chirp"
    if feat["occupancy"] < th["narrow_max"]:
        return "narrowband"
    return "wideband"


def analyze(x, fs, x_ref=None):
    """Classify every 1 ms block; the verdict is the most common class."""
    n = int(fs * BLOCK_S)
    blocks = [x[i:i + n] for i in range(0, len(x) - n + 1, n)]
    feats = [features(b, fs) for b in blocks]
    classes = [classify(ft) for ft in feats]
    result = {"blocks": len(blocks), "classes": classes,
              "verdict": Counter(classes).most_common(1)[0][0],
              "features": {k: float(np.median([ft[k] for ft in feats])) for k in feats[0]}}
    if x_ref is not None:                    # optional: compare with a clean recording
        ratio = np.mean(np.abs(x) ** 2) / np.mean(np.abs(x_ref) ** 2)
        result["power_rise_db"] = float(10 * np.log10(ratio))
        result["inr_db"] = float(10 * np.log10(ratio - 1)) if ratio > 1 else float("-inf")
    return result


# ---------------------------------------------------------------- output
def plot(x, fs, fc, title, path):
    """PSD of the first 1 ms block (relative to its floor) and spectrogram."""
    n = int(fs * BLOCK_S)
    f, p = psd_db(x[:n], fs)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.5))
    a1.plot((fc + f) / 1e6, p - np.percentile(p, 10))
    a1.axhline(THRESHOLDS["peak_db"], color="r", ls="--", lw=0.8, label="detection threshold")
    a1.set(xlabel="Frequency (MHz)", ylabel="dB above floor", title=title)
    a1.grid(alpha=0.3)
    a1.legend(loc="lower center")
    a2.specgram(x[:n], NFFT=128, Fs=fs / 1e6, Fc=fc / 1e6, noverlap=64, cmap="viridis")
    a2.set(xlabel="Time (us)", ylabel="Frequency (MHz)", title="Spectrogram, first 1 ms")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_report(name, fs, fc, r, path):
    """Markdown report: verdict, per-block classes, features, thresholds, plot."""
    lines = [f"# Interference report: {name}", "",
             f"- Center frequency: {fc / 1e6:.3f} MHz, sample rate {fs / 1e6:.3f} MHz",
             f"- Blocks of 1 ms analyzed: {r['blocks']}",
             f"- Classes per block: {dict(Counter(r['classes']))}",
             f"- **Verdict: {r['verdict']}**", "",
             "| Feature (median over blocks) | Value | Threshold |", "|---|---|---|"]
    limits = {"peak_db": "> %.2f dB = detected" % THRESHOLDS["peak_db"],
              "occupancy": "< %.2f = narrowband" % THRESHOLDS["narrow_max"],
              "sweep": "> %.2f = chirp" % THRESHOLDS["sweep"], "sweep_rate_mhz_us": "-"}
    lines += [f"| {k} | {v:.3f} | {limits[k]} |" for k, v in r["features"].items()]
    if "inr_db" in r:
        lines += ["", f"With clean reference: power rise {r['power_rise_db']:+.2f} dB, "
                      f"INR {r['inr_db']:.2f} dB"]
    lines += ["", "Detection only: this tool never transmits. Thresholds are example values.",
              "", "![PSD and spectrogram](plot.png)", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- checks
def selftest():
    """Known-answer checks. Returns True if all pass."""
    n = int(FS * 4e-3)
    ref = make_noise(n, seed=1)
    results = []

    # 1) a CW tone injected at 20 dB INR must be measured at 20 +/- 0.5 dB
    r = analyze(make_noise(n, seed=2) + make_interference("cw", n, 20.0), FS, ref)
    results.append((abs(r["inr_db"] - 20.0) <= 0.5, f"CW at 20 dB INR measured {r['inr_db']:.2f} dB"))

    # 2) a chirp of known sweep rate must be classified as chirp, rate within 5 %
    true_rate = 12e6 / 80e-6 / 1e12                    # 12 MHz in 80 us, in MHz/us
    r = analyze(make_noise(n, seed=3) + make_interference("chirp", n, 20.0), FS)
    est = r["features"]["sweep_rate_mhz_us"]
    results.append((r["verdict"] == "chirp" and abs(est / true_rate - 1) <= 0.05,
                    f"chirp {true_rate:.3f} MHz/us estimated {est:.3f}, class {r['verdict']}"))

    # 3) clean noise must not be flagged, with or without a reference
    r = analyze(make_noise(n, seed=4), FS, ref)
    results.append((r["verdict"] == "clean" and r["power_rise_db"] < THRESHOLDS["rise_db"],
                    f"clean noise: class {r['verdict']}, rise {r['power_rise_db']:+.3f} dB"))

    # 4) each synthetic type at 20 dB INR gets its own class
    for i, kind in enumerate(["cw", "narrowband", "wideband", "chirp"]):
        r = analyze(make_noise(n, seed=20 + i) + make_interference(kind, n, 20.0, seed=i), FS)
        want = "narrowband" if kind == "cw" else kind
        results.append((r["verdict"] == want, f"{kind} classified as {r['verdict']}"))

    for ok, text in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    return all(ok for ok, _ in results)


def main():
    parser = argparse.ArgumentParser(description="SigMF IQ -> interference report")
    parser.add_argument("--make-demo", metavar="DIR")
    parser.add_argument("--input", help=".sigmf-meta file to analyze")
    parser.add_argument("--reference", help="clean .sigmf-meta (optional)")
    parser.add_argument("--out", default="output", help="folder for report.md and plot.png")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.make_demo:
        make_demo(args.make_demo)
    if args.selftest:
        raise SystemExit(0 if selftest() else 1)
    if args.input:
        x, fs, fc = load_sigmf(args.input)
        x_ref = None
        if args.reference:
            x_ref, fs_ref, _ = load_sigmf(args.reference)
            if fs_ref != fs:
                parser.error("input and reference have different sample rates")
        r = analyze(x, fs, x_ref)
        name = Path(args.input).name.replace(".sigmf-meta", "")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        plot(x, fs, fc, name, out / "plot.png")
        write_report(name, fs, fc, r, out / "report.md")
        print(f"{name}: {r['verdict']} -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
