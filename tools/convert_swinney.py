"""tools/convert_swinney.py - Convert samples of the Swinney & Woods dataset to SigMF.

Dataset: C. J. Swinney and J. C. Woods, "Raw IQ dataset for GNSS GPS jamming
signal classification", Zenodo, 2021. https://doi.org/10.5281/zenodo.4629685
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

Each .mat file holds one variable, GNSS_plus_Jammer_awgn: 16368 complex
samples = 1 ms, so the sample rate is 16.368 MHz. The archive is 1.9 GB, so by
default only the files you ask for are fetched over HTTP (needs `remotezip`).

Usage:
  python tools/convert_swinney.py --split Training --per-class 2 --out data/public
  python tools/convert_swinney.py --zip Raw_IQ_Dataset.zip ...   (local copy)
"""
import argparse
import io
from pathlib import Path

import numpy as np
import scipy.io
import sigmf
from sigmf import SigMFFile

URL = "https://zenodo.org/records/4629685/files/Raw_IQ_Dataset.zip?download=1"
CLASSES = ["NoJam", "NB", "SingleAM", "SingleFM", "SingleChirp", "DME"]
FS = 16.368e6
CITATION = ("Swinney & Woods (2021), Raw IQ dataset for GNSS GPS jamming signal "
            "classification, Zenodo, doi:10.5281/zenodo.4629685")


def open_zip(local_path):
    """Open the local archive, or the remote one reading only what is needed."""
    if local_path:
        import zipfile
        return zipfile.ZipFile(local_path)
    from remotezip import RemoteZip
    return RemoteZip(URL)


def convert(zf, member, out_dir, cls):
    """Read one .mat file and write it as SigMF."""
    mat = scipy.io.loadmat(io.BytesIO(zf.read(member)))
    x = np.asarray(mat["GNSS_plus_Jammer_awgn"]).ravel().astype(np.complex64)
    stem = out_dir / f"swinney_{cls}_{Path(member).stem}"
    x.tofile(stem.with_suffix(".sigmf-data"))
    meta = SigMFFile(
        data_file=str(stem.with_suffix(".sigmf-data")),
        global_info={
            sigmf.DATATYPE_KEY: "cf32_le",
            sigmf.SAMPLE_RATE_KEY: FS,
            sigmf.DESCRIPTION_KEY: f"class={cls}; source file {member}; {CITATION}",
            sigmf.LICENSE_KEY: "https://creativecommons.org/licenses/by/4.0/",
        },
    )
    # Center frequency is not stored in the dataset: samples are complex baseband.
    meta.add_capture(0)
    meta.tofile(str(stem.with_suffix(".sigmf-meta")), overwrite=True)
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["Training", "Testing"], default="Training")
    parser.add_argument("--per-class", type=int, default=1)
    parser.add_argument("--classes", nargs="+", default=CLASSES, choices=CLASSES)
    parser.add_argument("--zip", help="local Raw_IQ_Dataset.zip (default: fetch remotely)")
    parser.add_argument("--out", default="data/public")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open_zip(args.zip) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".mat"))
        for cls in args.classes:
            prefix = f"Raw_IQ_Dataset/{args.split}/{cls}/"
            members = [n for n in names if n.startswith(prefix)][: args.per_class]
            for member in members:
                print("wrote", convert(zf, member, out_dir, cls))


if __name__ == "__main__":
    main()
