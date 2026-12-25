"""Download the Kaggle Gole Numerals dataset (not redistributed in this repo).

Dataset: https://www.kaggle.com/datasets/revelly/gole-numerals-dataset
Licence on Kaggle: "Other (specified in description)"; the description was
empty when checked on 2026-12-25, so use is limited to this assessment and
the data must not be redistributed. Requires a Kaggle account/API token
(kaggle.json in your Kaggle config directory, e.g. ~/.kaggle on
Linux/macOS or %USERPROFILE%\\.kaggle on Windows) OR manual download of
the zip from the dataset page.

Usage (from anywhere; paths resolve relative to the repository root):
    python scripts/download_dataset.py [--data-dir DIR]

--data-dir defaults to $GOLE_DATA_DIR, else <repo>/data. The dataset is
unzipped into <data-dir>/kaggle/, so metadata.csv / labels.csv end up at
<data-dir>/kaggle/metadata.csv etc., as scripts/gen_glyphs.py expects.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = "revelly/gole-numerals-dataset"
URL = "https://www.kaggle.com/datasets/revelly/gole-numerals-dataset"


def resolve_data_dir(value):
    raw = value or os.environ.get("GOLE_DATA_DIR") or "data"
    path = Path(raw).expanduser()
    return path if path.is_absolute() else ROOT / path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None,
                        help="data directory (default: $GOLE_DATA_DIR or <repo>/data)")
    args = parser.parse_args(argv)
    dest = resolve_data_dir(args.data_dir) / "kaggle"
    dest.mkdir(parents=True, exist_ok=True)
    print("Option A (Kaggle CLI):  kaggle datasets download -d", DATASET, "-p", dest, "--unzip")
    print("Option B: download the zip manually from")
    print(" ", URL)
    print("and unzip it into", dest)
    if shutil.which("kaggle") is None:
        print("error: 'kaggle' CLI not found on PATH. Install it "
              "(pip install kaggle) and add your API token, or use Option B.",
              file=sys.stderr)
        return 1
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", DATASET,
                        "-p", str(dest), "--unzip"], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Kaggle CLI download failed: {exc}", file=sys.stderr)
        print("Check your Kaggle API token, or use Option B above.",
              file=sys.stderr)
        return 1
    print("Downloaded into", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
