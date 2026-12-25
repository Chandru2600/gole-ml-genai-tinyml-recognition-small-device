"""Fetch the official GoleStandard fonts (not bundled in this repo).

Fonts: https://github.com/esetu-solutions/gole-number-system-fonts
Licence: Gole Number System Community Licence v1.0
(https://www.esetu.in/gole-number-system/licence) - keep font files
unmodified, load only one build (Ligature or PUA) at a time, and keep the
attribution: Gole Number System\u2122 by eSetu Solutions Pvt. Ltd. \u2013 https://www.esetu.in

Usage (from anywhere):
    python scripts/download_fonts.py [--dest DIR]

Clones into <repo>/gole-number-system-fonts by default (git-ignored);
scripts/gen_glyphs.py and scripts/make_test_assets.py look there, in
<repo>/node_modules (npm install @gole-number-system/gole-core), and at
$GOLE_PUA_TTF. Requires git on PATH and network access.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/esetu-solutions/gole-number-system-fonts"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=None,
                        help="clone destination (default: <repo>/gole-number-system-fonts)")
    args = parser.parse_args(argv)
    dest = Path(args.dest).expanduser() if args.dest else ROOT / "gole-number-system-fonts"
    if not dest.is_absolute():
        dest = ROOT / dest
    if (dest / "fonts" / "PUA" / "GoleStandard_PUA.ttf").is_file():
        print(f"Fonts already present at {dest}; nothing to do.")
        return 0
    if dest.exists() and any(dest.iterdir()):
        print(f"error: {dest} exists and is not a fonts checkout; "
              "remove it or pass --dest.", file=sys.stderr)
        return 1
    if shutil.which("git") is None:
        print("error: 'git' not found on PATH. Install git, or download "
              f"the fonts manually from {REPO_URL} into {dest}.",
              file=sys.stderr)
        return 1
    cmd = ["git", "clone", REPO_URL, str(dest)]
    print("Running:", " ".join(cmd))
    try:
        return subprocess.run(cmd).returncode
    except OSError as exc:
        print(f"error: could not run git: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
