"""Reassemble the signed Studio APK from the files in this checkout."""
from pathlib import Path
import hashlib
import tempfile

EXPECTED = "87270f8f1ff363e911b893d05f177435cdf7545f94e10056bba9de2961e3559b"
ROOT = Path(__file__).resolve().parent
APK = "GoleStudio_1.1.apk"

def main():
    dest = ROOT / APK
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != EXPECTED:
            raise SystemExit(f"Move the existing {dest.name} before running this script.")
        print(f"Already verified {dest}")
        return
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder) / APK
        with tmp.open("wb") as out:
            for i in range(13):
                part = ROOT / "parts" / f"{APK}.part{i:02d}"
                if not part.is_file():
                    raise SystemExit(f"Missing {part.name}. Extract the entire repository first.")
                data = part.read_bytes()
                digest.update(data)
                out.write(data)
        if digest.hexdigest() != EXPECTED:
            raise SystemExit("APK verification failed. Download a clean copy of the repository.")
        tmp.rename(dest)
    print(f"Verified {dest}")

if __name__ == "__main__":
    main()
