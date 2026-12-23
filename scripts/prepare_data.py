"""Download the handwriting data at a pinned commit, verify it and store it as arrays."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from basira.data import read_csv_archive

COMMIT = "13dd6509a70442d5cb81a687c4dbb28d5de78882"
URL = (
    "https://raw.githubusercontent.com/mloey/Arabic-Handwritten-Characters-Dataset/"
    f"{COMMIT}/Arabic%20Handwritten%20Characters%20Dataset%20CSV.zip"
)
SHA256 = "3dcf2ed8f57a5914078929a53a6302aeb1b065ffec5f0dd92b3b463a121d0161"
FOLDER = Path(__file__).resolve().parent.parent / "data"


def main() -> int:
    FOLDER.mkdir(exist_ok=True)
    archive = FOLDER / "letters.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        archive.unlink()
        print("checksum mismatch, file removed", file=sys.stderr)
        return 1
    read_csv_archive(archive, FOLDER / "letters.npz")
    print("ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
