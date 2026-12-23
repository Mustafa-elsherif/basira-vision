"""Copy a trained run into the package and the page."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="model")
    args = parser.parse_args()
    source = ROOT / "runs" / args.run
    target = ROOT / "src" / "basira" / "weights"
    target.mkdir(exist_ok=True)
    shutil.copy(source / "model.safetensors", target / "model.safetensors")
    shutil.copy(source / "meta.json", target / "meta.json")
    shutil.copy(source / "web.json", ROOT / "docs" / "model.json")
    print(f"published {source.name}")


if __name__ == "__main__":
    main()
