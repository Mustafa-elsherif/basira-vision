"""``basira read letter.png`` prints the three most likely letters."""

from __future__ import annotations

import argparse
import json
import sys

from PIL import Image, UnidentifiedImageError

from .reader import Reader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="basira", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    read = commands.add_parser("read", help="read one handwritten letter from an image")
    read.add_argument("images", nargs="+")
    read.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    reader, status = Reader(), 0
    for path in args.images:
        try:
            guesses = reader.read_file(path)
        except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as exc:
            print(f"{path}: cannot read ({exc.__class__.__name__})", file=sys.stderr)
            status = 1
            continue
        if args.json:
            print(
                json.dumps(
                    {"image": path, "guesses": [g.__dict__ for g in guesses]}, ensure_ascii=False
                )
            )
        elif not guesses:
            print(f"{path}: no ink found")
        else:
            options = ", ".join(f"{g.letter} {g.probability:.0%}" for g in guesses)
            print(f"{path}: {options}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
