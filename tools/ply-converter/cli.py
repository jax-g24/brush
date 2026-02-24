#!/usr/bin/env python3
"""CLI for converting Brush PLY exports to .splat and .usdz formats."""

import argparse
import sys
from pathlib import Path

from convert import ply_to_splat, ply_to_usdz


def main():
    parser = argparse.ArgumentParser(
        description="Convert Brush .ply exports to .splat / .usdz"
    )
    parser.add_argument("input", type=Path, help="Input .ply file")
    parser.add_argument(
        "-f",
        "--format",
        choices=["splat", "usdz", "both"],
        default="splat",
        help="Output format (default: splat)",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Output path (auto-detected if omitted)"
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: {args.input} does not exist", file=sys.stderr)
        sys.exit(1)

    if args.format in ("splat", "both"):
        out = args.output if args.format == "splat" else None
        ply_to_splat(args.input, out)

    if args.format in ("usdz", "both"):
        out = args.output if args.format == "usdz" else None
        ply_to_usdz(args.input, out)


if __name__ == "__main__":
    main()
