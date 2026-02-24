#!/usr/bin/env python3
"""CLI for the end-to-end object-to-splat pipeline."""

import argparse
import sys
from pathlib import Path

from pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: photos -> segment -> COLMAP -> train -> convert"
    )
    parser.add_argument("input_dir", type=Path, help="Directory of raw photos")
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Output directory"
    )
    parser.add_argument(
        "--skip-segment", action="store_true", help="Skip background removal"
    )
    parser.add_argument(
        "--skip-colmap", action="store_true", help="Skip COLMAP pose estimation"
    )
    parser.add_argument(
        "--skip-train", action="store_true", help="Skip Brush training"
    )
    parser.add_argument(
        "--skip-convert", action="store_true", help="Skip PLY conversion"
    )
    parser.add_argument(
        "--brush-binary", default="brush", help="Path to Brush CLI binary (default: brush)"
    )
    parser.add_argument(
        "--train-steps", type=int, default=30000, help="Training iterations (default: 30000)"
    )
    parser.add_argument(
        "--export-format",
        choices=["splat", "usdz", "both"],
        default="splat",
        help="Output format (default: splat)",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        print(f"Error: {args.input_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    run_pipeline(
        args.input_dir,
        args.output,
        skip_segment=args.skip_segment,
        skip_colmap=args.skip_colmap,
        skip_train=args.skip_train,
        skip_convert=args.skip_convert,
        brush_binary=args.brush_binary,
        train_steps=args.train_steps,
        export_format=args.export_format,
    )


if __name__ == "__main__":
    main()
