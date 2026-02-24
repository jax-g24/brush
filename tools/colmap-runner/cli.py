#!/usr/bin/env python3
"""CLI for running COLMAP SfM on a directory of images."""

import argparse
import sys
from pathlib import Path

from colmap_run import run_colmap


def main():
    parser = argparse.ArgumentParser(
        description="Run COLMAP SfM to produce camera poses from images"
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing images (or dataset dir with images/ subfolder)",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Output directory (default: input_dir)"
    )
    parser.add_argument(
        "--camera-model",
        default="OPENCV",
        help="COLMAP camera model (default: OPENCV)",
    )
    parser.add_argument(
        "--matcher",
        choices=["exhaustive", "sequential"],
        default="exhaustive",
        help="Feature matching strategy (default: exhaustive)",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU for feature extraction",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        print(f"Error: {args.input_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    run_colmap(
        args.input_dir,
        args.output,
        camera_model=args.camera_model,
        use_gpu=not args.no_gpu,
        matcher=args.matcher,
    )


if __name__ == "__main__":
    main()
