"""End-to-end pipeline: photos -> segment -> COLMAP -> train -> convert."""

import shutil
import subprocess
import sys
from pathlib import Path

# Add sibling tool directories to the import path
_tools_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_tools_dir / "object-segmenter"))
sys.path.insert(0, str(_tools_dir / "colmap-runner"))
sys.path.insert(0, str(_tools_dir / "ply-converter"))


def run_pipeline(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    skip_segment: bool = False,
    skip_colmap: bool = False,
    skip_train: bool = False,
    skip_convert: bool = False,
    brush_binary: str = "brush",
    train_steps: int = 30000,
    export_format: str = "splat",
) -> Path:
    """Run the full object-to-splat pipeline.

    Args:
        input_dir: Directory of raw photos (or pre-processed dataset).
        output_dir: Where to place final outputs. Defaults to ``<input_dir>_output``.
        skip_segment: Skip background removal step.
        skip_colmap: Skip COLMAP camera pose estimation.
        skip_train: Skip Brush training.
        skip_convert: Skip PLY-to-splat/usdz conversion.
        brush_binary: Path to Brush CLI binary.
        train_steps: Number of training iterations.
        export_format: Output format - "splat", "usdz", or "both".

    Returns:
        Path to the output directory.
    """
    input_dir = Path(input_dir)
    if output_dir is None:
        output_dir = input_dir.parent / f"{input_dir.name}_output"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Working dataset directory (where images/, masks/, sparse/ live)
    dataset_dir = output_dir / "dataset"

    # ── Stage 1: Segment ──
    if not skip_segment:
        print("=" * 60)
        print("Stage 1: Segmenting images")
        print("=" * 60)
        from segment import process_directory

        processed = process_directory(input_dir, dataset_dir)
        print(f"Segmented {len(processed)} images\n")
    else:
        print("Skipping segmentation")
        # If skipping segment, ensure dataset_dir has the right structure
        if not dataset_dir.exists():
            # Copy input as-is or point to it
            if (input_dir / "images").is_dir():
                dataset_dir = input_dir
            else:
                dataset_dir.mkdir(parents=True, exist_ok=True)
                images_dir = dataset_dir / "images"
                images_dir.mkdir(exist_ok=True)
                for f in input_dir.iterdir():
                    if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                        shutil.copy2(f, images_dir / f.name)

    # ── Stage 2: COLMAP ──
    if not skip_colmap:
        print("=" * 60)
        print("Stage 2: Running COLMAP")
        print("=" * 60)
        from colmap_run import run_colmap

        recon_dir = run_colmap(dataset_dir)
        print(f"COLMAP output: {recon_dir}\n")
    else:
        print("Skipping COLMAP")

    # ── Stage 3: Train ──
    export_dir = output_dir / "exports"
    if not skip_train:
        print("=" * 60)
        print("Stage 3: Training with Brush")
        print("=" * 60)
        export_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            brush_binary,
            str(dataset_dir),
            "--total-steps", str(train_steps),
            "--export-every", str(train_steps),
            "--export-path", str(export_dir),
        ]
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True)
        print(f"Training complete\n")
    else:
        print("Skipping training")

    # ── Stage 4: Convert ──
    if not skip_convert:
        print("=" * 60)
        print("Stage 4: Converting exports")
        print("=" * 60)
        from convert import ply_to_splat, ply_to_usdz

        ply_files = sorted(export_dir.glob("*.ply"))
        if not ply_files:
            print("Warning: no PLY files found in export directory")
        for ply_file in ply_files:
            if export_format in ("splat", "both"):
                ply_to_splat(ply_file)
            if export_format in ("usdz", "both"):
                ply_to_usdz(ply_file)
    else:
        print("Skipping conversion")

    print("=" * 60)
    print(f"Pipeline complete. Output: {output_dir}")
    print("=" * 60)
    return output_dir
