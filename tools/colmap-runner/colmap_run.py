"""Automate COLMAP SfM to produce camera poses from images.

Uses pycolmap (pip-installable) so no system COLMAP install is needed.
"""

from pathlib import Path

import pycolmap


def run_colmap(
    image_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    camera_model: str = "OPENCV",
    use_gpu: bool = True,
    matcher: str = "exhaustive",
) -> Path:
    """Run full COLMAP SfM pipeline on a directory of images.

    If *image_dir* contains an ``images/`` subdirectory (e.g. from the
    object-segmenter), COLMAP is run on that subdirectory and ``sparse/``
    is placed alongside it, producing a Brush-ready dataset layout.

    Args:
        image_dir: Directory containing images (or a dataset dir with images/ subfolder).
        output_dir: Where to write COLMAP output. Defaults to ``<image_dir>/sparse``.
        camera_model: COLMAP camera model name (default OPENCV).
        use_gpu: Whether to use GPU for feature extraction (default True).
        matcher: Matching strategy - "exhaustive" or "sequential" (default exhaustive).

    Returns:
        Path to the sparse reconstruction directory (containing cameras.bin, etc.).
    """
    image_dir = Path(image_dir)

    # Smart directory detection: if input has images/ subfolder, use it
    images_subdir = image_dir / "images"
    if images_subdir.is_dir():
        actual_image_dir = images_subdir
        if output_dir is None:
            output_dir = image_dir
    else:
        actual_image_dir = image_dir
        if output_dir is None:
            output_dir = image_dir

    output_dir = Path(output_dir)
    database_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    print(f"Images:   {actual_image_dir}")
    print(f"Output:   {output_dir}")
    print(f"Database: {database_path}")

    # Step 1: Feature extraction
    print("\n[1/3] Extracting features...")
    pycolmap.extract_features(
        database_path=str(database_path),
        image_path=str(actual_image_dir),
        camera_mode=pycolmap.CameraMode.AUTO,
        camera_model=camera_model,
        sift_options=pycolmap.SiftExtractionOptions(
            use_gpu=use_gpu,
        ),
    )

    # Step 2: Feature matching
    print("[2/3] Matching features...")
    if matcher == "sequential":
        pycolmap.match_sequential(database_path=str(database_path))
    else:
        pycolmap.match_exhaustive(database_path=str(database_path))

    # Step 3: Incremental mapping (sparse reconstruction)
    print("[3/3] Running incremental mapping...")
    reconstructions = pycolmap.incremental_mapping(
        database_path=str(database_path),
        image_path=str(actual_image_dir),
        output_path=str(sparse_dir),
    )

    if not reconstructions:
        raise RuntimeError(
            "COLMAP reconstruction failed - no valid reconstruction produced. "
            "This usually means there aren't enough feature matches between images. "
            "Try using more overlapping photos."
        )

    # Find the output reconstruction
    recon_dir = sparse_dir / "0"
    if not recon_dir.exists():
        # pycolmap may return reconstructions dict; find the first one
        candidates = sorted(sparse_dir.iterdir())
        if candidates:
            recon_dir = candidates[0]

    n_images = len(list(recon_dir.glob("images.*")))
    n_cameras = len(list(recon_dir.glob("cameras.*")))
    print(f"\nReconstruction complete: {recon_dir}")
    print(f"  cameras: {n_cameras} file(s), images: {n_images} file(s)")

    return recon_dir
