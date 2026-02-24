"""Convert Brush PLY exports to .splat and .usdz formats."""

import struct
from pathlib import Path

import numpy as np
from plyfile import PlyData

# Spherical harmonics DC constant (from brush-render project_visible.wgsl:51)
SH_C0 = 0.2820947917738781


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def read_brush_ply(path: str | Path) -> dict[str, np.ndarray]:
    """Read a Brush-exported PLY file and return Gaussian attributes.

    Returns dict with keys: xyz, log_scale, raw_opacity, rotation, sh_dc.
    """
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    n = len(v)

    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
    log_scale = np.column_stack(
        [v["scale_0"], v["scale_1"], v["scale_2"]]
    ).astype(np.float32)
    raw_opacity = np.array(v["opacity"], dtype=np.float32)
    rotation = np.column_stack(
        [v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]]
    ).astype(np.float32)
    sh_dc = np.column_stack(
        [v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]]
    ).astype(np.float32)

    return {
        "xyz": xyz,
        "log_scale": log_scale,
        "raw_opacity": raw_opacity,
        "rotation": rotation,
        "sh_dc": sh_dc,
        "n": n,
    }


def ply_to_splat(ply_path: str | Path, output_path: str | Path | None = None) -> Path:
    """Convert a Brush PLY to .splat format (32 bytes per Gaussian).

    Layout per Gaussian:
        position:  3 x float32 = 12 bytes
        scale:     3 x float32 = 12 bytes
        color:     4 x uint8   =  4 bytes (RGBA)
        rotation:  4 x uint8   =  4 bytes (wxyz, normalized to 0-255)
    """
    ply_path = Path(ply_path)
    if output_path is None:
        output_path = ply_path.with_suffix(".splat")
    output_path = Path(output_path)

    data = read_brush_ply(ply_path)
    n = data["n"]
    xyz = data["xyz"]
    log_scale = data["log_scale"]
    raw_opacity = data["raw_opacity"]
    rotation = data["rotation"]
    sh_dc = data["sh_dc"]

    # Convert scale from log-space
    scale = np.exp(log_scale)

    # Convert SH DC to RGB: rgb = clamp(sh_dc * SH_C0 + 0.5, 0, 1)
    rgb = np.clip(sh_dc * SH_C0 + 0.5, 0.0, 1.0)

    # Convert opacity: sigmoid(raw_opacity)
    alpha = _sigmoid(raw_opacity)

    # RGBA as uint8
    rgba = np.zeros((n, 4), dtype=np.uint8)
    rgba[:, 0] = (rgb[:, 0] * 255).astype(np.uint8)
    rgba[:, 1] = (rgb[:, 1] * 255).astype(np.uint8)
    rgba[:, 2] = (rgb[:, 2] * 255).astype(np.uint8)
    rgba[:, 3] = (alpha * 255).astype(np.uint8)

    # Normalize rotation quaternion, then map to 0-255
    rot_norm = rotation / (np.linalg.norm(rotation, axis=1, keepdims=True) + 1e-10)
    rot_u8 = np.clip(rot_norm * 128 + 128, 0, 255).astype(np.uint8)

    # Sort by distance from centroid (far-to-near) for progressive web rendering
    centroid = xyz.mean(axis=0)
    dists = np.sum((xyz - centroid) ** 2, axis=1)
    order = np.argsort(-dists)

    # Write binary .splat
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        for i in order:
            f.write(struct.pack("<3f", *xyz[i]))
            f.write(struct.pack("<3f", *scale[i]))
            f.write(bytes(rgba[i]))
            f.write(bytes(rot_u8[i]))

    print(f"Wrote {output_path} ({n} gaussians, {n * 32} bytes)")
    return output_path


def ply_to_usdz(ply_path: str | Path, output_path: str | Path | None = None) -> Path:
    """Convert a Brush PLY to .usdz format (point cloud approximation).

    Requires the ``usd-core`` package. Each Gaussian becomes a colored point
    with scale. Viewable in iOS Quick Look / macOS Preview.
    """
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, Vt
    except ImportError:
        raise ImportError(
            "usd-core is required for USDZ export. Install with: pip install usd-core"
        )

    ply_path = Path(ply_path)
    if output_path is None:
        output_path = ply_path.with_suffix(".usdz")
    output_path = Path(output_path)

    data = read_brush_ply(ply_path)
    xyz = data["xyz"]
    sh_dc = data["sh_dc"]

    # SH DC to RGB
    rgb = np.clip(sh_dc * SH_C0 + 0.5, 0.0, 1.0)

    # Create USD stage
    # We write a .usdc first then package as .usdz
    usdc_path = output_path.with_suffix(".usdc")
    stage = Usd.Stage.CreateNew(str(usdc_path))
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("upAxis", "Y")

    # Create point cloud
    points_prim = UsdGeom.Points.Define(stage, "/GaussianSplat")
    points_prim.CreatePointsAttr(
        Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in xyz])
    )

    # Set display color
    points_prim.CreateDisplayColorAttr(
        Vt.Vec3fArray([Gf.Vec3f(float(c[0]), float(c[1]), float(c[2])) for c in rgb])
    )

    # Set point widths from average scale
    scale = np.exp(data["log_scale"])
    widths = scale.mean(axis=1)
    points_prim.CreateWidthsAttr(Vt.FloatArray(widths.tolist()))

    stage.GetRootLayer().Save()

    # Package as USDZ
    output_path.parent.mkdir(parents=True, exist_ok=True)
    success = False
    try:
        from pxr import UsdUtils as _UsdUtils
        success = _UsdUtils.CreateNewUsdzPackage(
            Sdf.AssetPath(str(usdc_path)), str(output_path)
        )
    except ImportError:
        # Fallback: just rename usdc to usdz (single-file package)
        import shutil
        shutil.copy2(usdc_path, output_path)
        success = True

    # Clean up intermediate usdc
    usdc_path.unlink(missing_ok=True)

    if not success:
        raise RuntimeError(f"Failed to create USDZ package at {output_path}")

    print(f"Wrote {output_path} ({data['n']} points)")
    return output_path
