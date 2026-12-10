from __future__ import annotations

import math
from typing import Any

import numpy as np


ALIGNMENT_REVISION = "height-center-v1"


def height_center_transform(
    grid_size: tuple[int, int] | list[int],
    output_size: tuple[int, int] | list[int],
) -> dict[str, Any]:
    """Return the source-grid-pixel to output-image-pixel transform.

    Sizes use (width, height). The grid is uniformly scaled to output height
    and centered horizontally; neither input raster is resized or cropped.
    """
    grid_width, grid_height = (int(value) for value in grid_size)
    output_width, output_height = (int(value) for value in output_size)
    if min(grid_width, grid_height, output_width, output_height) < 1:
        raise ValueError("height_center_alignment_invalid_image_size")
    scale = float(output_height) / float(grid_height)
    offset_x = (float(output_width) - scale * float(grid_width)) / 2.0
    return {
        "revision": ALIGNMENT_REVISION,
        "grid_size": {"width": grid_width, "height": grid_height},
        "output_size": {"width": output_width, "height": output_height},
        "scale": scale,
        "offset_px": {"x": offset_x, "y": 0.0},
        "identity": grid_width == output_width and grid_height == output_height,
    }


def transform_points(points: np.ndarray, transform: dict[str, Any]) -> np.ndarray:
    points = np.asarray(points)
    if points.ndim < 1 or points.shape[-1] != 2:
        raise ValueError("height_center_alignment_expected_xy_points")
    scale = float(transform["scale"])
    offset_x = float(transform["offset_px"]["x"])
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset_x):
        raise ValueError("height_center_alignment_invalid_transform")
    output = points.astype(np.float64, copy=True)
    output[..., 0] = scale * output[..., 0] + offset_x
    output[..., 1] = scale * output[..., 1]
    if np.issubdtype(points.dtype, np.floating):
        return output.astype(points.dtype, copy=False)
    return output


def inverse_transform_points(points: np.ndarray, transform: dict[str, Any]) -> np.ndarray:
    points = np.asarray(points)
    if points.ndim < 1 or points.shape[-1] != 2:
        raise ValueError("height_center_alignment_expected_xy_points")
    scale = float(transform["scale"])
    offset_x = float(transform["offset_px"]["x"])
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset_x):
        raise ValueError("height_center_alignment_invalid_transform")
    output = points.astype(np.float64, copy=True)
    output[..., 0] = (output[..., 0] - offset_x) / scale
    output[..., 1] /= scale
    if np.issubdtype(points.dtype, np.floating):
        return output.astype(points.dtype, copy=False)
    return output


def transform_dense(dense: dict[str, Any], transform: dict[str, Any]) -> dict[str, Any]:
    """Copy a source-resolution Dense into the scene's output-image frame."""
    if transform.get("identity"):
        # Keep the legacy same-size rendering path numerically unchanged.
        return dict(dense)
    scale = float(transform["scale"])
    offset_x = float(transform["offset_px"]["x"])
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset_x):
        raise ValueError("height_center_alignment_invalid_transform")

    aligned: dict[str, Any] = {}
    for key, value in dense.items():
        aligned[key] = np.array(value, copy=True) if isinstance(value, np.ndarray) else value

    for key in ("cells", "spline_control_points"):
        if key not in aligned:
            continue
        points = np.asarray(aligned[key])
        if points.ndim < 1 or points.shape[-1] != 2:
            raise ValueError(f"height_center_alignment_invalid_xy_array:{key}")
        aligned[key] = transform_points(points, transform)

    for key in ("u_edge_lengths_px", "v_edge_lengths_px"):
        if key in aligned:
            lengths = np.asarray(aligned[key])
            aligned[key] = (lengths.astype(np.float64) * scale).astype(lengths.dtype, copy=False)

    return aligned
