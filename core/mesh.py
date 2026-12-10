from __future__ import annotations

from typing import Any

import numpy as np

from .preview import (
    MAPPING_CIRCUMFERENTIAL,
    central_surface_jacobian,
    circumferential_grid_coordinates,
    continuous_axis_value,
    continuous_chart_axes_px,
    continuous_scale_coordinates,
    visual_wrap_boundary,
)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def build_display_mesh(
    dense: dict[str, Any], run_id: str, image_width: int, image_height: int,
    mesh_samples_per_cell: int = 8,
) -> dict[str, Any]:
    if image_width < 1 or image_height < 1:
        raise ValueError("display_mesh_image_size_invalid")
    placement = np.asarray(dense.get("placement_mask", dense["valid_mask"]), bool)
    render_mask = np.asarray(dense.get("render_mask", dense["valid_mask"]), bool)
    rows, cols = placement.shape
    cells = np.asarray(dense["cells"], np.float32)
    row_offset = int(np.asarray(dense.get("row_offset", [0])).reshape(-1)[0])
    col_offset = int(np.asarray(dense.get("col_offset", [0])).reshape(-1)[0])
    samples = int(np.asarray(dense["samples_per_cell"]).reshape(-1)[0])
    mesh_samples = int(mesh_samples_per_cell)
    if mesh_samples < 1 or samples % mesh_samples:
        raise ValueError("display_mesh_samples_must_divide_dense_samples")
    if placement.shape != (rows, cols) or not np.all(placement):
        raise ValueError("circumferential_front_grid_incomplete")

    if "u_knots" not in dense or "v_knots" not in dense:
        dense.update(continuous_scale_coordinates(dense))
    u_knots = np.asarray(dense["u_knots"], np.float32)
    v_knots = np.asarray(dense["v_knots"], np.float32)
    if u_knots.shape != (cols + 1,) or v_knots.shape != (rows + 1,):
        raise ValueError("invalid_continuous_scale_coordinates")

    continuous_metric = central_surface_jacobian(dense, continuous=True)
    if not continuous_metric.get("ok"):
        raise ValueError(continuous_metric.get("reason") or "continuous_scale_metric_unavailable")
    circumferential = circumferential_grid_coordinates(dense)
    wrap = visual_wrap_boundary(dense)
    if not wrap.get("enabled") or wrap.get("policy") != "mesh-boundary-v1":
        raise ValueError(wrap.get("reason") or "mesh_bottom_boundary_unavailable")
    continuous_wrap_bottom_v = continuous_axis_value(v_knots, float(wrap.get("bottom_v", 1.0)))

    mesh_indices = np.arange(0, samples + 1, samples // mesh_samples, dtype=np.int64)
    local = mesh_indices.astype(np.float32) / float(samples)
    display_vertices: list[list[float]] = []
    continuous_uvs: list[list[float]] = []
    circumferential_uvs: list[list[float]] = []
    for row, col in zip(*np.where(render_mask)):
        patch = cells[row + row_offset, col + col_offset][np.ix_(mesh_indices, mesh_indices)]
        grid_u = (col + local) / cols
        grid_v = (row + local) / rows
        ordinary_uv = np.stack(np.meshgrid(grid_u, grid_v), axis=-1)
        cu = u_knots[col] + (u_knots[col + 1] - u_knots[col]) * local
        cv = v_knots[row] + (v_knots[row + 1] - v_knots[row]) * local
        continuous_uv = np.stack(np.meshgrid(cu, cv), axis=-1)
        circ_uv = circumferential["grid_uv"][row * samples:row * samples + samples + 1,
                                             col * samples:col * samples + samples + 1]
        circ_uv = circ_uv[np.ix_(mesh_indices, mesh_indices)]
        for iy in range(mesh_samples):
            for ix in range(mesh_samples):
                quad = (
                    (iy, ix), (iy, ix + 1), (iy + 1, ix + 1), (iy + 1, ix),
                )
                for triangle in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                    for py, px in triangle:
                        x, y = patch[py, px]
                        u, v = ordinary_uv[py, px]
                        display_vertices.append([float(x), float(y), float(u), float(v)])
                        continuous_uvs.append([float(value) for value in continuous_uv[py, px]])
                        circumferential_uvs.append([float(value) for value in circ_uv[py, px]])

    du = np.asarray([
        cells[row + row_offset, col + col_offset, samples // 2, -1]
        - cells[row + row_offset, col + col_offset, samples // 2, 0]
        for row, col in zip(*np.where(placement))
    ], np.float64)
    dv = np.asarray([
        cells[row + row_offset, col + col_offset, -1, samples // 2]
        - cells[row + row_offset, col + col_offset, 0, samples // 2]
        for row, col in zip(*np.where(placement))
    ], np.float64)
    extent = [
        float(np.linalg.norm(np.mean(du, axis=0) * cols)),
        float(np.linalg.norm(np.mean(dv, axis=0) * rows)),
    ]
    axis_u, axis_v = continuous_chart_axes_px(dense, u_knots, v_knots)
    circ_metric = circumferential["central_metric"]
    result = {
        "run_id": run_id,
        "schema_version": int(np.asarray(dense.get("schema_version", [11])).reshape(-1)[0]),
        "geometry_mode": "joint-spline-v2",
        "geometry_revision": "coherent-surface-v2",
        "bottom_boundary_policy": "mesh-boundary-v1",
        "mapping_modes_supported": [MAPPING_CIRCUMFERENTIAL],
        "visual_wrap_supported": True,
        "bottom_wrap_enabled": True,
        "bottom_wrap_reason": None,
        "wrap_bottom_v": float(wrap.get("bottom_v", 1.0)),
        "continuous_wrap_bottom_v": float(continuous_wrap_bottom_v),
        "wrap_bottom_curve_px": wrap.get("curve_px", []),
        "wrap_bottom_segments_px": wrap.get("curve_segments_px", []),
        "chart_bottom_curve_px": wrap.get("chart_bottom_curve_px", []),
        "chart_extent_px": extent,
        "continuous_chart_extent_px": [float(np.linalg.norm(axis_u)), float(np.linalg.norm(axis_v))],
        "image_size": {"width": int(image_width), "height": int(image_height)},
        "rows": int(rows),
        "cols": int(cols),
        "placement_mask": placement.astype(int).tolist(),
        "vertices": display_vertices,
        "continuous_uvs": continuous_uvs,
        "circumferential_uvs": circumferential_uvs,
        "central_metric": _json_value(central_surface_jacobian(dense)),
        "continuous_metric": _json_value(continuous_metric),
        "circumferential_metric": _json_value(circ_metric),
        "circumferential_diagnostics": _json_value({key: value for key, value in circumferential.items()
                                                       if key not in {"grid_uv", "u_knots", "v_knots", "central_metric"}}),
    }
    return result
