from __future__ import annotations

import cv2
import numpy as np

MAPPING_GLOBAL_MEAN = "global-mean-v1"
MAPPING_VISUAL_METRIC = "visual-metric-v1"
MAPPING_CONTINUOUS_SCALE = "continuous-scale-v1"
MAPPING_CONTINUOUS_GRID = "continuous-grid-v1"
MAPPING_CIRCUMFERENTIAL = "circumferential-grid-v1"
BOTTOM_BOUNDARY_LEGACY_TURN = "legacy-turn-v1"
BOTTOM_BOUNDARY_MESH = "mesh-boundary-v1"


def resolve_bottom_boundary_policy(dense: dict) -> str:
    raw = dense.get("bottom_boundary_policy")
    if raw is None:
        return BOTTOM_BOUNDARY_LEGACY_TURN
    values = np.asarray(raw).reshape(-1)
    if values.size != 1:
        raise ValueError("invalid_bottom_boundary_policy")
    value = values[0]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    policy = str(value)
    if policy not in {BOTTOM_BOUNDARY_LEGACY_TURN, BOTTOM_BOUNDARY_MESH}:
        raise ValueError("unsupported_bottom_boundary_policy")
    return policy


def uses_continuous_coordinates(mapping_mode: str) -> bool:
    return mapping_mode in {MAPPING_CONTINUOUS_SCALE, MAPPING_CONTINUOUS_GRID}


def uses_surface_coordinates(mapping_mode: str) -> bool:
    return uses_continuous_coordinates(mapping_mode) or mapping_mode == MAPPING_CIRCUMFERENTIAL


def continuous_scale_coordinates(dense: dict) -> dict:
    """Build shared monotone UV knots from robust Dense edge lengths."""
    placement = np.asarray(dense.get("placement_mask", dense["valid_mask"]), bool)
    rows, cols = placement.shape
    cells = dense["cells"]
    row_offset = int(dense.get("row_offset", 0))
    col_offset = int(dense.get("col_offset", 0))
    samples = int(dense["samples_per_cell"])
    row_lo, row_hi = int(np.floor(rows * 0.2)), max(int(np.ceil(rows * 0.8)), 1)
    col_lo, col_hi = int(np.floor(cols * 0.2)), max(int(np.ceil(cols * 0.8)), 1)

    u_pitch = np.full(cols, np.nan, np.float64)
    u_support = np.zeros(cols, np.int32)
    for c in range(cols):
        lengths = []
        for r in range(row_lo, min(rows, row_hi)):
            if placement[r, c]:
                patch = cells[r + row_offset, c + col_offset]
                length = float(np.linalg.norm(patch[samples // 2, -1] - patch[samples // 2, 0]))
                if np.isfinite(length) and length > 1e-3:
                    lengths.append(length)
        if lengths:
            u_pitch[c] = float(np.median(lengths))
            u_support[c] = len(lengths)

    v_pitch = np.full(rows, np.nan, np.float64)
    v_support = np.zeros(rows, np.int32)
    for r in range(rows):
        lengths = []
        for c in range(col_lo, min(cols, col_hi)):
            if placement[r, c]:
                patch = cells[r + row_offset, c + col_offset]
                length = float(np.linalg.norm(patch[-1, samples // 2] - patch[0, samples // 2]))
                if np.isfinite(length) and length > 1e-3:
                    lengths.append(length)
        if lengths:
            v_pitch[r] = float(np.median(lengths))
            v_support[r] = len(lengths)

    def regularize(values: np.ndarray, name: str) -> np.ndarray:
        valid = np.isfinite(values) & (values > 1e-3)
        if np.count_nonzero(valid) < max(2, int(np.ceil(len(values) * 0.6))):
            raise ValueError(f"continuous_scale_{name}_support_insufficient")
        indices = np.arange(len(values), dtype=np.float64)
        filled = np.interp(indices, indices[valid], values[valid])
        if len(filled) >= 3:
            padded = np.pad(filled, (1, 1), mode="edge")
            filled = np.asarray([np.median(padded[i : i + 3]) for i in range(len(filled))])
        typical = float(np.median(filled))
        if typical <= 1e-3 or not np.isfinite(typical):
            raise ValueError(f"continuous_scale_{name}_degenerate")
        return np.clip(filled, typical * 0.2, typical * 3.0)

    up = regularize(u_pitch, "u")
    vp = regularize(v_pitch, "v")
    u_knots = np.concatenate(([0.0], np.cumsum(up)))
    v_knots = np.concatenate(([0.0], np.cumsum(vp)))
    u_knots /= u_knots[-1]
    v_knots /= v_knots[-1]
    return {
        "u_knots": u_knots.astype(np.float32),
        "v_knots": v_knots.astype(np.float32),
        "u_edge_lengths_px": up.astype(np.float32),
        "v_edge_lengths_px": vp.astype(np.float32),
        "u_support": u_support,
        "v_support": v_support,
    }


def _circle_u(q: np.ndarray) -> np.ndarray:
    return 0.5 + np.arcsin(np.clip(2.0 * np.asarray(q, np.float64) - 1.0, -1.0, 1.0)) / np.pi


def circumferential_grid_coordinates(dense: dict) -> dict:
    """Map every Dense sample onto an angular coordinate around a circular section."""
    placement = np.asarray(dense.get("placement_mask", dense["valid_mask"]), bool)
    if placement.ndim != 2 or not np.any(placement) or not np.all(placement):
        raise ValueError("circumferential_front_grid_incomplete")
    rows, cols = placement.shape
    cells = np.asarray(dense["cells"], np.float64)
    row_offset = int(dense.get("row_offset", 0))
    col_offset = int(dense.get("col_offset", 0))
    k = int(dense["samples_per_cell"])
    if cells.ndim != 5 or cells.shape[-1] != 2 or cells.shape[2:4] != (k + 1, k + 1):
        raise ValueError("circumferential_dense_shape_invalid")
    if "u_knots" not in dense or "v_knots" not in dense:
        dense.update(continuous_scale_coordinates(dense))
    _, v_knots = _uv_axes(dense, rows, cols)

    height, width = rows * k + 1, cols * k + 1
    points = np.zeros((height, width, 2), np.float64)
    counts = np.zeros((height, width), np.uint8)
    for r in range(rows):
        for c in range(cols):
            patch = cells[r + row_offset, c + col_offset]
            ys = slice(r * k, r * k + k + 1)
            xs = slice(c * k, c * k + k + 1)
            points[ys, xs] += patch
            counts[ys, xs] += 1
    if np.any(counts == 0):
        raise ValueError("circumferential_dense_samples_missing")
    points /= counts[:, :, None]

    q_grid = np.empty((height, width), np.float64)
    order_repairs = []
    maximum_order_repair_px = 0.0
    for y in range(height):
        left, right = points[y, 0], points[y, -1]
        chord = right - left
        chord_sq = float(chord @ chord)
        if not np.isfinite(chord_sq) or chord_sq < 4.0:
            raise ValueError("circumferential_cross_section_degenerate")
        q = ((points[y] - left) @ chord) / chord_sq
        q[0], q[-1] = 0.0, 1.0
        if not np.all(np.isfinite(q)) or np.min(q) < -0.02 or np.max(q) > 1.02:
            raise ValueError("circumferential_cross_section_out_of_bounds")
        q = np.clip(q, 0.0, 1.0)
        if np.any(np.diff(q) <= 1e-8):
            ordered = np.maximum.accumulate(q)
            minimum_step = 1e-8
            for index in range(1, width - 1):
                ordered[index] = max(ordered[index], ordered[index - 1] + minimum_step)
            ordered[-1] = 1.0
            for index in range(width - 2, 0, -1):
                ordered[index] = min(ordered[index], ordered[index + 1] - minimum_step)
            if np.any(np.diff(ordered) <= 0.0):
                raise ValueError(f"circumferential_column_order_invalid:row={y};strict_order_unavailable")
            repair_px = float(np.max(np.abs(ordered - q)) * np.sqrt(chord_sq))
            if repair_px > 0.125:
                raise ValueError(
                    f"circumferential_column_order_invalid:row={y};"
                    f"repair_px={repair_px:.6f};limit_px=0.125"
                )
            order_repairs.append({
                "dense_row": int(y), "max_correction_px": repair_px,
                "repaired_sample_count": int(np.count_nonzero(np.abs(ordered - q) > 1e-12)),
            })
            maximum_order_repair_px = max(maximum_order_repair_px, repair_px)
            q = ordered
        q_grid[y] = q

    reference_rows = []
    reference_q = []
    for r in range(rows):
        for iy in range(k + 1):
            y = r * k + iy
            v = float(v_knots[r] + (v_knots[r + 1] - v_knots[r]) * iy / k)
            if 0.35 <= v <= 0.65:
                reference_rows.append(y)
                reference_q.append(q_grid[y])
    if len(reference_q) < max(3, k // 2):
        raise ValueError("circumferential_reference_support_insufficient")
    q_ref = np.median(np.stack(reference_q), axis=0)[::k]
    q_ref[0], q_ref[-1] = 0.0, 1.0
    if np.any(np.diff(q_ref) <= 1e-5):
        raise ValueError("circumferential_reference_order_invalid")
    u_knots = _circle_u(q_ref)
    if np.any(np.diff(u_knots) <= 1e-6):
        raise ValueError("circumferential_u_axis_degenerate")

    v_grid = np.empty(height, np.float64)
    for r in range(rows):
        for iy in range(k):
            v_grid[r * k + iy] = v_knots[r] + (v_knots[r + 1] - v_knots[r]) * iy / k
    v_grid[-1] = v_knots[-1]
    u_grid = _circle_u(q_grid)
    grid_uv = np.empty((height, width, 2), np.float32)
    grid_uv[:, :, 0] = u_grid.astype(np.float32)
    grid_uv[:, :, 1] = v_grid[:, None].astype(np.float32)

    estimates = []
    for r, c in zip(*np.where(placement)):
        if not (0.40 <= (r + 0.5) / rows <= 0.60 and 0.40 <= (c + 0.5) / cols <= 0.60):
            continue
        patch = cells[r + row_offset, c + col_offset]
        y = r * k + k // 2
        x0, x1 = c * k, (c + 1) * k
        du_den = float(u_grid[y, x1] - u_grid[y, x0])
        dv_den = float(v_knots[r + 1] - v_knots[r])
        if du_den <= 1e-8 or dv_den <= 1e-8:
            continue
        du = (patch[k // 2, -1] - patch[k // 2, 0]) / du_den
        dv = (patch[-1, k // 2] - patch[0, k // 2]) / dv_den
        jacobian = np.column_stack((du, dv))
        if np.all(np.isfinite(jacobian)) and abs(float(np.linalg.det(jacobian))) > 1e-6:
            estimates.append(jacobian)
    if len(estimates) < 3:
        raise ValueError("circumferential_central_metric_support_insufficient")
    jacobian = np.median(np.stack(estimates), axis=0)
    determinant = float(np.linalg.det(jacobian))
    condition = float(np.linalg.cond(jacobian))
    if not np.isfinite(determinant) or abs(determinant) < 1e-6 or not np.isfinite(condition) or condition > 40:
        raise ValueError("circumferential_central_metric_degenerate")
    horizontal_scale = float(np.linalg.norm(jacobian[:, 0]))
    vertical_scale = float(np.linalg.norm(jacobian[:, 1]))
    if min(horizontal_scale, vertical_scale) < 1e-6:
        raise ValueError("circumferential_central_axis_degenerate")
    cosine = float(np.clip(jacobian[:, 0] @ jacobian[:, 1] / (horizontal_scale * vertical_scale), -1.0, 1.0))
    def local_scale_ratio(target_q: float) -> float | None:
        ratios = []
        for y in reference_rows:
            idx = int(np.clip(np.searchsorted(q_grid[y], target_q), 1, width - 1))
            lo, hi = idx - 1, min(width - 1, idx + 1)
            dq = float(u_grid[y, hi] - u_grid[y, lo])
            if dq > 1e-8:
                side_scale = float(np.linalg.norm(points[y, hi] - points[y, lo])) / dq
                center_idx = int(np.clip(np.searchsorted(q_grid[y], 0.5), 1, width - 1))
                center_lo, center_hi = center_idx - 1, min(width - 1, center_idx + 1)
                center_du = float(u_grid[y, center_hi] - u_grid[y, center_lo])
                if center_du > 1e-8:
                    center_scale = float(np.linalg.norm(points[y, center_hi] - points[y, center_lo])) / center_du
                    if center_scale > 1e-8:
                        ratios.append(side_scale / center_scale)
        return float(np.median(ratios)) if ratios else None

    metrics = {
        "ok": True,
        "mapping_mode": MAPPING_CIRCUMFERENTIAL,
        "formula": "U=0.5+asin(2q-1)/pi",
        "reference_v": [0.35, 0.65],
        "reference_sections": len(reference_rows),
        "column_order_repair": {
            "method": "bounded_monotone_projection",
            "limit_px": 0.125,
            "repaired_row_count": len(order_repairs),
            "maximum_correction_px": maximum_order_repair_px,
            "rows": order_repairs,
        },
        "central_support": len(estimates),
        "central_axis_scales_px_per_uv": [horizontal_scale, vertical_scale],
        "central_grid_angle_deg": float(np.degrees(np.arccos(abs(cosine)))),
        "side_width_ratios": {"q_0_9": local_scale_ratio(0.9), "q_0_975": local_scale_ratio(0.975)},
        "analytic_side_width_ratios": {"q_0_9": 0.6, "q_0_975": 0.31225},
        "dense_shape": [height, width],
        "u_knots": u_knots.astype(np.float32),
        "v_knots": v_knots.astype(np.float32),
        "grid_uv": grid_uv,
        "central_metric": {"ok": True, "jacobian": jacobian, "support": len(estimates), "determinant": determinant, "condition": condition},
    }
    return metrics


def _uv_axes(dense: dict, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(dense.get("u_knots", np.linspace(0.0, 1.0, cols + 1)), np.float64)
    v = np.asarray(dense.get("v_knots", np.linspace(0.0, 1.0, rows + 1)), np.float64)
    if u.shape != (cols + 1,) or v.shape != (rows + 1,) or np.any(np.diff(u) <= 0) or np.any(np.diff(v) <= 0):
        raise ValueError("invalid_continuous_scale_coordinates")
    return u, v


def continuous_axis_value(knots: np.ndarray, equal_row_value: float) -> float:
    """Convert legacy equal-cell coordinates to the shared continuous knot axis."""
    axis = np.asarray(knots, np.float64)
    if axis.ndim != 1 or len(axis) < 2 or np.any(np.diff(axis) <= 0):
        raise ValueError("invalid_continuous_scale_coordinates")
    cells = len(axis) - 1
    position = float(np.clip(float(equal_row_value) * cells, 0.0, float(cells)))
    index = min(cells - 1, int(np.floor(position)))
    fraction = position - index
    return float(axis[index] + fraction * (axis[index + 1] - axis[index]))


def continuous_chart_axes_px(dense: dict, u_knots: np.ndarray, v_knots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cells = dense["cells"]
    placement = np.asarray(dense.get("placement_mask", dense["valid_mask"]), bool)
    rows, cols = placement.shape
    row_offset = int(dense.get("row_offset", 0))
    col_offset = int(dense.get("col_offset", 0))
    samples = int(dense["samples_per_cell"])
    horizontal = []
    for r in range(rows):
        if not 0.2 <= (r + 0.5) / rows <= 0.8:
            continue
        edges = [cells[r + row_offset, c + col_offset, samples // 2, -1] - cells[r + row_offset, c + col_offset, samples // 2, 0]
                 for c in range(cols) if placement[r, c]]
        if len(edges) >= max(2, int(np.ceil(cols * 0.6))):
            horizontal.append(np.sum(edges, axis=0))
    vertical = []
    for c in range(cols):
        if not 0.2 <= (c + 0.5) / cols <= 0.8:
            continue
        edges = [cells[r + row_offset, c + col_offset, -1, samples // 2] - cells[r + row_offset, c + col_offset, 0, samples // 2]
                 for r in range(rows) if placement[r, c]]
        if len(edges) >= max(2, int(np.ceil(rows * 0.6))):
            vertical.append(np.sum(edges, axis=0))
    if not horizontal or not vertical:
        raise ValueError("continuous_scale_chart_extent_insufficient")
    return np.median(np.stack(horizontal), axis=0), np.median(np.stack(vertical), axis=0)


def central_surface_jacobian(dense: dict, *, continuous: bool = False) -> dict:
    """Estimate the stable front-center image metric in normalized chart UV."""
    placement = np.asarray(dense.get("placement_mask", dense["valid_mask"]), bool)
    cells = dense["cells"]
    rows, cols = placement.shape
    row_offset = int(dense.get("row_offset", 0))
    col_offset = int(dense.get("col_offset", 0))
    samples = int(dense["samples_per_cell"])
    if continuous:
        try:
            if "u_knots" not in dense or "v_knots" not in dense:
                dense.update(continuous_scale_coordinates(dense))
            u_knots, v_knots = _uv_axes(dense, rows, cols)
        except ValueError as exc:
            return {"ok": False, "reason": str(exc), "support": 0}
    else:
        u_knots, v_knots = np.linspace(0.0, 1.0, cols + 1), np.linspace(0.0, 1.0, rows + 1)
    estimates = []
    for r, c in zip(*np.where(placement)):
        if not (0.40 <= (r + 0.5) / rows <= 0.60 and 0.40 <= (c + 0.5) / cols <= 0.60):
            continue
        patch = cells[r + row_offset, c + col_offset]
        du = (patch[samples // 2, -1] - patch[samples // 2, 0]) / (u_knots[c + 1] - u_knots[c])
        dv = (patch[-1, samples // 2] - patch[0, samples // 2]) / (v_knots[r + 1] - v_knots[r])
        jacobian = np.column_stack((du, dv)).astype(np.float64)
        if np.all(np.isfinite(jacobian)) and abs(float(np.linalg.det(jacobian))) > 1e-6:
            estimates.append(jacobian)
    if len(estimates) < 3:
        return {"ok": False, "reason": "insufficient_central_metric_support", "support": len(estimates)}
    jacobian = np.median(np.stack(estimates), axis=0)
    determinant = float(np.linalg.det(jacobian))
    condition = float(np.linalg.cond(jacobian))
    if not np.isfinite(determinant) or abs(determinant) < 1e-6 or not np.isfinite(condition) or condition > 40:
        return {"ok": False, "reason": "central_metric_degenerate", "support": len(estimates)}
    vertical = jacobian[:, 1] / np.linalg.norm(jacobian[:, 1])
    horizontal = np.asarray([vertical[1], -vertical[0]], np.float64)
    if float(horizontal @ jacobian[:, 0]) < 0:
        horizontal = -horizontal
    screen_basis = np.column_stack((horizontal, vertical))
    return {
        "ok": True,
        "jacobian": jacobian,
        "screen_basis": screen_basis,
        "vertical_angle_deg": float(np.degrees(np.arctan2(vertical[1], vertical[0]))),
        "support": len(estimates),
        "determinant": determinant,
        "condition": condition,
        "roi_uv": [0.40, 0.40, 0.60, 0.60],
    }


def _legacy_base_size(dense: dict, aspect: float, margin: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    cells = dense["cells"]
    placement = np.asarray(dense.get("placement_mask", dense["valid_mask"]), bool)
    rows, cols = placement.shape
    row_offset = int(dense.get("row_offset", 0))
    col_offset = int(dense.get("col_offset", 0))
    samples = int(dense["samples_per_cell"])
    local_cells = list(zip(*np.where(placement)))
    du = np.asarray([cells[r + row_offset, c + col_offset, samples // 2, -1] - cells[r + row_offset, c + col_offset, samples // 2, 0] for r, c in local_cells], np.float64)
    dv = np.asarray([cells[r + row_offset, c + col_offset, -1, samples // 2] - cells[r + row_offset, c + col_offset, 0, samples // 2] for r, c in local_cells], np.float64)
    axis_u, axis_v = np.mean(du, axis=0) * cols, np.mean(dv, axis=0) * rows
    width, height = float(np.linalg.norm(axis_u)), float(np.linalg.norm(axis_v))
    if width < 2 or height < 2:
        raise ValueError("chart_extent_too_small")
    usable = float(np.clip(1.0 - 2.0 * margin, 0.2, 1.0))
    fw = min(usable, usable * aspect * height / width)
    fh = fw * width / (aspect * height)
    if fh > usable:
        fh = usable
        fw = fh * aspect * height / width
    return fw, fh, axis_u, axis_v


def label_mapping(dense: dict, aspect: float, margin: float, size: float, mapping_mode: str) -> dict:
    """Return UV<->texture transforms; metric mode preserves source proportions at chart center."""
    if mapping_mode not in {MAPPING_GLOBAL_MEAN, MAPPING_VISUAL_METRIC, MAPPING_CONTINUOUS_SCALE, MAPPING_CONTINUOUS_GRID, MAPPING_CIRCUMFERENTIAL}:
        raise ValueError("invalid_mapping_mode")
    fw, fh, axis_u, axis_v = _legacy_base_size(dense, aspect, margin)
    if mapping_mode == MAPPING_GLOBAL_MEAN:
        fw, fh = fw * size, fh * size
        label_to_uv = np.diag([fw, fh]).astype(np.float64)
        return {
            "ok": True,
            "mapping_mode": mapping_mode,
            "label_to_uv": label_to_uv,
            "uv_to_label": np.linalg.inv(label_to_uv),
            "base_size_px": None,
            "central_metric": None,
            "chart_axes_px": [axis_u.tolist(), axis_v.tolist()],
        }
    circumferential = None
    if mapping_mode == MAPPING_CIRCUMFERENTIAL:
        try:
            circumferential = circumferential_grid_coordinates(dense)
            u_knots = circumferential["u_knots"]
            v_knots = circumferential["v_knots"]
            axis_u, axis_v = continuous_chart_axes_px(dense, u_knots, v_knots)
            width, height = float(np.linalg.norm(axis_u)), float(np.linalg.norm(axis_v))
            if width < 2 or height < 2:
                raise ValueError("circumferential_chart_extent_too_small")
            usable = float(np.clip(1.0 - 2.0 * margin, 0.2, 1.0))
            fw = min(usable, usable * aspect * height / width)
            fh = fw * width / (aspect * height)
            if fh > usable:
                fh = usable
                fw = fh * aspect * height / width
        except ValueError as exc:
            return {"ok": False, "mapping_mode": mapping_mode, "reason": str(exc)}
    elif uses_continuous_coordinates(mapping_mode):
        try:
            if "u_knots" not in dense or "v_knots" not in dense:
                dense.update(continuous_scale_coordinates(dense))
            u_knots, v_knots = _uv_axes(dense, np.asarray(dense.get("placement_mask", dense["valid_mask"])).shape[0], np.asarray(dense.get("placement_mask", dense["valid_mask"])).shape[1])
            axis_u, axis_v = continuous_chart_axes_px(dense, u_knots, v_knots)
            width, height = float(np.linalg.norm(axis_u)), float(np.linalg.norm(axis_v))
            if width < 2 or height < 2:
                raise ValueError("continuous_scale_chart_extent_too_small")
            usable = float(np.clip(1.0 - 2.0 * margin, 0.2, 1.0))
            fw = min(usable, usable * aspect * height / width)
            fh = fw * width / (aspect * height)
            if fh > usable:
                fh = usable
                fw = fh * aspect * height / width
        except ValueError as exc:
            return {"ok": False, "mapping_mode": mapping_mode, "reason": str(exc)}
    metric = circumferential["central_metric"] if circumferential is not None else central_surface_jacobian(dense, continuous=uses_continuous_coordinates(mapping_mode))
    if not metric["ok"]:
        return {**metric, "mapping_mode": mapping_mode}
    jacobian = metric["jacobian"]
    if circumferential is not None:
        baseline = label_mapping(dense, aspect, margin, size, MAPPING_CONTINUOUS_GRID)
        if not baseline.get("ok"):
            return {"ok": False, "mapping_mode": mapping_mode, "reason": baseline.get("reason", "continuous_metric_unavailable")}
        base_width_px = float(baseline["base_size_px"])
    else:
        old_projected_area = abs(float(np.linalg.det(jacobian))) * fw * fh
        base_width_px = float(np.sqrt(max(old_projected_area * aspect, 0.0)))
    if not np.isfinite(base_width_px) or base_width_px < 2:
        return {"ok": False, "mapping_mode": mapping_mode, "reason": "central_metric_scale_too_small", "support": metric["support"]}
    if mapping_mode in {MAPPING_CONTINUOUS_GRID, MAPPING_CIRCUMFERENTIAL}:
        horizontal_scale = float(np.linalg.norm(jacobian[:, 0]))
        vertical_scale = float(np.linalg.norm(jacobian[:, 1]))
        if min(horizontal_scale, vertical_scale) < 1e-6:
            return {"ok": False, "mapping_mode": mapping_mode, "reason": "central_metric_axis_degenerate", "support": metric["support"]}
        label_to_uv = np.diag([
            base_width_px * size / horizontal_scale,
            base_width_px * size / (aspect * vertical_scale),
        ])
        cosine = float(np.clip(jacobian[:, 0] @ jacobian[:, 1] / (horizontal_scale * vertical_scale), -1.0, 1.0))
        grid_angle = float(np.degrees(np.arccos(abs(cosine))))
        predicted_circle_ratio = float(np.sqrt((1.0 + abs(cosine)) / max(1.0 - abs(cosine), 1e-12)))
    else:
        screen_basis = metric["screen_basis"]
        screen_to_uv = np.linalg.inv(jacobian)
        label_to_uv = screen_to_uv @ screen_basis @ np.diag([base_width_px * size, base_width_px * size / aspect])
    determinant = float(np.linalg.det(label_to_uv))
    if not np.all(np.isfinite(label_to_uv)) or abs(determinant) < 1e-12:
        return {"ok": False, "mapping_mode": mapping_mode, "reason": "central_metric_mapping_degenerate", "support": metric["support"]}
    return {
        "ok": True,
        "mapping_mode": mapping_mode,
        "label_to_uv": label_to_uv,
        "uv_to_label": np.linalg.inv(label_to_uv),
        "base_size_px": base_width_px,
        "central_grid_angle_deg": grid_angle if mapping_mode == MAPPING_CONTINUOUS_GRID else None,
        "predicted_circle_axis_ratio": predicted_circle_ratio if mapping_mode == MAPPING_CONTINUOUS_GRID else None,
        "central_axis_scales_px_per_uv": [horizontal_scale, vertical_scale] if mapping_mode in {MAPPING_CONTINUOUS_GRID, MAPPING_CIRCUMFERENTIAL} else None,
        "circumferential_diagnostics": {key: value for key, value in circumferential.items() if key not in {"u_knots", "v_knots", "grid_uv", "central_metric"}} if circumferential is not None else None,
        "central_metric": {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in metric.items() if key != "ok" and key != "jacobian"} | {"jacobian": jacobian.tolist()},
        "chart_axes_px": [axis_u.tolist(), axis_v.tolist()],
    }


def _label_quad(center: tuple[float, float], label_to_uv: np.ndarray) -> np.ndarray:
    local = np.asarray([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], np.float64)
    return np.asarray(center, np.float64) + local @ label_to_uv.T


def _polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    return abs(float(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1)))) * 0.5


def _clip_polygon_axis(poly: np.ndarray, axis: int, value: float, keep_greater: bool) -> np.ndarray:
    if len(poly) == 0:
        return np.empty((0, 2), np.float64)
    output = []
    previous = poly[-1]
    previous_inside = previous[axis] >= value if keep_greater else previous[axis] <= value
    for current in poly:
        current_inside = current[axis] >= value if keep_greater else current[axis] <= value
        if current_inside != previous_inside:
            denominator = current[axis] - previous[axis]
            t = 0.0 if abs(float(denominator)) < 1e-12 else (value - previous[axis]) / denominator
            output.append(previous + t * (current - previous))
        if current_inside:
            output.append(current)
        previous, previous_inside = current, current_inside
    return np.asarray(output, np.float64).reshape((-1, 2))


def _clip_polygon_rect(poly: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    u0, v0, u1, v1 = bounds
    for axis, value, greater in ((0, u0, True), (0, u1, False), (1, v0, True), (1, v1, False)):
        poly = _clip_polygon_axis(poly, axis, value, greater)
    return poly


def _polygon_cells(poly: np.ndarray, rows: int, cols: int, u_knots: np.ndarray | None = None, v_knots: np.ndarray | None = None) -> list[tuple[int, int]]:
    if len(poly) < 3 or _polygon_area(poly) < 1e-12:
        return []
    u_axis = u_knots if u_knots is not None else np.linspace(0.0, 1.0, cols + 1)
    v_axis = v_knots if v_knots is not None else np.linspace(0.0, 1.0, rows + 1)
    c0 = max(0, int(np.searchsorted(u_axis, np.min(poly[:, 0]), side="right") - 1))
    c1 = min(cols - 1, int(np.searchsorted(u_axis, np.max(poly[:, 0]), side="left") - 1))
    r0 = max(0, int(np.searchsorted(v_axis, np.min(poly[:, 1]), side="right") - 1))
    r1 = min(rows - 1, int(np.searchsorted(v_axis, np.max(poly[:, 1]), side="left") - 1))
    covered = []
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            intersection = _clip_polygon_rect(poly, (float(u_axis[c]), float(v_axis[r]), float(u_axis[c + 1]), float(v_axis[r + 1])))
            if _polygon_area(intersection) > 1e-10:
                covered.append((r, c))
    return covered


def visual_wrap_boundary(dense: dict) -> dict:
    """Resolve the persisted bottom clipping boundary for visual-wrap placement."""
    cells = dense["cells"]
    placement = np.asarray(dense.get("placement_mask", dense["valid_mask"]), bool)
    rows, cols = placement.shape
    row_offset = int(dense.get("row_offset", 0))
    col_offset = int(dense.get("col_offset", 0))
    samples = int(dense["samples_per_cell"])
    policy = resolve_bottom_boundary_policy(dense)

    if policy == BOTTOM_BOUNDARY_MESH:
        col_start, col_end = int(np.ceil(cols * 0.2)), int(np.floor(cols * 0.8))
        central_columns = list(range(col_start, max(col_start + 1, col_end)))
        row_heights = np.full(rows, np.nan, np.float64)
        for r in range(rows):
            values = []
            for c in central_columns:
                if c < cols and placement[r, c]:
                    patch = cells[r + row_offset, c + col_offset]
                    values.append(float(np.linalg.norm(patch[-1, samples // 2] - patch[0, samples // 2])))
            if values:
                row_heights[r] = float(np.median(values))
        stable = row_heights[[0.35 <= (r + 0.5) / rows <= 0.65 for r in range(rows)]]
        stable = stable[np.isfinite(stable) & (stable > 1e-4)]
        baseline = float(np.median(stable)) if len(stable) else None
        bottom_values = row_heights[-1:][np.isfinite(row_heights[-1:])]
        bottom_deformation = {
            "stable_body_row_height_median_px": baseline,
            "bottom_row_height_median_px": float(np.median(bottom_values)) if len(bottom_values) else None,
            "bottom_to_stable_height_ratio": float(np.median(bottom_values) / baseline) if len(bottom_values) and baseline else None,
            "row_height_ratios": [float(value / baseline) if np.isfinite(value) and baseline else None for value in row_heights],
            "used_for_early_clipping": False,
        }
        segments: list[list[list[float]]] = []
        current: list[list[float]] = []
        for c in range(cols):
            if not placement[rows - 1, c]:
                if len(current) >= 2:
                    segments.append(current)
                current = []
                continue
            patch = cells[rows - 1 + row_offset, c + col_offset]
            edge = [[float(point[0]), float(point[1])] for point in patch[-1]]
            if current and np.linalg.norm(np.asarray(current[-1]) - np.asarray(edge[0])) <= 1e-3:
                current.extend(edge[1:])
            else:
                if len(current) >= 2:
                    segments.append(current)
                current = edge
        if len(current) >= 2:
            segments.append(current)
        supported_segments = [segment for segment in segments if len(segment) >= 4]
        enabled = bool(supported_segments)
        return {
            "policy": policy,
            "enabled": enabled,
            "reason": None if enabled else "mesh_bottom_boundary_unavailable",
            "bottom_v": 1.0,
            "curve_px": supported_segments[0] if len(supported_segments) == 1 else [],
            "curve_segments_px": supported_segments,
            "chart_bottom_curve_px": [point for segment in supported_segments for point in segment],
            "row_height_ratios": bottom_deformation["row_height_ratios"],
            "bottom_deformation": bottom_deformation,
        }

    col_start, col_end = int(np.ceil(cols * 0.2)), int(np.floor(cols * 0.8))
    central_columns = list(range(col_start, max(col_start + 1, col_end)))
    minimum_support = min(len(central_columns), max(2, int(np.ceil(len(central_columns) * 0.5))))
    heights = np.full(rows, np.nan, np.float64)
    for r in range(rows):
        values = []
        for c in central_columns:
            if c >= cols or not placement[r, c]:
                continue
            patch = cells[r + row_offset, c + col_offset]
            values.append(float(np.linalg.norm(patch[-1, samples // 2] - patch[0, samples // 2])))
        if len(values) >= minimum_support:
            heights[r] = float(np.median(values))
    stable = heights[[0.35 <= (r + 0.5) / rows <= 0.65 for r in range(rows)]]
    stable = stable[np.isfinite(stable) & (stable > 1e-4)]
    if len(stable) < 2:
        return {"policy": policy, "enabled": False, "reason": "insufficient_stable_body_rows", "bottom_v": 1.0, "curve_px": [], "curve_segments_px": []}
    baseline = float(np.median(stable))
    ratios = heights / baseline
    start = rows
    run = 0
    for r in range(rows - 1, -1, -1):
        if np.isfinite(ratios[r]) and ratios[r] < 0.90:
            run += 1
            start = r
        else:
            break
    if run < 2 or start / rows < 0.60:
        return {
            "policy": policy,
            "enabled": False,
            "reason": "bottom_turn_not_confident",
            "bottom_v": 1.0,
            "curve_px": [],
            "curve_segments_px": [],
            "row_height_ratios": [float(x) if np.isfinite(x) else None for x in ratios],
        }
    curve = []
    chart_bottom = []
    boundary_cell_row = min(start, rows - 1)
    for c in range(cols):
        if placement[boundary_cell_row, c]:
            patch = cells[boundary_cell_row + row_offset, c + col_offset]
            curve.extend([[float(point[0]), float(point[1])] for point in patch[0]])
        if placement[rows - 1, c]:
            patch = cells[rows - 1 + row_offset, c + col_offset]
            chart_bottom.extend([[float(point[0]), float(point[1])] for point in patch[-1]])
    return {
        "policy": policy,
        "enabled": bool(len(curve) >= 4),
        "reason": None if len(curve) >= 4 else "bottom_boundary_curve_unavailable",
        "bottom_v": float(start / rows),
        "curve_px": curve if len(curve) >= 4 else [],
        "curve_segments_px": [curve] if len(curve) >= 4 else [],
        "chart_bottom_curve_px": chart_bottom if len(chart_bottom) >= 4 else [],
        "baseline_row_height_px": baseline,
        "row_height_ratios": [float(x) if np.isfinite(x) else None for x in ratios],
    }


def placement_evaluation(
    mask: np.ndarray,
    center: tuple[float, float],
    fw: float,
    fh: float,
    margin: float,
    placement_mode: str = "contained",
    wrap_bottom_v: float = 1.0,
    bottom_wrap_enabled: bool = False,
    label_to_uv: np.ndarray | None = None,
    u_knots: np.ndarray | None = None,
    v_knots: np.ndarray | None = None,
) -> dict:
    rows, cols = mask.shape
    u, v = center
    if label_to_uv is not None:
        quad = _label_quad(center, np.asarray(label_to_uv, np.float64))
        full_area = _polygon_area(quad)
        if full_area <= 1e-12:
            return {"ok": False, "reason": "central_metric_mapping_degenerate"}
        if placement_mode == "contained":
            bounds = (margin, margin, 1.0 - margin, 1.0 - margin)
            if (np.min(quad[:, 0]) < bounds[0] - 1e-8 or np.max(quad[:, 0]) > bounds[2] + 1e-8
                    or np.min(quad[:, 1]) < bounds[1] - 1e-8 or np.max(quad[:, 1]) > bounds[3] + 1e-8):
                return {"ok": False, "reason": "no_valid_label_placement"}
            visible_quad = quad
        elif placement_mode == "visual-wrap":
            if not bottom_wrap_enabled and np.max(quad[:, 1]) > 1.0 - margin + 1e-8:
                return {"ok": False, "reason": "bottom_wrap_unavailable"}
            bounds = (margin, margin, 1.0 - margin, min(1.0 - margin, wrap_bottom_v if bottom_wrap_enabled else 1.0))
            visible_quad = _clip_polygon_rect(quad, bounds)
        else:
            return {"ok": False, "reason": "invalid_placement_mode"}
        visible_fraction = _polygon_area(visible_quad) / full_area
        if visible_fraction < 0.30:
            return {"ok": False, "reason": "label_visibility_below_minimum", "visible_fraction": visible_fraction}
        covered = _polygon_cells(visible_quad, rows, cols, u_knots, v_knots)
        if not covered or any(not mask[r, c] for r, c in covered):
            return {"ok": False, "reason": "no_valid_label_placement", "visible_fraction": visible_fraction}
        result = {
            "ok": True,
            "reason": None,
            "covered_cells": len(covered),
            "visible_fraction": float(visible_fraction),
            "label_quad_uv": quad.tolist(),
            "visible_quad_uv": visible_quad.tolist(),
            "clip_bounds": list(bounds),
        }
        return result
    u0, u1, v0, v1 = u - fw / 2, u + fw / 2, v - fh / 2, v + fh / 2
    if placement_mode == "contained":
        if u0 < margin - 1e-8 or u1 > 1 - margin + 1e-8 or v0 < margin - 1e-8 or v1 > 1 - margin + 1e-8:
            return {"ok": False, "reason": "no_valid_label_placement"}
        visible_box = (u0, v0, u1, v1)
    elif placement_mode == "visual-wrap":
        if not bottom_wrap_enabled and v1 > 1 - margin + 1e-8:
            return {"ok": False, "reason": "bottom_wrap_unavailable"}
        clip_u0, clip_u1 = margin, 1 - margin
        clip_v0, clip_v1 = margin, min(1 - margin, wrap_bottom_v if bottom_wrap_enabled else 1.0)
        visible_box = (max(u0, clip_u0), max(v0, clip_v0), min(u1, clip_u1), min(v1, clip_v1))
        visible_width = max(0.0, visible_box[2] - visible_box[0])
        visible_height = max(0.0, visible_box[3] - visible_box[1])
        visible_fraction = visible_width * visible_height / max(fw * fh, 1e-12)
        if visible_fraction < 0.30:
            return {"ok": False, "reason": "label_visibility_below_minimum", "visible_fraction": visible_fraction}
    else:
        return {"ok": False, "reason": "invalid_placement_mode"}
    c0 = max(0, int(np.floor(visible_box[0] * cols + 1e-8)))
    c1 = min(cols - 1, int(np.ceil(visible_box[2] * cols - 1e-8)) - 1)
    r0 = max(0, int(np.floor(visible_box[1] * rows + 1e-8)))
    r1 = min(rows - 1, int(np.ceil(visible_box[3] * rows - 1e-8)) - 1)
    if c0 < 0 or r0 < 0 or c1 >= cols or r1 >= rows:
        return {"ok": False, "reason": "no_valid_label_placement"}
    if c1 < c0 or r1 < r0:
        return {"ok": False, "reason": "label_visibility_below_minimum"}
    selected = np.asarray(mask[r0:r1 + 1, c0:c1 + 1], bool)
    if not selected.size or not np.all(selected):
        return {"ok": False, "reason": "no_valid_label_placement"}
    result = {"ok": True, "reason": None, "covered_cells": int(selected.size)}
    if placement_mode == "visual-wrap":
        result.update({"visible_fraction": visible_fraction, "clip_bounds": [clip_u0, clip_v0, clip_u1, clip_v1]})
    return result


def dense_checks(grid: np.ndarray | dict) -> dict:
    if isinstance(grid, dict):
        cells = grid["cells"]
        valid = np.asarray(grid["valid_mask"], bool).copy()
        signs = []
        rejected = []
        for r, c in zip(*np.where(valid)):
            patch = cells[r, c]
            du, dv = patch[:, 1:] - patch[:, :-1], patch[1:] - patch[:-1]
            jac = du[:-1, :, 0] * dv[:, :-1, 1] - du[:-1, :, 1] * dv[:, :-1, 0]
            nonzero = jac[np.abs(jac) > 1e-5]
            if np.any(~np.isfinite(jac)) or len(nonzero) < jac.size * 0.98:
                valid[r, c] = False
                rejected.append([int(r), int(c), "jacobian_degenerate"])
                continue
            sign = 1 if float(np.median(nonzero)) > 0 else -1
            if float(np.mean(np.sign(nonzero) != sign)) > 0.005:
                valid[r, c] = False
                rejected.append([int(r), int(c), "jacobian_fold"])
                continue
            signs.append((r, c, sign, float(np.min(np.abs(nonzero)))))
        if not signs:
            return {"ok": False, "reason": "no_dense_cells", "valid_mask": valid, "valid_cells": 0, "rejected_cells": rejected}
        overall = 1 if np.median([x[2] for x in signs]) >= 0 else -1
        for r, c, sign, _ in signs:
            if sign != overall:
                valid[r, c] = False
                rejected.append([int(r), int(c), "orientation_mismatch"])
        for r, c in zip(*np.where(valid)):
            if not valid[r, c]:
                continue
            for nr, nc, edge_a, edge_b in (
                (r, c + 1, cells[r, c, :, -1], cells[r, c + 1, :, 0]) if c + 1 < valid.shape[1] and valid[r, c + 1] else (r, c, None, None),
                (r + 1, c, cells[r, c, -1, :], cells[r + 1, c, 0, :]) if r + 1 < valid.shape[0] and valid[r + 1, c] else (r, c, None, None),
            ):
                if edge_a is not None and not np.allclose(edge_a, edge_b, atol=1.5, rtol=0):
                    valid[r, c] = False
                    valid[nr, nc] = False
                    rejected.extend(([int(r), int(c), "shared_edge_mismatch"], [int(nr), int(nc), "shared_edge_mismatch"]))
        overlap_diag = {"ok": True, "candidate_pairs": 0, "overlap_pairs": []}
        if grid.get("geometry_mode") == "joint-spline-v2":
            overlap_diag = _nonadjacent_cell_overlap_check(grid)
            if not overlap_diag["ok"]:
                return {
                    "ok": False, "reason": "joint_spline_nonadjacent_cells_overlap",
                    "valid_mask": valid, "valid_cells": int(valid.sum()), "rejected_cells": rejected,
                    "nonadjacent_overlap": overlap_diag,
                }
            source_valid = np.asarray(grid.get("source_valid_mask", grid["valid_mask"]), bool)
            lost_source_cells = np.argwhere(source_valid & ~valid)
            if len(lost_source_cells):
                return {
                    "ok": False, "reason": "joint_spline_source_cells_invalid",
                    "valid_mask": valid, "valid_cells": int(valid.sum()),
                    "source_valid_cells": int(source_valid.sum()),
                    "lost_source_cells": lost_source_cells.astype(int).tolist(),
                    "rejected_cells": rejected, "nonadjacent_overlap": overlap_diag,
                }
        components = _valid_components(valid)
        if not components or len(components[0]) < 4:
            return {"ok": False, "reason": "too_few_dense_cells", "valid_mask": valid, "valid_cells": int(valid.sum()), "rejected_cells": rejected}
        mins = [x[3] for x in signs if valid[x[0], x[1]]]
        return {"ok": True, "reason": None, "orientation": overall, "valid_fraction": float(valid.sum() / max(1, grid["source_valid_mask"].sum())), "valid_mask": valid, "valid_cells": int(valid.sum()), "components": [[list(x) for x in comp] for comp in components], "component_sizes": [len(x) for x in components], "min_abs_jacobian": float(min(mins)) if mins else 0.0, "rejected_cells": rejected, "nonadjacent_overlap": overlap_diag}
    if grid.ndim != 3 or min(grid.shape[:2]) < 2:
        return {"ok": False, "reason": "dense_grid_missing"}
    du = grid[:, 1:] - grid[:, :-1]
    dv = grid[1:] - grid[:-1]
    jac = du[:-1, :, 0] * dv[:, :-1, 1] - du[:-1, :, 1] * dv[:, :-1, 0]
    if np.any(~np.isfinite(jac)):
        return {"ok": False, "reason": "jacobian_non_finite"}
    nonzero = jac[np.abs(jac) > 1e-5]
    if len(nonzero) < jac.size * 0.98:
        return {"ok": False, "reason": "jacobian_degenerate", "valid_fraction": float(len(nonzero) / jac.size)}
    sign = 1 if float(np.median(nonzero)) > 0 else -1
    mismatch = float(np.mean(np.sign(nonzero) != sign))
    if mismatch > 0.005:
        return {"ok": False, "reason": "jacobian_fold", "fold_fraction": mismatch}
    return {"ok": True, "reason": None, "min_abs_jacobian": float(np.min(np.abs(nonzero))), "orientation": sign, "fold_fraction": mismatch}


def _nonadjacent_cell_overlap_check(grid: dict, *, scale: int = 2, overlap_tolerance_subpixels: int = 4) -> dict:
    """Raster-test non-neighbor cell interiors for projected self-overlap."""
    cells = np.asarray(grid["cells"], np.float32)
    valid = np.asarray(grid["valid_mask"], bool)
    records = []
    for row, col in zip(*np.where(valid)):
        patch = cells[row, col]
        polygon = np.concatenate((patch[0], patch[1:, -1], patch[-1, -2::-1], patch[-2:0:-1, 0])).astype(np.float64)
        if len(polygon) < 4 or not np.all(np.isfinite(polygon)):
            continue
        records.append({
            "row": int(row), "col": int(col), "polygon": polygon,
            "minimum": polygon.min(axis=0), "maximum": polygon.max(axis=0),
        })
    overlap_pairs = []
    candidate_pairs = 0
    for index, first in enumerate(records):
        for second in records[index + 1:]:
            if abs(first["row"] - second["row"]) <= 1 and abs(first["col"] - second["col"]) <= 1:
                continue
            lower = np.maximum(first["minimum"], second["minimum"])
            upper = np.minimum(first["maximum"], second["maximum"])
            if np.any(upper <= lower):
                continue
            candidate_pairs += 1
            width = max(2, int(np.ceil((upper[0] - lower[0]) * scale)) + 1)
            height = max(2, int(np.ceil((upper[1] - lower[1]) * scale)) + 1)
            first_mask = np.zeros((height, width), np.uint8)
            second_mask = np.zeros_like(first_mask)
            first_polygon = np.rint((first["polygon"] - lower) * scale).astype(np.int32)
            second_polygon = np.rint((second["polygon"] - lower) * scale).astype(np.int32)
            cv2.fillPoly(first_mask, [first_polygon], 1)
            cv2.fillPoly(second_mask, [second_polygon], 1)
            overlap = int(cv2.countNonZero(cv2.bitwise_and(first_mask, second_mask)))
            if overlap > overlap_tolerance_subpixels:
                overlap_pairs.append({
                    "first": [first["row"], first["col"]], "second": [second["row"], second["col"]],
                    "overlap_subpixels": overlap,
                })
                if len(overlap_pairs) >= 20:
                    break
        if len(overlap_pairs) >= 20:
            break
    return {"ok": not overlap_pairs, "candidate_pairs": candidate_pairs, "overlap_pairs": overlap_pairs, "raster_scale": scale, "overlap_tolerance_subpixels": overlap_tolerance_subpixels}


def _valid_components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    seen = np.zeros_like(mask, bool)
    out = []
    for r, c in zip(*np.where(mask)):
        if seen[r, c]:
            continue
        seen[r, c] = True
        stack, comp = [(int(r), int(c))], []
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append(comp)
    return sorted(out, key=lambda x: -len(x))


def _clip_poly(poly, axis: int, value: float, keep_greater: bool):
    if not poly:
        return []
    out = []
    prev = poly[-1]
    prev_in = prev[2 + axis] >= value if keep_greater else prev[2 + axis] <= value
    for cur in poly:
        cur_in = cur[2 + axis] >= value if keep_greater else cur[2 + axis] <= value
        if cur_in != prev_in:
            den = cur[2 + axis] - prev[2 + axis]
            t = 0.0 if abs(den) < 1e-12 else (value - prev[2 + axis]) / den
            out.append([prev[k] + t * (cur[k] - prev[k]) for k in range(len(prev))])
        if cur_in:
            out.append(cur)
        prev, prev_in = cur, cur_in
    return out


def _triangle_warp(layer: np.ndarray, label: np.ndarray, tri: list, uv_box: tuple[float, float, float, float] | None, alpha: float, direct_texture: bool = False) -> None:
    canvas = layer
    h, w = canvas.shape[:2]
    src = np.asarray([[v[0], v[1]] for v in tri], np.float32)
    if direct_texture:
        tex = np.asarray([[v[4] * (label.shape[1] - 1), v[5] * (label.shape[0] - 1)] for v in tri], np.float32)
    else:
        u0, v0, u1, v1 = uv_box
        tex = np.asarray([[(v[2] - u0) / (u1 - u0) * (label.shape[1] - 1), (v[3] - v0) / (v1 - v0) * (label.shape[0] - 1)] for v in tri], np.float32)
    if abs(float(cv2.contourArea(src))) < 1e-3:
        return
    matrix = cv2.getAffineTransform(src, tex)
    x0 = max(0, int(np.floor(src[:, 0].min())))
    y0 = max(0, int(np.floor(src[:, 1].min())))
    x1 = min(w, int(np.ceil(src[:, 0].max())) + 1)
    y1 = min(h, int(np.ceil(src[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    shift = matrix.copy()
    shift[:, 2] += shift[:, :2] @ np.array([x0, y0], np.float32)
    patch = cv2.warpAffine(label, shift, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    poly = np.round(src - [x0, y0]).astype(np.int32)
    cv2.fillConvexPoly(mask, poly, 255, cv2.LINE_AA)
    roi = canvas[y0:y1, x0:x1]
    active = mask > 0
    sampled_alpha = patch[:, :, 3].astype(np.float32) / 255.0
    sampled_rgb = np.zeros_like(patch[:, :, :3])
    nonzero = patch[:, :, 3] > 0
    sampled_rgb[nonzero] = np.clip(
        patch[:, :, :3][nonzero].astype(np.float32) * (255.0 / patch[:, :, 3][nonzero][:, None]),
        0,
        255,
    ).astype(np.uint8)
    roi[:, :, :3][active] = sampled_rgb[active]
    combined_alpha = mask.astype(np.float32) * sampled_alpha * alpha
    roi[:, :, 3] = np.maximum(roi[:, :, 3], np.round(combined_alpha).astype(np.uint8))



def _center_fits(mask: np.ndarray, center: tuple[float, float], fw: float, fh: float, margin: float) -> bool:
    return bool(placement_evaluation(mask, center, fw, fh, margin)["ok"])

def _safe_center(mask: np.ndarray, center: tuple[float, float], fw: float, fh: float, margin: float, axis_u: np.ndarray, axis_v: np.ndarray) -> tuple[float, float] | None:
    rows, cols = mask.shape
    u0, u1 = margin + fw / 2, 1 - margin - fw / 2
    v0, v1 = margin + fh / 2, 1 - margin - fh / 2
    if u0 > u1 or v0 > v1:
        return None
    req_u, req_v = float(np.clip(center[0], u0, u1)), float(np.clip(center[1], v0, v1))
    if placement_evaluation(mask, (req_u, req_v), fw, fh, margin)["ok"]:
        return req_u, req_v
    us = np.linspace(u0, u1, max(2, cols * 2 + 1))
    vs = np.linspace(v0, v1, max(2, rows * 2 + 1))
    uu, vv = np.meshgrid(us, vs)
    points = np.column_stack((uu.ravel(), vv.ravel()))
    offsets = (points[:, :1] - center[0]) * axis_u + (points[:, 1:] - center[1]) * axis_v
    order = np.argsort(np.linalg.norm(offsets, axis=1), kind="stable")
    for index in order:
        candidate = (float(points[index, 0]), float(points[index, 1]))
        if placement_evaluation(mask, candidate, fw, fh, margin)["ok"]:
            return candidate
    return None


def _render_sparse_label(rgb: np.ndarray, dense: dict, label_rgb: np.ndarray, *, margin: float, alpha: float, center_uv: tuple[float, float], size: float, strict_center: bool = False, placement_mode: str = "contained", wrap_bottom_v: float = 1.0, bottom_wrap_enabled: bool = False, mapping_mode: str = MAPPING_GLOBAL_MEAN) -> tuple[np.ndarray, dict, np.ndarray]:
    cells = dense["cells"]
    full_mask = np.asarray(dense["valid_mask"], bool)
    placement = np.asarray(dense.get("placement_mask", full_mask), bool)
    render_mask = np.asarray(dense.get("render_mask", placement), bool)
    row_offset = int(dense.get("row_offset", 0))
    col_offset = int(dense.get("col_offset", 0))
    empty = np.zeros((*rgb.shape[:2], 4), dtype=np.uint8)
    if not np.any(placement) or placement.shape != render_mask.shape:
        return rgb.copy(), {"ok": False, "reason": "dense_grid_missing"}, empty
    rows, cols = placement.shape
    if row_offset < 0 or col_offset < 0 or row_offset + rows > cells.shape[0] or col_offset + cols > cells.shape[1]:
        return rgb.copy(), {"ok": False, "reason": "invalid_placement_bounds"}, empty
    k = int(dense["samples_per_cell"])
    circumferential = None
    try:
        if mapping_mode == MAPPING_CIRCUMFERENTIAL:
            circumferential = circumferential_grid_coordinates(dense)
            u_knots = circumferential["u_knots"]
            v_knots = circumferential["v_knots"]
        elif uses_continuous_coordinates(mapping_mode):
            if "u_knots" not in dense or "v_knots" not in dense:
                dense.update(continuous_scale_coordinates(dense))
            u_knots, v_knots = _uv_axes(dense, rows, cols)
        else:
            u_knots, v_knots = np.linspace(0.0, 1.0, cols + 1), np.linspace(0.0, 1.0, rows + 1)
    except ValueError as exc:
        return rgb.copy(), {"ok": False, "reason": str(exc)}, empty
    mapping_wrap_bottom_v = continuous_axis_value(v_knots, wrap_bottom_v) if uses_surface_coordinates(mapping_mode) else float(wrap_bottom_v)
    aspect = float(label_rgb.shape[1]) / max(float(label_rgb.shape[0]), 1.0)
    try:
        mapping = label_mapping(dense, aspect, margin, size, mapping_mode)
    except ValueError as exc:
        return rgb.copy(), {"ok": False, "reason": str(exc)}, empty
    if not mapping["ok"]:
        return rgb.copy(), {"ok": False, "reason": mapping.get("reason", "central_metric_unavailable"), "mapping_mode": mapping_mode, "mapping_calibration": mapping}, empty
    axis_u, axis_v = [np.asarray(axis, np.float64) for axis in mapping["chart_axes_px"]]
    width, height = float(np.linalg.norm(axis_u)), float(np.linalg.norm(axis_v))
    if mapping_mode == MAPPING_GLOBAL_MEAN:
        fw, fh = np.diag(mapping["label_to_uv"])
        requested_eval = placement_evaluation(placement, center_uv, fw, fh, margin, placement_mode, mapping_wrap_bottom_v, bottom_wrap_enabled)
        center = center_uv if (strict_center or placement_mode == "visual-wrap") and requested_eval["ok"] else (None if strict_center or placement_mode == "visual-wrap" else _safe_center(placement, center_uv, fw, fh, margin, axis_u, axis_v))
    else:
        fw = fh = 0.0
        placement_axes = (u_knots, v_knots) if uses_surface_coordinates(mapping_mode) else (None, None)
        requested_eval = placement_evaluation(placement, center_uv, fw, fh, margin, placement_mode, mapping_wrap_bottom_v, bottom_wrap_enabled, mapping["label_to_uv"], *placement_axes)
        center = center_uv if requested_eval["ok"] else None
    if center is None:
        return rgb.copy(), {"ok": False, "reason": requested_eval.get("reason") or "no_valid_label_placement", "placement_evaluation": requested_eval, "mapping_mode": mapping_mode, "bottom_boundary_policy": resolve_bottom_boundary_policy(dense)}, empty
    if mapping_mode == MAPPING_GLOBAL_MEAN:
        accepted_eval = placement_evaluation(placement, center, fw, fh, margin, placement_mode, mapping_wrap_bottom_v, bottom_wrap_enabled)
    else:
        placement_axes = (u_knots, v_knots) if uses_surface_coordinates(mapping_mode) else (None, None)
        accepted_eval = placement_evaluation(placement, center, fw, fh, margin, placement_mode, mapping_wrap_bottom_v, bottom_wrap_enabled, mapping["label_to_uv"], *placement_axes)
    center_u, center_v = center
    layer = empty
    if mapping_mode == MAPPING_GLOBAL_MEAN:
        u0, u1, v0, v1 = center_u - fw / 2, center_u + fw / 2, center_v - fh / 2, center_v + fh / 2
        uv_box = (u0, v0, u1, v1)
        clip_box = uv_box if placement_mode == "contained" else tuple(accepted_eval["clip_bounds"])
        visible_box = (max(u0, clip_box[0]), max(v0, clip_box[1]), min(u1, clip_box[2]), min(v1, clip_box[3]))
        for r, c in zip(*np.where(render_mask)):
            cell_u0, cell_u1 = float(u_knots[c]), float(u_knots[c + 1])
            cell_v0, cell_v1 = float(v_knots[r]), float(v_knots[r + 1])
            if cell_u1 <= visible_box[0] or cell_u0 >= visible_box[2] or cell_v1 <= visible_box[1] or cell_v0 >= visible_box[3]:
                continue
            patch = cells[r + row_offset, c + col_offset]
            for iy in range(k):
                for ix in range(k):
                    uv = ((cell_u0 + (cell_u1-cell_u0)*ix/k, cell_v0 + (cell_v1-cell_v0)*iy/k), (cell_u0 + (cell_u1-cell_u0)*(ix+1)/k, cell_v0 + (cell_v1-cell_v0)*iy/k), (cell_u0 + (cell_u1-cell_u0)*(ix+1)/k, cell_v0 + (cell_v1-cell_v0)*(iy+1)/k), (cell_u0 + (cell_u1-cell_u0)*ix/k, cell_v0 + (cell_v1-cell_v0)*(iy+1)/k))
                    xy = (patch[iy, ix], patch[iy, ix+1], patch[iy+1, ix+1], patch[iy+1, ix])
                    corners = [[float(xy[j][0]), float(xy[j][1]), float(uv[j][0]), float(uv[j][1])] for j in range(4)]
                    for tri in ((corners[0], corners[1], corners[2]), (corners[0], corners[2], corners[3])):
                        poly = tri
                        for axis, value, greater in ((0, visible_box[0], True), (0, visible_box[2], False), (1, visible_box[1], True), (1, visible_box[3], False)):
                            poly = _clip_poly(poly, axis, value, greater)
                        for j in range(1, len(poly) - 1):
                            _triangle_warp(layer, label_rgb, [poly[0], poly[j], poly[j+1]], uv_box, alpha)
    else:
        basis = np.asarray(mapping["label_to_uv"], np.float64)
        quad = _label_quad(center, basis)
        visible_quad = np.asarray(accepted_eval["visible_quad_uv"], np.float64)
        visible_bounds = (float(np.min(visible_quad[:, 0])), float(np.min(visible_quad[:, 1])), float(np.max(visible_quad[:, 0])), float(np.max(visible_quad[:, 1])))
        r0 = max(0, int(np.searchsorted(v_knots, visible_bounds[1], side="right") - 1))
        r1 = min(rows, int(np.searchsorted(v_knots, visible_bounds[3], side="left")))
        c0 = max(0, int(np.searchsorted(u_knots, visible_bounds[0], side="right") - 1))
        c1 = min(cols, int(np.searchsorted(u_knots, visible_bounds[2], side="left")))
        clip_rect = accepted_eval["clip_bounds"] if placement_mode == "visual-wrap" else None
        uv_to_label = np.asarray(mapping["uv_to_label"], np.float64)
        for r in range(r0, r1):
            for c in range(c0, c1):
                if not render_mask[r, c]:
                    continue
                cell_u0, cell_u1 = float(u_knots[c]), float(u_knots[c + 1])
                cell_v0, cell_v1 = float(v_knots[r]), float(v_knots[r + 1])
                patch = cells[r + row_offset, c + col_offset]
                sample_uv = circumferential["grid_uv"][r * k:r * k + k + 1, c * k:c * k + k + 1] if circumferential is not None else None
                for iy in range(k):
                    for ix in range(k):
                        if sample_uv is not None:
                            uv = (sample_uv[iy, ix], sample_uv[iy, ix + 1], sample_uv[iy + 1, ix + 1], sample_uv[iy + 1, ix])
                        else:
                            uv = ((cell_u0 + (cell_u1-cell_u0)*ix/k, cell_v0 + (cell_v1-cell_v0)*iy/k), (cell_u0 + (cell_u1-cell_u0)*(ix+1)/k, cell_v0 + (cell_v1-cell_v0)*iy/k), (cell_u0 + (cell_u1-cell_u0)*(ix+1)/k, cell_v0 + (cell_v1-cell_v0)*(iy+1)/k), (cell_u0 + (cell_u1-cell_u0)*ix/k, cell_v0 + (cell_v1-cell_v0)*(iy+1)/k))
                        xy = (patch[iy, ix], patch[iy, ix+1], patch[iy+1, ix+1], patch[iy+1, ix])
                        corners = []
                        for j, point in enumerate(xy):
                            uv_point = np.asarray(uv[j], np.float64)
                            tex = uv_to_label @ (uv_point - center) + 0.5
                            corners.append([float(point[0]), float(point[1]), float(uv_point[0]), float(uv_point[1]), float(tex[0]), float(tex[1])])
                        for tri in ((corners[0], corners[1], corners[2]), (corners[0], corners[2], corners[3])):
                            poly = tri
                            for axis, value, greater in ((0, 0.0, True), (0, 1.0, False), (1, 0.0, True), (1, 1.0, False)):
                                poly = _clip_poly(poly, axis + 2, value, greater)
                            if clip_rect:
                                for axis, value, greater in ((0, clip_rect[0], True), (0, clip_rect[2], False), (1, clip_rect[1], True), (1, clip_rect[3], False)):
                                    poly = _clip_poly(poly, axis, value, greater)
                            for j in range(1, len(poly) - 1):
                                _triangle_warp(layer, label_rgb, [poly[0], poly[j], poly[j+1]], None, alpha, direct_texture=True)
    a = layer[:, :, 3:4].astype(np.float32) / 255.0
    canvas = np.clip(rgb * (1.0 - a) + layer[:, :, :3] * a, 0, 255).astype(np.uint8)
    yy, xx = np.nonzero(layer[:, :, 3])
    bbox = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1] if len(xx) else None
    if mapping_mode == MAPPING_GLOBAL_MEAN:
        label_uv = [u0, v0, u1, v1]
        visible_uv = list(visible_box)
        label_quad = None
    else:
        label_uv = [float(np.min(quad[:, 0])), float(np.min(quad[:, 1])), float(np.max(quad[:, 0])), float(np.max(quad[:, 1]))]
        visible_uv = visible_bounds
        label_quad = quad.tolist()
    return canvas, {"ok": bool(len(xx)), "reason": None if len(xx) else "label_outside_chart", "label_aspect": aspect, "label_uv": label_uv, "label_quad_uv": label_quad, "center_uv": [center_u, center_v], "requested_center_uv": list(center_uv), "snapped": float(np.linalg.norm(np.asarray(center) - np.asarray(center_uv))) > 1e-5, "size": size, "placement_mode": placement_mode, "mapping_mode": mapping_mode, "bottom_boundary_policy": resolve_bottom_boundary_policy(dense), "mapping_calibration": mapping.get("central_metric"), "central_grid_angle_deg": mapping.get("central_grid_angle_deg"), "central_axis_scales_px_per_uv": mapping.get("central_axis_scales_px_per_uv"), "predicted_circle_axis_ratio": mapping.get("predicted_circle_axis_ratio"), "circumferential_diagnostics": mapping.get("circumferential_diagnostics"), "label_to_uv": np.asarray(mapping["label_to_uv"], np.float64).tolist(), "visible_uv_box": visible_uv, "bottom_wrap_enabled": bool(bottom_wrap_enabled), "wrap_bottom_v": float(wrap_bottom_v), "mapping_wrap_bottom_v": float(mapping_wrap_bottom_v), "chart_extent_px": [round(width, 1), round(height, 1)], "uv_axes_px": [axis_u.tolist(), axis_v.tolist()], "label_bbox_px": bbox, "placement_evaluation": accepted_eval}, layer


def render_label(rgb: np.ndarray, dense: np.ndarray | dict, label_rgb: np.ndarray, *, margin: float = 0.08, alpha: float = 0.92, center_uv: tuple[float, float] = (0.5, 0.5), size: float = 1.0, strict_center: bool = False, placement_mode: str = "contained", wrap_bottom_v: float = 1.0, bottom_wrap_enabled: bool = False, mapping_mode: str = MAPPING_GLOBAL_MEAN) -> tuple[np.ndarray, dict, np.ndarray]:
    label_rgba = np.asarray(label_rgb)
    if label_rgba.ndim != 3 or label_rgba.shape[2] not in (3, 4):
        raise ValueError("invalid_label_image")
    if label_rgba.shape[2] == 3:
        label_rgba = np.dstack((label_rgba, np.full(label_rgba.shape[:2], 255, np.uint8)))
    else:
        label_rgba = label_rgba.copy()
    source_alpha = label_rgba[:, :, 3:4].astype(np.uint16)
    label_rgba[:, :, :3] = ((label_rgba[:, :, :3].astype(np.uint16) * source_alpha + 127) // 255).astype(np.uint8)
    if isinstance(dense, dict):
        if placement_mode == "visual-wrap" and resolve_bottom_boundary_policy(dense) == BOTTOM_BOUNDARY_MESH:
            # Saved mesh policy is authoritative, even if callers retained a legacy stop.
            boundary = visual_wrap_boundary(dense)
            wrap_bottom_v, bottom_wrap_enabled = boundary["bottom_v"], boundary["enabled"]
        return _render_sparse_label(rgb, dense, label_rgba, margin=margin, alpha=alpha, center_uv=center_uv, size=size, strict_center=strict_center, placement_mode=placement_mode, wrap_bottom_v=wrap_bottom_v, bottom_wrap_enabled=bottom_wrap_enabled, mapping_mode=mapping_mode)
    if mapping_mode != MAPPING_GLOBAL_MEAN:
        return rgb.copy(), {"ok": False, "reason": "visual_metric_requires_dense_surface"}, np.zeros((*rgb.shape[:2], 4), dtype=np.uint8)
    label_rgb = label_rgba
    empty = np.zeros((*rgb.shape[:2], 4), dtype=np.uint8)
    if dense.size == 0:
        return rgb.copy(), {"ok": False, "reason": "dense_grid_missing"}, empty
    nr, nc = dense.shape[:2]
    center_r, center_c = nr // 2, nc // 2
    width = float(np.linalg.norm(dense[center_r, -1] - dense[center_r, 0]))
    height = float(np.linalg.norm(dense[-1, center_c] - dense[0, center_c]))
    if width < 2 or height < 2:
        return rgb.copy(), {"ok": False, "reason": "chart_extent_too_small"}, empty
    aspect = float(label_rgb.shape[1]) / max(float(label_rgb.shape[0]), 1.0)
    usable = float(np.clip(1.0 - 2.0 * margin, 0.2, 1.0))
    fw = min(usable, usable * aspect * height / width)
    fh = fw * width / (aspect * height)
    if fh > usable:
        fh = usable
        fw = fh * aspect * height / width
    fw *= size
    fh *= size
    center_u = float(np.clip(center_uv[0], margin + fw / 2, 1 - margin - fw / 2))
    center_v = float(np.clip(center_uv[1], margin + fh / 2, 1 - margin - fh / 2))
    u0, u1 = center_u - fw / 2.0, center_u + fw / 2.0
    v0, v1 = center_v - fh / 2.0, center_v + fh / 2.0
    layer = empty
    uv_box = (u0, v0, u1, v1)
    steps_v, steps_u = nr - 1, nc - 1
    for r in range(steps_v):
        for c in range(steps_u):
            uv = [(c/steps_u, r/steps_v), ((c+1)/steps_u, r/steps_v), ((c+1)/steps_u, (r+1)/steps_v), (c/steps_u, (r+1)/steps_v)]
            xy = [dense[r,c], dense[r,c+1], dense[r+1,c+1], dense[r+1,c]]
            corners = [[float(xy[k][0]), float(xy[k][1]), float(uv[k][0]), float(uv[k][1])] for k in range(4)]
            for tri in ((corners[0], corners[1], corners[2]), (corners[0], corners[2], corners[3])):
                poly = tri
                poly = _clip_poly(poly, 0, u0, True)
                poly = _clip_poly(poly, 0, u1, False)
                poly = _clip_poly(poly, 1, v0, True)
                poly = _clip_poly(poly, 1, v1, False)
                for i in range(1, len(poly) - 1):
                    _triangle_warp(layer, label_rgb, [poly[0], poly[i], poly[i+1]], uv_box, alpha)
    a = layer[:, :, 3:4].astype(np.float32) / 255.0
    canvas = np.clip(rgb * (1.0 - a) + layer[:, :, :3] * a, 0, 255).astype(np.uint8)
    yy, xx = np.nonzero(layer[:, :, 3])
    bbox = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1] if len(xx) else None
    du = (dense[center_r, -1] - dense[center_r, 0]).tolist()
    dv = (dense[-1, center_c] - dense[0, center_c]).tolist()
    return canvas, {"ok": bool(len(xx)), "reason": None if len(xx) else "label_outside_chart", "label_aspect": aspect, "label_uv": [u0, v0, u1, v1], "center_uv": [center_u, center_v], "size": size, "chart_extent_px": [round(width, 1), round(height, 1)], "uv_axes_px": [du, dv], "label_bbox_px": bbox}, layer


def render_initial_label(rgb: np.ndarray, dense: dict, label: np.ndarray, *, margin: float, size: float, min_size: float = 0.35, mapping_mode: str = MAPPING_GLOBAL_MEAN, placement_mode: str = "contained") -> tuple[np.ndarray, dict, np.ndarray]:
    """Allow one initial size reduction; interactive rerenders stay strict."""
    center_uv = (0.5, 0.5)
    if uses_continuous_coordinates(mapping_mode):
        if "u_knots" not in dense or "v_knots" not in dense:
            dense.update(continuous_scale_coordinates(dense))
        center_uv = (
            continuous_axis_value(np.asarray(dense["u_knots"]), 0.5),
            continuous_axis_value(np.asarray(dense["v_knots"]), 0.5),
        )
    elif mapping_mode == MAPPING_CIRCUMFERENTIAL:
        coordinates = circumferential_grid_coordinates(dense)
        center_uv = (
            continuous_axis_value(coordinates["u_knots"], 0.5),
            continuous_axis_value(coordinates["v_knots"], 0.5),
        )
    wrap = visual_wrap_boundary(dense) if placement_mode == "visual-wrap" else {"enabled": False, "bottom_v": 1.0}
    render_options = {"mapping_mode": mapping_mode, "placement_mode": placement_mode, "wrap_bottom_v": wrap["bottom_v"], "bottom_wrap_enabled": wrap["enabled"]}
    requested_percent = int(round(size * 100))
    minimum_percent = int(round(min_size * 100))
    first = render_label(rgb, dense, label, margin=margin, size=requested_percent / 100.0, center_uv=center_uv, **render_options)
    if first[1].get("ok"):
        first[1].update({"requested_size": requested_percent / 100.0, "size_adjusted": False, "adjustment_reason": None})
        return first
    requested_reason = first[1].get("reason")
    if requested_percent <= minimum_percent:
        first[1].update({"requested_size": requested_percent / 100.0, "size_adjusted": False, "minimum_size": min_size})
        return first
    smallest = render_label(rgb, dense, label, margin=margin, size=minimum_percent / 100.0, center_uv=center_uv, **render_options)
    if not smallest[1].get("ok"):
        smallest[1].update({"requested_size": requested_percent / 100.0, "size_adjusted": False, "minimum_size": min_size, "adjustment_reason": requested_reason})
        return smallest
    best = smallest
    low, high = minimum_percent + 1, requested_percent - 1
    while low <= high:
        candidate_percent = (low + high) // 2
        candidate = render_label(rgb, dense, label, margin=margin, size=candidate_percent / 100.0, center_uv=center_uv, **render_options)
        if candidate[1].get("ok"):
            best = candidate
            low = candidate_percent + 1
        else:
            high = candidate_percent - 1
    best[1].update({
        "requested_size": requested_percent / 100.0,
        "size_adjusted": True,
        "adjustment_reason": requested_reason or "requested_size_exceeds_safe_region",
        "minimum_size": min_size,
    })
    return best
