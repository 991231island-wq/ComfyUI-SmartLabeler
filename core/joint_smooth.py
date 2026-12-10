from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix, csr_matrix, diags, vstack


CURVATURE_STRENGTH = 0.16
MIXED_STRENGTH = 0.035
RELIABLE_SHIFT_STROKES = 0.125
INFERRED_SHIFT_STROKES = 0.25
FIT_RELAXATION_SCALE = 0.5


def _stencils(rows: int, cols: int, u: np.ndarray, v: np.ndarray):
    umed = float(np.median(np.diff(u)))
    vmed = float(np.median(np.diff(v)))
    for r in range(1, rows - 1):
        h0, h1 = (v[r] - v[r - 1]) / vmed, (v[r + 1] - v[r]) / vmed
        coeff = np.asarray([2 / ((h0 + h1) * h0), -2 * (1 / h0 + 1 / h1) / (h0 + h1), 2 / ((h0 + h1) * h1)])
        for c in range(cols):
            yield [(r - 1, c, coeff[0]), (r, c, coeff[1]), (r + 1, c, coeff[2])], CURVATURE_STRENGTH * 0.5 * (h0 + h1)
    for c in range(1, cols - 1):
        h0, h1 = (u[c] - u[c - 1]) / umed, (u[c + 1] - u[c]) / umed
        coeff = np.asarray([2 / ((h0 + h1) * h0), -2 * (1 / h0 + 1 / h1) / (h0 + h1), 2 / ((h0 + h1) * h1)])
        for r in range(rows):
            yield [(r, c - 1, coeff[0]), (r, c, coeff[1]), (r, c + 1, coeff[2])], CURVATURE_STRENGTH * 0.5 * (h0 + h1)
    for r in range(rows - 1):
        for c in range(cols - 1):
            hu = (u[c + 1] - u[c]) / umed
            hv = (v[r + 1] - v[r]) / vmed
            scale = 1 / np.sqrt(max(hu * hv, 1e-6))
            yield [(r, c, scale), (r, c + 1, -scale), (r + 1, c, -scale), (r + 1, c + 1, scale)], MIXED_STRENGTH


def _smooth_nodes(points: np.ndarray, reliable: np.ndarray, u: np.ndarray, v: np.ndarray, stroke: float):
    rows, cols = reliable.shape
    variable_index = -np.ones((rows, cols), np.int32)
    free = [(r, c) for r in range(1, rows - 1) for c in range(1, cols - 1)]
    for index, (r, c) in enumerate(free):
        variable_index[r, c] = index

    data_weights = np.asarray([3.0 if reliable[r, c] else 1.0 for r, c in free], np.float64)
    data = diags(np.sqrt(data_weights), format="csr")
    stencil_rows, stencil_cols, stencil_values = [], [], []
    rhs_basis, strengths = [], []
    for stencil, strength in _stencils(rows, cols, u, v):
        row_index = len(rhs_basis)
        rhs = np.zeros(2, np.float64)
        root = float(np.sqrt(strength))
        for r, c, value in stencil:
            index = int(variable_index[r, c])
            rhs -= root * value * points[r, c]
            if index >= 0:
                stencil_rows.append(row_index)
                stencil_cols.append(index)
                stencil_values.append(root * value)
        rhs_basis.append(rhs)
        strengths.append(strength)

    curvature = coo_matrix((stencil_values, (stencil_rows, stencil_cols)), shape=(len(rhs_basis), len(free))).tocsr()
    system = vstack((data, curvature), format="csr")
    result = points.copy()
    movements = []
    for dimension in range(2):
        target = np.concatenate((np.zeros(len(free)), np.asarray(rhs_basis)[:, dimension]))
        node_limits = np.asarray([stroke * (RELIABLE_SHIFT_STROKES if reliable[r, c] else INFERRED_SHIFT_STROKES) / np.sqrt(2) for r, c in free])
        fit = lsq_linear(system, target, bounds=(-node_limits, node_limits), method="trf", tol=1e-6, max_iter=500, lsmr_tol="auto")
        if not fit.success and fit.optimality > 1e-4:
            raise ValueError(f"joint_smoothing_solver_not_converged: status={fit.status}, optimality={fit.optimality:.3g}, iterations={fit.nit}")
        for (r, c), delta in zip(free, fit.x):
            result[r, c, dimension] += delta
        movements.append({"solver_iterations": int(fit.nit), "optimality": float(fit.optimality), "cost": float(fit.cost)})
    displacement = np.linalg.norm(result - points, axis=2)
    return result, displacement, movements


def _sample_coordinates(knots: np.ndarray, index: int, count: int = 17) -> np.ndarray:
    return np.linspace(float(knots[index]), float(knots[index + 1]), count, endpoint=False, dtype=np.float64)


def joint_smooth_chart(chart: dict[str, Any], stroke: float) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Fit one shared, bounded-curvature surface and derive both line families from it."""
    if chart.get("status") != "validated":
        return None, {"ok": False, "reason": "joint_smoothing_requires_validated_surface"}
    u = np.asarray(chart.get("surface_u", []), np.float64)
    v = np.asarray(chart.get("surface_v", []), np.float64)
    rows, cols = len(v), len(u)
    if rows < 4 or cols < 4 or np.any(np.diff(u) <= 0) or np.any(np.diff(v) <= 0):
        return None, {"ok": False, "reason": "joint_smoothing_parameter_grid_invalid"}

    hits = {(int(item["latitude"]), int(item["meridian"])): item for item in chart.get("intersections", [])}
    if len(hits) != rows * cols:
        return None, {"ok": False, "reason": "joint_smoothing_intersections_incomplete"}
    points = np.asarray([[hits[(r, c)]["xy"] for c in range(cols)] for r in range(rows)], np.float64)
    reliable = np.asarray([[hits[(r, c)].get("state") == "observed" for c in range(cols)] for r in range(rows)], bool)

    try:
        smoothed, _, solver = _smooth_nodes(points, reliable, u, v, float(stroke))
        delta = FIT_RELAXATION_SCALE * (smoothed - points)
        displacement = np.linalg.norm(delta, axis=2)
        u_delta = PchipInterpolator(u, delta, axis=1, extrapolate=True)
    except Exception as exc:
        return None, {"ok": False, "reason": str(exc)[:180] or "joint_smoothing_failed"}

    old_meridians = chart["meridians"]
    old_latitudes = chart["latitudes"]
    meridian_arcs, latitude_arcs = [], []
    for tracks, cache in ((old_meridians, meridian_arcs), (old_latitudes, latitude_arcs)):
        for track in tracks:
            poly = np.asarray(track["polyline"], np.float64)
            arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))))
            cache.append((poly, arc))

    v_interpolators: dict[float, PchipInterpolator] = {}

    def sample_arc(curve, arc, start, end, fraction):
        query = float(start) + np.asarray(fraction, np.float64) * (float(end) - float(start))
        return np.stack([np.interp(query, arc, curve[:, axis]) for axis in range(2)], axis=-1)

    def smooth_displacement(u_value, v_value):
        uu, vv = np.broadcast_arrays(np.asarray(u_value, np.float64), np.asarray(v_value, np.float64))
        flat_u, flat_v = uu.reshape(-1), vv.reshape(-1)
        result = np.empty((len(flat_u), 2), np.float32)
        unique_u, inverse = np.unique(flat_u, return_inverse=True)
        for index, u_value in enumerate(unique_u):
            key = float(u_value)
            interpolator = v_interpolators.get(key)
            if interpolator is None:
                interpolator = PchipInterpolator(v, u_delta(key), axis=0, extrapolate=False)
                v_interpolators[key] = interpolator
            selection = inverse == index
            result[selection] = interpolator(flat_v[selection])
        points = result.reshape((*uu.shape, 2))
        return points.reshape(2) if points.ndim == 1 else points

    def surface_point(u_value, v_value) -> np.ndarray:
        uu, vv = np.broadcast_arrays(np.asarray(u_value, np.float64), np.asarray(v_value, np.float64))
        flat_u, flat_v = uu.reshape(-1), vv.reshape(-1)
        base = np.empty((len(flat_u), 2), np.float64)
        for index, (uq, vq) in enumerate(zip(flat_u, flat_v)):
            col = int(np.clip(np.searchsorted(u, uq, side="right") - 1, 0, cols - 2))
            row = int(np.clip(np.searchsorted(v, vq, side="right") - 1, 0, rows - 2))
            x = float(np.clip((uq - u[col]) / (u[col + 1] - u[col]), 0.0, 1.0))
            y = float(np.clip((vq - v[row]) / (v[row + 1] - v[row]), 0.0, 1.0))
            h00, h10 = hits[(row, col)], hits[(row, col + 1)]
            h01, h11 = hits[(row + 1, col)], hits[(row + 1, col + 1)]
            top_spec = (*latitude_arcs[row], h00["s_weft"], h10["s_weft"])
            bottom_spec = (*latitude_arcs[row + 1], h01["s_weft"], h11["s_weft"])
            left_spec = (*meridian_arcs[col], h00["s_mer"], h01["s_mer"])
            right_spec = (*meridian_arcs[col + 1], h10["s_mer"], h11["s_mer"])
            top = sample_arc(*top_spec, x)
            bottom = sample_arc(*bottom_spec, x)
            left = sample_arc(*left_spec, y)
            right = sample_arc(*right_spec, y)
            p00, p10 = sample_arc(*top_spec, 0.0), sample_arc(*top_spec, 1.0)
            p01, p11 = sample_arc(*bottom_spec, 0.0), sample_arc(*bottom_spec, 1.0)
            bilinear = (1 - x) * (1 - y) * p00 + x * (1 - y) * p10 + x * y * p11 + (1 - x) * y * p01
            base[index] = (1 - y) * top + y * bottom + (1 - x) * left + x * right - bilinear
        moved = base + smooth_displacement(uu, vv).reshape(-1, 2)
        points = np.asarray(moved.reshape((*uu.shape, 2)), np.float32)
        return points.reshape(2) if points.ndim == 1 else points

    meridian_params = np.unique(np.concatenate([_sample_coordinates(v, r) for r in range(rows - 1)] + [np.asarray([v[-1]])]))
    latitude_params = np.unique(np.concatenate([_sample_coordinates(u, c) for c in range(cols - 1)] + [np.asarray([u[-1]])]))

    chart = dict(chart)
    chart["_joint_surface_sampler"] = surface_point
    chart["_joint_surface_u"] = u
    chart["_joint_surface_v"] = v
    meridians, latitudes = [], []
    for c, u_value in enumerate(u):
        params = meridian_params
        poly = surface_point(float(u_value), params)
        prior = old_meridians[c]
        meridians.append({**prior, "polyline": poly.tolist(), "point_confidence": [1.0] * len(poly), "state": prior.get("state", "joint_smooth")})
    for r, v_value in enumerate(v):
        params = latitude_params
        poly = surface_point(params, float(v_value))
        prior = old_latitudes[r]
        latitudes.append({**prior, "polyline": poly.tolist(), "point_confidence": [1.0] * len(poly), "state": prior.get("state", "joint_smooth")})

    intersections = []
    for r in range(rows):
        for c in range(cols):
            prior = dict(hits[(r, c)])
            point = surface_point(float(u[c]), float(v[r]))
            prior.update({"xy": point.astype(float).tolist(), "joint_state": "observed" if reliable[r, c] else "inferred"})
            intersections.append(prior)
    chart.update({"meridians": meridians, "latitudes": latitudes, "intersections": intersections})
    chart.setdefault("quality", {})
    chart["quality"] = {**chart["quality"], "geometry_mode": "joint-smooth-v1"}

    limits = np.full((rows, cols), float(stroke) * INFERRED_SHIFT_STROKES, np.float64)
    limits[reliable] = float(stroke) * RELIABLE_SHIFT_STROKES
    limits[[0, -1], :] = 0.0
    limits[:, [0, -1]] = 0.0
    exceeded = displacement > limits + 1e-5
    if np.any(exceeded):
        r, c = np.argwhere(exceeded)[0]
        return None, {"ok": False, "reason": "joint_smoothing_anchor_shift_exceeded", "row": int(r), "col": int(c), "shift_px": float(displacement[r, c]), "limit_px": float(limits[r, c])}

    diag = {"ok": True, "mode": "joint-smooth-v1", "method": "curve_constrained_coons_plus_shared_pchip_displacement", "surface_continuity": "shared_positions_with_c1_displacement; base_normal_derivative_not_constrained", "rows": rows, "cols": cols,
        "reliable_internal_nodes": int(np.count_nonzero(reliable[1:-1, 1:-1])), "inferred_internal_nodes": int((rows - 2) * (cols - 2) - np.count_nonzero(reliable[1:-1, 1:-1])),
        "max_reliable_shift_px": float(np.max(displacement[reliable])) if np.any(reliable) else 0.0,
        "max_inferred_shift_px": float(np.max(displacement[~reliable])) if np.any(~reliable) else 0.0,
        "shift_p95_px": float(np.percentile(displacement[1:-1, 1:-1], 95)),
        "max_allowed_reliable_shift_px": float(stroke) * RELIABLE_SHIFT_STROKES, "max_allowed_inferred_shift_px": float(stroke) * INFERRED_SHIFT_STROKES,
        "curvature_strength": CURVATURE_STRENGTH, "mixed_strength": MIXED_STRENGTH, "fit_relaxation_scale": FIT_RELAXATION_SCALE, "solver": solver}
    return chart, diag
