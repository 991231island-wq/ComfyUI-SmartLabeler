from __future__ import annotations

import math
import time
from typing import Any, Callable

import cv2
import numpy as np
from scipy.interpolate import BSpline
from scipy.integrate import quad
from scipy.optimize import NonlinearConstraint, linprog, minimize
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, diags, eye, hstack, kron, vstack
from scipy.sparse.linalg import lsqr


DEGREE = 3
PARAMETER_GEOMETRY_TOLERANCE_PX = 0.001
MERIDIAN_WARP_CONTROL_RATIO = 1.0
MERIDIAN_WARP_INITIAL_SHAPE = (8, 8)
MERIDIAN_WARP_MAX_SHAPE = (24, 26)
MERIDIAN_DISPLACEMENT_WEIGHT = 1e-8
MERIDIAN_SMOOTH_WEIGHT = 1.0
MERIDIAN_GAP_SMOOTHNESS_MULTIPLIER = 30.0
MERIDIAN_GAP_INTERPOLATION_WEIGHT = 0.01
MERIDIAN_WARP_MINIMUM_DERIVATIVE = 1e-4
MERIDIAN_CORRESPONDENCE_REVISION = "meridian-correspondence-v4"
LATITUDE_PARAMETER_REVISION = "boundary-parameter-v2"
LATITUDE_PARAMETER_CANDIDATE_REVISION = "boundary-parameter-v3"
COHERENT_SURFACE_V1_REVISION = "coherent-surface-v1"
COHERENT_SURFACE_REVISION = "coherent-surface-v2"
COHERENT_SURFACE_REVISIONS = (COHERENT_SURFACE_V1_REVISION, COHERENT_SURFACE_REVISION)
BOUNDARY_PREPARATION_REVISION = "cold-start-v1"
DERIVATIVE_AUDIT_REVISION = "scale-aware-v1"
FEASIBILITY_RESTORATION_REVISION = "restore-start-v1"
SOLVER_CONTINUATION_REVISION = "active-set-resume-v1"
MERIDIAN_ROUGHNESS_ZONES = (("shoulder", 0.0, 0.12), ("middle", 0.12, 0.86), ("lower", 0.86, 1.0))
MERIDIAN_ROUGHNESS_TRANSITION_WIDTH = 0.03
MERIDIAN_SMOOTH_SAMPLE_COUNT = 161
MERIDIAN_SMOOTH_WINDOW = 21
MERIDIAN_METRIC_ABSOLUTE_FLOOR = 1e-5
MERIDIAN_METRIC_SOFTMIN_TEMPERATURE = 5e-7
MERIDIAN_MINIMAX_SOFTMAX_TEMPERATURE = 1e-3
MERIDIAN_METRIC_CONSTRAINT_SCALE = 3.0
MERIDIAN_MONOTONE_SOFTMIN_TEMPERATURE = 1e-8
MERIDIAN_MINIMAX_GEOMETRY_TIEBREAK = 1e-3


def _fixed_zones_by_smooth_track(
    smooth_us: np.ndarray,
    axis_us: np.ndarray,
    records: list[dict[str, Any]],
    fixed_regions: dict[str, list[str]],
) -> tuple[dict[int, str], dict[str, set[str]]]:
    """Bind reduction targets to measured fault tracks; probes remain preservation guards."""
    track_rows: list[tuple[float, str]] = []
    for record in records:
        column = int(record["col"])
        track_rows.append((float(axis_us[column]), str(record["track_id"])))
    track_rows.sort()

    def zones_for(track_id: str) -> set[str]:
        zones = {str(zone) for zone in fixed_regions.get(track_id, [])}
        if track_id == "m06":
            zones.update(("shoulder", "middle", "lower"))
        elif track_id == "m08":
            zones.add("middle")
        return zones

    row_tracks: dict[int, str] = {}
    track_zones: dict[str, set[str]] = {}
    track_positions = np.asarray([position for position, _ in track_rows], np.float64)
    for row_index, parameter_u in enumerate(np.asarray(smooth_us, np.float64)):
        exact = np.flatnonzero(np.abs(track_positions - parameter_u) <= 1e-9)
        if len(exact):
            source_track = track_rows[int(exact[0])][1]
            track_zones[source_track] = zones_for(source_track)
        else:
            source_track = f"probe-u-{float(parameter_u):.8f}"
            track_zones[source_track] = set()
        row_tracks[row_index] = source_track
    return row_tracks, track_zones


def _smooth_max_with_gradient(
    values: np.ndarray, gradients: np.ndarray, temperature: float,
) -> tuple[float, np.ndarray]:
    values = np.asarray(values, np.float64).reshape(-1)
    gradients = np.asarray(gradients, np.float64)
    if not len(values):
        return 0.0, np.zeros(gradients.shape[1:], np.float64)
    peak = float(np.max(values))
    exponentials = np.exp((values - peak) / max(float(temperature), 1e-12))
    weights = exponentials / float(np.sum(exponentials))
    smooth_max = peak + max(float(temperature), 1e-12) * math.log(float(np.sum(exponentials)))
    return float(smooth_max), np.tensordot(weights, gradients, axes=(0, 0))


def _open_knots(control_count: int) -> np.ndarray:
    interior_count = control_count - DEGREE - 1
    interior = np.linspace(0.0, 1.0, interior_count + 2, dtype=np.float64)[1:-1] if interior_count > 0 else np.empty(0)
    return np.concatenate((np.zeros(DEGREE + 1), interior, np.ones(DEGREE + 1)))


def _nested_knot_subset(
    control_count: int, final_knots: np.ndarray, required_knots: tuple[float, ...] = (),
) -> np.ndarray:
    """Choose a balanced, nested subset from an explicit final knot topology."""
    count = int(control_count)
    knots = np.asarray(final_knots, np.float64)
    maximum = len(knots) - DEGREE - 1
    if count < DEGREE + 1 or maximum < count:
        raise ValueError("invalid_nested_knot_control_count")
    available = list(np.unique(knots)[1:-1])
    required = sorted({float(value) for value in required_knots})
    if len(required) > count - DEGREE - 1 or any(
        min((abs(value - candidate) for candidate in available), default=float("inf")) > 1e-10
        for value in required
    ):
        raise ValueError("required_nested_knots_unavailable")
    selected = required.copy()
    available = [value for value in available if all(abs(value - fixed) > 1e-10 for fixed in required)]
    while len(selected) < count - DEGREE - 1:
        bounds = np.asarray([0.0, *sorted(selected), 1.0], np.float64)
        spans = [(float(right - left), float(left), float(right)) for left, right in zip(bounds[:-1], bounds[1:])]
        candidates = [
            (width, left, right, value)
            for width, left, right in spans
            for value in available
            if left + 1e-12 < value < right - 1e-12
        ]
        if not candidates:
            raise ValueError("nested_knot_subset_exhausted")
        _, left, right, value = min(
            candidates,
            key=lambda row: (-row[0], abs(row[3] - 0.5 * (row[1] + row[2])), row[3]),
        )
        selected.append(value)
        available.remove(value)
    return np.concatenate((
        np.zeros(DEGREE + 1), np.asarray(sorted(selected), np.float64), np.ones(DEGREE + 1),
    ))


def _nested_uniform_knots(control_count: int, maximum_control_count: int) -> np.ndarray:
    """Choose a balanced subset of the final uniform knots for nested refinement."""
    return _nested_knot_subset(control_count, _open_knots(int(maximum_control_count)))


def _meridian_correspondence_maximum_knots(
    maximum_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Reserve V resolution for the interior wave band and its zone transitions."""
    maximum_u, maximum_v = (int(value) for value in maximum_shape)
    knots_u = _open_knots(maximum_u)
    interior_count = maximum_v - DEGREE - 1
    transition_boundaries = tuple(high for _, _, high in MERIDIAN_ROUGHNESS_ZONES[:-1])
    transition_width = MERIDIAN_ROUGHNESS_TRANSITION_WIDTH
    transition_knots = sorted({
        float(np.clip(boundary + offset * transition_width, 1e-6, 1.0 - 1e-6))
        for boundary in transition_boundaries
        for offset in (-1.0, -0.5, 0.0, 0.5)
    })
    remaining = interior_count - len(transition_knots)
    if remaining < 0:
        return knots_u, _open_knots(maximum_v)
    if remaining:
        central_low = transition_boundaries[0] + 2.0 * transition_width
        central_high = transition_boundaries[-1] - 2.0 * transition_width
        central_knots = np.linspace(central_low, central_high, remaining, dtype=np.float64)
    else:
        central_knots = np.empty(0, np.float64)
    interior = np.sort(np.concatenate((transition_knots, central_knots)))
    if len(interior) != interior_count or np.any(np.diff(interior) <= 1e-10):
        raise ValueError("meridian_transition_knot_topology_invalid")
    knots_v = np.concatenate((np.zeros(DEGREE + 1), interior, np.ones(DEGREE + 1)))
    return knots_u, knots_v


def _open_knots_on_axis(control_count: int, axis: np.ndarray) -> np.ndarray:
    interior_count = control_count - DEGREE - 1
    values = np.asarray(axis, np.float64).reshape(-1)
    candidates = values[1:-1]
    if interior_count <= 0:
        interior = np.empty(0, np.float64)
    elif len(candidates) >= interior_count:
        indices = np.rint(np.linspace(0, len(candidates) - 1, interior_count)).astype(int)
        interior = candidates[indices]
    else:
        interior = np.linspace(0.0, 1.0, interior_count + 2, dtype=np.float64)[1:-1]
    if np.any(np.diff(interior) <= 0):
        raise ValueError("horizontal_warp_axis_knots_not_strict")
    return np.concatenate((np.zeros(DEGREE + 1), interior, np.ones(DEGREE + 1)))


def _dynamic_identity_u_bounds(
    center_u: np.ndarray, local_radius: np.ndarray,
    previous_u: np.ndarray | None = None, next_u: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bound evidence around its crossing-supported trajectory, not its original column."""
    center = np.asarray(center_u, np.float64).reshape(-1)
    radius = np.broadcast_to(np.asarray(local_radius, np.float64), center.shape)
    low = np.maximum(0.0, center - radius)
    high = np.minimum(1.0, center + radius)
    if previous_u is not None:
        previous = np.broadcast_to(np.asarray(previous_u, np.float64), center.shape)
        present = np.isfinite(previous)
        low = np.where(present, np.maximum(low, 0.5 * (previous + center)), low)
    if next_u is not None:
        following = np.broadcast_to(np.asarray(next_u, np.float64), center.shape)
        present = np.isfinite(following)
        high = np.where(present, np.minimum(high, 0.5 * (following + center)), high)
    return low, high


def _project_points_to_spline_u(
    base: dict[str, Any], points: np.ndarray, v_values: np.ndarray,
    lower_u: np.ndarray, upper_u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, np.float64).reshape(-1, 2)
    v_values = np.asarray(v_values, np.float64).reshape(-1)
    lower = np.broadcast_to(np.asarray(lower_u, np.float64), v_values.shape)
    upper = np.broadcast_to(np.asarray(upper_u, np.float64), v_values.shape)
    if np.any(upper <= lower):
        raise ValueError("meridian_projection_window_not_positive")
    fractions = np.linspace(0.0, 1.0, 161, dtype=np.float64)
    candidates = lower[:, None] + (upper - lower)[:, None] * fractions[None, :]
    candidate_v = np.broadcast_to(v_values[:, None], candidates.shape)
    projected = _evaluate_base_joint_spline(base, candidates, candidate_v).astype(np.float64)
    squared = np.sum((projected - points[:, None, :]) ** 2, axis=2)
    target_u = candidates[np.arange(len(points)), np.argmin(squared, axis=1)]
    step = (upper - lower) / (len(fractions) - 1)
    for _ in range(3):
        offsets = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
        candidates = np.clip(target_u[:, None] + step[:, None] * offsets[None, :], lower[:, None], upper[:, None])
        candidate_v = np.broadcast_to(v_values[:, None], candidates.shape)
        projected = _evaluate_base_joint_spline(base, candidates, candidate_v).astype(np.float64)
        squared = np.sum((projected - points[:, None, :]) ** 2, axis=2)
        target_u = candidates[np.arange(len(points)), np.argmin(squared, axis=1)]
        step *= 0.25
    return target_u, step


def _project_points_to_spline_v_trajectory(
    base: dict[str, Any], points: np.ndarray, arc_positions: np.ndarray,
    anchor_arc: np.ndarray, anchor_v: np.ndarray, anchor_target_u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign evidence V by image-space projection onto its crossing-supported trajectory."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    arc_positions = np.asarray(arc_positions, np.float64).reshape(-1)
    anchor_arc = np.asarray(anchor_arc, np.float64).reshape(-1)
    anchor_v = np.asarray(anchor_v, np.float64).reshape(-1)
    anchor_target_u = np.asarray(anchor_target_u, np.float64).reshape(-1)
    bracket = np.clip(np.searchsorted(anchor_arc, arc_positions, side="right") - 1, 0, len(anchor_arc) - 2)
    lower = anchor_v[bracket]
    upper = anchor_v[bracket + 1]
    fractions = np.linspace(0.0, 1.0, 161, dtype=np.float64)
    candidates = lower[:, None] + (upper - lower)[:, None] * fractions[None, :]
    trajectory_u = np.interp(candidates.reshape(-1), anchor_v, anchor_target_u).reshape(candidates.shape)
    projected = _evaluate_base_joint_spline(base, trajectory_u, candidates).astype(np.float64)
    squared = np.sum((projected - points[:, None, :]) ** 2, axis=2)
    best_index = np.argmin(squared, axis=1)
    target_v = candidates[np.arange(len(points)), best_index]
    step = (upper - lower) / (len(fractions) - 1)
    for _ in range(3):
        offsets = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
        candidates = np.clip(target_v[:, None] + step[:, None] * offsets[None, :], lower[:, None], upper[:, None])
        trajectory_u = np.interp(candidates.reshape(-1), anchor_v, anchor_target_u).reshape(candidates.shape)
        projected = _evaluate_base_joint_spline(base, trajectory_u, candidates).astype(np.float64)
        squared = np.sum((projected - points[:, None, :]) ** 2, axis=2)
        best_index = np.argmin(squared, axis=1)
        target_v = candidates[np.arange(len(points)), best_index]
        step *= 0.25
    target_u = np.interp(target_v, anchor_v, anchor_target_u)
    return target_u, target_v, np.sqrt(np.min(squared, axis=1))


def _basis(values: np.ndarray, knots: np.ndarray, control_count: int) -> np.ndarray:
    x = np.clip(np.asarray(values, np.float64).reshape(-1), 0.0, 1.0)
    return BSpline.design_matrix(x, knots, DEGREE, extrapolate=False).toarray()[:, :control_count]


def _basis_derivative(values: np.ndarray, knots: np.ndarray, control_count: int, order: int = 1) -> np.ndarray:
    x = np.clip(np.asarray(values, np.float64).reshape(-1), 0.0, 1.0)
    basis = BSpline(knots, np.eye(control_count, dtype=np.float64), DEGREE, axis=0, extrapolate=False)
    return np.asarray(basis.derivative(order)(x), np.float64)


def _basis_extrapolated(values: np.ndarray, knots: np.ndarray, control_count: int, order: int = 0) -> np.ndarray:
    x = np.asarray(values, np.float64).reshape(-1)
    if order == 0:
        return BSpline.design_matrix(x, knots, DEGREE, extrapolate=True).toarray()[:, :control_count]
    spline = BSpline(knots, np.eye(control_count, dtype=np.float64), DEGREE, axis=0, extrapolate=True)
    return np.asarray(spline.derivative(order)(x), np.float64)


def _evaluate_base_joint_spline(spec: dict[str, Any], u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
    controls = np.asarray(spec["control_points"], np.float64)
    ku = np.asarray(spec["u_knots"], np.float64)
    kv = np.asarray(spec["v_knots"], np.float64)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    shape = uu.shape
    bu = _basis(uu.reshape(-1), ku, controls.shape[0])
    bv = _basis(vv.reshape(-1), kv, controls.shape[1])
    points = np.einsum("ni,nj,nijc->nc", bu, bv, controls[None, :, :, :], optimize=True)
    return points.reshape((*shape, 2))


def _evaluate_base_joint_spline_du(spec: dict[str, Any], u: np.ndarray, v: np.ndarray) -> np.ndarray:
    controls = np.asarray(spec["control_points"], np.float64)
    ku = np.asarray(spec["u_knots"], np.float64)
    kv = np.asarray(spec["v_knots"], np.float64)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    bu = _basis_derivative(uu.reshape(-1), ku, controls.shape[0])
    bv = _basis(vv.reshape(-1), kv, controls.shape[1])
    points = np.einsum("ni,nj,ijc->nc", bu, bv, controls, optimize=True)
    return points.reshape((*uu.shape, 2))


def _evaluate_base_joint_spline_dv(spec: dict[str, Any], u: np.ndarray, v: np.ndarray) -> np.ndarray:
    controls = np.asarray(spec["control_points"], np.float64)
    ku = np.asarray(spec["u_knots"], np.float64)
    kv = np.asarray(spec["v_knots"], np.float64)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    bu = _basis(uu.reshape(-1), ku, controls.shape[0])
    bv = _basis_derivative(vv.reshape(-1), kv, controls.shape[1])
    points = np.einsum("ni,nj,ijc->nc", bu, bv, controls, optimize=True)
    return points.reshape((*uu.shape, 2))


def _evaluate_base_joint_spline_duu(spec: dict[str, Any], u: np.ndarray, v: np.ndarray) -> np.ndarray:
    controls = np.asarray(spec["control_points"], np.float64)
    ku = np.asarray(spec["u_knots"], np.float64)
    kv = np.asarray(spec["v_knots"], np.float64)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    bu = _basis_derivative(uu.reshape(-1), ku, controls.shape[0], 2)
    bv = _basis(vv.reshape(-1), kv, controls.shape[1])
    points = np.einsum("ni,nj,ijc->nc", bu, bv, controls, optimize=True)
    return points.reshape((*uu.shape, 2))


def _evaluate_base_joint_spline_duv(spec: dict[str, Any], u: np.ndarray, v: np.ndarray) -> np.ndarray:
    controls = np.asarray(spec["control_points"], np.float64)
    ku = np.asarray(spec["u_knots"], np.float64)
    kv = np.asarray(spec["v_knots"], np.float64)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    bu = _basis_derivative(uu.reshape(-1), ku, controls.shape[0])
    bv = _basis_derivative(vv.reshape(-1), kv, controls.shape[1])
    points = np.einsum("ni,nj,ijc->nc", bu, bv, controls, optimize=True)
    return points.reshape((*uu.shape, 2))


def _local_polyline_tangent(points: np.ndarray, point: np.ndarray) -> np.ndarray:
    line = np.asarray(points, np.float64).reshape(-1, 2)
    query = np.asarray(point, np.float64).reshape(2)
    segments = np.diff(line, axis=0)
    lengths_squared = np.sum(segments * segments, axis=1)
    valid = lengths_squared > 1e-12
    if not np.any(valid):
        return np.asarray([1.0, 0.0], np.float64)
    starts = line[:-1][valid]
    vectors = segments[valid]
    fractions = np.clip(np.sum((query - starts) * vectors, axis=1) / lengths_squared[valid], 0.0, 1.0)
    closest = starts + fractions[:, None] * vectors
    index = int(np.argmin(np.sum((closest - query) ** 2, axis=1)))
    return vectors[index] / np.sqrt(lengths_squared[valid][index])


def _continuous_color_run_support(
    mask: np.ndarray, point: np.ndarray, tangent: np.ndarray, stroke_width_px: float,
) -> dict[str, Any]:
    image = np.asarray(mask)
    center = np.asarray(point, np.float64).reshape(2)
    direction = np.asarray(tangent, np.float64).reshape(2)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    stroke = max(float(stroke_width_px), 1.0)
    offsets = stroke * np.asarray([-2.5, -1.8, 1.8, 2.5], np.float64)
    radius = max(1.25, 0.65 * stroke)
    hits: list[bool] = []
    distances: list[float] = []
    for offset in offsets:
        sample = center + offset * direction
        x, y = np.rint(sample).astype(int)
        search = int(math.ceil(radius))
        x0, x1 = max(0, x - search), min(image.shape[1], x + search + 1)
        y0, y1 = max(0, y - search), min(image.shape[0], y + search + 1)
        yy, xx = np.where(image[y0:y1, x0:x1] > 0)
        if not len(xx):
            hits.append(False)
            distances.append(float("inf"))
            continue
        distance = np.hypot(xx + x0 - sample[0], yy + y0 - sample[1])
        nearest = float(np.min(distance))
        hits.append(nearest <= radius)
        distances.append(nearest)
    negative = int(sum(hits[:2]))
    positive = int(sum(hits[2:]))
    return {
        "sample_count": len(hits), "supported_sample_count": int(sum(hits)),
        "negative_side_count": negative, "positive_side_count": positive,
        "continuous": negative >= 1 and positive >= 1 and sum(hits) >= 2,
        "support_fraction": float(np.mean(hits)),
        "nearest_distance_p95_px": float(np.percentile([value for value in distances if np.isfinite(value)], 95)) if any(np.isfinite(distances)) else None,
    }


def _nonuniform_second_difference(axis: np.ndarray) -> np.ndarray:
    values = np.asarray(axis, np.float64).reshape(-1)
    if len(values) < 3:
        return np.zeros((0, len(values)), np.float64)
    matrix = np.zeros((len(values) - 2, len(values)), np.float64)
    for index in range(1, len(values) - 1):
        left, right = values[index] - values[index - 1], values[index + 1] - values[index]
        total = left + right
        matrix[index - 1, index - 1] = 2.0 / (total * left)
        matrix[index - 1, index] = -2.0 / (left * right)
        matrix[index - 1, index + 1] = 2.0 / (total * right)
    return matrix


def _merge_parameter_samples(
    preferred_axes: tuple[np.ndarray, ...], additional_samples: tuple[np.ndarray, ...],
    tolerance: float = 1e-10,
) -> np.ndarray:
    preferred = [np.asarray(axis, np.float64).reshape(-1) for axis in preferred_axes]
    candidates = np.sort(np.concatenate((*preferred, *(np.asarray(axis, np.float64).reshape(-1) for axis in additional_samples))))
    merged: list[float] = []
    start = 0
    while start < len(candidates):
        end = start + 1
        while end < len(candidates) and candidates[end] - candidates[start] <= tolerance:
            end += 1
        center = float(np.mean(candidates[start:end]))
        selected = None
        for axis in preferred:
            matches = axis[np.abs(axis - center) <= tolerance]
            if len(matches):
                selected = float(matches[np.argmin(np.abs(matches - center))])
                break
        merged.append(center if selected is None else selected)
        start = end
    return np.asarray(merged, np.float64)


def _quadrature_weights(axis: np.ndarray) -> np.ndarray:
    values = np.asarray(axis, np.float64).reshape(-1)
    if len(values) < 2:
        return np.ones_like(values)
    delta = np.diff(values)
    if np.any(delta <= 0.0):
        raise ValueError("quadrature_axis_not_strictly_increasing")
    weights = np.empty_like(values)
    weights[0], weights[-1] = delta[0] * 0.5, delta[-1] * 0.5
    if len(values) > 2:
        weights[1:-1] = (delta[:-1] + delta[1:]) * 0.5
    return weights


def _local_quadratic_highpass(arc: np.ndarray, window: int = MERIDIAN_SMOOTH_WINDOW) -> np.ndarray:
    """Return a local quadratic residual operator using physical arc coordinates."""
    x = np.asarray(arc, np.float64).reshape(-1)
    count = len(x)
    width = min(int(window), count if count % 2 else count - 1)
    if count < 5 or width < 5:
        return np.zeros((count, count), np.float64)
    width = width if width % 2 else width - 1
    smoother = np.zeros((count, count), np.float64)
    half = width // 2
    for index in range(count):
        start = min(max(index - half, 0), count - width)
        selection = np.arange(start, start + width)
        local = x[selection] - x[index]
        scale = max(float(np.max(np.abs(local))), 1e-9)
        design = np.column_stack((np.ones(width), local / scale, (local / scale) ** 2))
        smoother[index, selection] = np.linalg.pinv(design)[0]
    return np.eye(count, dtype=np.float64) - smoother


def _directional_gradient_audit(
    objective, gradient, value: np.ndarray, *, direction_count: int = 8, step: float = 1e-6,
) -> dict[str, Any]:
    point = np.asarray(value, np.float64).reshape(-1)
    analytic = np.asarray(gradient(point), np.float64).reshape(-1)
    rng = np.random.default_rng(20261006)
    rows = []
    for _ in range(direction_count):
        direction = rng.normal(size=point.shape)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        finite = (float(objective(point + step * direction)) - float(objective(point - step * direction))) / (2.0 * step)
        exact = float(np.dot(analytic, direction))
        absolute = abs(finite - exact)
        relative = absolute / max(abs(finite), abs(exact), 1e-6)
        rows.append({"finite_difference": finite, "analytic": exact, "absolute_error": absolute, "relative_error": relative})
    return {
        "direction_count": len(rows), "maximum_relative_error": max(row["relative_error"] for row in rows),
        "maximum_absolute_error": max(row["absolute_error"] for row in rows),
        "near_zero_absolute_error": max((row["absolute_error"] for row in rows if max(abs(row["finite_difference"]), abs(row["analytic"])) < 1e-6), default=0.0),
        "passed": all(
            row["absolute_error"] <= 1e-6
            if max(abs(row["finite_difference"]), abs(row["analytic"])) < 1e-6
            else row["relative_error"] <= 1e-4
            for row in rows
        ),
        "directions": rows,
    }


def _adaptive_directional_difference_audit(
    finite_difference: Callable[[float], np.ndarray],
    analytic: np.ndarray,
    initial_step: float,
    *,
    relative_tolerance: float = 1e-4,
    absolute_tolerance: float = 1e-6,
    stability_tolerance: float = 1e-5,
    max_halvings: int = 6,
) -> dict[str, Any]:
    """Require a stable finite-difference sequence before trusting a derivative check."""
    exact = np.asarray(analytic, np.float64).reshape(-1)
    step = float(initial_step)
    if not np.isfinite(step) or step <= 0.0:
        return {"passed": False, "failure_class": "invalid_finite_difference_step", "steps": []}

    estimates: list[np.ndarray] = []
    step_records: list[dict[str, Any]] = []
    stable_pair_count = 0
    for refinement in range(int(max_halvings) + 1):
        current_step = step / (2.0 ** refinement)
        estimate = np.asarray(finite_difference(current_step), np.float64).reshape(-1)
        if estimate.shape != exact.shape or not np.all(np.isfinite(estimate)):
            return {
                "passed": False, "failure_class": "nonfinite_or_mismatched_finite_difference",
                "initial_step": step, "steps": step_records,
            }
        estimates.append(estimate)
        magnitude = max(float(np.linalg.norm(estimate)), float(np.linalg.norm(exact)))
        absolute_error = float(np.linalg.norm(estimate - exact))
        relative_error = absolute_error / max(float(np.linalg.norm(estimate)), float(np.linalg.norm(exact)), 1e-8)
        derivative_pass = (
            absolute_error <= absolute_tolerance
            if magnitude < 1e-6 else relative_error <= relative_tolerance
        )
        record: dict[str, Any] = {
            "step": current_step,
            "finite_difference_norm": float(np.linalg.norm(estimate)),
            "analytic_norm": float(np.linalg.norm(exact)),
            "absolute_error": absolute_error,
            "relative_error": relative_error,
            "near_zero": magnitude < 1e-6,
            "derivative_pass": derivative_pass,
        }
        if len(estimates) > 1:
            previous = estimates[-2]
            change = float(np.linalg.norm(estimate - previous))
            pair_magnitude = max(float(np.linalg.norm(estimate)), float(np.linalg.norm(previous)))
            pair_relative = change / max(float(np.linalg.norm(estimate)), float(np.linalg.norm(previous)), 1e-8)
            pair_stable = (
                change <= absolute_tolerance
                if pair_magnitude < 1e-6 else pair_relative <= stability_tolerance
            )
            stable_pair_count = stable_pair_count + 1 if pair_stable else 0
            record.update({
                "change_from_previous": change,
                "relative_change_from_previous": pair_relative,
                "stable_pair": pair_stable,
                "stable_pair_count": stable_pair_count,
            })
        step_records.append(record)

        if stable_pair_count >= 2:
            recent = estimates[-2:]
            recent_passes = []
            for candidate in recent:
                candidate_magnitude = max(float(np.linalg.norm(candidate)), float(np.linalg.norm(exact)))
                candidate_absolute = float(np.linalg.norm(candidate - exact))
                candidate_relative = candidate_absolute / max(
                    float(np.linalg.norm(candidate)), float(np.linalg.norm(exact)), 1e-8,
                )
                recent_passes.append(
                    candidate_absolute <= absolute_tolerance
                    if candidate_magnitude < 1e-6 else candidate_relative <= relative_tolerance
                )
            return {
                "passed": bool(all(recent_passes)),
                "failure_class": None if all(recent_passes) else "analytic_derivative_mismatch",
                "initial_step": step,
                "stable_after_refinements": refinement,
                "stable_pair_count": stable_pair_count,
                "finite_difference_norm": float(np.linalg.norm(estimate)),
                "analytic_norm": float(np.linalg.norm(exact)),
                "absolute_error": absolute_error,
                "relative_error": relative_error,
                "near_zero": magnitude < 1e-6,
                "steps": step_records,
            }

    return {
        "passed": False,
        "failure_class": "finite_difference_not_stable",
        "initial_step": step,
        "stable_pair_count": stable_pair_count,
        "steps": step_records,
    }


def _append_zero_augmented_jacobian(jacobian: np.ndarray) -> np.ndarray:
    rows = np.atleast_2d(np.asarray(jacobian, np.float64))
    return np.column_stack((rows, np.zeros((rows.shape[0], 1), np.float64)))


def _final_geometry_smoothness_cost_gradient(
    smooth_xy: np.ndarray, base_du: np.ndarray, base_dv: np.ndarray,
    base_duu: np.ndarray, base_duv: np.ndarray, horizontal_u_derivative: np.ndarray,
    horizontal_v_derivative: np.ndarray, basis_value: np.ndarray, basis_u: np.ndarray,
    basis_v: np.ndarray, sample_weights: np.ndarray, stroke_scale: float,
    tangent_reference: float, width_reference: float,
    smoothing_weight: float, highpass: np.ndarray, horizontal_highpass: np.ndarray,
    component_weights: dict[str, float] | None = None,
    *, return_component_gradients: bool = False,
    zones: dict[str, np.ndarray] | None = None,
    return_zoned_cross_column_metrics: bool = False,
) -> tuple[float, np.ndarray, dict[str, float]] | tuple[
    float, np.ndarray, dict[str, float], dict[str, np.ndarray],
    dict[tuple[str, str], tuple[float, np.ndarray]],
]:
    smooth_xy = np.asarray(smooth_xy, np.float64)
    base_du = np.asarray(base_du, np.float64)
    base_dv = np.asarray(base_dv, np.float64)
    base_duu = np.asarray(base_duu, np.float64)
    base_duv = np.asarray(base_duv, np.float64)
    hu = np.asarray(horizontal_u_derivative, np.float64)
    hv = np.asarray(horizontal_v_derivative, np.float64)
    b = np.asarray(basis_value, np.float64)
    bu = np.asarray(basis_u, np.float64)
    bv = np.asarray(basis_v, np.float64)
    weights = np.asarray(sample_weights, np.float64)
    tangent = base_du * hv[..., None] + base_dv
    width = base_du * hu[..., None]
    tangent_norm = np.sqrt(np.sum(tangent * tangent, axis=-1) + 1e-20)
    width_norm = np.sqrt(np.sum(width * width, axis=-1) + 1e-20)
    tangent_unit = tangent / tangent_norm[..., None]
    width_unit = width / width_norm[..., None]
    log_tangent_scale = np.log(tangent_norm / tangent_reference)
    log_width_scale = np.log(width_norm / width_reference)
    final_shear = np.sum(tangent_unit * width_unit, axis=-1)

    hp_operator = np.asarray(highpass, np.float64)
    if hp_operator.ndim == 2:
        hp_operator = np.broadcast_to(hp_operator, (smooth_xy.shape[0], *hp_operator.shape))
    hp_position = np.einsum("cij,cjd->cid", hp_operator, smooth_xy, optimize=True)
    hp_tangent = np.einsum("cij,cjd->cid", hp_operator, tangent_unit, optimize=True)
    hp_log_tangent = np.einsum("cij,cj->ci", hp_operator, log_tangent_scale, optimize=True)
    hp_log_width = np.einsum("cij,cj->ci", hp_operator, log_width_scale, optimize=True)
    hp_shear = np.einsum("cij,cj->ci", hp_operator, final_shear, optimize=True)
    weight_sum = max(float(np.sum(weights)), 1e-12)
    position_denominator = max(weight_sum * 2.0 * stroke_scale ** 2, 1e-8)
    vector_denominator = max(weight_sum * 2.0, 1e-8)
    scalar_denominator = weight_sum
    hp_position_cost = float(np.sum(weights[..., None] * hp_position ** 2) / position_denominator)
    hp_tangent_cost = float(np.sum(weights[..., None] * hp_tangent ** 2) / vector_denominator)
    hp_tangent_scale_cost = float(np.sum(weights * hp_log_tangent ** 2) / scalar_denominator)
    hp_width_scale_cost = float(np.sum(weights * hp_log_width ** 2) / scalar_denominator)
    hp_shear_cost = 0.5 * float(np.sum(weights * hp_shear ** 2) / scalar_denominator)

    hp_tangent_scale_u = horizontal_highpass @ log_tangent_scale
    hp_width_scale_u = horizontal_highpass @ log_width_scale
    hp_shear_u = horizontal_highpass @ final_shear
    horizontal_weights = weights
    horizontal_denominator = max(float(np.sum(horizontal_weights)), 1e-12)
    horizontal_tangent_cost = float(np.sum(horizontal_weights * hp_tangent_scale_u ** 2) / horizontal_denominator)
    horizontal_width_cost = float(np.sum(horizontal_weights * hp_width_scale_u ** 2) / horizontal_denominator)
    horizontal_shear_cost = 0.5 * float(np.sum(horizontal_weights * hp_shear_u ** 2) / horizontal_denominator)

    coefficients = {
        "tangent_high_frequency": 1.0,
        "longitudinal_scale_high_frequency": 1.0,
        "transverse_scale_high_frequency": 1.0,
        "final_shear_high_frequency": 1.0,
        "longitudinal_scale_across_columns": 1.0,
        "transverse_scale_across_columns": 1.0,
        "final_shear_across_columns": 1.0,
    }
    if component_weights:
        coefficients.update({key: float(value) for key, value in component_weights.items()})

    projected_tangent = np.einsum("cji,cjd->cid", hp_operator, weights[..., None] * hp_tangent, optimize=True)
    projected_log_tangent = np.einsum("cji,cj->ci", hp_operator, weights * hp_log_tangent, optimize=True)
    projected_log_width = np.einsum("cji,cj->ci", hp_operator, weights * hp_log_width, optimize=True)
    projected_shear = np.einsum("cji,cj->ci", hp_operator, weights * hp_shear, optimize=True)
    horizontal_tangent_gradient = horizontal_highpass.T @ (horizontal_weights * hp_tangent_scale_u) / horizontal_denominator
    horizontal_width_gradient = horizontal_highpass.T @ (horizontal_weights * hp_width_scale_u) / horizontal_denominator
    horizontal_shear_gradient = horizontal_highpass.T @ (horizontal_weights * hp_shear_u) / horizontal_denominator
    q_tangent_unit = 2.0 * projected_tangent / vector_denominator * coefficients["tangent_high_frequency"]
    q_width_unit = np.zeros_like(q_tangent_unit)
    q_log_tangent = (
        2.0 * projected_log_tangent / scalar_denominator * coefficients["longitudinal_scale_high_frequency"]
        + 2.0 * horizontal_tangent_gradient * coefficients["longitudinal_scale_across_columns"]
    )
    q_log_width = (
        2.0 * projected_log_width / scalar_denominator * coefficients["transverse_scale_high_frequency"]
        + 2.0 * horizontal_width_gradient * coefficients["transverse_scale_across_columns"]
    )
    q_shear = (
        projected_shear / scalar_denominator * coefficients["final_shear_high_frequency"]
        + horizontal_shear_gradient * coefficients["final_shear_across_columns"]
    )
    tangent_unit_projection = np.sum(tangent_unit * q_tangent_unit, axis=-1)
    width_unit_projection = np.sum(width_unit * q_width_unit, axis=-1)
    q_tangent = (q_tangent_unit - tangent_unit * tangent_unit_projection[..., None]) / tangent_norm[..., None]
    q_width = (q_width_unit - width_unit * width_unit_projection[..., None]) / width_norm[..., None]
    q_tangent += tangent_unit * (q_log_tangent / tangent_norm)[..., None]
    q_width += width_unit * (q_log_width / width_norm)[..., None]
    q_tangent += q_shear[..., None] * (width_unit - final_shear[..., None] * tangent_unit) / tangent_norm[..., None]
    q_width += q_shear[..., None] * (tangent_unit - final_shear[..., None] * width_unit) / width_norm[..., None]
    q_h = np.sum(q_tangent * (base_duu * hv[..., None] + base_duv), axis=-1)
    q_h += np.sum(q_width * (base_duu * hu[..., None]), axis=-1)
    q_hu = np.sum(q_width * base_du, axis=-1)
    q_hv = np.sum(q_tangent * base_du, axis=-1)
    smooth_gradient = np.einsum("cs,csf->f", q_h, b, optimize=True)
    smooth_gradient += np.einsum("cs,csf->f", q_hu, bu, optimize=True)
    smooth_gradient += np.einsum("cs,csf->f", q_hv, bv, optimize=True)
    components = {
        "position_high_frequency": hp_position_cost,
        "tangent_high_frequency": hp_tangent_cost,
        "longitudinal_scale_high_frequency": hp_tangent_scale_cost,
        "transverse_scale_high_frequency": hp_width_scale_cost,
        "final_shear_high_frequency": hp_shear_cost,
        "longitudinal_scale_across_columns": horizontal_tangent_cost,
        "transverse_scale_across_columns": horizontal_width_cost,
        "final_shear_across_columns": horizontal_shear_cost,
    }
    geometry_total = sum(
        components[key] * coefficients[key]
        for key in components if key != "position_high_frequency"
    )
    if not return_component_gradients:
        return smoothing_weight * float(geometry_total), smoothing_weight * smooth_gradient, components

    def map_component_gradient(
        tangent_unit_gradient: np.ndarray | None = None,
        log_tangent_gradient: np.ndarray | None = None,
        log_width_gradient: np.ndarray | None = None,
        shear_gradient: np.ndarray | None = None,
    ) -> np.ndarray:
        q_tangent_unit = np.zeros_like(tangent_unit) if tangent_unit_gradient is None else tangent_unit_gradient
        q_log_tangent = np.zeros_like(log_tangent_scale) if log_tangent_gradient is None else log_tangent_gradient
        q_log_width = np.zeros_like(log_width_scale) if log_width_gradient is None else log_width_gradient
        q_shear_component = np.zeros_like(final_shear) if shear_gradient is None else shear_gradient
        tangent_projection = np.sum(tangent_unit * q_tangent_unit, axis=-1)
        q_tangent = (q_tangent_unit - tangent_unit * tangent_projection[..., None]) / tangent_norm[..., None]
        q_width = np.zeros_like(width_unit)
        q_tangent += tangent_unit * (q_log_tangent / tangent_norm)[..., None]
        q_width += width_unit * (q_log_width / width_norm)[..., None]
        q_tangent += q_shear_component[..., None] * (width_unit - final_shear[..., None] * tangent_unit) / tangent_norm[..., None]
        q_width += q_shear_component[..., None] * (tangent_unit - final_shear[..., None] * width_unit) / width_norm[..., None]
        q_h = np.sum(q_tangent * (base_duu * hv[..., None] + base_duv), axis=-1)
        q_h += np.sum(q_width * (base_duu * hu[..., None]), axis=-1)
        q_hu = np.sum(q_width * base_du, axis=-1)
        q_hv = np.sum(q_tangent * base_du, axis=-1)
        result = np.einsum("cs,csf->f", q_h, b, optimize=True)
        result += np.einsum("cs,csf->f", q_hu, bu, optimize=True)
        result += np.einsum("cs,csf->f", q_hv, bv, optimize=True)
        return result

    component_gradients = {
        "tangent_high_frequency": map_component_gradient(
            tangent_unit_gradient=2.0 * projected_tangent / vector_denominator,
        ),
        "longitudinal_scale_high_frequency": map_component_gradient(
            log_tangent_gradient=2.0 * projected_log_tangent / scalar_denominator,
        ),
        "transverse_scale_high_frequency": map_component_gradient(
            log_width_gradient=2.0 * projected_log_width / scalar_denominator,
        ),
        "final_shear_high_frequency": map_component_gradient(
            shear_gradient=projected_shear / scalar_denominator,
        ),
        "longitudinal_scale_across_columns": map_component_gradient(
            log_tangent_gradient=2.0 * horizontal_tangent_gradient,
        ),
        "transverse_scale_across_columns": map_component_gradient(
            log_width_gradient=2.0 * horizontal_width_gradient,
        ),
        "final_shear_across_columns": map_component_gradient(
            shear_gradient=horizontal_shear_gradient,
        ),
    }
    position_projection = np.einsum("cji,cjd->cid", hp_operator, weights[..., None] * hp_position, optimize=True)
    position_h_gradient = np.sum(
        2.0 * position_projection / position_denominator * base_du,
        axis=-1,
    )
    component_gradients["position_high_frequency"] = np.einsum(
        "cs,csf->f", position_h_gradient, b, optimize=True,
    )
    zoned_cross_column_metrics: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    if return_zoned_cross_column_metrics and zones:
        across_columns = {
            "longitudinal_scale_across_columns": (hp_tangent_scale_u, "log_tangent_gradient"),
            "transverse_scale_across_columns": (hp_width_scale_u, "log_width_gradient"),
            "shear_across_columns": (hp_shear_u, "shear_gradient"),
        }
        for zone_name, raw_indices in zones.items():
            zone_mask = np.zeros(weights.shape[1], dtype=bool)
            zone_mask[np.asarray(raw_indices, np.int64)] = True
            zone_weights = horizontal_weights[:, zone_mask]
            denominator = max(float(np.sum(zone_weights)), 1e-12)
            for metric_name, (residual_values, gradient_kind) in across_columns.items():
                values = residual_values[:, zone_mask]
                metric = math.sqrt(max(float(np.sum(zone_weights * values ** 2) / denominator), 0.0))
                projected = np.zeros_like(residual_values)
                projected[:, zone_mask] = zone_weights * values / (denominator * max(metric, 1e-10))
                axis_gradient = horizontal_highpass.T @ projected
                if gradient_kind == "log_tangent_gradient":
                    gradient = map_component_gradient(log_tangent_gradient=axis_gradient)
                elif gradient_kind == "log_width_gradient":
                    gradient = map_component_gradient(log_width_gradient=axis_gradient)
                else:
                    gradient = map_component_gradient(shear_gradient=axis_gradient)
                zoned_cross_column_metrics[(zone_name, metric_name)] = (metric, gradient)
    if return_zoned_cross_column_metrics:
        return smoothing_weight * float(geometry_total), smoothing_weight * smooth_gradient, components, component_gradients, zoned_cross_column_metrics
    return smoothing_weight * float(geometry_total), smoothing_weight * smooth_gradient, components, component_gradients


def _local_curve_metric_values_gradients(
    base_du: np.ndarray, base_dv: np.ndarray, base_duu: np.ndarray, base_duv: np.ndarray,
    horizontal_u_derivative: np.ndarray, horizontal_v_derivative: np.ndarray,
    basis_value: np.ndarray, basis_u: np.ndarray, basis_v: np.ndarray,
    highpass: np.ndarray, tangent_reference: float, width_reference: float,
    zones: dict[str, np.ndarray],
) -> dict[str, dict[str, tuple[float, np.ndarray]]]:
    """Local tangent, longitudinal/transverse scale, and shear metrics with analytic gradients."""
    du = np.asarray(base_du, np.float64)
    dv = np.asarray(base_dv, np.float64)
    duu = np.asarray(base_duu, np.float64)
    duv = np.asarray(base_duv, np.float64)
    hu = np.asarray(horizontal_u_derivative, np.float64).reshape(-1)
    hv = np.asarray(horizontal_v_derivative, np.float64).reshape(-1)
    b = np.asarray(basis_value, np.float64)
    bu = np.asarray(basis_u, np.float64)
    bv = np.asarray(basis_v, np.float64)
    operator = np.asarray(highpass, np.float64)

    tangent = du * hv[:, None] + dv
    width = du * hu[:, None]
    tangent_norm = np.maximum(np.linalg.norm(tangent, axis=1), 1e-10)
    width_norm = np.maximum(np.linalg.norm(width, axis=1), 1e-10)
    tangent_unit = tangent / tangent_norm[:, None]
    width_unit = width / width_norm[:, None]
    shear = np.sum(tangent_unit * width_unit, axis=1)
    hp_tangent = operator @ tangent_unit
    hp_log_scale = operator @ np.log(tangent_norm / max(float(tangent_reference), 1e-10))
    hp_log_width = operator @ np.log(width_norm / max(float(width_reference), 1e-10))
    hp_shear = operator @ shear
    residual_epsilon = 1e-6
    hp_tangent_norm_smooth = np.sqrt(np.sum(hp_tangent ** 2, axis=1) + residual_epsilon ** 2)
    hp_tangent_norm = hp_tangent_norm_smooth - residual_epsilon
    metric_series = {
        "turning_jitter_lp12_deg": np.degrees(np.arctan(hp_tangent_norm)),
        "log_scale_jitter_p95": np.sqrt(hp_log_scale ** 2 + residual_epsilon ** 2) - residual_epsilon,
        "transverse_scale_jitter_p95": np.sqrt(hp_log_width ** 2 + residual_epsilon ** 2) - residual_epsilon,
        "shear_jitter_p95": np.sqrt(hp_shear ** 2 + residual_epsilon ** 2) - residual_epsilon,
    }

    def smooth_upper_metric(values: np.ndarray, indices: np.ndarray, order: int = 12) -> tuple[float, np.ndarray]:
        selected = np.maximum(np.asarray(values, np.float64)[indices], 0.0)
        scale = max(float(np.max(selected, initial=0.0)), 1e-12)
        normalized = np.maximum(selected / scale, 0.0)
        norm = float(np.mean(normalized ** order) ** (1.0 / order))
        value = scale * norm
        weights = np.zeros(len(values), np.float64)
        if norm > 1e-12:
            weights[indices] = normalized ** (order - 1) / (len(indices) * norm ** (order - 1))
        return value, weights

    results: dict[str, dict[str, tuple[float, np.ndarray]]] = {}
    for zone_name, raw_indices in zones.items():
        indices = np.asarray(raw_indices, np.int64).reshape(-1)
        if not len(indices):
            continue
        rows: dict[str, tuple[float, np.ndarray]] = {}
        for metric_name, values in metric_series.items():
            metric, selected_weights = smooth_upper_metric(values, indices)
            q_tangent_unit = np.zeros_like(tangent_unit)
            q_log_tangent = np.zeros(len(tangent_norm), np.float64)
            q_log_width = np.zeros(len(width_norm), np.float64)
            q_shear = np.zeros(len(tangent_norm), np.float64)
            if metric_name == "turning_jitter_lp12_deg":
                q_highpass = (
                    selected_weights * (180.0 / np.pi)
                    / (hp_tangent_norm_smooth * (1.0 + hp_tangent_norm ** 2))
                )[:, None] * hp_tangent
                q_tangent_unit = operator.T @ q_highpass
            elif metric_name == "log_scale_jitter_p95":
                q_highpass = selected_weights * hp_log_scale / np.sqrt(hp_log_scale ** 2 + residual_epsilon ** 2)
                q_log_tangent = operator.T @ q_highpass
            elif metric_name == "transverse_scale_jitter_p95":
                q_highpass = selected_weights * hp_log_width / np.sqrt(hp_log_width ** 2 + residual_epsilon ** 2)
                q_log_width = operator.T @ q_highpass
            else:
                q_highpass = selected_weights * hp_shear / np.sqrt(hp_shear ** 2 + residual_epsilon ** 2)
                q_shear = operator.T @ q_highpass

            tangent_projection = np.sum(tangent_unit * q_tangent_unit, axis=1)
            q_tangent = (q_tangent_unit - tangent_unit * tangent_projection[:, None]) / tangent_norm[:, None]
            q_tangent += tangent_unit * (q_log_tangent / tangent_norm)[:, None]
            q_tangent += q_shear[:, None] * (width_unit - shear[:, None] * tangent_unit) / tangent_norm[:, None]
            q_width = width_unit * (q_log_width / width_norm)[:, None]
            q_width += q_shear[:, None] * (tangent_unit - shear[:, None] * width_unit) / width_norm[:, None]
            q_h = np.sum(q_tangent * (duu * hv[:, None] + duv), axis=1)
            q_h += np.sum(q_width * (duu * hu[:, None]), axis=1)
            q_hu = np.sum(q_width * du, axis=1)
            q_hv = np.sum(q_tangent * du, axis=1)
            gradient = (
                b.T @ q_h + bu.T @ q_hu + bv.T @ q_hv
            )
            constraint_name = {
                "turning_jitter_lp12_deg": "turning_jitter_lp12_deg",
                "log_scale_jitter_p95": "log_scale_jitter_lp12",
                "transverse_scale_jitter_p95": "transverse_scale_jitter_lp12",
                "shear_jitter_p95": "shear_jitter_lp12",
            }[metric_name]
            rows[constraint_name] = (metric, gradient)
        results[zone_name] = rows
    return results


def _highpass_matrix(sample_count: int = MERIDIAN_SMOOTH_SAMPLE_COUNT) -> np.ndarray:
    window = min(MERIDIAN_SMOOTH_WINDOW, sample_count if sample_count % 2 else sample_count - 1)
    if window < 5:
        return np.zeros((sample_count, sample_count), np.float64)
    smoother = savgol_filter(np.eye(sample_count, dtype=np.float64), window, 2, axis=0, mode="interp")
    return np.eye(sample_count, dtype=np.float64) - smoother


def _uniform_arc_v(spec: dict[str, Any], u: float, sample_count: int = MERIDIAN_SMOOTH_SAMPLE_COUNT) -> np.ndarray:
    probe_v = np.linspace(0.0, 1.0, 2049, dtype=np.float64)
    points = _evaluate_base_joint_spline(spec, np.full_like(probe_v, u), probe_v).astype(np.float64)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    if arc[-1] <= 1e-8:
        return np.linspace(0.0, 1.0, sample_count, dtype=np.float64)
    return np.interp(np.linspace(0.0, arc[-1], sample_count), arc, probe_v)


def _evaluate_horizontal_warp(warp: dict[str, Any], u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
    controls = np.asarray(warp["control_points"], np.float64)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    bu = _basis(uu.reshape(-1), np.asarray(warp["u_knots"], np.float64), controls.shape[0])
    bv = _basis(vv.reshape(-1), np.asarray(warp["v_knots"], np.float64), controls.shape[1])
    values = np.einsum("ni,nj,ij->n", bu, bv, controls, optimize=True)
    return values.reshape(uu.shape)


def _evaluate_horizontal_warp_du(warp: dict[str, Any], u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
    controls = np.asarray(warp["control_points"], np.float64)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    bu = _basis_derivative(uu.reshape(-1), np.asarray(warp["u_knots"], np.float64), controls.shape[0])
    bv = _basis(vv.reshape(-1), np.asarray(warp["v_knots"], np.float64), controls.shape[1])
    values = np.einsum("ni,nj,ij->n", bu, bv, controls, optimize=True)
    return values.reshape(uu.shape)


def _evaluate_horizontal_warp_dv(warp: dict[str, Any], u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
    controls = np.asarray(warp["control_points"], np.float64)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    bu = _basis(uu.reshape(-1), np.asarray(warp["u_knots"], np.float64), controls.shape[0])
    bv = _basis_derivative(vv.reshape(-1), np.asarray(warp["v_knots"], np.float64), controls.shape[1])
    values = np.einsum("ni,nj,ij->n", bu, bv, controls, optimize=True)
    return values.reshape(uu.shape)


def _refine_warp_control_net(
    warp: dict[str, Any], target_shape: tuple[int, int],
    maximum_shape: tuple[int, int] | None = None,
    maximum_knots: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Insert knots without changing the represented map, adding at most two per axis."""
    controls = np.asarray(warp["control_points"], np.float64)
    knots_u = np.asarray(warp["u_knots"], np.float64)
    knots_v = np.asarray(warp["v_knots"], np.float64)
    final_shape = target_shape if maximum_shape is None else maximum_shape

    def insert_axis(values: np.ndarray, knots: np.ndarray, axis: int, target: int, maximum: int):
        target = min(int(target), values.shape[axis] + 2)
        maximum = max(int(maximum), target)
        moved = np.moveaxis(np.asarray(values, np.float64), axis, 0)
        knots = np.asarray(knots, np.float64).copy()
        if maximum_knots is not None:
            canonical = np.unique(np.asarray(maximum_knots[axis], np.float64))
            nearest = np.argmin(np.abs(knots[:, None] - canonical[None, :]), axis=1)
            canonical_values = canonical[nearest]
            snap = np.abs(knots - canonical_values) <= 2e-7
            knots[snap] = canonical_values[snap]
        spline = BSpline(knots, moved, DEGREE, axis=0, extrapolate=False)
        target_nodes = (
            np.unique(np.asarray(maximum_knots[axis], np.float64))[1:-1]
            if maximum_knots is not None
            else np.unique(_open_knots(maximum))[1:-1] if maximum_shape is not None
            else None
        )
        transition_priority = []
        if axis == 1 and maximum_knots is not None:
            boundaries = tuple(high for _, _, high in MERIDIAN_ROUGHNESS_ZONES[:-1])
            half = 0.5 * MERIDIAN_ROUGHNESS_TRANSITION_WIDTH
            full = MERIDIAN_ROUGHNESS_TRANSITION_WIDTH
            transition_priority = [
                boundaries[0] - half, boundaries[-1] - half,
                boundaries[0] + half, boundaries[-1] + half,
                boundaries[0] - full, boundaries[-1] - full,
                boundaries[0] + full, boundaries[-1] + full,
            ]
        while values.shape[axis] < target:
            unique = np.unique(knots)
            spans = [(float(right - left), float(left), float(right))
                     for left, right in zip(unique[:-1], unique[1:]) if right - left > 1e-8]
            if not spans:
                raise ValueError("meridian_warp_no_insertable_knot_span")
            preferred = next((
                float(node) for node in transition_priority
                if target_nodes is not None
                and np.min(np.abs(target_nodes - node)) <= 1e-10
                and np.min(np.abs(unique - node)) > 1e-10
                and any(left + 1e-12 < node < right - 1e-12 for _, left, right in spans)
            ), None)
            if preferred is not None:
                location = preferred
            elif target_nodes is None:
                _, left, right = max(spans, key=lambda row: (row[0], -row[1]))
                location = 0.5 * (left + right)
            else:
                present = np.asarray(unique, np.float64)
                candidates = [
                    (width, left, right, float(node))
                    for width, left, right in spans
                    for node in target_nodes
                    if left + 1e-12 < node < right - 1e-12
                    and np.min(np.abs(present - node)) > 1e-10
                ]
                if not candidates:
                    raise ValueError("meridian_warp_nested_refinement_nodes_exhausted")
                _, left, right, location = min(
                    candidates,
                    key=lambda row: (-row[0], abs(row[3] - 0.5 * (row[1] + row[2])), row[3]),
                )
            spline = spline.insert_knot(location)
            moved, knots = np.asarray(spline.c, np.float64), np.asarray(spline.t, np.float64)
            values = np.moveaxis(moved, 0, axis)
        return values, knots

    controls, knots_u = insert_axis(controls, knots_u, 0, target_shape[0], final_shape[0])
    controls, knots_v = insert_axis(controls, knots_v, 1, target_shape[1], final_shape[1])
    return {"degree": DEGREE, "u_knots": knots_u, "v_knots": knots_v, "control_points": controls}


def _knot_span_probes(knots: np.ndarray, subdivisions: int = 3) -> np.ndarray:
    breaks = np.unique(np.asarray(knots, np.float64))
    pieces = [np.linspace(left, right, subdivisions + 1)[:-1] for left, right in zip(breaks[:-1], breaks[1:]) if right > left]
    return np.concatenate((*pieces, breaks[-1:])) if pieces else breaks


def _internal_support_gaps(support_v: np.ndarray) -> list[tuple[float, float]]:
    values = np.unique(np.asarray(support_v, np.float64).reshape(-1))
    if len(values) < 3:
        return []
    spacings = np.diff(values)
    typical = float(np.median(spacings[spacings > 1e-8]))
    threshold = max(5.0 * typical, 0.04)
    return [
        (float(values[index]), float(values[index + 1]))
        for index, spacing in enumerate(spacings)
        if spacing > threshold and index > 0 and index + 2 < len(values)
    ]


def _build_gap_interpolation_targets(
    records: list[dict[str, Any]], axis_u: np.ndarray, smoothing_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    by_column = {int(item["col"]): item for item in records}
    target_u: list[np.ndarray] = []
    target_v: list[np.ndarray] = []
    target_scale: list[np.ndarray] = []
    target_column: list[np.ndarray] = []
    diagnostics = []
    for item in records:
        col = int(item["col"])
        gaps = _internal_support_gaps(item["sample_v"])
        if not gaps:
            continue
        for low, high in gaps:
            query_v = smoothing_v[col][(smoothing_v[col] >= low) & (smoothing_v[col] <= high)]
            selected = []
            for side in (-1, 1):
                candidates = [
                    by_column[index]
                    for index in sorted(by_column, key=lambda value: abs(value - col))
                    if (index - col) * side > 0
                ]
                accepted = []
                for neighbor in candidates:
                    count = int(neighbor["sample_count"])
                    order = np.argsort(np.asarray(neighbor["sample_v"], np.float64))
                    sample_v = np.asarray(neighbor["sample_v"], np.float64)[order]
                    sample_u = np.asarray(neighbor["target_u"], np.float64)[:count][order]
                    supported = (query_v >= sample_v[0]) & (query_v <= sample_v[-1])
                    for gap_low, gap_high in _internal_support_gaps(sample_v):
                        supported &= ~((query_v >= gap_low) & (query_v <= gap_high))
                    if np.all(supported):
                        accepted.append((int(neighbor["col"]), sample_v, sample_u))
                    if len(accepted) == 2:
                        break
                selected.extend(accepted)
            neighbor_cols = sorted({entry[0] for entry in selected})
            status = "missing_two_sided_neighbor"
            degree = 0
            if len(neighbor_cols) >= 2 and any(value < col for value in neighbor_cols) and any(value > col for value in neighbor_cols) and len(query_v):
                sample_values = np.asarray([
                    np.interp(query_v, sample_v, sample_u)
                    for _, sample_v, sample_u in selected
                ], np.float64)
                neighbor_u = np.asarray([axis_u[index] for index, _, _ in selected], np.float64)
                degree = min(3, len(neighbor_u) - 1)
                estimate = np.empty(len(query_v), np.float64)
                for sample_index in range(len(query_v)):
                    coefficients = np.polynomial.polynomial.polyfit(neighbor_u, sample_values[:, sample_index], degree)
                    estimate[sample_index] = np.polynomial.polynomial.polyval(axis_u[col], coefficients)
                span = float(np.max(neighbor_u) - np.min(neighbor_u))
                target_u.append(estimate)
                target_v.append(query_v)
                target_scale.append(np.full(len(query_v), span, np.float64))
                target_column.append(np.full(len(query_v), float(axis_u[col]), np.float64))
                status = "two_sided_neighbor_polynomial_interpolation"
            diagnostics.append({
                "track_id": item["track_id"], "col": col, "v_interval": [low, high],
                "neighbor_columns": neighbor_cols, "interpolation_degree": degree,
                "sample_count": len(query_v) if status == "two_sided_neighbor_polynomial_interpolation" else 0,
                "status": status,
            })
    if not target_v:
        empty = np.empty(0, np.float64)
        return empty, empty, empty, np.empty(0, np.int32), diagnostics
    return (
        np.concatenate(target_column).astype(np.float64), np.concatenate(target_v),
        np.concatenate(target_u), np.concatenate(target_scale), diagnostics,
    )


def _polyline_crossings(a: np.ndarray, b: np.ndarray, tolerance_px: float) -> list[dict[str, Any]]:
    """Return unique finite-segment intersections, collapsing duplicate vertex hits."""
    first = np.asarray(a, np.float64).reshape(-1, 2)
    second = np.asarray(b, np.float64).reshape(-1, 2)
    if min(len(first), len(second)) < 2:
        return []
    da, db = np.diff(first, axis=0), np.diff(second, axis=0)
    arc_a = np.concatenate(([0.0], np.cumsum(np.linalg.norm(da, axis=1))))
    arc_b = np.concatenate(([0.0], np.cumsum(np.linalg.norm(db, axis=1))))
    found: list[dict[str, Any]] = []
    lengths_a = np.linalg.norm(da, axis=1)
    lengths_b = np.linalg.norm(db, axis=1)
    for i, (p, r) in enumerate(zip(first[:-1], da)):
        denominator = r[0] * db[:, 1] - r[1] * db[:, 0]
        valid_denominator = np.abs(denominator) > 1e-9
        delta = second[:-1] - p
        numerator_a = delta[:, 0] * db[:, 1] - delta[:, 1] * db[:, 0]
        numerator_b = delta[:, 0] * r[1] - delta[:, 1] * r[0]
        ta = np.divide(numerator_a, denominator, out=np.full_like(denominator, np.inf), where=valid_denominator)
        tb = np.divide(numerator_b, denominator, out=np.full_like(denominator, np.inf), where=valid_denominator)
        indices = np.flatnonzero(valid_denominator & (ta >= -1e-7) & (ta <= 1.0000001) & (tb >= -1e-7) & (tb <= 1.0000001))
        for j in indices:
            along_a, along_b = float(np.clip(ta[j], 0.0, 1.0)), float(np.clip(tb[j], 0.0, 1.0))
            point = p + along_a * r
            if not any(np.linalg.norm(point - old["xy"]) <= tolerance_px for old in found):
                found.append({
                    "xy": point, "arc_a": float(arc_a[i] + along_a * lengths_a[i]),
                    "arc_b": float(arc_b[j] + along_b * lengths_b[j]),
                })
    return found


def _meridian_roughness(
    spec: dict[str, Any], u: float, low: float, high: float,
    sample_count: int = MERIDIAN_SMOOTH_SAMPLE_COUNT,
) -> dict[str, Any]:
    sample_count = max(int(sample_count), 9)
    warp = spec.get("horizontal_warp")
    base = {key: value for key, value in spec.items() if key != "horizontal_warp"}
    v = _uniform_arc_v(base, 0.5, sample_count)
    zone_mask = (v >= float(low)) & (v <= float(high))
    if np.count_nonzero(zone_mask) < 3:
        zone_mask[np.argsort(np.abs(v - 0.5 * (low + high)))[:3]] = True
    u_values = np.full_like(v, u)
    if isinstance(warp, dict):
        mapped_u = _evaluate_horizontal_warp(warp, u_values, v)
        horizontal_scale = _evaluate_horizontal_warp_du(warp, u_values, v)
        horizontal_dv = _evaluate_horizontal_warp_dv(warp, u_values, v)
    else:
        mapped_u = u_values
        horizontal_scale = np.ones_like(v)
        horizontal_dv = np.zeros_like(v)
    points = _evaluate_base_joint_spline(base, mapped_u, v).astype(np.float64)
    base_du = _evaluate_base_joint_spline_du(base, mapped_u, v).astype(np.float64)
    base_dv = _evaluate_base_joint_spline_dv(base, mapped_u, v).astype(np.float64)
    tangent_v = base_du * horizontal_dv[:, None] + base_dv
    tangent_u = base_du * horizontal_scale[:, None]
    longitudinal_scale = np.maximum(np.linalg.norm(tangent_v, axis=1), 1e-8)
    tangent_v_unit = tangent_v / longitudinal_scale[:, None]
    tangent_u_unit = tangent_u / np.maximum(np.linalg.norm(tangent_u, axis=1)[:, None], 1e-8)
    final_shear = np.sum(tangent_v_unit * tangent_u_unit, axis=1)
    baseline_points = _evaluate_base_joint_spline(base, np.full_like(v, u), v).astype(np.float64)
    baseline_arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(baseline_points, axis=0), axis=1))))
    operator = _local_quadratic_highpass(
        baseline_arc,
        window=min(MERIDIAN_SMOOTH_WINDOW, sample_count if sample_count % 2 else sample_count - 1),
    )
    hp_tangent = operator @ tangent_v_unit
    hp_log_scale = operator @ np.log(longitudinal_scale)
    hp_shear = operator @ final_shear
    tangent_jitter = np.arctan(np.linalg.norm(hp_tangent, axis=1))

    return {
        "sample_count": sample_count,
        "highpass_window": min(MERIDIAN_SMOOTH_WINDOW, sample_count if sample_count % 2 else sample_count - 1),
        "turning_jitter_p95_deg": float(np.percentile(np.degrees(tangent_jitter[zone_mask]), 95)),
        "turning_jitter_units": "degrees_local_quadratic_tangent_residual",
        "log_scale_jitter_p95": float(np.percentile(np.abs(hp_log_scale[zone_mask]), 95)),
        "shear_jitter_p95": float(np.percentile(np.abs(hp_shear[zone_mask]), 95)),
        "shear_abs_p95": float(np.percentile(np.abs(final_shear[zone_mask]), 95)),
        "turning_sampling": "shared_parameter_v_with_local_quadratic_fit_in_image_arc_length",
        "scale_sampling": "analytic_final_longitudinal_derivative_shared_v_local_arc_fit",
        "shear_sampling": "analytic_final_uv_tangent_dot_shared_v_local_arc_fit",
    }


def evaluate_joint_spline(spec: dict[str, Any], u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
    warp = spec.get("horizontal_warp")
    if not isinstance(warp, dict):
        return _evaluate_base_joint_spline(spec, u, v)
    uu, vv = np.broadcast_arrays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    source_u = _evaluate_horizontal_warp(warp, uu, vv)
    return _evaluate_base_joint_spline(spec, source_u, vv)


def _minimum_crossing_relaxation_for_monotonicity(
    derivative_basis: np.ndarray,
    derivative_fixed: np.ndarray,
    derivative_minimum: np.ndarray,
    crossing_basis: np.ndarray,
    crossing_fixed: np.ndarray,
    crossing_target: np.ndarray,
    crossing_pixel_scale: np.ndarray,
) -> dict[str, Any]:
    """Find an L1 witness showing how much hard crossings must move to restore monotonicity."""
    control_count = int(derivative_basis.shape[1])
    crossing_count = int(len(crossing_target))
    if not crossing_count:
        return {"status": "no_hard_crossings", "conflicts": []}

    slack_identity = eye(crossing_count, format="csr", dtype=np.float64)
    empty_monotone_slack = csr_matrix((len(derivative_fixed), crossing_count), dtype=np.float64)
    monotone = hstack((-csr_matrix(derivative_basis), empty_monotone_slack), format="csr")
    positive_error = hstack((csr_matrix(crossing_basis), -slack_identity), format="csr")
    negative_error = hstack((-csr_matrix(crossing_basis), -slack_identity), format="csr")
    constraints = vstack((monotone, positive_error, negative_error), format="csr")
    bounds = np.concatenate((
        derivative_fixed - derivative_minimum,
        crossing_target - crossing_fixed,
        crossing_fixed - crossing_target,
    ))
    scale = np.maximum(np.asarray(crossing_pixel_scale, np.float64), 1e-8)
    result = linprog(
        np.concatenate((np.zeros(control_count, np.float64), scale)),
        A_ub=constraints, b_ub=bounds,
        bounds=[(None, None)] * control_count + [(0.0, None)] * crossing_count,
        method="highs",
    )
    if not result.success:
        return {"status": "witness_solver_failed", "solver_message": str(result.message), "conflicts": []}

    parameters = np.asarray(result.x[:control_count], np.float64)
    residual_u = np.asarray(crossing_basis @ parameters + crossing_fixed - crossing_target, np.float64)
    residual_px = residual_u * scale
    slack_px = np.asarray(result.x[control_count:], np.float64) * scale
    active = np.flatnonzero(slack_px > 0.01)
    inactive = np.flatnonzero(slack_px <= 0.01)
    derivative_values = derivative_fixed + derivative_basis @ parameters
    return {
        "status": "minimum_l1_relaxation_witness",
        "interpretation": "diagnostic_only; does not relax candidate hard constraints; witness may be non-unique",
        "minimum_total_crossing_shift_px": float(np.sum(slack_px)),
        "maximum_crossing_shift_px": float(np.max(slack_px)) if len(slack_px) else 0.0,
        "active_conflict_count": int(len(active)),
        "maximum_remaining_crossing_shift_px": float(np.max(np.abs(residual_px[inactive]))) if len(inactive) else 0.0,
        "minimum_monotone_derivative": float(np.min(derivative_values)) if len(derivative_values) else None,
        "required_monotone_derivative": float(np.min(derivative_minimum)) if len(derivative_minimum) else None,
        "conflicts": [
            {
                "index": int(index),
                "required_target_shift_u": float(residual_u[index]),
                "required_target_shift_px": float(residual_px[index]),
                "absolute_shift_px": float(slack_px[index]),
            }
            for index in active
        ],
    }


def fit_meridian_correspondence(
    chart: dict[str, Any], extracted: dict[str, Any], rgb: np.ndarray, stroke_width_px: float,
    *, gradient_audit: bool = False, _control_seed: dict[str, Any] | None = None,
    _maximum_knots: tuple[np.ndarray, np.ndarray] | None = None,
    _refinement_attempt: int = 0,
    _geometry_component_reference: dict[str, float] | None = None,
    _refinement_limit_shape: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit a monotone shared U remap while keeping every latitude as the same curve."""
    base = chart.get("joint_spline")
    us = np.asarray(chart.get("parameter_u", []), np.float64)
    vs = np.asarray(chart.get("parameter_v", []), np.float64)
    if not isinstance(base, dict) or len(us) < 4 or len(vs) < 4:
        return chart, {"ok": False, "reason": "meridian_warp_base_geometry_unavailable"}
    refinement_limit_shape = MERIDIAN_WARP_MAX_SHAPE if _refinement_limit_shape is None else tuple(
        min(int(_refinement_limit_shape[index]), int(MERIDIAN_WARP_MAX_SHAPE[index]))
        for index in range(2)
    )
    maximum_knots = _maximum_knots or _meridian_correspondence_maximum_knots(MERIDIAN_WARP_MAX_SHAPE)
    base = {key: value for key, value in base.items() if key != "horizontal_warp"}
    source_to_col = {int(key): int(value) for key, value in chart.get("source_to_surface_column", {}).items()}
    latitude_rows = {}
    identity = chart.get("latitude_identity_diagnostics", base.get("latitude_identity_diagnostics", []))
    for item in identity:
        if item.get("status") == "matched" and item.get("row") is not None:
            latitude_rows[int(item["source_track"])] = int(item["row"])
    if not latitude_rows:
        latitude_rows = {index: index for index in range(min(len(vs), len(extracted.get("tracks", {}).get("latitude", []))))}
    latitude_tracks = extracted.get("tracks", {}).get("latitude", [])
    masks = __import__(__package__ + ".extract", fromlist=["_color_masks"])._color_masks(rgb)
    meridian_mask = masks["meridian"]
    weak_masks = __import__(__package__ + ".extract", fromlist=["_candidate_color_masks"])._candidate_color_masks(rgb)
    latitude_mask = masks["latitude"]

    records: list[dict[str, Any]] = []
    correspondence_diagnostics: list[dict[str, Any]] = []
    crossing_tolerance = max(0.75, float(stroke_width_px) * 0.4)

    prepared: list[dict[str, Any]] = []
    for source_index, track in enumerate(extracted.get("tracks", {}).get("meridian", [])):
        col = source_to_col.get(source_index)
        if col is None or not 0 <= col < len(us):
            continue
        raw = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
        if len(raw) < 8:
            continue
        points, point_arc = _sample_track_with_arc(raw, maximum=100)
        arc_raw = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))))
        anchors_by_row: dict[int, dict[str, Any]] = {}
        crossing_notes = []
        for source_latitude, row in latitude_rows.items():
            if not 0 <= source_latitude < len(latitude_tracks) or not 0 <= row < len(vs):
                continue
            latitude = np.asarray(latitude_tracks[source_latitude].get("polyline", []), np.float64).reshape(-1, 2)
            hits = _polyline_crossings(raw, latitude, crossing_tolerance)
            if len(hits) != 1:
                crossing_notes.append({"row": row, "latitude_id": latitude_tracks[source_latitude].get("id"), "status": "ambiguous" if len(hits) > 1 else "missing", "candidate_count": len(hits)})
                continue
            hit = hits[0]
            anchors_by_row[row] = {"arc": hit["arc_a"], "v": float(vs[row]), "xy": hit["xy"], "latitude_id": latitude_tracks[source_latitude].get("id"), "row": row, "source_latitude": source_latitude}
        track_id = str(track.get("id", f"m{source_index:02d}"))
        if len(anchors_by_row) < 2:
            correspondence_diagnostics.append({"track_id": track_id, "source_index": source_index, "col": col, "status": "insufficient_unique_crossings", "rows": crossing_notes})
            continue
        known_rows = sorted(anchors_by_row)
        for row in range(len(vs)):
            if row in anchors_by_row:
                continue
            lower = max((known for known in known_rows if known < row), default=None)
            upper = min((known for known in known_rows if known > row), default=None)
            if lower is not None and upper is not None:
                latitude_id = chart["latitudes"][row].get("id") if row < len(chart.get("latitudes", [])) else None
                crossing_notes.append({"row": row, "status": "interpolated_between_unique_crossings", "bracket_rows": [lower, upper], "latitude_id": latitude_id})
            else:
                crossing_notes.append({"row": row, "status": "unverified_no_two_sided_support"})
        anchors = [anchors_by_row[row] for row in known_rows]
        anchor_arc = np.asarray([item["arc"] for item in anchors], np.float64)
        anchor_v = np.asarray([item["v"] for item in anchors], np.float64)
        oriented_point_arc = point_arc
        if np.all(np.diff(anchor_arc) < 0):
            anchor_arc = arc_raw[-1] - anchor_arc
            oriented_point_arc = arc_raw[-1] - point_arc
            for item in anchors:
                item["arc"] = float(arc_raw[-1] - item["arc"])
        if np.any(np.diff(anchor_arc) <= max(0.25, stroke_width_px * 0.2)) or np.any(np.diff(anchor_v) <= 0):
            crossing_notes.append({"status": "row_order_conflict", "rows": [int(item["row"]) for item in anchors]})
            correspondence_diagnostics.append({"track_id": track_id, "source_index": source_index, "col": col, "status": "row_order_conflict", "anchors": [{"row": item["row"], "latitude_id": item["latitude_id"]} for item in anchors], "notes": crossing_notes})
            continue
        all_anchor_points = np.asarray([item["xy"] for item in anchors], np.float64)
        all_anchor_v = np.asarray([item["v"] for item in anchors], np.float64)
        all_anchor_target_u, _ = _project_points_to_spline_u(
            base, all_anchor_points, all_anchor_v, np.zeros(len(anchors)), np.ones(len(anchors)),
        )
        source_latitude_tracks = extracted.get("tracks", {}).get("latitude", [])
        supported_anchors: list[dict[str, Any]] = []
        for anchor, target in zip(anchors, all_anchor_target_u):
            anchor["target_u"] = float(target)
            anchor_xy = np.asarray(anchor["xy"], np.float64)
            source_latitude = int(anchor["source_latitude"])
            latitude_track = source_latitude_tracks[source_latitude]
            meridian_tangent = _local_polyline_tangent(raw, anchor_xy)
            latitude_tangent = _local_polyline_tangent(latitude, anchor_xy)
            strong_mer = _continuous_color_run_support(meridian_mask, anchor_xy, meridian_tangent, stroke_width_px)
            strong_lat = _continuous_color_run_support(latitude_mask, anchor_xy, latitude_tangent, stroke_width_px)
            weak_mer = _continuous_color_run_support(weak_masks["meridian"], anchor_xy, meridian_tangent, stroke_width_px)
            weak_lat = _continuous_color_run_support(weak_masks["latitude"], anchor_xy, latitude_tangent, stroke_width_px)
            meridian_confidence = float(track.get("confidence", 0.0) or 0.0)
            latitude_confidence = float(latitude_track.get("confidence", 0.0) or 0.0)
            provenance_supported = (
                meridian_confidence >= 0.55 and latitude_confidence >= 0.55
                and "observed" in str(track.get("status", ""))
                and "observed" in str(latitude_track.get("status", ""))
            )
            strong = provenance_supported and strong_mer["continuous"] and strong_lat["continuous"]
            weak = provenance_supported and not strong and weak_mer["continuous"] and weak_lat["continuous"]
            anchor["evidence"] = "strong" if strong else "weak" if weak else "ambiguous"
            anchor["color_support"] = {
                "strong_meridian": strong_mer, "strong_latitude": strong_lat,
                "weak_meridian": weak_mer, "weak_latitude": weak_lat,
                "provenance_supported": provenance_supported,
            }
            anchor["track_provenance"] = {
                "meridian_status": track.get("status"), "meridian_confidence": track.get("confidence"),
                "latitude_status": latitude_track.get("status"), "latitude_confidence": latitude_track.get("confidence"),
            }
            projected_xy = _evaluate_base_joint_spline(base, float(target), float(anchor["v"])).reshape(2).astype(np.float64)
            anchor["minimum_reachable_error_px"] = float(np.linalg.norm(projected_xy - anchor_xy))
            if strong or weak:
                supported_anchors.append(anchor)
            else:
                crossing_notes.append({
                    "row": int(anchor["row"]), "latitude_id": anchor["latitude_id"],
                    "status": "ambiguous_color_support", "raw_xy": anchor_xy.tolist(),
                    "color_support": anchor["color_support"],
                })
        anchors = supported_anchors
        if len(anchors) < 2:
            correspondence_diagnostics.append({
                "track_id": track_id, "source_index": source_index, "col": col,
                "status": "insufficient_color_supported_crossings", "rows": crossing_notes,
            })
            continue
        anchor_arc = np.asarray([item["arc"] for item in anchors], np.float64)
        anchor_v = np.asarray([item["v"] for item in anchors], np.float64)
        anchor_target_u = np.asarray([item["target_u"] for item in anchors], np.float64)
        for anchor in anchors:
            anchor["fit_target_xy"] = _evaluate_base_joint_spline(
                base, float(anchor["target_u"]), float(anchor["v"]),
            ).reshape(2).astype(np.float64).tolist()
        prepared.append({
            "track_id": track_id, "source_index": source_index, "col": col, "raw": raw, "points": points,
            "arc_raw_end": float(arc_raw[-1]), "oriented_point_arc": oriented_point_arc,
            "anchor_arc": anchor_arc, "anchor_v": anchor_v, "anchor_target_u": anchor_target_u,
            "anchors": anchors, "crossing_notes": crossing_notes,
        })

    identity_crossing_conflicts = []
    anchors_by_row: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for item in prepared:
        for anchor in item["anchors"]:
            anchors_by_row.setdefault(int(anchor["row"]), []).append((item, anchor))
    for row, entries in anchors_by_row.items():
        entries.sort(key=lambda pair: int(pair[0]["col"]))
        target_values = np.asarray([float(anchor["target_u"]) for _, anchor in entries], np.float64)
        if np.any(np.diff(target_values) <= 1e-5):
            identity_crossing_conflicts.append({
                "row": row, "reason": "crossing_identity_order_conflict",
                "tracks": [item["track_id"] for item, _ in entries], "target_u": target_values.tolist(),
            })
            continue
        for index, (item, anchor) in enumerate(entries):
            lower = 0.0 if index == 0 else 0.5 * (target_values[index - 1] + target_values[index])
            upper = 1.0 if index == len(entries) - 1 else 0.5 * (target_values[index] + target_values[index + 1])
            if upper - lower <= 1e-6:
                identity_crossing_conflicts.append({
                    "row": row, "track_id": item["track_id"], "reason": "crossing_identity_interval_collapsed",
                    "interval_u": [float(lower), float(upper)],
                })
                continue
            point = np.asarray(anchor["xy"], np.float64).reshape(1, 2)
            v_value = np.asarray([anchor["v"]], np.float64)
            projected_u, _ = _project_points_to_spline_u(base, point, v_value, np.asarray([lower]), np.asarray([upper]))
            anchor["target_u"] = float(projected_u[0])
            projected_xy = _evaluate_base_joint_spline(base, float(projected_u[0]), float(anchor["v"])).reshape(2)
            anchor["fit_target_xy"] = projected_xy.tolist()
            anchor["minimum_reachable_error_px"] = float(np.linalg.norm(projected_xy - point.reshape(2)))
            item["anchor_target_u"] = np.asarray([entry["target_u"] for entry in item["anchors"]], np.float64)

    prepared_by_col = {int(item["col"]): item for item in prepared}
    for item in prepared:
        col = int(item["col"])
        anchors = item["anchors"]
        anchor_arc, anchor_v, anchor_target_u = item["anchor_arc"], item["anchor_v"], item["anchor_target_u"]
        oriented_point_arc = item["oriented_point_arc"]
        in_supported_span = (oriented_point_arc >= anchor_arc[0]) & (oriented_point_arc <= anchor_arc[-1])
        points = item["points"]
        px = np.clip(np.rint(points[:, 0]).astype(int), 0, rgb.shape[1] - 1)
        py = np.clip(np.rint(points[:, 1]).astype(int), 0, rgb.shape[0] - 1)
        supported = (meridian_mask[py, px] > 0) & in_supported_span
        if int(np.count_nonzero(supported)) < 8:
            correspondence_diagnostics.append({"track_id": item["track_id"], "source_index": item["source_index"], "col": col, "status": "insufficient_color_samples", "notes": item["crossing_notes"]})
            continue
        points = points[supported]
        sample_arc = oriented_point_arc[supported]
        expected_u, v_values, trajectory_projection_error = _project_points_to_spline_v_trajectory(
            base, points, sample_arc, anchor_arc, anchor_v, anchor_target_u,
        )
        if np.any(np.diff(v_values) <= 1e-8):
            correspondence_diagnostics.append({
                "track_id": item["track_id"], "source_index": item["source_index"], "col": col,
                "status": "nonmonotone_image_space_v_projection",
                "nonmonotone_sample_count": int(np.count_nonzero(np.diff(v_values) <= 1e-8)),
                "median_projection_error_px": float(np.median(trajectory_projection_error)),
            })
            continue

        def neighboring_trajectory(neighbor_col: int) -> np.ndarray | None:
            neighbor = prepared_by_col.get(neighbor_col)
            if neighbor is None:
                return None
            neighbor_v = neighbor["anchor_v"]
            if np.any(v_values < neighbor_v[0]) or np.any(v_values > neighbor_v[-1]):
                return None
            return np.interp(v_values, neighbor_v, neighbor["anchor_target_u"])

        previous_u = neighboring_trajectory(col - 1) if col > 0 else None
        next_u = neighboring_trajectory(col + 1) if col + 1 < len(us) else None
        local_gaps = []
        if col > 0:
            local_gaps.append(float(us[col] - us[col - 1]))
        if col + 1 < len(us):
            local_gaps.append(float(us[col + 1] - us[col]))
        local_gap = min(local_gaps) if local_gaps else 1.0
        has_neighbor_support = previous_u is not None or next_u is not None
        radius = np.full(len(points), 1.0 if has_neighbor_support else max(0.75 * local_gap, 1e-5), np.float64)
        lower_u, upper_u = _dynamic_identity_u_bounds(expected_u, radius, previous_u, next_u)
        valid_window = upper_u > lower_u + 1e-7
        ambiguous_windows = int(np.count_nonzero(~valid_window))
        if ambiguous_windows:
            item["crossing_notes"].append({"status": "ambiguous_dynamic_identity_window", "sample_count": ambiguous_windows, "reason": "neighboring_crossing_supported_meridians_reverse_or_collapse"})
            points, v_values, expected_u = points[valid_window], v_values[valid_window], expected_u[valid_window]
            lower_u, upper_u = lower_u[valid_window], upper_u[valid_window]
        if len(points) < 8:
            correspondence_diagnostics.append({"track_id": item["track_id"], "source_index": item["source_index"], "col": col, "status": "ambiguous_dynamic_identity_window", "notes": item["crossing_notes"]})
            continue
        target_u, _ = _project_points_to_spline_u(base, points, v_values, lower_u, upper_u)
        target_xy = _evaluate_base_joint_spline(base, target_u, v_values).astype(np.float64)
        boundary_tolerance = np.maximum((upper_u - lower_u) * 0.005, 1e-6)
        window_limited = (target_u <= lower_u + boundary_tolerance) | (target_u >= upper_u - boundary_tolerance)
        derivative_u = _evaluate_base_joint_spline(base, np.clip(target_u + 0.002, 0.0, 1.0), v_values).astype(np.float64) - _evaluate_base_joint_spline(base, np.clip(target_u - 0.002, 0.0, 1.0), v_values).astype(np.float64)
        pixel_scale = np.maximum(np.linalg.norm(derivative_u, axis=1) / 0.004, 1.0)
        baseline_at_track = _evaluate_base_joint_spline(base, np.full_like(v_values, us[col]), v_values).astype(np.float64)
        anchor_points = np.asarray([anchor["xy"] for anchor in anchors], np.float64)
        anchor_scale = np.maximum(np.linalg.norm(
            _evaluate_base_joint_spline(base, np.clip(anchor_target_u + 0.002, 0.0, 1.0), anchor_v).astype(np.float64)
            - _evaluate_base_joint_spline(base, np.clip(anchor_target_u - 0.002, 0.0, 1.0), anchor_v).astype(np.float64), axis=1
        ) / 0.004, 1.0)
        support_confidence = min(1.0, max(0.2, len(anchors) / max(len(vs), 1)))
        anchor_weights = np.asarray([
            support_confidence * (1.0 if anchor["evidence"] == "strong" else 0.2)
            for anchor in anchors
        ], np.float64)
        endpoint_anchors = (anchor_v <= vs[0] + 1e-8) | (anchor_v >= vs[-1] - 1e-8)
        anchor_weights[endpoint_anchors] *= 1.5
        sample_weights = np.full(len(points), support_confidence, np.float64)
        records.append({
            "track_id": item["track_id"], "source_index": item["source_index"], "support_confidence": support_confidence,
            "col": col,
            "u": np.concatenate((np.full(len(points), us[col]), np.full(len(anchors), us[col]))),
            "v": np.concatenate((v_values, anchor_v)),
            "target_u": np.concatenate((target_u, anchor_target_u)), "points": np.concatenate((points, anchor_points)),
            "pixel_scale": np.concatenate((pixel_scale, anchor_scale)),
            "sample_count": len(points), "sample_u": np.full(len(points), us[col]), "sample_v": v_values,
            "sample_points": points, "fit_weights": np.concatenate((sample_weights, anchor_weights)),
            "projection_error_px": np.linalg.norm(target_xy - points, axis=1),
            "trajectory_v_projection_error_px": trajectory_projection_error,
            "window_limited_sample_count": int(np.count_nonzero(window_limited)),
            "window_limited_sample_fraction": float(np.mean(window_limited)),
            "crossings": anchors, "crossing_notes": item["crossing_notes"],
        })
        correspondence_diagnostics.append({
            "track_id": item["track_id"], "source_index": item["source_index"], "col": col,
            "status": "matched", "observed_rows": [int(anchor["row"]) for anchor in anchors],
            "projection_window": "crossing_supported_image_space_trajectory_v_then_dynamic_neighbor_identity",
            "window_limited_sample_count": int(np.count_nonzero(window_limited)),
            "window_limited_sample_fraction": float(np.mean(window_limited)),
            "ambiguous_window_sample_count": ambiguous_windows, "notes": item["crossing_notes"],
        })

    if len(records) < 3:
        return chart, {"ok": False, "reason": "meridian_warp_insufficient_supported_tracks", "supported_track_count": len(records)}
    crossing_tolerance_px = max(float(stroke_width_px), 1.0)
    early_unreachable = [
        {
            "track_id": item["track_id"], "row": int(anchor["row"]),
            "latitude_id": anchor["latitude_id"],
            "minimum_reachable_error_px": float(anchor["minimum_reachable_error_px"]),
            "tolerance_px": crossing_tolerance_px,
            "evidence": anchor["evidence"],
            "track_provenance": anchor["track_provenance"],
        }
        for item in records for anchor in item["crossings"]
        if anchor["evidence"] == "strong" and anchor["minimum_reachable_error_px"] > crossing_tolerance_px
    ]
    if early_unreachable:
        hard_reachable_count = sum(
            anchor["evidence"] == "strong" and anchor["minimum_reachable_error_px"] <= crossing_tolerance_px
            for item in records if 0 < int(item["col"]) < len(us) - 1
            for anchor in item["crossings"]
        )
        diagnostics = {
            "ok": False, "revision": MERIDIAN_CORRESPONDENCE_REVISION,
            "reason": "reliable_crossing_unreachable_on_frozen_latitude",
            "solver_success": False, "solution_available": False,
            "candidate_geometry_status": "frozen_fallback",
            "optimization_attempted": False,
            "reliable_crossing_conflicts": early_unreachable,
            "optimization_crossing_failures": [],
            "hard_reliable_crossing_count": int(hard_reachable_count),
            "supported_track_count": len(records),
            "supported_sample_count": int(sum(item["sample_count"] for item in records)),
            "crossing_tolerance_px": crossing_tolerance_px,
            "message": "A strong crossing is farther than one local line width from its frozen latitude; geometry fitting was not run.",
        }
        candidate = {**chart, "joint_spline_candidate": False, "meridian_correspondence_diagnostics": diagnostics}
        return candidate, diagnostics
    obs_u = np.concatenate([item["u"] for item in records])
    obs_v = np.concatenate([item["v"] for item in records])
    target_u = np.concatenate([item["target_u"] for item in records])
    obs_points = np.concatenate([item["points"] for item in records])
    obs_col = np.concatenate([np.full(len(item["u"]), item["col"], np.int32) for item in records])
    data_weight = np.concatenate([item["fit_weights"] for item in records])
    endpoint_weight = np.ones(len(obs_v), np.float64)
    endpoint_weight[(obs_v <= vs[0] + 0.015) | (obs_v >= vs[-1] - 0.015)] = 6.0
    if _control_seed is None:
        nu, nv = MERIDIAN_WARP_INITIAL_SHAPE
        ku = _nested_knot_subset(nu, maximum_knots[0])
        required_v_knots = tuple(high for _, _, high in MERIDIAN_ROUGHNESS_ZONES[:-1])
        kv = _nested_knot_subset(nv, maximum_knots[1], required_knots=required_v_knots)
    else:
        seed_controls = np.asarray(_control_seed["control_points"], np.float64)
        nu, nv = seed_controls.shape
        ku, kv = np.asarray(_control_seed["u_knots"], np.float64), np.asarray(_control_seed["v_knots"], np.float64)
    identity_control_u = np.asarray([np.mean(ku[index + 1:index + DEGREE + 1]) for index in range(nu)], np.float64)
    identity_increments = np.diff(identity_control_u)
    free_count = (nu - 2) * nv
    obs_basis = _make_design(obs_u, obs_v, ku, kv, nu, nv).reshape(-1, nu, nv)
    obs_free_basis = obs_basis[:, 1:-1, :].reshape(len(obs_u), free_count)
    obs_fixed = obs_basis[:, -1, :].sum(axis=1)
    column_smoothing_v_array = np.asarray([_uniform_arc_v(base, float(value)) for value in us], np.float64)
    shared_smoothing_v = _uniform_arc_v(base, 0.5, MERIDIAN_SMOOTH_SAMPLE_COUNT)
    support_gap_mask = np.zeros((len(us), len(shared_smoothing_v)), dtype=bool)
    support_gap_diagnostics = []
    for item in records:
        col = int(item["col"])
        for low, high in _internal_support_gaps(item["sample_v"]):
            support_gap_mask[col] |= (shared_smoothing_v >= low) & (shared_smoothing_v <= high)
            support_gap_diagnostics.append({"track_id": item["track_id"], "col": col, "v_interval": [low, high]})
    column_sample_weights = 1.0 + (MERIDIAN_GAP_SMOOTHNESS_MULTIPLIER - 1.0) * support_gap_mask.astype(np.float64)
    smooth_us = _merge_parameter_samples(
        (us, 0.5 * (us[:-1] + us[1:])),
        (_knot_span_probes(ku, subdivisions=2),),
    )
    smoothing_v_array = np.broadcast_to(shared_smoothing_v, (len(smooth_us), len(shared_smoothing_v))).copy()
    smoothness_sample_weights = np.stack([
        np.interp(smooth_us, us, column_sample_weights[:, sample])
        for sample in range(MERIDIAN_SMOOTH_SAMPLE_COUNT)
    ], axis=1)
    region_weight = np.zeros_like(shared_smoothing_v)
    region_count = 0
    for region_index, (_, low, high) in enumerate(MERIDIAN_ROUGHNESS_ZONES):
        upper_inclusive = region_index == len(MERIDIAN_ROUGHNESS_ZONES) - 1
        region = (shared_smoothing_v >= low) & (
            (shared_smoothing_v <= high) if upper_inclusive else (shared_smoothing_v < high)
        )
        region_measure = _quadrature_weights(shared_smoothing_v) * region
        total_measure = float(np.sum(region_measure))
        if total_measure > 1e-12:
            region_weight += region_measure / total_measure
            region_count += 1
    if region_count:
        smoothness_sample_weights *= (region_weight / region_count)[None, :]
    else:
        smoothness_sample_weights *= _quadrature_weights(shared_smoothing_v)[None, :]
    smoothness_sample_weights *= _quadrature_weights(smooth_us)[:, None]

    def arc_highpass(value: float) -> np.ndarray:
        points = _evaluate_base_joint_spline(
            base, np.full_like(shared_smoothing_v, float(value)), shared_smoothing_v,
        ).astype(np.float64)
        arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        return _local_quadratic_highpass(arc)

    highpass = np.stack([arc_highpass(float(value)) for value in smooth_us], axis=0)
    gap_prior_u, gap_prior_v, gap_prior_target, gap_prior_scale, gap_prior_diagnostics = _build_gap_interpolation_targets(
        records, us, column_smoothing_v_array,
    )
    if len(gap_prior_u):
        gap_prior_design = _make_design(gap_prior_u, gap_prior_v, ku, kv, nu, nv).reshape(-1, nu, nv)
        gap_prior_basis = gap_prior_design[:, 1:-1, :].reshape(len(gap_prior_u), free_count)
        gap_prior_fixed = gap_prior_design[:, -1, :].sum(axis=1)
    else:
        gap_prior_basis = np.empty((0, free_count), np.float64)
        gap_prior_fixed = np.empty(0, np.float64)
    smoothing_u_array = np.broadcast_to(smooth_us[:, None], smoothing_v_array.shape).copy()
    smooth_flat_u = smoothing_u_array.reshape(-1)
    smooth_flat_v = smoothing_v_array.reshape(-1)
    base_controls = np.asarray(base["control_points"], np.float64)
    base_ku, base_kv = np.asarray(base["u_knots"], np.float64), np.asarray(base["v_knots"], np.float64)
    base_nu, base_nv = base_controls.shape[:2]
    smooth_v_basis = _basis(smooth_flat_v, base_kv, base_nv)
    smooth_v_basis_d = _basis_derivative(smooth_flat_v, base_kv, base_nv)
    smooth_control_v = np.einsum("nj,ijc->nic", smooth_v_basis, base_controls, optimize=True)
    smooth_control_v_d = np.einsum("nj,ijc->nic", smooth_v_basis_d, base_controls, optimize=True)
    obs_v_basis = _basis(obs_v, base_kv, base_nv)
    obs_control_v = np.einsum("nj,ijc->nic", obs_v_basis, base_controls, optimize=True)
    u_basis_spline = BSpline(base_ku, np.eye(base_nu, dtype=np.float64), DEGREE, axis=0, extrapolate=True)
    u_basis_spline_d = u_basis_spline.derivative(1)
    u_basis_spline_dd = u_basis_spline.derivative(2)
    center_tangent_reference = max(float(np.linalg.norm(_evaluate_base_joint_spline_dv(base, 0.5, 0.5))), 1e-8)
    center_width_reference = max(float(np.linalg.norm(_evaluate_base_joint_spline_du(base, 0.5, 0.5))), 1e-8)
    smooth_bu = _basis(smooth_flat_u, ku, nu).reshape(len(smooth_us), MERIDIAN_SMOOTH_SAMPLE_COUNT, nu)
    smooth_bv = _basis(smooth_flat_v, kv, nv).reshape(len(smooth_us), MERIDIAN_SMOOTH_SAMPLE_COUNT, nv)
    smooth_bu_d = _basis_derivative(smooth_flat_u, ku, nu).reshape(len(smooth_us), MERIDIAN_SMOOTH_SAMPLE_COUNT, nu)
    smooth_bv_d = _basis_derivative(smooth_flat_v, kv, nv).reshape(len(smooth_us), MERIDIAN_SMOOTH_SAMPLE_COUNT, nv)
    smooth_basis_full = np.einsum("csi,csj->csij", smooth_bu, smooth_bv, optimize=True)
    smooth_basis_u_full = np.einsum("csi,csj->csij", smooth_bu_d, smooth_bv, optimize=True)
    smooth_basis_v_full = np.einsum("csi,csj->csij", smooth_bu, smooth_bv_d, optimize=True)
    smooth_basis = smooth_basis_full[:, :, 1:-1, :].reshape(len(smooth_us), MERIDIAN_SMOOTH_SAMPLE_COUNT, free_count)
    smooth_basis_u = smooth_basis_u_full[:, :, 1:-1, :].reshape(len(smooth_us), MERIDIAN_SMOOTH_SAMPLE_COUNT, free_count)
    smooth_basis_v = smooth_basis_v_full[:, :, 1:-1, :].reshape(len(smooth_us), MERIDIAN_SMOOTH_SAMPLE_COUNT, free_count)
    smooth_fixed = smooth_basis_full[:, :, -1, :].sum(axis=-1)
    smooth_u_fixed = smooth_basis_u_full[:, :, -1, :].sum(axis=-1)
    smooth_v_fixed = smooth_basis_v_full[:, :, -1, :].sum(axis=-1)
    horizontal_highpass = _local_quadratic_highpass(smooth_us, MERIDIAN_SMOOTH_WINDOW)
    fixed_regions = chart.get("meridian_correspondence_fixed_regions", {})
    track_by_smooth_row, fixed_zones_by_metric_track = _fixed_zones_by_smooth_track(
        smooth_us, us, records, fixed_regions,
    )
    zone_indices = {
        name: np.flatnonzero((shared_smoothing_v >= low) & (shared_smoothing_v < high if high < 1.0 else shared_smoothing_v <= high))
        for name, low, high in MERIDIAN_ROUGHNESS_ZONES
    }

    # Positive derivative B-spline coefficients guarantee monotonicity over the full domain.
    identity_parameters = np.broadcast_to(identity_control_u[1:-1, None], (nu - 2, nv)).reshape(-1).copy()
    if _control_seed is not None:
        starting_parameters = np.asarray(_control_seed["control_points"], np.float64)[1:-1, :].reshape(-1).copy()
    else:
        sample_weights = np.sqrt(np.maximum(data_weight * endpoint_weight, 0.0))
        if np.any(sample_weights > 0.0):
            weighted_basis = obs_free_basis * sample_weights[:, None]
            weighted_target = (target_u - obs_fixed) * sample_weights
            starting_parameters = np.linalg.lstsq(weighted_basis, weighted_target, rcond=None)[0]
        else:
            starting_parameters = identity_parameters.copy()
    increment_rows, increment_fixed, increment_minimum = [], [], []
    for index in range(nu - 1):
        knot_span = max(float(ku[index + DEGREE + 1] - ku[index + 1]), 1e-12)
        minimum_delta = MERIDIAN_WARP_MINIMUM_DERIVATIVE * knot_span / DEGREE
        for column in range(nv):
            row = np.zeros(free_count, np.float64)
            fixed_value = 0.0
            if index == 0:
                row[column] = 1.0
            elif index == nu - 2:
                row[(nu - 3) * nv + column] = -1.0
                fixed_value = 1.0
            else:
                row[index * nv + column] = 1.0
                row[(index - 1) * nv + column] = -1.0
            increment_rows.append(row)
            increment_fixed.append(fixed_value)
            increment_minimum.append(minimum_delta)
    monotone_basis = np.asarray(increment_rows, np.float64)
    monotone_fixed = np.asarray(increment_fixed, np.float64)
    monotone_minimum = np.asarray(increment_minimum, np.float64)
    stroke_scale = max(float(stroke_width_px), 1.0)
    corridor_crossing_u = []
    corridor_crossing_v = []
    corridor_crossing_xy = []
    corridor_crossing_target = []
    corridor_crossing_radius = []
    corridor_crossing_meta = []
    for item in records:
        if int(item["col"]) <= 0 or int(item["col"]) >= len(us) - 1:
            continue
        for anchor in item["crossings"]:
            if anchor["evidence"] != "strong" or anchor["minimum_reachable_error_px"] > stroke_scale:
                continue
            u_value, v_value = float(us[int(item["col"])]), float(anchor["v"])
            target_value = float(anchor["target_u"])
            tangent_scale = max(float(np.linalg.norm(_evaluate_base_joint_spline_du(base, target_value, v_value))), 1.0)
            remaining_px = math.sqrt(max(stroke_scale ** 2 - float(anchor["minimum_reachable_error_px"]) ** 2, 0.0))
            radius_u = remaining_px / tangent_scale
            corridor_crossing_u.append(u_value)
            corridor_crossing_v.append(v_value)
            corridor_crossing_xy.append(np.asarray(anchor["xy"], np.float64))
            corridor_crossing_target.append(target_value)
            corridor_crossing_radius.append(radius_u)
            corridor_crossing_meta.append({
                "track_id": item["track_id"], "column": int(item["col"]),
                "row": int(anchor["row"]), "latitude_id": anchor["latitude_id"],
                "evidence": anchor["evidence"], "target_u": target_value,
                "v": v_value, "tolerance_px": stroke_scale,
                "minimum_reachable_error_px": float(anchor["minimum_reachable_error_px"]),
                "corridor_radius_u": radius_u,
            })
    corridor_crossing_basis = np.empty((0, free_count), np.float64)
    corridor_crossing_fixed = np.empty(0, np.float64)
    corridor_crossing_xy = np.asarray(corridor_crossing_xy, np.float64).reshape(-1, 2)
    corridor_crossing_target = np.asarray(corridor_crossing_target, np.float64)
    corridor_crossing_radius = np.asarray(corridor_crossing_radius, np.float64)
    if corridor_crossing_u:
        crossing_design = _make_design(
            np.asarray(corridor_crossing_u, np.float64), np.asarray(corridor_crossing_v, np.float64),
            ku, kv, nu, nv,
        ).reshape(-1, nu, nv)
        corridor_crossing_basis = crossing_design[:, 1:-1, :].reshape(len(corridor_crossing_u), free_count)
        corridor_crossing_fixed = crossing_design[:, -1, :].sum(axis=1)
    corridor_crossing_lower = corridor_crossing_target - corridor_crossing_radius
    corridor_crossing_upper = corridor_crossing_target + corridor_crossing_radius
    line_evidence_u, line_evidence_v, line_evidence_xy, line_evidence_meta = [], [], [], []
    for item in records:
        sample_count = len(item["sample_v"])
        chosen = np.unique(np.rint(np.linspace(0, sample_count - 1, min(24, sample_count))).astype(int))
        column_u = float(us[int(item["col"])])
        for index in chosen:
            line_evidence_u.append(column_u)
            line_evidence_v.append(float(item["sample_v"][index]))
            line_evidence_xy.append(np.asarray(item["sample_points"][index], np.float64))
            line_evidence_meta.append({"track_id": item["track_id"], "column": int(item["col"]), "sample_index": int(index)})
    line_evidence_u = np.asarray(line_evidence_u, np.float64)
    line_evidence_v = np.asarray(line_evidence_v, np.float64)
    line_evidence_xy = np.asarray(line_evidence_xy, np.float64).reshape(-1, 2)
    line_evidence_design = _make_design(line_evidence_u, line_evidence_v, ku, kv, nu, nv).reshape(-1, nu, nv)
    line_evidence_basis = line_evidence_design[:, 1:-1, :].reshape(len(line_evidence_u), free_count)
    line_evidence_fixed = line_evidence_design[:, -1, :].sum(axis=1)
    infeasibility_witness = None
    particular = starting_parameters.copy()

    def solve_monotone_feasibility(
        derivative_basis: np.ndarray, derivative_fixed: np.ndarray, derivative_minimum: np.ndarray,
    ):
        identity = eye(free_count, format="csr", dtype=np.float64)
        zero = csr_matrix((len(derivative_fixed), free_count), dtype=np.float64)
        monotone_ineq = hstack((-csr_matrix(derivative_basis), zero), format="csr")
        distance_positive = hstack((identity, -identity), format="csr")
        distance_negative = hstack((-identity, -identity), format="csr")
        constraint_blocks = [monotone_ineq]
        constraint_limits = [derivative_fixed - derivative_minimum]
        if len(corridor_crossing_target):
            crossing = csr_matrix(corridor_crossing_basis)
            zero_cross = csr_matrix((len(corridor_crossing_target), free_count), dtype=np.float64)
            constraint_blocks.extend((
                hstack((crossing, zero_cross), format="csr"),
                hstack((-crossing, zero_cross), format="csr"),
            ))
            constraint_limits.extend((
                corridor_crossing_upper - corridor_crossing_fixed,
                corridor_crossing_fixed - corridor_crossing_lower,
            ))
        a_ub = vstack((*constraint_blocks, distance_positive, distance_negative), format="csr")
        b_ub = np.concatenate((
            *constraint_limits, particular, -particular,
        ))
        return linprog(
            np.concatenate((np.zeros(free_count, np.float64), np.ones(free_count, np.float64))),
            A_ub=a_ub, b_ub=b_ub,
            bounds=[(None, None)] * free_count + [(0.0, None)] * free_count,
            method="highs",
        )

    weight_sum = max(float(np.sum(data_weight * endpoint_weight)), 1e-8)
    displacement_scale = max(float(np.median(np.diff(us))), 1e-4)
    smoothing_weight = MERIDIAN_SMOOTH_WEIGHT
    geometry_component_weights = {
        "tangent_high_frequency": 1.0,
        "longitudinal_scale_high_frequency": 1.0,
        "transverse_scale_high_frequency": 1.0,
        "final_shear_high_frequency": 1.0,
        "longitudinal_scale_across_columns": 1.0,
        "transverse_scale_across_columns": 1.0,
        "final_shear_across_columns": 1.0,
    }

    def objective_parts(value: np.ndarray) -> tuple[
        float, np.ndarray, float, np.ndarray, dict[str, float],
        dict[tuple[str, str, str], tuple[float, np.ndarray]], dict[str, np.ndarray],
    ]:
        mapped_u = obs_fixed + obs_free_basis @ value
        obs_u_basis = np.asarray(u_basis_spline(mapped_u), np.float64)
        obs_u_basis_d = np.asarray(u_basis_spline_d(mapped_u), np.float64)
        predicted = np.einsum("ni,nic->nc", obs_u_basis, obs_control_v, optimize=True)
        derivative = np.einsum("ni,nic->nc", obs_u_basis_d, obs_control_v, optimize=True)
        residual = predicted - obs_points
        normalized = residual / stroke_scale
        magnitude = np.linalg.norm(normalized, axis=1)
        huber = np.where(magnitude <= 1.0, 0.5 * magnitude ** 2, magnitude - 0.5)
        robust_gradient = residual / (stroke_scale ** 2)
        outlier = magnitude > 1.0
        robust_gradient[outlier] /= magnitude[outlier, None]
        weighted = data_weight * endpoint_weight
        data_cost = float(np.sum(weighted * huber) / weight_sum)
        evidence_gradient = obs_free_basis.T @ (weighted * np.sum(robust_gradient * derivative, axis=1) / weight_sum)

        displacement = (mapped_u - target_u) / displacement_scale
        displacement_cost = MERIDIAN_DISPLACEMENT_WEIGHT * float(np.mean(displacement ** 2))
        evidence_gradient += obs_free_basis.T @ (2.0 * MERIDIAN_DISPLACEMENT_WEIGHT * displacement / displacement_scale / len(displacement))
        gap_interpolation_cost = 0.0
        if len(gap_prior_u):
            gap_residual = (gap_prior_fixed + gap_prior_basis @ value - gap_prior_target) / gap_prior_scale
            gap_interpolation_cost = MERIDIAN_GAP_INTERPOLATION_WEIGHT * float(np.mean(gap_residual ** 2))
            evidence_gradient += gap_prior_basis.T @ (
                2.0 * MERIDIAN_GAP_INTERPOLATION_WEIGHT * gap_residual / gap_prior_scale / len(gap_residual)
            )

        smooth_u = smooth_fixed + np.einsum("csf,f->cs", smooth_basis, value)
        horizontal_u_derivative = smooth_u_fixed + np.einsum("csf,f->cs", smooth_basis_u, value)
        horizontal_v_derivative = smooth_v_fixed + np.einsum("csf,f->cs", smooth_basis_v, value)
        smooth_h_flat = smooth_u.reshape(-1)
        smooth_h_basis = np.asarray(u_basis_spline(smooth_h_flat), np.float64)
        smooth_h_basis_d = np.asarray(u_basis_spline_d(smooth_h_flat), np.float64)
        smooth_h_basis_dd = np.asarray(u_basis_spline_dd(smooth_h_flat), np.float64)
        smooth_shape = (len(smooth_us), MERIDIAN_SMOOTH_SAMPLE_COUNT, 2)
        smooth_xy = np.einsum("ni,nic->nc", smooth_h_basis, smooth_control_v, optimize=True).reshape(smooth_shape)
        smooth_du = np.einsum("ni,nic->nc", smooth_h_basis_d, smooth_control_v, optimize=True).reshape(smooth_shape)
        smooth_dv = np.einsum("ni,nic->nc", smooth_h_basis, smooth_control_v_d, optimize=True).reshape(smooth_shape)
        smooth_duu = np.einsum("ni,nic->nc", smooth_h_basis_dd, smooth_control_v, optimize=True).reshape(smooth_shape)
        smooth_duv = np.einsum("ni,nic->nc", smooth_h_basis_d, smooth_control_v_d, optimize=True).reshape(smooth_shape)
        smooth_cost, smooth_gradient, geometry_components, geometry_component_gradients, zoned_cross_column_metrics = _final_geometry_smoothness_cost_gradient(
            smooth_xy, smooth_du, smooth_dv, smooth_duu, smooth_duv,
            horizontal_u_derivative, horizontal_v_derivative,
            smooth_basis, smooth_basis_u, smooth_basis_v, smoothness_sample_weights,
            stroke_scale, center_tangent_reference, center_width_reference,
            smoothing_weight, highpass, horizontal_highpass, geometry_component_weights,
            return_component_gradients=True, zones=zone_indices,
            return_zoned_cross_column_metrics=True,
        )
        local_metrics: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
        for row_index, parameter_u in enumerate(smooth_us):
            line_metrics = _local_curve_metric_values_gradients(
                smooth_du[row_index], smooth_dv[row_index], smooth_duu[row_index], smooth_duv[row_index],
                horizontal_u_derivative[row_index], horizontal_v_derivative[row_index],
                smooth_basis[row_index], smooth_basis_u[row_index], smooth_basis_v[row_index],
                highpass[row_index], center_tangent_reference, center_width_reference, zone_indices,
            )
            track_id = track_by_smooth_row.get(row_index, f"probe-u-{float(parameter_u):.8f}")
            for zone_name, metrics in line_metrics.items():
                for metric_name, metric_value in metrics.items():
                    local_metrics[(track_id, zone_name, metric_name)] = metric_value
        for (zone_name, metric_name), metric_value in zoned_cross_column_metrics.items():
            local_metrics[("cross-column", zone_name, metric_name)] = metric_value
        return (
            data_cost + displacement_cost + gap_interpolation_cost,
            evidence_gradient,
            smooth_cost,
            smooth_gradient,
            geometry_components,
            local_metrics,
            geometry_component_gradients,
        )

    identity_parts = objective_parts(identity_parameters)
    identity_components = identity_parts[4]
    identity_local_metrics = identity_parts[5]
    geometry_component_weights = {
        key: 1.0 / max(float(identity_components.get(key, 0.0)), 1e-6)
        for key in geometry_component_weights
    }
    cross_column_fixed_zones = {
        str(zone)
        for zones in fixed_regions.values()
        for zone in zones
    }
    local_metric_specs = []
    for key, (baseline_value, _) in identity_local_metrics.items():
        track_id, zone_name, metric_name = key
        is_fixed_fault = (
            zone_name in fixed_zones_by_metric_track.get(track_id, set())
            or (track_id == "cross-column" and zone_name in cross_column_fixed_zones)
        )
        baseline_value = float(baseline_value)
        if baseline_value <= MERIDIAN_METRIC_ABSOLUTE_FLOOR:
            limit = baseline_value + MERIDIAN_METRIC_ABSOLUTE_FLOOR
        elif is_fixed_fault:
            limit = 0.5 * baseline_value + MERIDIAN_METRIC_ABSOLUTE_FLOOR
        else:
            limit = 1.05 * baseline_value + MERIDIAN_METRIC_ABSOLUTE_FLOOR
        local_metric_specs.append((key, float(limit), "fixed_fault" if is_fixed_fault else "normal"))
    local_metric_groups_map: dict[tuple[str, str], list[tuple[tuple[str, str, str], float, str]]] = {}
    for spec in local_metric_specs:
        key = spec[0]
        local_metric_groups_map.setdefault((key[0], key[1]), []).append(spec)
    local_metric_groups = [
        (group_key, group_specs)
        for group_key, group_specs in local_metric_groups_map.items()
    ]

    def local_groups_for_reduction(reduction: float):
        specs = []
        for key, final_limit, kind in local_metric_specs:
            baseline_value = float(identity_local_metrics[key][0])
            if baseline_value <= MERIDIAN_METRIC_ABSOLUTE_FLOOR:
                limit = baseline_value + MERIDIAN_METRIC_ABSOLUTE_FLOOR
            elif kind == "fixed_fault":
                limit = (1.0 - float(reduction)) * baseline_value + MERIDIAN_METRIC_ABSOLUTE_FLOOR
            else:
                limit = final_limit
            specs.append((key, float(limit), kind))
        grouped: dict[tuple[str, str], list[tuple[tuple[str, str, str], float, str]]] = {}
        for spec in specs:
            key = spec[0]
            grouped.setdefault((key[0], key[1]), []).append(spec)
        return [(group_key, group_specs) for group_key, group_specs in grouped.items()]

    objective_cache: dict[str, Any] = {"value": None, "parts": None}

    def cached_parts(value: np.ndarray):
        if objective_cache["value"] is None or not np.array_equal(objective_cache["value"], value):
            objective_cache.update({"value": value.copy(), "parts": objective_parts(value)})
        return objective_cache["parts"]

    def evidence_objective(value: np.ndarray) -> float:
        return float(cached_parts(value)[0])

    def evidence_gradient(value: np.ndarray) -> np.ndarray:
        return cached_parts(value)[1]

    def geometry_objective(value: np.ndarray) -> float:
        return float(cached_parts(value)[2])

    def geometry_gradient(value: np.ndarray) -> np.ndarray:
        return cached_parts(value)[3]

    feasibility = solve_monotone_feasibility(monotone_basis, monotone_fixed, monotone_minimum)
    feasible_start_found = bool(feasibility.success)
    feasible_start = np.asarray(feasibility.x[:free_count], np.float64) if feasible_start_found else starting_parameters.copy()
    feasible_start_l1_change = float(np.sum(np.abs(feasible_start - starting_parameters)))
    geometry_objective_start = None
    geometry_objective_minimax = None
    geometry_objective_optimum = None
    geometry_objective_final = None
    geometry_components_start: dict[str, float] = {}
    geometry_components_feasible_start: dict[str, float] = {}
    geometry_components_minimax: dict[str, float] = {}
    geometry_components_optimum: dict[str, float] = {}
    geometry_components_final: dict[str, float] = {}
    geometry_solver_scale = None
    evidence_solver_scale = None
    geometry_homotopy_attempts: list[dict[str, Any]] = []
    geometry_evidence_limit = None
    geometry_homotopy_complete = False
    minimax_solver_success = False
    minimax_target_met = False
    minimax_optimum = None
    if feasible_start_found:
        start_parts = objective_parts(feasible_start)
        geometry_objective_start = float(start_parts[2])
        geometry_components_feasible_start = dict(start_parts[4])
        geometry_components_start = dict(
            identity_components if _geometry_component_reference is None else _geometry_component_reference
        )
    if not feasible_start_found:
        infeasibility_witness = {
            "status": "monotonicity_and_crossing_corridors_infeasible",
            "solver_message": str(feasibility.message),
            "crossing_corridors": corridor_crossing_meta,
        }

    crossing_track_ids = list(dict.fromkeys(str(item["track_id"]) for item in corridor_crossing_meta))
    crossing_groups = [
        np.flatnonzero(np.asarray([str(item["track_id"]) for item in corridor_crossing_meta]) == track_id)
        for track_id in crossing_track_ids
    ]
    line_track_ids = list(dict.fromkeys(str(item["track_id"]) for item in line_evidence_meta))
    line_groups = [
        np.flatnonzero(np.asarray([str(item["track_id"]) for item in line_evidence_meta]) == track_id)
        for track_id in line_track_ids
    ]

    def make_slsqp_constraints(
        derivative_basis: np.ndarray, derivative_fixed: np.ndarray, derivative_min: np.ndarray,
        maximum_geometry_cost: float | None = None,
        metric_groups: list[tuple[tuple[str, str], list[tuple[tuple[str, str, str], float, str]]]] | None = None,
    ) -> list[dict[str, Any]]:
        active_metric_groups = local_metric_groups if metric_groups is None else metric_groups
        derivative_groups = [np.arange(column, len(derivative_fixed), nv, dtype=np.int64) for column in range(nv)]

        def monotone_values(value: np.ndarray) -> np.ndarray:
            slack = derivative_fixed + derivative_basis @ value - derivative_min
            margins = []
            for selection in derivative_groups:
                selected = slack[selection]
                minimum = float(np.min(selected))
                exponential = np.exp(-(selected - minimum) / MERIDIAN_MONOTONE_SOFTMIN_TEMPERATURE)
                margins.append(minimum - MERIDIAN_MONOTONE_SOFTMIN_TEMPERATURE * math.log(float(np.sum(exponential))))
            return np.asarray(margins, np.float64)

        def monotone_jacobian(value: np.ndarray) -> np.ndarray:
            slack = derivative_fixed + derivative_basis @ value - derivative_min
            rows = []
            for selection in derivative_groups:
                selected = slack[selection]
                minimum = float(np.min(selected))
                exponential = np.exp(-(selected - minimum) / MERIDIAN_MONOTONE_SOFTMIN_TEMPERATURE)
                weights = exponential / float(np.sum(exponential))
                rows.append(weights @ derivative_basis[selection])
            return np.asarray(rows, np.float64)

        constraints: list[dict[str, Any]] = [{
            "type": "ineq", "fun": monotone_values, "jac": monotone_jacobian,
        }]

        def grouped_distance_margin(
            value: np.ndarray, basis: np.ndarray, fixed: np.ndarray,
            v_values: np.ndarray, xy: np.ndarray, groups: list[np.ndarray],
            *, order: int, limit_px: float, soft_max: bool = False,
        ) -> tuple[np.ndarray, np.ndarray]:
            mapped = fixed + basis @ value
            predicted = _evaluate_base_joint_spline(base, mapped, v_values).astype(np.float64)
            derivative_u = _evaluate_base_joint_spline_du(base, mapped, v_values).astype(np.float64)
            residual = predicted - xy
            distance_epsilon = max(0.01 * float(stroke_scale), 1e-6)
            distances = np.sqrt(np.sum(residual ** 2, axis=1) + distance_epsilon ** 2)
            distance_gradient = (
                np.sum(residual * derivative_u, axis=1) / distances
            )[:, None] * basis
            margins, gradients = [], []
            for selection in groups:
                selected = distances[selection]
                if soft_max:
                    selected_squared = np.sum(residual[selection] ** 2, axis=1)
                    peak = float(np.max(selected_squared))
                    tau = max(0.01 * float(limit_px), 1e-9)
                    exp_values = np.exp((selected_squared - peak) / tau)
                    weights = exp_values / float(np.sum(exp_values))
                    aggregate = peak + tau * math.log(float(np.sum(exp_values)))
                    selected_gradient = (
                        2.0 * residual[selection]
                        * derivative_u[selection]
                    ).sum(axis=1)[:, None] * basis[selection]
                else:
                    scale = max(float(np.max(selected)), 1e-12)
                    normalized = selected / scale
                    normalized_norm = float(np.mean(normalized ** order) ** (1.0 / order))
                    aggregate = scale * normalized_norm
                    weights = normalized ** (order - 1) / (
                        len(selection) * max(normalized_norm, 1e-12) ** (order - 1)
                    )
                    selected_gradient = distance_gradient[selection]
                margins.append(float(limit_px) - aggregate)
                gradients.append(-(weights @ selected_gradient))
            return np.asarray(margins, np.float64), np.asarray(gradients, np.float64)

        if len(corridor_crossing_target):
            def crossing_values(value: np.ndarray) -> np.ndarray:
                return grouped_distance_margin(
                    value, corridor_crossing_basis, corridor_crossing_fixed,
                    np.asarray(corridor_crossing_v, np.float64), corridor_crossing_xy,
                    crossing_groups, order=16, limit_px=stroke_scale ** 2, soft_max=True,
                )[0] / (stroke_scale ** 2)

            def crossing_jacobian(value: np.ndarray) -> np.ndarray:
                return grouped_distance_margin(
                    value, corridor_crossing_basis, corridor_crossing_fixed,
                    np.asarray(corridor_crossing_v, np.float64), corridor_crossing_xy,
                    crossing_groups, order=16, limit_px=stroke_scale ** 2, soft_max=True,
                )[1] / (stroke_scale ** 2)

            constraints.append({"type": "ineq", "fun": crossing_values, "jac": crossing_jacobian})
        if len(line_evidence_u):
            def line_evidence_values(value: np.ndarray) -> np.ndarray:
                tail = grouped_distance_margin(
                    value, line_evidence_basis, line_evidence_fixed,
                    line_evidence_v, line_evidence_xy, line_groups,
                    order=12, limit_px=stroke_scale,
                )[0] / stroke_scale
                maximum = grouped_distance_margin(
                    value, line_evidence_basis, line_evidence_fixed,
                    line_evidence_v, line_evidence_xy, line_groups,
                    order=16, limit_px=(2.0 * stroke_scale) ** 2, soft_max=True,
                )[0] / ((2.0 * stroke_scale) ** 2)
                return np.concatenate((tail, maximum))

            def line_evidence_jacobian(value: np.ndarray) -> np.ndarray:
                tail = grouped_distance_margin(
                    value, line_evidence_basis, line_evidence_fixed,
                    line_evidence_v, line_evidence_xy, line_groups,
                    order=12, limit_px=stroke_scale,
                )[1] / stroke_scale
                maximum = grouped_distance_margin(
                    value, line_evidence_basis, line_evidence_fixed,
                    line_evidence_v, line_evidence_xy, line_groups,
                    order=16, limit_px=(2.0 * stroke_scale) ** 2, soft_max=True,
                )[1] / ((2.0 * stroke_scale) ** 2)
                return np.vstack((tail, maximum))

            constraints.append({"type": "ineq", "fun": line_evidence_values, "jac": line_evidence_jacobian})
        if active_metric_groups:
            def local_metric_values(value: np.ndarray) -> np.ndarray:
                metrics = cached_parts(value)[5]
                margins = []
                for _, group_specs in active_metric_groups:
                    slacks = np.asarray([limit - metrics[key][0] for key, limit, _ in group_specs], np.float64)
                    minimum = float(np.min(slacks))
                    exponential = np.exp(-(slacks - minimum) / MERIDIAN_METRIC_SOFTMIN_TEMPERATURE)
                    margins.append(MERIDIAN_METRIC_CONSTRAINT_SCALE * (
                        minimum - MERIDIAN_METRIC_SOFTMIN_TEMPERATURE * math.log(float(np.sum(exponential)))
                    ))
                return np.asarray(margins, np.float64)

            def local_metric_jacobian(value: np.ndarray) -> np.ndarray:
                metrics = cached_parts(value)[5]
                rows = []
                for _, group_specs in active_metric_groups:
                    slacks = np.asarray([limit - metrics[key][0] for key, limit, _ in group_specs], np.float64)
                    minimum = float(np.min(slacks))
                    exponential = np.exp(-(slacks - minimum) / MERIDIAN_METRIC_SOFTMIN_TEMPERATURE)
                    weights = exponential / float(np.sum(exponential))
                    metric_gradients = np.vstack([metrics[key][1] for key, _, _ in group_specs])
                    rows.append(-MERIDIAN_METRIC_CONSTRAINT_SCALE * (weights @ metric_gradients))
                return np.asarray(rows, np.float64)

            constraints.append({"type": "ineq", "fun": local_metric_values, "jac": local_metric_jacobian})
        if maximum_geometry_cost is not None:
            constraints.append({
                "type": "ineq",
                "fun": lambda value: maximum_geometry_cost - geometry_objective(value),
                "jac": lambda value: -geometry_gradient(value),
            })
        return constraints

    result = None
    monotonicity_projection = {"applied": False, "success": None, "l1_distance": 0.0}
    gradient_audit_result = None
    if feasible_start_found:
        if gradient_audit:
            evidence_audit = _directional_gradient_audit(evidence_objective, evidence_gradient, feasible_start)
            geometry_audit = _directional_gradient_audit(geometry_objective, geometry_gradient, feasible_start)
            geometry_cap_audit = _directional_gradient_audit(
                lambda value: geometry_objective_start - geometry_objective(value),
                lambda value: -geometry_gradient(value),
                feasible_start,
            )
            component_gradient_audits = {
                key: _directional_gradient_audit(
                    lambda value, key=key: float(cached_parts(value)[4][key]),
                    lambda value, key=key: cached_parts(value)[6][key],
                    feasible_start,
                )
                for key in geometry_components_start
            }
            geometry_component_audit = {
                "component_gradients": component_gradient_audits,
                "maximum_relative_error": max((
                    item["maximum_relative_error"]
                    for item in component_gradient_audits.values()
                ), default=0.0),
                "maximum_absolute_error": max((
                    item["maximum_absolute_error"]
                    for item in component_gradient_audits.values()
                ), default=0.0),
                "passed": all(item["passed"] for item in component_gradient_audits.values()),
            }
            direct_constraints = make_slsqp_constraints(monotone_basis, monotone_fixed, monotone_minimum)
            monotone_constraint = direct_constraints[0]
            monotone_audit = _directional_gradient_audit(
                lambda value: float(np.sum(monotone_constraint["fun"](value))),
                lambda value: np.sum(np.asarray(monotone_constraint["jac"](value), np.float64), axis=0),
                feasible_start,
            )
            monotone_row_audits = [
                _directional_gradient_audit(
                    lambda value, index=index: float(monotone_constraint["fun"](value)[index]),
                    lambda value, index=index: np.asarray(monotone_constraint["jac"](value), np.float64)[index],
                    feasible_start, direction_count=2,
                )
                for index in range(nv)
            ]
            monotone_audit["control_column_row_audit"] = {
                "row_count": len(monotone_row_audits),
                "failed_row_count": sum(not item["passed"] for item in monotone_row_audits),
                "maximum_relative_error": max((item["maximum_relative_error"] for item in monotone_row_audits), default=0.0),
                "maximum_absolute_error": max((item["maximum_absolute_error"] for item in monotone_row_audits), default=0.0),
                "passed": all(item["passed"] for item in monotone_row_audits),
            }
            monotone_audit["passed"] = bool(monotone_audit["passed"] and monotone_audit["control_column_row_audit"]["passed"])
            if len(corridor_crossing_target):
                crossing_constraint = direct_constraints[1]
                crossing_audit = _directional_gradient_audit(
                    lambda value: float(np.sum(crossing_constraint["fun"](value))),
                    lambda value: np.sum(np.asarray(crossing_constraint["jac"](value), np.float64), axis=0),
                    feasible_start,
                )
                crossing_row_audits = [
                    _directional_gradient_audit(
                        lambda value, index=index: float(crossing_constraint["fun"](value)[index]),
                        lambda value, index=index: np.asarray(crossing_constraint["jac"](value), np.float64)[index],
                        feasible_start, direction_count=2,
                    )
                    for index in range(len(crossing_groups))
                ]
                crossing_audit["group_row_audit"] = {
                    "row_count": len(crossing_row_audits),
                    "track_ids": crossing_track_ids,
                    "failed_row_count": sum(not item["passed"] for item in crossing_row_audits),
                    "maximum_relative_error": max((item["maximum_relative_error"] for item in crossing_row_audits), default=0.0),
                    "maximum_absolute_error": max((item["maximum_absolute_error"] for item in crossing_row_audits), default=0.0),
                }
            else:
                crossing_audit = {"passed": True, "direction_count": 0, "maximum_relative_error": 0.0, "maximum_absolute_error": 0.0}
            if len(line_evidence_u):
                line_constraint_index = 1 + int(bool(len(corridor_crossing_target)))
                line_constraint = direct_constraints[line_constraint_index]
                line_audit = _directional_gradient_audit(
                    lambda value: float(np.sum(line_constraint["fun"](value))),
                    lambda value: np.sum(np.asarray(line_constraint["jac"](value), np.float64), axis=0),
                    feasible_start,
                )
                line_values = np.asarray(line_constraint["fun"](feasible_start), np.float64)
                line_row_audits = [
                    _directional_gradient_audit(
                        lambda value, index=index: float(line_constraint["fun"](value)[index]),
                        lambda value, index=index: np.asarray(line_constraint["jac"](value), np.float64)[index],
                        feasible_start, direction_count=2,
                    )
                    for index in range(len(line_values))
                ]
                line_audit["group_row_audit"] = {
                    "row_count": len(line_row_audits),
                    "track_ids": line_track_ids,
                    "rows": [
                        {
                            "kind": "tail_p_norm" if index < len(line_track_ids) else "soft_max_squared_distance",
                            "track_id": line_track_ids[index % len(line_track_ids)],
                            "margin_at_audit_point": float(line_values[index]),
                            "maximum_relative_error": item["maximum_relative_error"],
                            "maximum_absolute_error": item["maximum_absolute_error"],
                            "passed": item["passed"],
                        }
                        for index, item in enumerate(line_row_audits)
                    ],
                    "failed_row_count": sum(not item["passed"] for item in line_row_audits),
                    "passed": all(item["passed"] for item in line_row_audits),
                }
                line_audit["passed"] = bool(line_audit["passed"] and line_audit["group_row_audit"]["passed"])
            else:
                line_audit = {"passed": True, "direction_count": 0, "maximum_relative_error": 0.0, "maximum_absolute_error": 0.0}
            if local_metric_groups:
                local_constraint = direct_constraints[1 + int(bool(len(corridor_crossing_target))) + int(bool(len(line_evidence_u)))]
                local_audit = {"passed": True, "direction_count": 0, "maximum_relative_error": 0.0, "maximum_absolute_error": 0.0}
                group_row_audits = [
                    _directional_gradient_audit(
                        lambda value, index=index: float(local_constraint["fun"](value)[index]),
                        lambda value, index=index: np.asarray(local_constraint["jac"](value), np.float64)[index],
                        feasible_start, direction_count=2, step=1e-7,
                    )
                    for index in range(len(local_metric_groups))
                ]
                local_audit["constraint_row_audit"] = {
                    "row_count": len(group_row_audits),
                    "failed_row_count": sum(not item["passed"] for item in group_row_audits),
                    "maximum_relative_error": max((item["maximum_relative_error"] for item in group_row_audits), default=0.0),
                    "maximum_absolute_error": max((item["maximum_absolute_error"] for item in group_row_audits), default=0.0),
                    "maximum_near_zero_absolute_error": max((item["near_zero_absolute_error"] for item in group_row_audits), default=0.0),
                    "failed_rows": [
                        {"key": list(local_metric_groups[index][0]), "maximum_relative_error": item["maximum_relative_error"], "maximum_absolute_error": item["maximum_absolute_error"], "directions": item["directions"]}
                        for index, item in enumerate(group_row_audits) if not item["passed"]
                    ],
                    "passed": all(item["passed"] for item in group_row_audits),
                }
                audit_metrics = cached_parts(feasible_start)[5]
                local_audit["component_values_at_audit_point"] = [
                    {
                        "key": list(key),
                        "value": float(audit_metrics[key][0]),
                        "limit": float(limit),
                        "ratio": float(audit_metrics[key][0] / limit),
                    }
                    for key, limit, _ in local_metric_specs
                ]
                failed_group_indices = [
                    index for index, item in enumerate(group_row_audits) if not item["passed"]
                ]
                local_audit["failed_row_component_audits"] = [
                    {
                        "group": list(local_metric_groups[index][0]),
                        "components": [
                            {
                                "metric": key[2],
                                **_directional_gradient_audit(
                                    lambda value, metric_key=key: float(cached_parts(value)[5][metric_key][0]),
                                    lambda value, metric_key=key: cached_parts(value)[5][metric_key][1],
                                    feasible_start, direction_count=2,
                                ),
                            }
                            for key, _, _ in local_metric_groups[index][1]
                        ],
                    }
                    for group_index in failed_group_indices
                    for index in [group_index]
                ]
                local_audit["passed"] = bool(local_audit["constraint_row_audit"]["passed"])
            else:
                local_audit = {"passed": True, "direction_count": 0, "maximum_relative_error": 0.0, "maximum_absolute_error": 0.0}
            gradient_audit_result = {
                "evidence": evidence_audit, "final_geometry": geometry_audit,
                "geometry_cost_upper_bound_gradient": geometry_cap_audit,
                "geometry_components": geometry_component_audit,
                "direct_monotone_derivative_coefficients": monotone_audit,
                "direct_crossing_pixel_corridor": crossing_audit,
                "direct_meridian_pixel_corridor": line_audit,
                "local_smoothness_percentile_constraints": local_audit,
                "passed": bool(evidence_audit["passed"] and geometry_audit["passed"] and geometry_cap_audit["passed"] and geometry_component_audit["passed"] and monotone_audit["passed"] and crossing_audit["passed"] and line_audit["passed"] and local_audit["passed"]),
                "direct_crossing_constraint_rows": int(len(corridor_crossing_target)),
                "direct_meridian_constraint_rows": int(len(line_evidence_u)),
                "feasible_start": {
                    "l1_control_change": feasible_start_l1_change,
                    "geometry_components": geometry_components_feasible_start,
                    "geometry_component_changes_from_identity": {
                        key: float(value - geometry_components_start.get(key, value))
                        for key, value in geometry_components_feasible_start.items()
                    },
                    "fixed_fault_metric_values": {
                        repr(key): float(value[0])
                        for key, value in identity_local_metrics.items()
                        if any(spec[0] == key and spec[2] == "fixed_fault" for spec in local_metric_specs)
                    },
                },
            }
            if not gradient_audit_result["passed"]:
                diagnostics = {
                    "ok": False, "revision": MERIDIAN_CORRESPONDENCE_REVISION,
                    "reason": "analytic_gradient_audit_failed", "solver_success": False,
                    "solution_available": False, "gradient_audit": gradient_audit_result,
                    "crossing_corridor_count": len(corridor_crossing_target),
                }
                return {**chart, "joint_spline_candidate": False, "meridian_correspondence_diagnostics": diagnostics}, diagnostics
            diagnostics = {
                "ok": True, "revision": MERIDIAN_CORRESPONDENCE_REVISION,
                "reason": None, "solver_success": None, "solution_available": False,
                "gradient_audit": gradient_audit_result,
                "crossing_corridor_count": len(corridor_crossing_target),
                "supported_track_count": len(records),
                "audit_only": True,
            }
            return {**chart, "joint_spline_candidate": False, "meridian_correspondence_diagnostics": diagnostics}, diagnostics
        fixed_metric_specs = [
            spec for spec in local_metric_specs
            if spec[2] == "fixed_fault"
            and float(identity_local_metrics[spec[0]][0]) > MERIDIAN_METRIC_ABSOLUTE_FLOOR
        ]
        fixed_metric_keys = {spec[0] for spec in fixed_metric_specs}
        normal_metric_groups = []
        for group_key, group_specs in local_groups_for_reduction(0.0):
            normal_specs = [spec for spec in group_specs if spec[0] not in fixed_metric_keys]
            if normal_specs:
                normal_metric_groups.append((group_key, normal_specs))

        primary_constraints = make_slsqp_constraints(
            monotone_basis, monotone_fixed, monotone_minimum,
            metric_groups=normal_metric_groups,
        )
        def augment_primary_constraint_jacobian(augmented: np.ndarray, constraint: dict[str, Any]) -> np.ndarray:
            return _append_zero_augmented_jacobian(constraint["jac"](augmented[:-1]))

        primary_constraints = [
            {
                "type": "ineq",
                "fun": lambda augmented, constraint=constraint: constraint["fun"](augmented[:-1]),
                "jac": lambda augmented, constraint=constraint: augment_primary_constraint_jacobian(augmented, constraint),
            }
            for constraint in primary_constraints
        ]

        def minimax_constraint_values(augmented: np.ndarray) -> np.ndarray:
            if not fixed_metric_specs:
                return np.asarray([float(augmented[-1])], np.float64)
            metrics = cached_parts(augmented[:-1])[5]
            ratios = np.asarray([
                metrics[key][0] / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
                for key, _, _ in fixed_metric_specs
            ], np.float64)
            ratio_gradients = np.vstack([
                metrics[key][1] / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
                for key, _, _ in fixed_metric_specs
            ])
            worst_ratio, _ = _smooth_max_with_gradient(
                ratios, ratio_gradients, MERIDIAN_MINIMAX_SOFTMAX_TEMPERATURE,
            )
            return np.asarray([float(augmented[-1]) - worst_ratio], np.float64)

        def minimax_constraint_jacobian(augmented: np.ndarray) -> np.ndarray:
            if not fixed_metric_specs:
                return np.asarray([np.concatenate((np.zeros(free_count, np.float64), np.ones(1, np.float64)))])
            metrics = cached_parts(augmented[:-1])[5]
            ratios = np.asarray([
                metrics[key][0] / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
                for key, _, _ in fixed_metric_specs
            ], np.float64)
            ratio_gradients = np.vstack([
                metrics[key][1] / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
                for key, _, _ in fixed_metric_specs
            ])
            _, worst_ratio_gradient = _smooth_max_with_gradient(
                ratios, ratio_gradients, MERIDIAN_MINIMAX_SOFTMAX_TEMPERATURE,
            )
            return np.asarray([np.concatenate((-worst_ratio_gradient, np.ones(1, np.float64)))])

        primary_constraints.append({
            "type": "ineq", "fun": minimax_constraint_values, "jac": minimax_constraint_jacobian,
        })
        starting_ratios = [
            cached_parts(feasible_start)[5][key][0]
            / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
            for key, _, _ in fixed_metric_specs
        ]
        starting_smooth_max, _ = _smooth_max_with_gradient(
            np.asarray(starting_ratios, np.float64),
            np.zeros((len(starting_ratios), 0), np.float64),
            MERIDIAN_MINIMAX_SOFTMAX_TEMPERATURE,
        )
        minimax_start = np.concatenate((feasible_start, [starting_smooth_max + 1e-4]))
        minimax_objective_scale = max(float(minimax_start[-1]), 1.0)
        minimax_geometry_scale = max(float(geometry_objective_start or 0.0), 1.0)
        augmented_result = minimize(
            lambda value: (
                float(value[-1]) / minimax_objective_scale
                + MERIDIAN_MINIMAX_GEOMETRY_TIEBREAK
                * geometry_objective(value[:-1]) / minimax_geometry_scale
            ),
            minimax_start,
            jac=lambda value: np.concatenate((
                MERIDIAN_MINIMAX_GEOMETRY_TIEBREAK
                * geometry_gradient(value[:-1]) / minimax_geometry_scale,
                [1.0 / minimax_objective_scale],
            )),
            method="SLSQP",
            bounds=[(None, None)] * free_count + [(0.0, None)],
            constraints=primary_constraints,
            options={"maxiter": 600, "ftol": 1e-10, "disp": False},
        )
        minimax_parameters = np.asarray(augmented_result.x[:-1], np.float64)
        minimax_optimum = float(augmented_result.x[-1])
        minimax_solver_success = bool(augmented_result.success)
        exact_fixed_failures = [
            list(key) for key, limit, _ in fixed_metric_specs
            if cached_parts(minimax_parameters)[5][key][0] > limit + 1e-8
        ]
        minimax_target_met = bool(minimax_solver_success and not exact_fixed_failures)
        geometry_homotopy_complete = minimax_target_met
        geometry_result = augmented_result
        geometry_result.x = minimax_parameters
        geometry_result.fun = float(geometry_objective(minimax_parameters))
        geometry_result.success = minimax_solver_success
        if not minimax_solver_success:
            geometry_result.message = str(augmented_result.message)
        elif exact_fixed_failures:
            geometry_result.message = "minimax_smoothness_target_not_reached: " + repr(exact_fixed_failures)
        else:
            geometry_result.message = "smoothness_minimax_target_met"
        geometry_homotopy_attempts.append({
            "method": "auxiliary_variable_minimax",
            "geometry_objective_tiebreak_weight": MERIDIAN_MINIMAX_GEOMETRY_TIEBREAK,
            "geometry_objective_tiebreak_scale": minimax_geometry_scale,
            "solver_success": minimax_solver_success,
            "target_met": minimax_target_met,
            "target_reduction_ratio": 0.5,
            "worst_baseline_metric_ratio": minimax_optimum,
            "solver_message": str(augmented_result.message),
            "iterations": int(augmented_result.nit),
            "objective_cost": float(geometry_result.fun),
            "failed_fixed_metrics": exact_fixed_failures,
        })
        geometry_objective_minimax = float(geometry_objective(minimax_parameters))
        geometry_components_minimax = dict(objective_parts(minimax_parameters)[4])

        if minimax_target_met:
            minimax_ratio_limit = max(minimax_optimum * 1.01, minimax_optimum + 1e-8)

            def minimax_preservation_values(value: np.ndarray) -> np.ndarray:
                if not fixed_metric_specs:
                    return np.asarray([minimax_ratio_limit], np.float64)
                metrics = cached_parts(value)[5]
                ratios = np.asarray([
                    metrics[key][0] / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
                    for key, _, _ in fixed_metric_specs
                ], np.float64)
                ratio_gradients = np.vstack([
                    metrics[key][1] / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
                    for key, _, _ in fixed_metric_specs
                ])
                worst_ratio, _ = _smooth_max_with_gradient(
                    ratios, ratio_gradients, MERIDIAN_MINIMAX_SOFTMAX_TEMPERATURE,
                )
                return np.asarray([
                    minimax_ratio_limit - worst_ratio
                ], np.float64)

            def minimax_preservation_jacobian(value: np.ndarray) -> np.ndarray:
                if not fixed_metric_specs:
                    return np.zeros((1, free_count), np.float64)
                metrics = cached_parts(value)[5]
                ratios = np.asarray([
                    metrics[key][0] / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
                    for key, _, _ in fixed_metric_specs
                ], np.float64)
                ratio_gradients = np.vstack([
                    metrics[key][1] / max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
                    for key, _, _ in fixed_metric_specs
                ])
                _, worst_ratio_gradient = _smooth_max_with_gradient(
                    ratios, ratio_gradients, MERIDIAN_MINIMAX_SOFTMAX_TEMPERATURE,
                )
                return -worst_ratio_gradient[None, :]

            geometry_constraints = make_slsqp_constraints(
                monotone_basis, monotone_fixed, monotone_minimum,
                metric_groups=normal_metric_groups,
            )
            geometry_constraints.append({
                "type": "ineq", "fun": minimax_preservation_values, "jac": minimax_preservation_jacobian,
            })
            geometry_solver_scale = max(float(np.linalg.norm(geometry_gradient(minimax_parameters))), 1.0)
            geometry_result = minimize(
                lambda value: geometry_objective(value) / geometry_solver_scale,
                minimax_parameters,
                jac=lambda value: geometry_gradient(value) / geometry_solver_scale,
                method="SLSQP",
                constraints=geometry_constraints,
                options={"maxiter": 400, "ftol": 1e-9, "disp": False},
            )
            geometry_result.fun = float(geometry_objective(geometry_result.x))
            geometry_objective_optimum = float(geometry_result.fun)
            geometry_components_optimum = dict(objective_parts(geometry_result.x)[4])
            geometry_homotopy_attempts.append({
                "method": "geometry_smoothness_tiebreak_with_minimax_preserved",
                "solver_success": bool(geometry_result.success),
                "solver_message": str(geometry_result.message),
                "iterations": int(geometry_result.nit),
                "objective_cost": geometry_objective_optimum,
                "minimax_ratio_limit": minimax_ratio_limit,
            })

        if minimax_target_met and geometry_result.success:
            geometry_evidence_limit = max(
                float(geometry_objective_optimum) * 1.01,
                float(geometry_objective_optimum) + 1e-8,
            )
            evidence_constraints = make_slsqp_constraints(
                monotone_basis, monotone_fixed, monotone_minimum,
                maximum_geometry_cost=geometry_evidence_limit,
                metric_groups=normal_metric_groups,
            )
            evidence_constraints.append({
                "type": "ineq", "fun": minimax_preservation_values, "jac": minimax_preservation_jacobian,
            })
            evidence_start = np.asarray(geometry_result.x, np.float64)
            evidence_solver_scale = max(float(np.linalg.norm(evidence_gradient(evidence_start))), 1.0)
            result = minimize(
                lambda value: evidence_objective(value) / evidence_solver_scale,
                evidence_start,
                jac=lambda value: evidence_gradient(value) / evidence_solver_scale,
                method="SLSQP",
                constraints=evidence_constraints,
                options={"maxiter": 400, "ftol": 1e-9, "disp": False},
            )
            result.fun = float(evidence_objective(result.x))
        elif minimax_target_met:
            result = geometry_result
        else:
            result = geometry_result
        parameters = np.asarray(result.x, np.float64)
        geometry_objective_final = float(geometry_objective(parameters))
        geometry_components_final = dict(objective_parts(parameters)[4])
        if result.success:
            monotone_slack = monotone_fixed + monotone_basis @ parameters - monotone_minimum
            direct_crossing_slack = (
                make_slsqp_constraints(monotone_basis, monotone_fixed, monotone_minimum)[1]["fun"](parameters)
                if len(corridor_crossing_target) else np.empty(0, np.float64)
            )
            if min(float(np.min(monotone_slack)), float(np.min(direct_crossing_slack)) if len(direct_crossing_slack) else 0.0) < -1e-7:
                result.success = False
                result.message = f"{result.message}; final nonlinear constraint verification failed"
    else:
        parameters = starting_parameters.copy()
    monotonicity_refinements = 0
    monotonicity_refinement_infeasible = False
    dense_u = np.linspace(0.0, 1.0, 513, dtype=np.float64)
    dense_v = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    dense_grid_u, dense_grid_v = np.meshgrid(dense_u, dense_v)
    controls = np.vstack((np.zeros((1, nv)), parameters.reshape(nu - 2, nv), np.ones((1, nv)))).astype(np.float64)
    warp = {"degree": DEGREE, "u_knots": np.asarray(ku, np.float64), "v_knots": np.asarray(kv, np.float64), "control_points": controls}
    warped = {**base, "horizontal_warp": warp}

    before = np.linalg.norm(_evaluate_base_joint_spline(base, obs_u, obs_v).astype(np.float64) - obs_points, axis=1)
    after = np.linalg.norm(evaluate_joint_spline(warped, obs_u, obs_v).astype(np.float64) - obs_points, axis=1)
    fit_solution_converged = bool(result is not None and result.success and feasible_start_found)
    per_track = []
    offset = 0
    for item in records:
        count = len(item["u"])
        old_error, new_error = before[offset:offset + count], after[offset:offset + count]
        crossing_rows = []
        for anchor in item["crossings"]:
            u0, v0 = float(us[int(item["col"])]), float(vs[int(anchor["row"])])
            raw_xy = np.asarray(anchor["xy"], np.float64)
            old_xy = _evaluate_base_joint_spline(base, u0, v0).reshape(2).astype(np.float64)
            new_xy = evaluate_joint_spline(warped, u0, v0).reshape(2).astype(np.float64)
            crossing_rows.append({
                "row": int(anchor["row"]), "latitude_id": anchor["latitude_id"], "observed_xy": raw_xy.tolist(),
                "before_error_px": float(np.linalg.norm(old_xy - raw_xy)),
                "after_error_px": float(np.linalg.norm(new_xy - raw_xy)),
                "minimum_reachable_error_px": float(anchor["minimum_reachable_error_px"]),
                "optimization_error_px": float(np.linalg.norm(new_xy - np.asarray(anchor["fit_target_xy"], np.float64))) if fit_solution_converged else None,
                "evidence": anchor["evidence"], "color_support": anchor["color_support"],
                "track_provenance": anchor["track_provenance"],
                "target_u": float(anchor.get("target_u", u0)),
                "fitted_u": float(_evaluate_horizontal_warp(warp, u0, v0)) if fit_solution_converged else None,
            })
        endpoint_rows = [crossing_rows[0], crossing_rows[-1]] if crossing_rows else []
        endpoint_before = float(np.mean([row["before_error_px"] for row in endpoint_rows])) if endpoint_rows else None
        endpoint_after = float(np.mean([row["after_error_px"] for row in endpoint_rows])) if endpoint_rows else None
        roughness_zones = {}
        for zone, low, high in MERIDIAN_ROUGHNESS_ZONES:
            old_roughness = _meridian_roughness(base, float(us[int(item["col"])]), low, high)
            new_roughness = _meridian_roughness(warped, float(us[int(item["col"])]), low, high)
            fixed_region_zones = chart.get("meridian_correspondence_fixed_regions", {}).get(item["track_id"], [])
            fixed_fault = (
                item["track_id"] == "m06"
                or (item["track_id"] == "m08" and zone == "middle")
                or zone in fixed_region_zones
            )
            metric_rows = {}
            region_pass = True
            for key in ("turning_jitter_p95_deg", "log_scale_jitter_p95", "shear_jitter_p95"):
                old_value, new_value = float(old_roughness[key]), float(new_roughness[key])
                if old_value <= MERIDIAN_METRIC_ABSOLUTE_FLOOR:
                    passed = new_value <= old_value + MERIDIAN_METRIC_ABSOLUTE_FLOOR
                    reduction = None
                elif fixed_fault:
                    passed = new_value <= 0.5 * old_value + MERIDIAN_METRIC_ABSOLUTE_FLOOR
                    reduction = 1.0 - new_value / old_value
                else:
                    passed = new_value <= 1.05 * old_value + MERIDIAN_METRIC_ABSOLUTE_FLOOR
                    reduction = 1.0 - new_value / old_value
                metric_rows[key] = {
                    "before": old_value, "after": new_value, "reduction_ratio": reduction,
                    "passed": bool(passed),
                    "limit": "preserve_near_zero" if old_value <= MERIDIAN_METRIC_ABSOLUTE_FLOOR else ("at_least_50_percent_reduction" if fixed_fault else "no_more_than_5_percent_regression"),
                }
                region_pass &= bool(passed)
            roughness_zones[zone] = {
                "before": old_roughness, "after": new_roughness,
                "turning_jitter_reduction_ratio": float(1.0 - new_roughness["turning_jitter_p95_deg"] / max(old_roughness["turning_jitter_p95_deg"], 1e-8)),
                "log_scale_jitter_reduction_ratio": float(1.0 - new_roughness["log_scale_jitter_p95"] / max(old_roughness["log_scale_jitter_p95"], 1e-8)),
                "shear_jitter_reduction_ratio": float(1.0 - new_roughness["shear_jitter_p95"] / max(old_roughness["shear_jitter_p95"], 1e-8)),
                "fixed_fault_region": fixed_fault,
                "acceptance_metrics": metric_rows, "acceptance_passed": region_pass,
            }
        per_track.append({
            "track_id": item["track_id"], "col": int(item["col"]), "sample_count": count,
            "before_p95_px": float(np.percentile(old_error, 95)), "after_p95_px": float(np.percentile(new_error, 95)),
            "before_max_px": float(np.max(old_error)), "after_max_px": float(np.max(new_error)),
            "p95_reduction_ratio": float(1.0 - np.percentile(new_error, 95) / max(np.percentile(old_error, 95), 1e-6)),
            "evidence_corridor_passed": bool(np.percentile(new_error, 95) <= stroke_scale and np.max(new_error) <= 2.0 * stroke_scale),
            "evidence_corridor_tolerance_px": stroke_scale,
            "crossings": crossing_rows, "endpoint_rows": [int(row["row"]) for row in endpoint_rows],
            "endpoint_before_mean_px": endpoint_before, "endpoint_after_mean_px": endpoint_after,
            "endpoint_reduction_ratio": None if endpoint_before is None else float(1.0 - endpoint_after / max(endpoint_before, 1e-6)),
            "dynamic_window_limited_sample_count": item["window_limited_sample_count"],
            "dynamic_window_limited_sample_fraction": item["window_limited_sample_fraction"],
            "roughness_zones": roughness_zones,
        })
        offset += count

    probe = np.linspace(0.0, 1.0, 513)
    probe_u, probe_v = np.meshgrid(probe, np.linspace(0.0, 1.0, 65))
    mapped_probe = _evaluate_horizontal_warp(warp, probe_u, probe_v)
    derivative_probe = _evaluate_horizontal_warp_du(warp, probe_u, probe_v)
    control_increments = np.diff(controls, axis=0)
    minimum_control_increment = float(np.min(control_increments))
    derivative_denominators = np.asarray([
        ku[index + DEGREE + 1] - ku[index + 1] for index in range(nu - 1)
    ], np.float64)
    derivative_coefficients = DEGREE * control_increments / derivative_denominators[:, None]
    minimum_derivative_coefficient = float(np.min(derivative_coefficients))
    horizontal_scale_ratio = derivative_probe
    sampled_horizontal_increment = np.diff(mapped_probe, axis=1)
    monotone = bool(minimum_derivative_coefficient >= MERIDIAN_WARP_MINIMUM_DERIVATIVE - 1e-7 and np.min(derivative_probe) > 0.0 and np.max(np.abs(mapped_probe[:, 0])) < 1e-6 and np.max(np.abs(mapped_probe[:, -1] - 1.0)) < 1e-6)
    solution_available = bool(result is not None and result.success and feasible_start_found)
    latitude_errors = []
    dense_u = np.linspace(0.0, 1.0, 8193)
    for value in np.linspace(0.0, 1.0, max(2 * len(vs) - 1, 3)):
        vv = np.full_like(dense_u, value)
        old_line = _evaluate_base_joint_spline(base, dense_u, vv).astype(np.float64)
        mapped_u = _evaluate_horizontal_warp(warp, dense_u, vv)
        inverse_u = np.interp(dense_u, mapped_u, dense_u)
        new_line = evaluate_joint_spline(warped, inverse_u, vv).astype(np.float64)
        latitude_errors.extend(np.linalg.norm(old_line - new_line, axis=1).tolist())
    latitude_max = float(max(latitude_errors, default=float("inf")))
    row_correspondence: dict[int, list[dict[str, Any]]] = {}
    for item in per_track:
        for crossing in item.get("crossings", []):
            row_correspondence.setdefault(int(crossing["row"]), []).append({
                "track_id": item["track_id"], "col": int(item["col"]),
                "target_u": float(crossing["target_u"]), "fitted_u": crossing["fitted_u"],
                "optimization_error_px": crossing["optimization_error_px"],
                "observed_evidence_error_px": float(crossing["after_error_px"]),
            })
    row_order_diagnostics = []
    required_scale_ratios = []
    for row, entries in sorted(row_correspondence.items()):
        entries.sort(key=lambda entry: entry["col"])
        target_gaps = np.diff([entry["target_u"] for entry in entries])
        fitted_values = [entry["fitted_u"] for entry in entries]
        fitted_gaps = np.diff(fitted_values) if all(value is not None for value in fitted_values) else np.empty(0)
        target_knots = [(0.0, 0.0)] + [(float(us[entry["col"]]), float(entry["target_u"])) for entry in entries] + [(1.0, 1.0)]
        interval_ratios = [
            (right[1] - left[1]) / (right[0] - left[0])
            for left, right in zip(target_knots, target_knots[1:])
            if right[0] - left[0] > 1e-8
        ]
        required_scale_ratios.extend(interval_ratios)
        row_order_diagnostics.append({
            "row": row, "entries": entries, "minimum_target_gap": float(np.min(target_gaps)) if len(target_gaps) else None,
            "target_order_ok": bool(np.all(target_gaps > 1e-5)),
            "fitted_order_ok": bool(np.all(fitted_gaps > 1e-5)) if len(fitted_gaps) else None,
            "maximum_crossing_fit_error_px": max((entry["observed_evidence_error_px"] for entry in entries), default=None),
            "maximum_crossing_projection_error_px": max((entry["optimization_error_px"] for entry in entries if entry["optimization_error_px"] is not None), default=None),
            "maximum_observed_evidence_error_px": max((entry["observed_evidence_error_px"] for entry in entries), default=0.0),
            "required_target_scale_ratio_max": max(interval_ratios, default=None),
        })
    crossing_order_ok = fit_solution_converged and all(
        item["target_order_ok"] and item["fitted_order_ok"] is not False for item in row_order_diagnostics
    )
    crossing_fit_max = max((item["maximum_crossing_fit_error_px"] for item in row_order_diagnostics if item["maximum_crossing_fit_error_px"] is not None), default=float("inf"))
    reliable_conflicts = [
        {"track_id": item["track_id"], "row": crossing["row"], "latitude_id": crossing["latitude_id"],
         "minimum_reachable_error_px": crossing["minimum_reachable_error_px"],
         "tolerance_px": max(float(stroke_width_px), 1.0)}
        for item in per_track for crossing in item["crossings"]
        if crossing["evidence"] == "strong" and crossing["minimum_reachable_error_px"] > max(float(stroke_width_px), 1.0)
    ]
    optimization_crossing_failures = [
        {
            "track_id": item["track_id"], "row": crossing["row"], "latitude_id": crossing["latitude_id"],
            "minimum_reachable_error_px": crossing["minimum_reachable_error_px"],
            "optimization_error_px": crossing["optimization_error_px"],
            "observed_evidence_error_px": crossing["after_error_px"],
            "tolerance_px": max(float(stroke_width_px), 1.0),
        }
        for item in per_track for crossing in item["crossings"]
        if solution_available
        and crossing["evidence"] == "strong"
        and crossing["minimum_reachable_error_px"] <= max(float(stroke_width_px), 1.0)
        and crossing["after_error_px"] > max(float(stroke_width_px), 1.0)
    ]
    crossing_fit_ok = (
        crossing_order_ok and crossing_fit_max <= max(float(stroke_width_px), 1.0)
        and not reliable_conflicts and not optimization_crossing_failures and not identity_crossing_conflicts
    )
    smoothness_failures = [
        {"track_id": track["track_id"], "column": track["col"], "zone": zone}
        for track in per_track for zone, values in track["roughness_zones"].items()
        if not values["acceptance_passed"]
    ]
    final_local_metrics = objective_parts(parameters)[5]
    final_fixed_metric_ratios = []
    for key, _, _ in fixed_metric_specs:
        baseline_value = max(float(identity_local_metrics[key][0]), MERIDIAN_METRIC_ABSOLUTE_FLOOR)
        final_value = float(final_local_metrics[key][0])
        final_fixed_metric_ratios.append({
            "key": list(key), "baseline": float(identity_local_metrics[key][0]),
            "final": final_value, "ratio": final_value / baseline_value,
        })
    final_fixed_metric_ratios.sort(key=lambda item: item["ratio"], reverse=True)
    local_failure_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key, limit, _ in local_metric_specs:
        value = float(final_local_metrics[key][0])
        if value <= float(limit) + 1e-8:
            continue
        track_id, zone, metric_name = key
        local_failure_groups.setdefault((track_id, zone), []).append({
            "metric": metric_name, "value": value, "limit": float(limit),
        })
    reported_smoothness_failures = {
        (str(item["track_id"]), str(item["zone"])): item
        for item in smoothness_failures
    }
    for (track_id, zone), failed_metrics in local_failure_groups.items():
        failure = reported_smoothness_failures.get((track_id, zone))
        if failure is None:
            parameter_u = None
            if track_id.startswith("probe-u-"):
                parameter_u = float(track_id.removeprefix("probe-u-"))
            failure = {"track_id": track_id, "column": None, "parameter_u": parameter_u, "zone": zone}
            smoothness_failures.append(failure)
            reported_smoothness_failures[(track_id, zone)] = failure
        failure["optimizer_metric_failures"] = failed_metrics
    evidence_corridor_failures = [
        {"track_id": track["track_id"], "column": track["col"], "p95_px": track["after_p95_px"], "max_px": track["after_max_px"]}
        for track in per_track if not track["evidence_corridor_passed"]
    ]
    if len(corridor_crossing_target) and solution_available:
        fitted_corridors = corridor_crossing_fixed + corridor_crossing_basis @ parameters
        corridor_violations = np.maximum(corridor_crossing_lower - fitted_corridors, 0.0) + np.maximum(fitted_corridors - corridor_crossing_upper, 0.0)
        crossing_corridor_max_violation_u = float(np.max(corridor_violations))
    else:
        crossing_corridor_max_violation_u = 0.0 if not len(corridor_crossing_target) else None
    m06 = next((item for item in per_track if item["track_id"] == "m06"), None)
    solver_ok = bool(result is not None and result.success and feasible_start_found and np.all(np.isfinite(parameters)))
    solver_failure_class = None
    if not solver_ok and result is not None:
        solver_failure_class = {
            8: "line_search_stalled",
            9: "iteration_limit",
        }.get(int(getattr(result, "status", -1)), "optimizer_failed")
    failure_reason = None
    if reliable_conflicts:
        failure_reason = "reliable_crossing_unreachable_on_frozen_latitude"
    elif monotonicity_refinement_infeasible:
        failure_reason = "monotonicity_control_coefficient_infeasible"
    elif not feasible_start_found:
        failure_reason = "reliable_crossing_constraints_infeasible"
    elif minimax_solver_success and not minimax_target_met:
        failure_reason = "local_smoothness_target_not_reached"
    elif not solver_ok:
        failure_reason = "geometry_optimizer_not_converged"
    elif latitude_max > 0.125:
        failure_reason = "latitude_geometry_preservation_exceeded"
    elif not monotone:
        failure_reason = "horizontal_warp_not_strictly_monotone"
    elif identity_crossing_conflicts or not crossing_order_ok:
        failure_reason = "crossing_identity_order_conflict"
    elif optimization_crossing_failures:
        failure_reason = "reachable_crossing_optimizer_residual_exceeds_tolerance"
    elif evidence_corridor_failures:
        failure_reason = "meridian_evidence_pixel_corridor_not_met"
    elif smoothness_failures:
        failure_reason = "local_smoothness_regression_or_target_not_met"
    summary = {
        "ok": solver_ok and monotone and latitude_max <= 0.125 and crossing_fit_ok and not smoothness_failures and not evidence_corridor_failures,
        "revision": MERIDIAN_CORRESPONDENCE_REVISION,
        "reason": failure_reason,
        "monotone": monotone, "control_shape": [nu, nv], "solver_success": solver_ok,
        "solution_available": solution_available,
        "candidate_geometry_status": "optimized" if solution_available else ("rejected_optimization" if result is not None else "frozen_fallback"),
        "solver_message": str(result.message) if result is not None else "No monotone control net satisfies all reliable crossing corridors",
        "solver_failure_class": solver_failure_class,
        "maximum_crossing_target_error_px": max((crossing["optimization_error_px"] for item in per_track for crossing in item["crossings"] if crossing["optimization_error_px"] is not None), default=None),
        "reliable_crossing_corridor_count": int(len(corridor_crossing_target)),
        "reliable_crossing_corridor_max_violation_u": crossing_corridor_max_violation_u,
        "reliable_crossing_corridor_monotone_feasible": feasible_start_found,
        "crossing_constraint_type": "nonlinear_image_space_pixel_distance_corridors",
        "smoothness_gate": {
            "passed": not smoothness_failures,
            "metric_source": "same analytic final-geometry derivatives as objective",
            "normal_region_max_regression_ratio": 0.05,
            "fixed_region_required_reduction_ratio": 0.5,
            "absolute_floor": MERIDIAN_METRIC_ABSOLUTE_FLOOR,
            "constraint_scale": MERIDIAN_METRIC_CONSTRAINT_SCALE,
            "softmin_temperature": MERIDIAN_METRIC_SOFTMIN_TEMPERATURE,
            "minimax_softmax_temperature": MERIDIAN_MINIMAX_SOFTMAX_TEMPERATURE,
            "failures": smoothness_failures,
        },
        "geometry_component_diagnostics": {
            "global_caps_enforced": False,
            "global_caps_replacement": "per_track_zone_local_metrics_and_geometry_objective_tiebreak",
            "baseline_source": "unwarped_identity_F0",
            "reference": geometry_components_start,
            "feasible_start": geometry_components_feasible_start,
            "at_minimax": geometry_components_minimax,
            "after_geometry_smoothing": geometry_components_optimum,
            "final": geometry_components_final,
        },
        "meridian_evidence_gate": {
            "passed": not evidence_corridor_failures,
            "p95_tolerance_px": stroke_scale,
            "maximum_tolerance_px": 2.0 * stroke_scale,
            "failures": evidence_corridor_failures,
        },
        "gradient_audit": gradient_audit_result,
        "primary_smoothness_minimax": {
            "method": "auxiliary_variable_smooth_max_over_fixed_fault_metrics",
            "constraint_row_count": 1 if fixed_metric_specs else 0,
            "normal_region_constraint_row_count": len(normal_metric_groups),
            "target_applicable": bool(fixed_metric_specs),
            "fixed_metric_count": len(fixed_metric_specs),
            "solver_success": minimax_solver_success,
            "target_met": minimax_target_met,
            "worst_baseline_metric_ratio": minimax_optimum if fixed_metric_specs else None,
            "actual_worst_final_metric_ratio": final_fixed_metric_ratios[0]["ratio"] if final_fixed_metric_ratios else None,
            "worst_final_metric": final_fixed_metric_ratios[0] if final_fixed_metric_ratios else None,
            "top_final_metrics": final_fixed_metric_ratios[:10],
            "required_reduction_ratio": 0.5,
            "failed_metrics": geometry_homotopy_attempts[-1].get("failed_fixed_metrics", []) if geometry_homotopy_attempts else [],
            "iterations": geometry_homotopy_attempts[-1].get("iterations") if geometry_homotopy_attempts else None,
        },
        "monotonicity_infeasibility_witness": infeasibility_witness,
        "crossing_anchor_count": sum(len(item["crossings"]) for item in per_track),
        "minimum_horizontal_control_increment": minimum_control_increment,
        "minimum_horizontal_derivative_control_coefficient": minimum_derivative_coefficient,
        "minimum_sampled_horizontal_increment": float(np.min(sampled_horizontal_increment)),
        "minimum_sampled_horizontal_derivative": float(np.min(derivative_probe)),
        "minimum_collocation_horizontal_derivative": float(np.min(derivative_probe)),
        "minimum_collocation_derivative_slack": float(np.min(monotone_fixed + monotone_basis @ parameters - monotone_minimum)) if feasible_start_found else None,
        "monotonicity_refinements": monotonicity_refinements,
        "minimum_control_spacing_ratio": float(np.min(control_increments / identity_increments[:, None])),
        "horizontal_scale_ratio_p05": float(np.percentile(horizontal_scale_ratio, 5)),
        "horizontal_scale_ratio_min": float(np.min(horizontal_scale_ratio)),
        "horizontal_scale_ratio_max": float(np.max(horizontal_scale_ratio)),
        "required_target_scale_ratio_max": float(max(required_scale_ratios, default=0.0)),
        "regularization": {"displacement_weight": MERIDIAN_DISPLACEMENT_WEIGHT, "final_geometry_highpass_weight": smoothing_weight, "minimax_geometry_tiebreak_weight": MERIDIAN_MINIMAX_GEOMETRY_TIEBREAK, "gap_smoothness_multiplier": MERIDIAN_GAP_SMOOTHNESS_MULTIPLIER, "gap_interpolation_weight": MERIDIAN_GAP_INTERPOLATION_WEIGHT, "minimum_horizontal_derivative": MERIDIAN_WARP_MINIMUM_DERIVATIVE, "highpass_samples": MERIDIAN_SMOOTH_SAMPLE_COUNT, "highpass_window": MERIDIAN_SMOOTH_WINDOW, "crossings": "continuous_color_provenance_verified_direct_pixel_distance", "crossing_constraint_type": "nonlinear_pixel_corridors", "line_distance_smoothing_fraction_of_stroke": 0.01, "monotonicity": "positive_tensor_bspline_derivative_coefficients", "control_shape_initial": list(MERIDIAN_WARP_INITIAL_SHAPE), "control_shape_maximum": list(MERIDIAN_WARP_MAX_SHAPE), "control_shape_refinement_limit": list(refinement_limit_shape), "v_knot_strategy": "four_transition_knots_per_boundary_then_uniform_center_band", "v_transition_boundaries": [high for _, _, high in MERIDIAN_ROUGHNESS_ZONES[:-1]], "v_transition_node_offsets_in_widths": [-1.0, -0.5, 0.0, 0.5], "v_transition_half_width": MERIDIAN_ROUGHNESS_TRANSITION_WIDTH / 2.0, "v_transition_full_width": MERIDIAN_ROUGHNESS_TRANSITION_WIDTH, "smooth_u_sample_count": len(smooth_us), "smooth_u_sampling": "meridians_midcolumns_and_spline_knot_span_probes", "smooth_v_sampling": "shared_central_reference_v", "longitudinal_smoothing": "local_quadratic_in_image_arc_length", "cross_column_smoothing": "local_quadratic_highpass_in_nonuniform_u", "cross_column_highpass_window": MERIDIAN_SMOOTH_WINDOW, "smooth_metrics": ["final_tangent", "final_log_scales_fixed_center_reference", "final_shear", "cross_column_local_quadratic_highpass"], "sampling_weights": "single_normalized_nonuniform_uv_quadrature", "diagnostic_sampling_counts": [161, 321, 641], "diagnostic_convergence_gate": "relative_metric_delta_321_to_641_le_0.05"},
        "geometry_component_weights": geometry_component_weights,
        "support_gap_smoothing_intervals": support_gap_diagnostics,
        "gap_interpolation_priors": gap_prior_diagnostics,
        "monotonicity_projection": monotonicity_projection,
        "solver_iterations": 0 if result is None else int(result.nit), "supported_track_count": len(records),
        "geometry_objective": {
            "start": geometry_objective_start,
            "stage1_minimax_cost": geometry_objective_minimax,
            "stage2_smoothness_optimum": geometry_objective_optimum,
            "final_after_evidence_refinement": geometry_objective_final,
            "evidence_refinement_upper_bound": geometry_evidence_limit,
            "evidence_refinement_upper_bound_respected": bool(
                geometry_evidence_limit is not None and geometry_objective_final is not None
                and geometry_objective_final <= geometry_evidence_limit + 1e-7
            ),
            "evidence_refinement_upper_bound_excess": None if geometry_evidence_limit is None or geometry_objective_final is None
            else float(max(geometry_objective_final - geometry_evidence_limit, 0.0)),
            "components_start": geometry_components_start,
            "components_after_minimax": geometry_components_minimax,
            "components_stage1_optimum": geometry_components_optimum,
            "components_final": geometry_components_final,
            "solver_gradient_scale": geometry_solver_scale,
            "evidence_solver_gradient_scale": evidence_solver_scale,
            "homotopy_attempts": geometry_homotopy_attempts,
            "stage2_geometry_solver_success": bool(geometry_result.success) if result is not None and feasible_start_found else False,
        },
        "supported_sample_count": int(len(obs_u)), "latitude_bidirectional_max_deviation_px": latitude_max,
        "meridian_evidence_before_p95_px": float(np.percentile(before, 95)),
        "meridian_evidence_after_p95_px": float(np.percentile(after, 95)),
        "meridian_evidence_reduction_ratio": float(1.0 - np.percentile(after, 95) / max(np.percentile(before, 95), 1e-6)),
        "tracks": per_track, "correspondence": correspondence_diagnostics,
        "reliable_crossing_conflicts": reliable_conflicts,
        "optimization_crossing_failures": optimization_crossing_failures,
        "crossing_identity_conflicts": identity_crossing_conflicts,
        "row_correspondence": row_order_diagnostics,
        "crossing_correspondence": {
            "order_ok": crossing_order_ok, "fit_ok": crossing_fit_ok,
            "max_optimization_error_px": crossing_fit_max if solution_available else None,
            "max_observed_evidence_error_px": max((row["maximum_observed_evidence_error_px"] for row in row_order_diagnostics), default=float("inf")),
            "tolerance_px": float(stroke_width_px),
        },
        "fixed_region_metrics": {
            "m06_endpoint_reduction_ratio": None if m06 is None else m06.get("endpoint_reduction_ratio"),
            "m06_endpoint_before_mean_px": None if m06 is None else m06.get("endpoint_before_mean_px"),
            "m06_endpoint_after_mean_px": None if m06 is None else m06.get("endpoint_after_mean_px"),
            "m06_crossings": [] if m06 is None else m06.get("crossings", []),
            "m06_roughness_zones": {} if m06 is None else m06.get("roughness_zones", {}),
        },
        "control_points": controls.tolist(), "u_knots": ku.tolist(), "v_knots": kv.tolist(),
        "control_shape_refinement_limit": list(refinement_limit_shape),
        "objective_cost": 0.0 if result is None else float(result.fun),
    }
    candidate = {**chart, "joint_spline": warped, "geometry_revision": MERIDIAN_CORRESPONDENCE_REVISION}
    samples = max(129, (len(vs) - 1) * 12 + 1)
    meridians = []
    for col, value in enumerate(us):
        param = np.linspace(0.0, 1.0, samples, dtype=np.float32)
        line = evaluate_joint_spline(warped, np.full_like(param, value), param)
        meridians.append({**chart["meridians"][col], "polyline": line.tolist(), "state": "meridian_correspondence_candidate", "order_coord": float(value)})
    latitudes = []
    for row, value in enumerate(vs):
        param = np.linspace(0.0, 1.0, samples, dtype=np.float32)
        line = evaluate_joint_spline(warped, param, np.full_like(param, value))
        latitudes.append({**chart["latitudes"][row], "polyline": line.tolist(), "state": "meridian_correspondence_candidate", "order_coord": float(value)})
    intersections = []
    for hit in chart.get("intersections", []):
        updated = dict(hit)
        point = evaluate_joint_spline(warped, us[int(hit["meridian"])], vs[int(hit["latitude"])]).reshape(2)
        updated["xy"] = point.tolist()
        intersections.append(updated)
    candidate.update({"meridians": meridians, "latitudes": latitudes, "intersections": intersections, "joint_spline_candidate": True})
    candidate["meridian_correspondence_diagnostics"] = summary
    refinement_reasons = {
        "geometry_optimizer_not_converged",
        "reachable_crossing_optimizer_residual_exceeds_tolerance",
        "meridian_evidence_pixel_corridor_not_met",
        "local_smoothness_target_not_reached",
    }
    can_refine = (
        not summary["ok"] and failure_reason in refinement_reasons and not reliable_conflicts
        and (nu < refinement_limit_shape[0] or nv < refinement_limit_shape[1])
    )
    if can_refine:
        next_shape = (
            min(nu + 2, refinement_limit_shape[0]),
            min(nv + 2, refinement_limit_shape[1]),
        )
        refined_seed = _refine_warp_control_net(
            warp, next_shape, MERIDIAN_WARP_MAX_SHAPE, maximum_knots,
        )
        next_candidate, next_diagnostics = fit_meridian_correspondence(
            chart, extracted, rgb, stroke_width_px,
            _control_seed=refined_seed, _refinement_attempt=_refinement_attempt + 1,
            _maximum_knots=maximum_knots,
            _geometry_component_reference=geometry_components_start,
            _refinement_limit_shape=refinement_limit_shape,
        )
        prior_attempt = {
            "control_shape": [nu, nv], "reason": failure_reason,
            "solver_success": solver_ok, "solver_message": str(result.message) if result is not None else None,
            "geometry_component_reference": geometry_components_start,
            "global_component_caps_enforced": False,
            "geometry_homotopy_attempts": geometry_homotopy_attempts,
            "maximum_strong_crossing_error_px": max((row["after_error_px"] for item in per_track for row in item["crossings"] if row["evidence"] == "strong"), default=None),
        }
        next_diagnostics = dict(next_diagnostics)
        next_diagnostics["control_net_attempts"] = [prior_attempt, *next_diagnostics.get("control_net_attempts", [])]
        next_candidate["meridian_correspondence_diagnostics"] = next_diagnostics
        return next_candidate, next_diagnostics
    summary["control_net_attempts"] = [{
        "control_shape": [nu, nv], "reason": failure_reason,
        "solver_success": solver_ok, "solver_message": str(result.message) if result is not None else None,
        "geometry_component_reference": geometry_components_start,
        "global_component_caps_enforced": False,
        "refinement_limit_shape": list(refinement_limit_shape),
        "geometry_homotopy_attempts": geometry_homotopy_attempts,
        "maximum_strong_crossing_error_px": max((row["after_error_px"] for item in per_track for row in item["crossings"] if row["evidence"] == "strong"), default=None),
    }]
    summary["control_refinement_attempt"] = int(_refinement_attempt)
    summary["control_refinement_limit_reached"] = bool(
        nu >= refinement_limit_shape[0] and nv >= refinement_limit_shape[1]
    )
    summary["control_capacity_exhausted"] = bool(
        failure_reason in refinement_reasons and (nu >= MERIDIAN_WARP_MAX_SHAPE[0] and nv >= MERIDIAN_WARP_MAX_SHAPE[1])
    )
    if summary["ok"]:
        capacity_status = "passed"
    elif summary["control_capacity_exhausted"]:
        capacity_status = "maximum_grid_target_not_met"
    elif failure_reason == "geometry_optimizer_not_converged":
        capacity_status = "solver_not_converged_capacity_unassessed"
    elif failure_reason == "local_smoothness_target_not_reached":
        capacity_status = "target_unmet_with_larger_grid_available"
    elif failure_reason in refinement_reasons:
        capacity_status = "evidence_limited_refinement_available"
    else:
        capacity_status = "capacity_unassessed_other_failure"
    summary["control_capacity_diagnostic"] = {
        "status": capacity_status,
        "current_shape": [nu, nv],
        "maximum_shape": list(MERIDIAN_WARP_MAX_SHAPE),
        "solver_success": solver_ok,
        "failure_reason": failure_reason,
    }
    candidate["meridian_correspondence_diagnostics"] = summary
    return candidate, summary


def _sample_track(polyline: np.ndarray, maximum: int = 180) -> np.ndarray:
    return _sample_track_with_arc(polyline, maximum)[0]


def _reparameterize_seed_meridians_from_intersections(
    chart: dict[str, Any], *, tolerance_px: float = 0.75,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Assign each unchanged seed curve a V coordinate from its current crossings."""
    us = np.asarray(chart.get("parameter_u", []), np.float64)
    vs = np.asarray(chart.get("parameter_v", []), np.float64)
    tracks = chart.get("meridians", [])
    hits: dict[tuple[int, int], dict[str, Any]] = {
        (int(hit["meridian"]), int(hit["latitude"])): hit
        for hit in chart.get("intersections", [])
    }
    if len(tracks) != len(us) or len(vs) < 2:
        return None, {"ok": False, "reason": "seed_meridian_parameter_grid_invalid"}

    remapped: list[dict[str, Any]] = []
    max_geometry_error = 0.0
    max_crossing_residual = 0.0
    max_parameter_delta = 0.0
    updated_tracks = []
    for col, source_track in enumerate(tracks):
        points = np.asarray(source_track.get("polyline", []), np.float64).reshape(-1, 2)
        old_v = np.asarray(source_track.get("parameter_values", []), np.float64).reshape(-1)
        if len(points) < 2 or len(old_v) != len(points):
            return None, {"ok": False, "reason": "seed_meridian_samples_invalid", "column": col}
        arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        rows = np.arange(len(vs), dtype=np.int64)
        nodes = [hits.get((col, int(row))) for row in rows]
        if any(node is None or "s_mer" not in node for node in nodes):
            missing = [int(row) for row, node in zip(rows, nodes) if node is None or "s_mer" not in node]
            return None, {"ok": False, "reason": "seed_meridian_crossing_missing", "column": col, "rows": missing}
        anchor_arc = np.asarray([float(node["s_mer"]) for node in nodes], np.float64)
        anchor_v = vs.copy()
        if np.any(~np.isfinite(anchor_arc)) or np.any(np.diff(anchor_arc) <= 1e-6):
            return None, {
                "ok": False, "reason": "seed_meridian_crossing_order_conflict",
                "column": col, "anchor_arc_px": anchor_arc.tolist(), "anchor_v": anchor_v.tolist(),
            }
        if abs(anchor_arc[0]) > tolerance_px or abs(anchor_arc[-1] - arc[-1]) > tolerance_px:
            return None, {
                "ok": False, "reason": "seed_meridian_crossing_range_mismatch",
                "column": col, "curve_length_px": float(arc[-1]),
                "first_anchor_arc_px": float(anchor_arc[0]),
                "last_anchor_arc_px": float(anchor_arc[-1]),
            }
        raw_endpoint_anchor_arc = anchor_arc[[0, -1]].copy()
        anchor_arc = anchor_arc.copy()
        anchor_arc[0], anchor_arc[-1] = 0.0, float(arc[-1])
        if np.any(np.diff(anchor_arc) <= 1e-6):
            return None, {
                "ok": False, "reason": "seed_meridian_crossing_order_conflict_after_endpoint_clamp",
                "column": col, "anchor_arc_px": anchor_arc.tolist(), "anchor_v": anchor_v.tolist(),
            }
        new_v = np.interp(arc, anchor_arc, anchor_v)
        invalid_steps = np.flatnonzero((np.diff(new_v) <= 0.0) & (np.diff(arc) > 1e-12))
        if len(invalid_steps):
            return None, {
                "ok": False, "reason": "seed_meridian_remap_not_strict", "column": col,
                "nonpositive_parameter_steps": invalid_steps.astype(int).tolist(),
                "zero_or_negative_arc_steps": np.flatnonzero(np.diff(arc) <= 1e-12).astype(int).tolist(),
            }
        crossing_residual = 0.0
        for row, node in enumerate(nodes):
            target = np.asarray(node["xy"], np.float64)
            location = float(np.interp(anchor_arc[row], arc, np.arange(len(arc), dtype=np.float64)))
            lo = int(np.floor(location))
            hi = min(lo + 1, len(points) - 1)
            point = points[lo] + (location - lo) * (points[hi] - points[lo])
            crossing_residual = max(crossing_residual, float(np.linalg.norm(point - target)))
        max_parameter_delta = max(max_parameter_delta, float(np.max(np.abs(new_v - old_v))))
        sample_arc = np.unique(np.concatenate((arc, anchor_arc)))
        sample_points = np.column_stack([np.interp(sample_arc, arc, points[:, dim]) for dim in range(2)])
        sample_v = np.interp(sample_arc, anchor_arc, anchor_v)
        remapped_anchor = np.column_stack([
            np.interp(anchor_v, sample_v, sample_points[:, dim]) for dim in range(2)
        ])
        source_anchor = np.column_stack([
            np.interp(anchor_arc, arc, points[:, dim]) for dim in range(2)
        ])
        track_geometry_error = float(np.max(np.linalg.norm(remapped_anchor - source_anchor, axis=1)))
        max_geometry_error = max(max_geometry_error, track_geometry_error)
        max_crossing_residual = max(max_crossing_residual, crossing_residual)
        updated_track = {**source_track, "polyline": sample_points.tolist(), "parameter_values": sample_v.tolist()}
        source_confidence = np.asarray(source_track.get("point_confidence", []), np.float64).reshape(-1)
        if len(source_confidence) == len(points):
            updated_track["point_confidence"] = np.interp(sample_arc, arc, source_confidence).tolist()
        updated_tracks.append(updated_track)
        remapped.append({
            "column": col, "identity": source_track.get("id"),
            "row_anchor_count": len(anchor_arc),
            "old_v_at_crossings": np.interp(anchor_arc, arc, old_v).tolist(),
            "new_v_at_crossings": anchor_v.tolist(),
            "crossing_arc_px": anchor_arc.tolist(),
            "curve_length_px": float(arc[-1]),
            "max_parameter_change": float(np.max(np.abs(new_v-old_v))),
            "endpoint_anchor_arc_adjustment_px": (raw_endpoint_anchor_arc - anchor_arc[[0, -1]]).tolist(),
            "max_intersection_position_error_px": track_geometry_error,
            "max_intersection_to_curve_residual_px": crossing_residual,
            "geometry_changed": bool(track_geometry_error > PARAMETER_GEOMETRY_TOLERANCE_PX),
        })
    result = {**chart, "meridians": updated_tracks}
    return result, {
        "ok": max_geometry_error <= PARAMETER_GEOMETRY_TOLERANCE_PX,
        "reason": None if max_geometry_error <= PARAMETER_GEOMETRY_TOLERANCE_PX else "seed_meridian_reparameterization_moved_geometry",
        "policy": "arc-length-to-current-intersection-V; curve pixel positions preserved",
        "max_intersection_position_error_px": float(max_geometry_error),
        "max_intersection_to_curve_residual_px": float(max_crossing_residual),
        "max_sample_parameter_change": float(max_parameter_delta),
        "meridians": remapped,
    }


def _reparameterize_seed_latitudes_from_intersections(
    chart: dict[str, Any], *, tolerance_px: float = 0.75,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Assign each unchanged seed latitude a U coordinate from its current crossings."""
    us = np.asarray(chart.get("parameter_u", []), np.float64)
    vs = np.asarray(chart.get("parameter_v", []), np.float64)
    tracks = chart.get("latitudes", [])
    hits: dict[tuple[int, int], dict[str, Any]] = {
        (int(hit["meridian"]), int(hit["latitude"])): hit
        for hit in chart.get("intersections", [])
    }
    if len(tracks) != len(vs) or len(us) < 2:
        return None, {"ok": False, "reason": "seed_latitude_parameter_grid_invalid"}

    remapped: list[dict[str, Any]] = []
    max_geometry_error = 0.0
    max_crossing_residual = 0.0
    max_parameter_delta = 0.0
    updated_tracks = []
    for row, source_track in enumerate(tracks):
        points = np.asarray(source_track.get("polyline", []), np.float64).reshape(-1, 2)
        old_u = np.asarray(source_track.get("parameter_values", []), np.float64).reshape(-1)
        if len(points) < 2 or len(old_u) != len(points):
            return None, {"ok": False, "reason": "seed_latitude_samples_invalid", "row": row}
        arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        columns = np.arange(len(us), dtype=np.int64)
        nodes = [hits.get((int(col), row)) for col in columns]
        if any(node is None or "s_weft" not in node for node in nodes):
            missing = [int(col) for col, node in zip(columns, nodes) if node is None or "s_weft" not in node]
            return None, {"ok": False, "reason": "seed_latitude_crossing_missing", "row": row, "columns": missing}
        anchor_arc = np.asarray([float(node["s_weft"]) for node in nodes], np.float64)
        anchor_u = us.copy()
        if np.any(~np.isfinite(anchor_arc)) or np.any(np.diff(anchor_arc) <= 1e-6):
            return None, {
                "ok": False, "reason": "seed_latitude_crossing_order_conflict",
                "row": row, "anchor_arc_px": anchor_arc.tolist(), "anchor_u": anchor_u.tolist(),
            }
        if abs(anchor_arc[0]) > tolerance_px or abs(anchor_arc[-1] - arc[-1]) > tolerance_px:
            return None, {
                "ok": False, "reason": "seed_latitude_crossing_range_mismatch", "row": row,
                "curve_length_px": float(arc[-1]), "first_anchor_arc_px": float(anchor_arc[0]),
                "last_anchor_arc_px": float(anchor_arc[-1]),
            }
        raw_endpoint_anchor_arc = anchor_arc[[0, -1]].copy()
        anchor_arc = anchor_arc.copy()
        anchor_arc[0], anchor_arc[-1] = 0.0, float(arc[-1])
        if np.any(np.diff(anchor_arc) <= 1e-6):
            return None, {
                "ok": False, "reason": "seed_latitude_crossing_order_conflict_after_endpoint_clamp",
                "row": row, "anchor_arc_px": anchor_arc.tolist(), "anchor_u": anchor_u.tolist(),
            }
        new_u = np.interp(arc, anchor_arc, anchor_u)
        nonpositive_steps = np.flatnonzero((np.diff(new_u) <= 0.0) & (np.diff(arc) > 1e-12))
        if len(nonpositive_steps):
            return None, {
                "ok": False, "reason": "seed_latitude_remap_not_strict", "row": row,
                "curve_sample_count": int(len(points)),
                "curve_length_px": float(arc[-1]),
                "zero_or_negative_arc_steps": np.flatnonzero(np.diff(arc) <= 0.0).astype(int).tolist(),
                "nonpositive_parameter_steps": nonpositive_steps.astype(int).tolist(),
                "failed_arc_px": [[float(arc[index]), float(arc[index + 1])] for index in nonpositive_steps[:32]],
                "failed_arc_delta_px": [float(arc[index + 1] - arc[index]) for index in nonpositive_steps[:32]],
                "failed_point_delta_px": [float(np.linalg.norm(points[index + 1] - points[index])) for index in nonpositive_steps[:32]],
                "failed_u": [[float(new_u[index]), float(new_u[index + 1])] for index in nonpositive_steps[:32]],
                "anchor_arc_px": anchor_arc.tolist(), "anchor_u": anchor_u.tolist(),
            }
        crossing_residual = 0.0
        for col, node in enumerate(nodes):
            target = np.asarray(node["xy"], np.float64)
            location = float(np.interp(anchor_arc[col], arc, np.arange(len(arc), dtype=np.float64)))
            lo = int(np.floor(location))
            hi = min(lo + 1, len(points) - 1)
            point = points[lo] + (location - lo) * (points[hi] - points[lo])
            crossing_residual = max(crossing_residual, float(np.linalg.norm(point - target)))
        max_parameter_delta = max(max_parameter_delta, float(np.max(np.abs(new_u - old_u))))
        sample_arc = np.unique(np.concatenate((arc, anchor_arc)))
        sample_points = np.column_stack([np.interp(sample_arc, arc, points[:, dim]) for dim in range(2)])
        sample_u = np.interp(sample_arc, anchor_arc, anchor_u)
        remapped_anchor = np.column_stack([
            np.interp(anchor_u, sample_u, sample_points[:, dim]) for dim in range(2)
        ])
        source_anchor = np.column_stack([
            np.interp(anchor_arc, arc, points[:, dim]) for dim in range(2)
        ])
        track_geometry_error = float(np.max(np.linalg.norm(remapped_anchor - source_anchor, axis=1)))
        max_geometry_error = max(max_geometry_error, track_geometry_error)
        max_crossing_residual = max(max_crossing_residual, crossing_residual)
        updated_track = {**source_track, "polyline": sample_points.tolist(), "parameter_values": sample_u.tolist()}
        source_confidence = np.asarray(source_track.get("point_confidence", []), np.float64).reshape(-1)
        if len(source_confidence) == len(points):
            updated_track["point_confidence"] = np.interp(sample_arc, arc, source_confidence).tolist()
        updated_tracks.append(updated_track)
        remapped.append({
            "row": row, "identity": source_track.get("id"), "column_anchor_count": len(anchor_arc),
            "old_u_at_crossings": np.interp(anchor_arc, arc, old_u).tolist(),
            "new_u_at_crossings": anchor_u.tolist(), "crossing_arc_px": anchor_arc.tolist(),
            "curve_length_px": float(arc[-1]), "max_parameter_change": float(np.max(np.abs(new_u - old_u))),
            "endpoint_anchor_arc_adjustment_px": (raw_endpoint_anchor_arc - anchor_arc[[0, -1]]).tolist(),
            "max_intersection_position_error_px": track_geometry_error,
            "max_intersection_to_curve_residual_px": crossing_residual,
            "geometry_changed": bool(track_geometry_error > PARAMETER_GEOMETRY_TOLERANCE_PX),
        })
    result = {**chart, "latitudes": updated_tracks}
    return result, {
        "ok": max_geometry_error <= PARAMETER_GEOMETRY_TOLERANCE_PX,
        "reason": None if max_geometry_error <= PARAMETER_GEOMETRY_TOLERANCE_PX else "seed_latitude_reparameterization_moved_geometry",
        "policy": "arc-length-to-current-intersection-U; curve pixel positions preserved",
        "max_intersection_position_error_px": float(max_geometry_error),
        "max_intersection_to_curve_residual_px": float(max_crossing_residual),
        "max_sample_parameter_change": float(max_parameter_delta), "latitudes": remapped,
    }


def _sample_track_with_arc(polyline: np.ndarray, maximum: int = 180) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(polyline, np.float64).reshape(-1, 2)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    if len(points) <= maximum:
        return points, arc
    keep = np.linspace(0.0, arc[-1], maximum)
    sampled = np.column_stack([np.interp(keep, arc, points[:, dim]) for dim in range(2)])
    return sampled, keep


def _latitude_edge_collocation_samples(
    points: np.ndarray, u_values: np.ndarray, supported: np.ndarray,
    *, maximum_spacing_px: float = 0.5, edge_band: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample only observed edge segments so fitted and verified curves share support."""
    line = np.asarray(points, np.float64).reshape(-1, 2)
    params = np.asarray(u_values, np.float64).reshape(-1)
    valid = np.asarray(supported, bool).reshape(-1)
    if len(line) != len(params) or len(line) != len(valid) or len(line) < 2 or maximum_spacing_px <= 0:
        return np.empty((0, 2), np.float64), np.empty(0, np.float64)
    extra_points: list[np.ndarray] = []
    extra_u: list[np.ndarray] = []
    for index, (first, second) in enumerate(zip(line[:-1], line[1:])):
        u0, u1 = float(params[index]), float(params[index + 1])
        if not (valid[index] and valid[index + 1] and np.isfinite(u0) and np.isfinite(u1)):
            continue
        in_left_edge = max(u0, u1) <= edge_band
        in_right_edge = min(u0, u1) >= 1.0 - edge_band
        if not (in_left_edge or in_right_edge):
            continue
        length = float(np.linalg.norm(second - first))
        steps = int(math.ceil(length / maximum_spacing_px))
        if steps <= 1:
            continue
        fractions = np.arange(1, steps, dtype=np.float64) / steps
        extra_points.append(first[None, :] + fractions[:, None] * (second - first)[None, :])
        extra_u.append(u0 + fractions * (u1 - u0))
    if not extra_points:
        return np.empty((0, 2), np.float64), np.empty(0, np.float64)
    return np.concatenate(extra_points), np.concatenate(extra_u)


def _supported_track_segments(
    points: np.ndarray, parameters: np.ndarray, supported: np.ndarray, turnback: np.ndarray,
    color_distance: np.ndarray, *, edge_predicate: Any, color_tolerance_px: float,
    maximum_spacing_px: float = 0.5,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Densify identity-supported source segments and retain only continuous color support."""
    line = np.asarray(points, np.float64).reshape(-1, 2)
    values = np.asarray(parameters, np.float64).reshape(-1)
    valid = np.asarray(supported, bool).reshape(-1)
    rejected = np.asarray(turnback, bool).reshape(-1)
    distance_map = np.asarray(color_distance, np.float32)
    output_points: list[np.ndarray] = []
    output_parameters: list[np.ndarray] = []
    if not (len(line) == len(values) == len(valid) == len(rejected)) or len(line) < 2:
        return output_points, output_parameters
    for index, (first, second) in enumerate(zip(line[:-1], line[1:])):
        u0, u1 = float(values[index]), float(values[index + 1])
        if not (valid[index] and valid[index + 1]) or rejected[index] or rejected[index + 1]:
            continue
        if not (np.isfinite(u0) and np.isfinite(u1) and edge_predicate(np.asarray([u0, u1])).all()):
            continue
        length = float(np.linalg.norm(second - first))
        steps = max(1, int(math.ceil(length / max(float(maximum_spacing_px), 1e-6))))
        fractions = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        segment_points = first[None, :] + fractions[:, None] * (second - first)[None, :]
        segment_parameters = u0 + fractions * (u1 - u0)
        px = np.clip(np.rint(segment_points[:, 0]).astype(int), 0, distance_map.shape[1] - 1)
        py = np.clip(np.rint(segment_points[:, 1]).astype(int), 0, distance_map.shape[0] - 1)
        color_supported = distance_map[py, px] <= float(color_tolerance_px)
        good = np.flatnonzero(color_supported)
        if len(good) < 2:
            continue
        breaks = np.flatnonzero(np.diff(good) > 1) + 1
        for run in np.split(good, breaks):
            if len(run) >= 2:
                output_points.append(segment_points[run])
                output_parameters.append(segment_parameters[run])
    return output_points, output_parameters


def _project_track_anchor(
    points: np.ndarray, point: np.ndarray, *, allow_endpoint_extension: bool,
    distance_limit_px: float, extension_limit_px: float,
) -> tuple[float, float, float, str]:
    """Project an anchor to a track, using signed arc only for bounded endpoint extensions."""
    line = np.asarray(points, np.float64).reshape(-1, 2)
    query = np.asarray(point, np.float64).reshape(2)
    if len(line) < 2:
        return float("nan"), float("inf"), 0.0, "track_too_short"
    delta = np.diff(line, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    arcs = np.concatenate(([0.0], np.cumsum(lengths)))
    denom = np.maximum(np.sum(delta * delta, axis=1), 1e-12)
    fraction = np.clip(np.sum((query - line[:-1]) * delta, axis=1) / denom, 0.0, 1.0)
    projected = line[:-1] + fraction[:, None] * delta
    distances = np.linalg.norm(projected - query, axis=1)
    index = int(np.argmin(distances))
    arc_value = float(arcs[index] + fraction[index] * lengths[index])
    distance = float(distances[index])
    extension = 0.0
    method = "finite_polyline_projection"

    candidates: list[tuple[float, float, float, str]] = []
    endpoint_outside: list[tuple[float, float]] = []
    for endpoint_segment, is_start in ((0, True), (len(delta) - 1, False)):
        segment = delta[endpoint_segment]
        segment_length = float(lengths[endpoint_segment])
        if segment_length <= 1e-8:
            continue
        raw_fraction = float(np.dot(query - line[endpoint_segment], segment) / np.dot(segment, segment))
        outside = raw_fraction < 0.0 if is_start else raw_fraction > 1.0
        if not outside:
            continue
        point_index = 0 if is_start else len(line) - 1
        endpoint = line[point_index]
        arc_from_endpoint = np.concatenate(([0.0], np.cumsum(
            lengths if is_start else lengths[::-1]
        )))
        tangent_window = min(float(arc_from_endpoint[-1]), max(2.0 * distance_limit_px, 8.0))
        window_end = int(np.searchsorted(arc_from_endpoint, tangent_window, side="left"))
        window_end = min(max(window_end, 1), len(line) - 1)
        local_points = line[:window_end + 1] if is_start else line[-window_end - 1:][::-1]
        local_arc = arc_from_endpoint[:window_end + 1]
        centered = local_points - endpoint
        decay = max(tangent_window, 1.0)
        fit_weights = np.exp(-local_arc / decay)
        covariance = (centered * fit_weights[:, None]).T @ centered
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        tangent = eigenvectors[:, int(np.argmax(eigenvalues))]
        inward = local_points[-1] - endpoint
        if float(tangent @ inward) < 0.0:
            tangent = -tangent
        signed_distance = float((query - endpoint) @ tangent)
        # The fitted tangent is oriented inward at either endpoint; outside is opposite it.
        outside_signed = -signed_distance
        if outside_signed <= 0.0:
            continue
        foot = endpoint + signed_distance * tangent
        cross_track = float(np.linalg.norm(query - foot))
        extra = outside_signed
        endpoint_outside.append((cross_track, float(extra)))
        if allow_endpoint_extension and extra <= extension_limit_px and cross_track <= distance_limit_px:
            signed_arc = -extra if is_start else float(arcs[-1] + extra)
            candidates.append((cross_track, signed_arc, float(extra), "bounded_endpoint_tangent_extension"))
    if candidates:
        candidate = min(candidates, key=lambda item: (item[0], item[2]))
        if candidate[0] < distance:
            distance, arc_value, extension, method = candidate
    elif endpoint_outside:
        cross_track, extension = min(endpoint_outside, key=lambda item: (item[0], item[1]))
        return float("nan"), cross_track, extension, "outside_fragment_endpoint_not_clamped"

    return arc_value, distance, extension, method


def _map_track_anchors(
    points: np.ndarray, anchors: list[tuple], *,
    distance_limit_px: float, extension_limit_px: float,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Map raw track samples through ordered identity anchors without clamping endpoints."""
    line = np.asarray(points, np.float64).reshape(-1, 2)
    if len(line) < 2:
        return None, {"status": "rejected", "reason": "track_too_short", "anchors": []}
    sample_arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
    mapped_anchors: list[dict[str, Any]] = []
    for anchor_index, anchor in enumerate(anchors):
        anchor_xy, parameter = anchor[:2]
        value = float(parameter)
        boundary = bool(anchor[2]) if len(anchor) > 2 else abs(value) <= 1e-8 or abs(value - 1.0) <= 1e-8
        arc_value, distance, extension, method = _project_track_anchor(
            line, anchor_xy, allow_endpoint_extension=boundary,
            distance_limit_px=distance_limit_px, extension_limit_px=extension_limit_px,
        )
        mapped_anchors.append({
            "anchor_index": anchor_index, "parameter": value,
            "arc_px": arc_value if np.isfinite(arc_value) else None,
            "distance_px": distance if np.isfinite(distance) else None,
            "extension_px": extension, "method": method,
            "accepted": bool(np.isfinite(arc_value) and distance <= distance_limit_px),
        })
    accepted = [item for item in mapped_anchors if item["accepted"]]
    if len(accepted) < 2:
        return None, {"status": "unverified", "reason": "insufficient_corresponding_anchors", "anchors": mapped_anchors}
    accepted.sort(key=lambda item: (float(item["arc_px"]), int(item["anchor_index"])))
    min_arc_gap = max(0.25, distance_limit_px * 0.1)
    unique: list[dict[str, Any]] = []
    for item in accepted:
        if unique and float(item["arc_px"]) - float(unique[-1]["arc_px"]) <= min_arc_gap:
            if abs(float(item["parameter"]) - float(unique[-1]["parameter"])) > 1e-7:
                return None, {
                    "status": "rejected", "reason": "duplicate_arc_with_conflicting_parameters",
                    "anchors": mapped_anchors,
                    "conflict": [unique[-1]["anchor_index"], item["anchor_index"]],
                }
            unique[-1]["merged_anchor_indices"] = [unique[-1]["anchor_index"], item["anchor_index"]]
            continue
        unique.append(item)
    arc_values = np.asarray([float(item["arc_px"]) for item in unique], np.float64)
    parameter_values = np.asarray([float(item["parameter"]) for item in unique], np.float64)
    if len(arc_values) < 2 or np.any(np.diff(parameter_values) <= 0.0):
        return None, {
            "status": "rejected", "reason": "anchor_order_conflict",
            "anchors": mapped_anchors,
            "ordered_parameters": parameter_values.tolist(),
        }
    result = np.full(len(sample_arc), np.nan, np.float64)
    in_bracket = (sample_arc >= arc_values[0]) & (sample_arc <= arc_values[-1])
    result[in_bracket] = np.interp(sample_arc[in_bracket], arc_values, parameter_values)
    endpoint_parameters = {
        "raw_start_u_or_v": float(result[0]) if np.isfinite(result[0]) else None,
        "raw_end_u_or_v": float(result[-1]) if np.isfinite(result[-1]) else None,
        "bracket_arc_px": [float(arc_values[0]), float(arc_values[-1])],
    }
    return result, {
        "status": "mapped", "reason": None, "anchors": mapped_anchors,
        "accepted_anchor_count": int(len(unique)), "raw_endpoints": endpoint_parameters,
    }


def _isolated_reversal_mask(points: np.ndarray, minimum_turn_degrees: float = 38.0) -> np.ndarray:
    """Mark isolated one-vertex turn-backs without smoothing the measured curve."""
    line = np.asarray(points, np.float64).reshape(-1, 2)
    rejected = np.zeros(len(line), bool)
    if len(line) < 4:
        return rejected
    vectors = np.diff(line, axis=0)
    norms = np.linalg.norm(vectors, axis=1)
    angles = np.zeros(max(len(vectors) - 1, 0), np.float64)
    for index in range(len(angles)):
        a, b = vectors[index], vectors[index + 1]
        if norms[index] <= 1e-6 or norms[index + 1] <= 1e-6:
            continue
        angles[index] = math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], float(np.dot(a, b))))
    threshold = float(minimum_turn_degrees)
    for angle_index in range(len(angles) - 1):
        before, after = angles[angle_index], angles[angle_index + 1]
        if abs(before) >= threshold and abs(after) >= threshold and before * after < 0.0:
            rejected[int(np.argmax(np.abs([before, after]))) + angle_index + 1] = True
    return rejected


def _sample_track_confidence(track: dict[str, Any], sampled_arc: np.ndarray) -> np.ndarray:
    points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
    confidence = np.asarray(track.get("point_confidence", []), np.float64).reshape(-1)
    if len(points) < 2 or len(confidence) != len(points):
        return np.ones(len(sampled_arc), np.float64)
    source_arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    return np.interp(np.asarray(sampled_arc, np.float64), source_arc, np.clip(confidence, 0.0, 1.0))


def _polyline_distances(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float64).reshape(-1, 2)
    line = np.asarray(polyline, np.float64).reshape(-1, 2)
    if len(line) < 2 or not len(points):
        return np.full(len(points), np.inf, np.float64)
    start, delta = line[:-1], np.diff(line, axis=0)
    denom = np.maximum(np.sum(delta * delta, axis=1), 1e-8)
    result = np.full(len(points), np.inf, np.float64)
    for offset in range(0, len(points), 64):
        batch = points[offset:offset + 64]
        fraction = np.clip(((batch[:, None, :] - start[None, :, :]) * delta[None, :, :]).sum(axis=2) / denom[None, :], 0.0, 1.0)
        projection = start[None, :, :] + fraction[:, :, None] * delta[None, :, :]
        result[offset:offset + len(batch)] = np.sqrt(np.min(np.sum((projection - batch[:, None, :]) ** 2, axis=2), axis=1))
    return result


def _linear_second(count: int) -> csr_matrix:
    if count < 3:
        return csr_matrix((0, count), dtype=np.float64)
    return diags((np.ones(count - 2), -2 * np.ones(count - 2), np.ones(count - 2)), (0, 1, 2), shape=(count - 2, count), format="csr")


def _spline_second_derivative_penalty(knots: np.ndarray, count: int) -> csr_matrix:
    """Build an integrated, parameter-aware curvature penalty for a cubic spline."""
    knots = np.asarray(knots, np.float64)
    unique = np.unique(knots)
    nodes, weights = np.polynomial.legendre.leggauss(5)
    parameters: list[float] = []
    quadrature_weights: list[float] = []
    for start, end in zip(unique[:-1], unique[1:]):
        span = float(end - start)
        if span <= 1e-10:
            continue
        parameters.extend(((start + end) * 0.5 + span * 0.5 * nodes).tolist())
        quadrature_weights.extend((span * 0.5 * weights).tolist())
    if not parameters:
        return csr_matrix((0, count), dtype=np.float64)
    basis = BSpline(knots, np.eye(count, dtype=np.float64), DEGREE, axis=0, extrapolate=False)
    second = np.asarray(basis.derivative(2)(np.asarray(parameters, np.float64)), np.float64)
    # Normalize against the nominal control spacing so the penalty remains
    # comparable as local knots are inserted into nonuniform spans.
    nominal_spacing = 1.0 / max(count - DEGREE, 1)
    scale = np.sqrt(np.asarray(quadrature_weights, np.float64) * nominal_spacing**3)
    return csr_matrix(second * scale[:, None])


def _surface_curvature_regularizer(
    ku: np.ndarray, kv: np.ndarray, nu: int, nv: int,
) -> csr_matrix:
    """Parameter-aware tensor regularizer for one shared surface."""
    second_u = _spline_second_derivative_penalty(ku, nu)
    second_v = _spline_second_derivative_penalty(kv, nv)
    reg_u = kron(second_u / math.sqrt(max(nv, 1)), eye(nv, format="csr"), format="csr")
    reg_v = kron(eye(nu, format="csr"), second_v / math.sqrt(max(nu, 1)), format="csr")
    mixed_u = _linear_second(nu)
    mixed_v = _linear_second(nv)
    mixed = kron(mixed_u, mixed_v, format="csr")
    return vstack((reg_u, reg_v, mixed), format="csr")


def _cell_center_probe_axes(parameters: np.ndarray) -> np.ndarray:
    values = np.asarray(parameters, np.float64).reshape(-1)
    if len(values) < 2 or np.any(np.diff(values) <= 0.0):
        raise ValueError("jacobian_probe_parameters_must_be_strictly_increasing")
    return np.unique(np.concatenate([
        np.linspace(float(first), float(second), 3, dtype=np.float64)
        for first, second in zip(values[:-1], values[1:])
    ]))


def _fold_cell_jacobian_probe_points(
    rejected_cells: list[list[Any]], parameter_u: np.ndarray, parameter_v: np.ndarray,
    subdivisions: int,
) -> np.ndarray:
    us = np.asarray(parameter_u, np.float64).reshape(-1)
    vs = np.asarray(parameter_v, np.float64).reshape(-1)
    count = max(2, int(subdivisions))
    probes: list[np.ndarray] = []
    for record in rejected_cells:
        if len(record) < 3 or str(record[2]) != "jacobian_fold":
            continue
        row, col = int(record[0]), int(record[1])
        if not (0 <= row < len(vs) - 1 and 0 <= col < len(us) - 1):
            continue
        local_u = np.linspace(us[col], us[col + 1], count + 1, dtype=np.float64)
        local_v = np.linspace(vs[row], vs[row + 1], count + 1, dtype=np.float64)
        center_u = 0.5 * (local_u[:-1] + local_u[1:])
        center_v = 0.5 * (local_v[:-1] + local_v[1:])
        uu, vv = np.meshgrid(center_u, center_v, indexing="ij")
        probes.append(np.column_stack((uu.reshape(-1), vv.reshape(-1))))
    return np.concatenate(probes, axis=0) if probes else np.empty((0, 2), np.float64)


def _local_surface_control_ids(
    basis_u: np.ndarray, basis_v: np.ndarray, probe_ids: np.ndarray,
    free_ids: np.ndarray, nu: int, nv: int, halo: int = 1,
) -> np.ndarray:
    """Return free tensor controls whose spline support touches local probes."""
    probes = np.asarray(probe_ids, np.int64).reshape(-1)
    free = np.asarray(free_ids, np.int64).reshape(-1)
    if not len(probes):
        return free
    support = (np.abs(np.asarray(basis_u)[probes]) + np.abs(np.asarray(basis_v)[probes])) > 1e-12
    active = np.any(support, axis=0).reshape(int(nu), int(nv))
    radius = max(0, int(halo))
    if radius:
        expanded = active.copy()
        for du in range(-radius, radius + 1):
            for dv in range(-radius, radius + 1):
                source_u = slice(max(0, -du), min(nu, nu - du))
                source_v = slice(max(0, -dv), min(nv, nv - dv))
                target_u = slice(max(0, du), min(nu, nu + du))
                target_v = slice(max(0, dv), min(nv, nv + dv))
                expanded[target_u, target_v] |= active[source_u, source_v]
        active = expanded
    return np.intersect1d(free, np.flatnonzero(active.reshape(-1)), assume_unique=False)


def _constraint_surface_control_ids(
    basis_u: np.ndarray, basis_v: np.ndarray, jacobian_positions: np.ndarray,
    corridor_design: csr_matrix, corridor_positions: np.ndarray,
    free_ids: np.ndarray, nu: int, nv: int, halo: int = 1,
) -> tuple[np.ndarray, dict[str, int]]:
    """Collect movable controls touched by both fold and position constraints."""
    free = np.asarray(free_ids, np.int64).reshape(-1)
    support = np.zeros(int(nu) * int(nv), dtype=bool)
    jacobian_positions = np.asarray(jacobian_positions, np.int64).reshape(-1)
    corridor_positions = np.asarray(corridor_positions, np.int64).reshape(-1)
    jacobian_support_count = 0
    corridor_support_count = 0
    if len(jacobian_positions):
        jacobian_support = np.any(
            (np.abs(np.asarray(basis_u, np.float64)[jacobian_positions]) > 1e-12)
            | (np.abs(np.asarray(basis_v, np.float64)[jacobian_positions]) > 1e-12),
            axis=0,
        )
        support |= jacobian_support
        jacobian_support_count = int(np.count_nonzero(jacobian_support))
    if len(corridor_positions) and corridor_design.shape[0]:
        rows = corridor_design[corridor_positions].tocsr()
        if rows.nnz:
            corridor_ids = np.unique(rows.indices[np.abs(rows.data) > 1e-12])
            support[corridor_ids] = True
            corridor_support_count = int(len(corridor_ids))
    raw_support_count = int(np.count_nonzero(support))
    active = support.reshape(int(nu), int(nv))
    radius = max(0, int(halo))
    if radius and np.any(active):
        expanded = active.copy()
        for du in range(-radius, radius + 1):
            for dv in range(-radius, radius + 1):
                source_u = slice(max(0, -du), min(nu, nu - du))
                source_v = slice(max(0, -dv), min(nv, nv - dv))
                target_u = slice(max(0, du), min(nu, nu + du))
                target_v = slice(max(0, dv), min(nv, nv + dv))
                expanded[target_u, target_v] |= active[source_u, source_v]
        active = expanded
    selected = np.intersect1d(free, np.flatnonzero(active.reshape(-1)), assume_unique=False)
    return selected, {
        "jacobian_structural_control_count": jacobian_support_count,
        "corridor_structural_control_count": corridor_support_count,
        "union_structural_control_count": raw_support_count,
        "selected_with_halo_count": int(len(selected)),
    }


def _enforce_positive_surface_jacobian(
    controls: np.ndarray, ku: np.ndarray, kv: np.ndarray, fixed_mask: np.ndarray,
    fixed_values: np.ndarray, u: np.ndarray, v: np.ndarray, xy: np.ndarray,
    weights: np.ndarray, robust: np.ndarray, regularizer: csr_matrix,
    fixed_ids: np.ndarray, free_ids: np.ndarray, corridor_ids: np.ndarray,
    orientation: int, positive_start_controls: np.ndarray | None = None,
    additional_probe_grid: tuple[np.ndarray, np.ndarray] | None = None,
    additional_probe_points: np.ndarray | None = None,
    corridor_tolerance_px: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Move an unconstrained fit only within the feasible positive-Jacobian set."""
    current = np.asarray(controls, np.float64).reshape(-1, 2).copy()
    nu, nv = current.shape[0] // fixed_mask.shape[1], fixed_mask.shape[1]
    incoming_probe_grid = None if additional_probe_grid is None else tuple(
        np.asarray(axis, np.float64).copy() for axis in additional_probe_grid
    )
    incoming_probe_points = (
        np.empty((0, 2), np.float64) if additional_probe_points is None
        else np.asarray(additional_probe_points, np.float64).reshape(-1, 2)
    )
    span_u = np.unique(np.asarray(ku, np.float64))
    span_v = np.unique(np.asarray(kv, np.float64))
    probe_u = np.unique(np.concatenate(([0.0], 0.5 * (span_u[:-1] + span_u[1:]), [1.0])))
    probe_v = np.unique(np.concatenate(([0.0], 0.5 * (span_v[:-1] + span_v[1:]), [1.0])))
    if additional_probe_grid is not None:
        probe_u = np.unique(np.concatenate((probe_u, np.asarray(additional_probe_grid[0], np.float64))))
        probe_v = np.unique(np.concatenate((probe_v, np.asarray(additional_probe_grid[1], np.float64))))
    probe_u = probe_u[(probe_u >= 0.0) & (probe_u <= 1.0)]
    probe_v = probe_v[(probe_v >= 0.0) & (probe_v <= 1.0)]
    uu, vv = np.meshgrid(probe_u, probe_v, indexing="ij")
    qu, qv = uu.reshape(-1), vv.reshape(-1)
    if additional_probe_points is not None:
        local_points = np.asarray(additional_probe_points, np.float64).reshape(-1, 2)
        qu = np.concatenate((qu, local_points[:, 0]))
        qv = np.concatenate((qv, local_points[:, 1]))
    bu, dbu = _basis(qu, ku, nu), _basis_derivative(qu, ku, nu)
    bv, dbv = _basis(qv, kv, nv), _basis_derivative(qv, kv, nv)
    basis_u = np.einsum("ni,nj->nij", dbu, bv, optimize=True).reshape(len(qu), -1)
    basis_v = np.einsum("ni,nj->nij", bu, dbv, optimize=True).reshape(len(qu), -1)
    signed_orientation = 1.0 if int(orientation) >= 0 else -1.0
    derivative_u = basis_u @ current
    derivative_v = basis_v @ current
    initial_det = signed_orientation * (
        derivative_u[:, 0] * derivative_v[:, 1] - derivative_u[:, 1] * derivative_v[:, 0]
    )
    minimum_det = 1e-8
    initial_bad = int(np.count_nonzero(initial_det <= minimum_det))
    corridor_ids = np.asarray(corridor_ids, np.int64)
    target_xy = np.asarray(xy, np.float64)
    corridor_design = None
    corridor_design_free = None
    active_corridor_positions = np.empty(0, np.int64)
    tolerance = None if corridor_tolerance_px is None else float(corridor_tolerance_px)
    initial_corridor_error = np.empty(0, np.float64)
    initial_corridor_outside = 0
    if len(corridor_ids) and tolerance is not None:
        corridor_design = _make_design(u, v, ku, kv, nu, nv)[corridor_ids]
        initial_corridor_error = np.linalg.norm(
            corridor_design @ current - target_xy[corridor_ids], axis=1,
        )
        initial_corridor_outside = int(np.count_nonzero(initial_corridor_error > tolerance + 1e-6))
    if not initial_bad and not initial_corridor_outside:
        return current.reshape(np.asarray(controls).shape), {
            "attempted": False, "ok": True, "reason": "initial_fit_positive",
            "probe_count": int(len(qu)), "minimum_signed_jacobian": float(np.min(initial_det)),
            "corridor_constraint_count": int(len(corridor_ids) if tolerance is not None else 0),
            "initial_corridor_outside_count": 0,
        }
    if len(free_ids) * 2 > 2800 or len(qu) > 14000:
        return current.reshape(np.asarray(controls).shape), {
            "attempted": False, "ok": False, "reason": "positive_jacobian_solver_budget_exceeded",
            "free_scalar_count": int(len(free_ids) * 2), "probe_count": int(len(qu)),
            "free_scalar_budget": 2800, "probe_budget": 14000,
            "initial_fold_probe_count": initial_bad,
            "minimum_signed_jacobian": float(np.min(initial_det)),
        }

    design = _make_design(u, v, ku, kv, nu, nv)
    fixed_controls = np.asarray(fixed_values, np.float64).reshape(-1, 2).copy()
    effective_weight_all = np.maximum(np.asarray(weights, np.float64) * np.asarray(robust, np.float64), 1e-8)
    # Exact corridor inequalities below already prevent evidence drift. Keep
    # the legacy penalty only for callers that do not request hard corridors.
    corridor_scale = 0.0 if corridor_tolerance_px is not None else math.sqrt(
        max(float(np.mean(effective_weight_all)), 1.0) * 10000.0
    )
    non_corridor = np.setdiff1d(np.arange(len(target_xy), dtype=np.int64), corridor_ids, assume_unique=False)
    if len(non_corridor) > 1400:
        non_corridor = non_corridor[np.unique(np.rint(np.linspace(0, len(non_corridor) - 1, 1400)).astype(int))]
    objective_ids = np.unique(np.concatenate((non_corridor, corridor_ids)))
    objective_design = design[objective_ids]
    objective_target = target_xy[objective_ids]
    effective_weight = effective_weight_all[objective_ids]
    objective_scale = max(float(np.sum(effective_weight)), 1.0)
    start_controls = current.copy()
    start_source = "current_positive_fit" if initial_bad == 0 else "unconstrained_fit"
    if initial_bad:
        start_candidates = positive_start_controls if isinstance(positive_start_controls, (list, tuple)) else [positive_start_controls]
        best_start_score: tuple[int, float, float] | None = None
        for candidate_controls in start_candidates:
            if candidate_controls is None:
                continue
            proposed = np.asarray(candidate_controls, np.float64).reshape(-1, 2).copy()
            if proposed.shape != current.shape:
                continue
            proposed[fixed_ids] = current[fixed_ids]
            proposed_det = signed_orientation * (
                (basis_u @ proposed)[:, 0] * (basis_v @ proposed)[:, 1]
                - (basis_u @ proposed)[:, 1] * (basis_v @ proposed)[:, 0]
            )
            if not np.all(np.isfinite(proposed)) or np.min(proposed_det) <= minimum_det:
                continue
            if len(corridor_ids) and tolerance is not None:
                candidate_error = np.linalg.norm(
                    (corridor_design @ proposed) - target_xy[corridor_ids], axis=1,
                )
                score = (
                    int(np.count_nonzero(candidate_error > tolerance + 1e-3)),
                    float(np.max(candidate_error)),
                    float(np.percentile(candidate_error, 95)),
                )
            else:
                score = (0, 0.0, 0.0)
            if best_start_score is None or score < best_start_score:
                best_start_score = score
                start_controls = proposed
                start_source = "best_positive_candidate_by_corridor_error"
    jacobian_scale = max(float(np.percentile(np.abs(initial_det), 50)), 1.0)
    start_u_derivative = basis_u @ start_controls
    start_v_derivative = basis_v @ start_controls
    start_det = signed_orientation * (
        start_u_derivative[:, 0] * start_v_derivative[:, 1]
        - start_u_derivative[:, 1] * start_v_derivative[:, 0]
    )
    start_jacobian_values = start_det / jacobian_scale - minimum_det
    danger_positions = np.unique(np.concatenate((
        np.flatnonzero(initial_det <= minimum_det),
        np.flatnonzero(start_jacobian_values < 0.05),
    )))
    solver_free_ids = free_ids.copy()
    local_control_solve = False
    if len(free_ids) * 2 > 800 and len(danger_positions):
        local_ids = _local_surface_control_ids(
            basis_u, basis_v, danger_positions, free_ids, nu, nv, halo=1,
        )
        if 16 <= len(local_ids) < len(free_ids):
            solver_free_ids = local_ids
            local_control_solve = True
    fixed_controls = start_controls.copy()
    fixed_controls[fixed_ids] = current[fixed_ids]
    reg_free = regularizer[:, solver_free_ids]
    start = start_controls[solver_free_ids].reshape(-1).copy()
    if len(corridor_ids) and tolerance is not None:
        corridor_design_free = corridor_design[:, solver_free_ids]
        corridor_affected = np.any(np.abs(corridor_design_free) > 1e-12, axis=1)
        active_budget = min(len(corridor_ids), max(300, min(1200, len(start) * 2)))
        start_corridor_error = np.linalg.norm(
            corridor_design @ start_controls - target_xy[corridor_ids], axis=1,
        )
        active_corridor_positions = np.flatnonzero(
            (start_corridor_error >= tolerance - 1e-3) & corridor_affected
        )
        if not len(active_corridor_positions):
            supported = np.flatnonzero(corridor_affected)
            if len(supported):
                order = np.argsort(start_corridor_error[supported])
                active_corridor_positions = supported[order[-min(32, len(supported)):]]
        if len(active_corridor_positions) > active_budget:
            keep = np.argsort(start_corridor_error[active_corridor_positions])[-active_budget:]
            active_corridor_positions = np.sort(active_corridor_positions[keep])
    jacobian_affected = np.any(
        (np.abs(basis_u[:, solver_free_ids]) + np.abs(basis_v[:, solver_free_ids])) > 1e-12,
        axis=1,
    )
    active_jacobian_positions = np.flatnonzero((start_jacobian_values < 0.05) & jacobian_affected)
    jacobian_constraint_budget = min(300, max(16, len(start)))
    if len(active_jacobian_positions) > jacobian_constraint_budget:
        active_jacobian_positions = active_jacobian_positions[
            np.argsort(start_jacobian_values[active_jacobian_positions])[:jacobian_constraint_budget]
        ]

    def unpack(values: np.ndarray) -> np.ndarray:
        result = fixed_controls.copy()
        result[solver_free_ids] = np.asarray(values, np.float64).reshape(-1, 2)
        return result

    def objective(values: np.ndarray) -> tuple[float, np.ndarray]:
        flat = unpack(values)
        residual = objective_design @ flat - objective_target
        cost = 0.5 * float(np.sum(effective_weight[:, None] * residual * residual))
        gradient = (objective_design[:, solver_free_ids].T @ (effective_weight[:, None] * residual)).reshape(-1)
        penalty_residual = regularizer @ flat
        cost += 0.5 * float(np.sum(penalty_residual * penalty_residual))
        gradient += (reg_free.T @ penalty_residual).reshape(-1)
        if len(corridor_ids):
            corridor_delta = design[corridor_ids] @ flat - target_xy[corridor_ids]
            cost += 0.5 * corridor_scale**2 * float(np.sum(corridor_delta * corridor_delta))
            gradient += (corridor_scale**2 * design[corridor_ids][:, solver_free_ids].T @ corridor_delta).reshape(-1)
        return cost / objective_scale, gradient / objective_scale

    def jacobian_constraint(
        values: np.ndarray, positions: np.ndarray | None = None, *, with_jacobian: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        selected = np.arange(len(qu), dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        flat = unpack(values)
        basis_u_selected, basis_v_selected = basis_u[selected], basis_v[selected]
        pu, pv = basis_u_selected @ flat, basis_v_selected @ flat
        det = signed_orientation * (pu[:, 0] * pv[:, 1] - pu[:, 1] * pv[:, 0])
        normalized = det / jacobian_scale - minimum_det
        if not with_jacobian:
            return normalized, np.empty((0, len(solver_free_ids) * 2), np.float64)
        grad_x = basis_u_selected * pv[:, 1, None] - basis_v_selected * pu[:, 1, None]
        grad_y = basis_v_selected * pu[:, 0, None] - basis_u_selected * pv[:, 0, None]
        jac = np.empty((len(selected), len(solver_free_ids) * 2), np.float64)
        jac[:, 0::2] = signed_orientation * grad_x[:, solver_free_ids] / jacobian_scale
        jac[:, 1::2] = signed_orientation * grad_y[:, solver_free_ids] / jacobian_scale
        return normalized, jac

    def corridor_constraint(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if corridor_design is None or corridor_design_free is None or tolerance is None:
            return np.ones(0, np.float64), np.empty((0, len(solver_free_ids) * 2), np.float64)
        flat = unpack(values)
        selected_design = corridor_design[active_corridor_positions]
        selected_free_design = corridor_design_free[active_corridor_positions]
        selected_target = target_xy[corridor_ids[active_corridor_positions]]
        delta = selected_design @ flat - selected_target
        tolerance_sq = max(tolerance * tolerance, 1e-12)
        values_out = (tolerance_sq - np.sum(delta * delta, axis=1)) / tolerance_sq
        jac = np.empty((len(active_corridor_positions), len(solver_free_ids) * 2), np.float64)
        jac[:, 0::2] = -2.0 * delta[:, 0, None] * selected_free_design / tolerance_sq
        jac[:, 1::2] = -2.0 * delta[:, 1, None] * selected_free_design / tolerance_sq
        return values_out, jac

    def active_jacobian_constraint(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return jacobian_constraint(values, active_jacobian_positions)

    probe_direction = np.random.default_rng(20261008).normal(size=len(start))
    probe_direction /= max(float(np.linalg.norm(probe_direction)), 1e-12)
    gradient_step = 1e-5
    objective_value, objective_gradient = objective(start)
    constraint_value, constraint_gradient = active_jacobian_constraint(start)
    objective_fd = (objective(start + gradient_step * probe_direction)[0] - objective(start - gradient_step * probe_direction)[0]) / (2.0 * gradient_step)
    objective_analytic = float(objective_gradient @ probe_direction)
    constraint_fd = (
        active_jacobian_constraint(start + gradient_step * probe_direction)[0]
        - active_jacobian_constraint(start - gradient_step * probe_direction)[0]
    ) / (2.0 * gradient_step)
    constraint_analytic = constraint_gradient @ probe_direction
    objective_gradient_error = float(
        abs(objective_fd - objective_analytic) / max(abs(objective_fd), abs(objective_analytic), 1e-6)
    )
    constraint_gradient_error = float(
        np.linalg.norm(constraint_fd - constraint_analytic)
        / max(float(np.linalg.norm(constraint_fd)), float(np.linalg.norm(constraint_analytic)), 1e-8)
    )
    gradient_check = {
        "objective_directional_relative_error": objective_gradient_error,
        "jacobian_constraint_directional_relative_error": constraint_gradient_error,
        "step": gradient_step,
        "passed": bool(objective_gradient_error <= 1e-4 and constraint_gradient_error <= 1e-4),
    }
    if len(corridor_ids) and tolerance is not None:
        corridor_value, corridor_gradient = corridor_constraint(start)
        corridor_fd = (
            corridor_constraint(start + gradient_step * probe_direction)[0]
            - corridor_constraint(start - gradient_step * probe_direction)[0]
        ) / (2.0 * gradient_step)
        corridor_analytic = corridor_gradient @ probe_direction
        corridor_gradient_error = float(
            np.linalg.norm(corridor_fd - corridor_analytic)
            / max(float(np.linalg.norm(corridor_fd)), float(np.linalg.norm(corridor_analytic)), 1e-8)
        )
        gradient_check["corridor_constraint_directional_relative_error"] = corridor_gradient_error
        gradient_check["passed"] = bool(gradient_check["passed"] and corridor_gradient_error <= 1e-4)
    if not gradient_check["passed"]:
        feasible_start = start_controls if start_source != "unconstrained_fit" else current
        return feasible_start.reshape(np.asarray(controls).shape), {
            "attempted": False, "ok": bool(start_source != "unconstrained_fit"),
            "reason": "positive_jacobian_gradient_check_failed",
            "probe_count": int(len(qu)), "initial_fold_probe_count": initial_bad,
            "start_source": start_source, "gradient_check": gradient_check,
        }

    from scipy.optimize import minimize

    constraints = []
    if len(active_jacobian_positions):
        constraints.append({
            "type": "ineq",
            "fun": lambda values: active_jacobian_constraint(values)[0],
            "jac": lambda values: active_jacobian_constraint(values)[1],
        })
    if len(corridor_ids) and tolerance is not None:
        constraints.append({
            "type": "ineq",
            "fun": lambda values: corridor_constraint(values)[0],
            "jac": lambda values: corridor_constraint(values)[1],
        })
    active_set_history: list[dict[str, Any]] = []
    result = None
    candidate = start_controls.copy()
    active_set_limit = 8
    active_set_stalled = False
    active_set_budget_exceeded = False
    corridor_outside_without_local_support = 0
    for active_iteration in range(active_set_limit):
        result = minimize(
            objective, start, jac=True, method="SLSQP",
            constraints=constraints,
            options={"maxiter": 300, "ftol": 1e-7, "disp": False},
        )
        if not np.all(np.isfinite(result.x)):
            break
        candidate = unpack(result.x)
        if not len(corridor_ids) or tolerance is None:
            break
        full_error = np.linalg.norm(
            corridor_design @ candidate - target_xy[corridor_ids], axis=1,
        )
        outside_positions = np.flatnonzero(full_error > tolerance + 1e-3)
        active_set_history.append({
            "iteration": int(active_iteration + 1),
            "active_constraint_count": int(len(active_corridor_positions)),
            "outside_count": int(len(outside_positions)),
            "max_error_px": float(np.max(full_error)),
            "solver_success": bool(result.success),
            "solver_status": int(result.status),
        })
        if not len(outside_positions):
            break
        reachable_outside = outside_positions[corridor_affected[outside_positions]]
        corridor_outside_without_local_support = int(len(outside_positions) - len(reachable_outside))
        newly_violated = np.setdiff1d(reachable_outside, active_corridor_positions, assume_unique=False)
        if not len(newly_violated):
            active_set_stalled = True
            break
        remaining_budget = max(0, active_budget - len(active_corridor_positions))
        if remaining_budget == 0:
            active_set_stalled = True
            active_set_budget_exceeded = True
            break
        if len(newly_violated) > remaining_budget:
            priority = full_error[newly_violated]
            newly_violated = newly_violated[np.argsort(priority)[-remaining_budget:]]
        # Keep every previously activated corridor sample. Replacing the set
        # with only the current worst errors made adjacent batches oscillate:
        # satisfying one batch could release another batch on the next solve.
        active_corridor_positions = np.union1d(active_corridor_positions, newly_violated)
        start = result.x.copy()
    if result is None:
        raise RuntimeError("positive_jacobian_active_set_solver_did_not_run")
    values, _ = jacobian_constraint(candidate[solver_free_ids].reshape(-1), with_jacobian=False)
    signed = values * jacobian_scale + minimum_det * jacobian_scale
    jacobian_okay = bool(np.all(np.isfinite(candidate)) and np.min(values) >= -1e-7)
    if not jacobian_okay and start_source != "unconstrained_fit":
        candidate = start_controls
        values, _ = jacobian_constraint(candidate[solver_free_ids].reshape(-1), with_jacobian=False)
        signed = values * jacobian_scale + minimum_det * jacobian_scale
        jacobian_okay = bool(np.all(np.isfinite(candidate)) and np.min(values) >= -1e-7)
    if len(corridor_ids) and tolerance is not None:
        candidate_corridor_error = np.linalg.norm(
            corridor_design @ candidate - target_xy[corridor_ids], axis=1,
        )
        corridor_okay = bool(
            np.all(np.isfinite(candidate_corridor_error))
            and np.all(candidate_corridor_error <= tolerance + 1e-3)
        )
    else:
        candidate_corridor_error = np.empty(0, np.float64)
        corridor_okay = True
    okay = bool(jacobian_okay)
    return candidate.reshape(np.asarray(controls).shape), {
        "attempted": True, "ok": okay, "solver_success": bool(result.success),
        "solver_status": int(result.status), "solver_message": str(result.message),
        "iterations": int(getattr(result, "nit", 0)), "probe_count": int(len(qu)),
        "initial_fold_probe_count": initial_bad,
        "local_control_solve": bool(local_control_solve),
        "solver_free_control_count": int(len(solver_free_ids)),
        "solver_free_scalar_count": int(len(solver_free_ids) * 2),
        "fold_danger_probe_count": int(len(danger_positions)),
        "start_source": start_source,
        "gradient_check": gradient_check,
        "final_fold_probe_count": int(np.count_nonzero(signed <= minimum_det)),
        "minimum_signed_jacobian": float(np.min(signed)),
        "corridor_ok": bool(corridor_okay),
        "jacobian_constraint_count": int(len(active_jacobian_positions)),
        "corridor_constraint_count": int(len(corridor_ids) if tolerance is not None else 0),
        "initial_corridor_outside_count": int(initial_corridor_outside),
        "final_corridor_outside_count": int(np.count_nonzero(candidate_corridor_error > tolerance + 1e-3)) if tolerance is not None else 0,
        "final_corridor_max_error_px": float(np.max(candidate_corridor_error)) if len(candidate_corridor_error) else 0.0,
        "corridor_active_constraint_count": int(len(active_corridor_positions)),
        "corridor_active_set_iterations": active_set_history,
        "corridor_active_set_stalled": bool(active_set_stalled),
        "corridor_active_set_budget": int(active_budget) if len(corridor_ids) and tolerance is not None else 0,
        "corridor_active_set_budget_exceeded": bool(active_set_budget_exceeded),
        "corridor_outside_without_local_support": int(corridor_outside_without_local_support),
    }


def _enforce_positive_surface_jacobian_sparse(
    controls: np.ndarray, ku: np.ndarray, kv: np.ndarray, fixed_mask: np.ndarray,
    fixed_values: np.ndarray, u: np.ndarray, v: np.ndarray, xy: np.ndarray,
    weights: np.ndarray, robust: np.ndarray, regularizer: csr_matrix,
    fixed_ids: np.ndarray, free_ids: np.ndarray, corridor_ids: np.ndarray,
    orientation: int, positive_start_controls: np.ndarray | None = None,
    additional_probe_grid: tuple[np.ndarray, np.ndarray] | None = None,
    additional_probe_points: np.ndarray | None = None,
    corridor_tolerance_px: float | None = None, time_budget_s: float = 180.0,
    active_solve_budget: int = 8,
    continuation_session: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit evidence and smoothness while actively preserving a positive surface Jacobian."""
    started = time.perf_counter()
    current = np.asarray(controls, np.float64).reshape(-1, 2).copy()
    nu, nv = current.shape[0] // fixed_mask.shape[1], fixed_mask.shape[1]
    incoming_probe_grid = None if additional_probe_grid is None else tuple(
        np.asarray(axis, np.float64).reshape(-1).copy() for axis in additional_probe_grid
    )
    incoming_probe_points = (
        np.empty((0, 2), np.float64) if additional_probe_points is None
        else np.asarray(additional_probe_points, np.float64).reshape(-1, 2).copy()
    )
    if (not np.all(np.isfinite(incoming_probe_points))
            or (len(incoming_probe_points) and np.any(
                (incoming_probe_points < 0.0) | (incoming_probe_points > 1.0)
            ))):
        raise ValueError("solver_continuation_probe_points_invalid")
    saved_solver_state = None
    if continuation_session is not None:
        proposed_state = continuation_session.get("solver_state")
        if isinstance(proposed_state, dict) and proposed_state.get("ready"):
            if (tuple(map(int, proposed_state.get("control_shape", ()))) != (nu, nv)
                    or not np.array_equal(np.asarray(proposed_state.get("u_knots", []), np.float64), np.asarray(ku, np.float64))
                    or not np.array_equal(np.asarray(proposed_state.get("v_knots", []), np.float64), np.asarray(kv, np.float64))):
                raise ValueError("solver_continuation_control_net_mismatch")
            for key, value in (("u_samples", u), ("v_samples", v), ("target_xy", xy)):
                if not np.array_equal(np.asarray(proposed_state.get(key)), np.asarray(value)):
                    raise ValueError(f"solver_continuation_{key}_mismatch")
            saved_grid = proposed_state.get("additional_probe_grid")
            if ((saved_grid is None) != (incoming_probe_grid is None)
                    or (saved_grid is not None and any(
                        not np.array_equal(np.asarray(saved_grid[index]), incoming_probe_grid[index])
                        for index in range(2)
                    ))):
                raise ValueError("solver_continuation_probe_grid_mismatch")
            saved_solver_state = proposed_state
    span_u, span_v = np.unique(np.asarray(ku, np.float64)), np.unique(np.asarray(kv, np.float64))
    probe_u = np.unique(np.concatenate(([0.0], 0.5 * (span_u[:-1] + span_u[1:]), [1.0])))
    probe_v = np.unique(np.concatenate(([0.0], 0.5 * (span_v[:-1] + span_v[1:]), [1.0])))
    if additional_probe_grid is not None:
        probe_u = np.unique(np.concatenate((probe_u, np.asarray(additional_probe_grid[0], np.float64))))
        probe_v = np.unique(np.concatenate((probe_v, np.asarray(additional_probe_grid[1], np.float64))))
    probe_u = probe_u[(probe_u >= 0.0) & (probe_u <= 1.0)]
    probe_v = probe_v[(probe_v >= 0.0) & (probe_v <= 1.0)]
    if saved_solver_state is not None and "compiled_matrices" in saved_solver_state:
        compiled = saved_solver_state["compiled_matrices"]
        qu, qv = compiled["qu"], compiled["qv"]
        basis_u, basis_v = compiled["basis_u"], compiled["basis_v"]
        prior_extra = np.asarray(saved_solver_state.get("additional_probe_points", []), np.float64).reshape(-1, 2)
        prior_keys = {tuple(map(float, point)) for point in prior_extra}
        new_points = np.asarray([
            point for point in incoming_probe_points
            if tuple(map(float, point)) not in prior_keys
        ], np.float64).reshape(-1, 2)
        if len(new_points):
            added_bu, added_dbu = _basis(new_points[:, 0], ku, nu), _basis_derivative(new_points[:, 0], ku, nu)
            added_bv, added_dbv = _basis(new_points[:, 1], kv, nv), _basis_derivative(new_points[:, 1], kv, nv)
            basis_u = np.vstack((basis_u, np.einsum("ni,nj->nij", added_dbu, added_bv, optimize=True).reshape(len(new_points), -1)))
            basis_v = np.vstack((basis_v, np.einsum("ni,nj->nij", added_bu, added_dbv, optimize=True).reshape(len(new_points), -1)))
            qu = np.concatenate((qu, new_points[:, 0]))
            qv = np.concatenate((qv, new_points[:, 1]))
            new_probe_ids = np.arange(len(qu) - len(new_points), len(qu), dtype=np.int64)
            incoming_probe_points = np.vstack((prior_extra, new_points))
        else:
            new_probe_ids = np.zeros(0, np.int64)
            incoming_probe_points = prior_extra
    else:
        uu, vv = np.meshgrid(probe_u, probe_v, indexing="ij")
        qu, qv = uu.reshape(-1), vv.reshape(-1)
        if len(incoming_probe_points):
            points = incoming_probe_points
            qu, qv = np.concatenate((qu, points[:, 0])), np.concatenate((qv, points[:, 1]))
            new_probe_ids = np.arange(len(qu) - len(points), len(qu), dtype=np.int64)
        else:
            new_probe_ids = np.zeros(0, np.int64)
        bu, dbu = _basis(qu, ku, nu), _basis_derivative(qu, ku, nu)
        bv, dbv = _basis(qv, kv, nv), _basis_derivative(qv, kv, nv)
        basis_u = np.einsum("ni,nj->nij", dbu, bv, optimize=True).reshape(len(qu), -1)
        basis_v = np.einsum("ni,nj->nij", bu, dbv, optimize=True).reshape(len(qu), -1)
    sign = 1.0 if int(orientation) >= 0 else -1.0
    floor_relative = 1e-7
    det_scale = max(float(np.percentile(np.abs(
        (basis_u @ current)[:, 0] * (basis_v @ current)[:, 1]
        - (basis_u @ current)[:, 1] * (basis_v @ current)[:, 0]
    ), 50)), 1.0)
    if saved_solver_state is not None:
        det_scale = float(saved_solver_state["compiled_matrices"]["det_scale"])
    fixed_mask = np.asarray(fixed_mask, bool).reshape(-1)
    fixed_ids, free_ids = np.asarray(fixed_ids, np.int64), np.asarray(free_ids, np.int64)
    fixed = np.asarray(fixed_values, np.float64).reshape(-1, 2).copy()
    fixed[fixed_ids] = current[fixed_ids]
    corridor_ids = np.asarray(corridor_ids, np.int64).reshape(-1)
    target_xy = np.asarray(xy, np.float64)
    tolerance = None if corridor_tolerance_px is None else float(corridor_tolerance_px)
    if saved_solver_state is not None:
        if (not np.array_equal(np.asarray(saved_solver_state["fixed_ids"], np.int64), fixed_ids)
                or not np.array_equal(np.asarray(saved_solver_state["free_ids"], np.int64), free_ids)
                or not np.array_equal(np.asarray(saved_solver_state["fixed_values"], np.float64), fixed)
                or saved_solver_state.get("orientation") != int(orientation)
                or saved_solver_state.get("corridor_tolerance") != tolerance):
            raise ValueError("solver_continuation_fixed_or_constraint_definition_mismatch")
    if saved_solver_state is not None and "compiled_matrices" in saved_solver_state:
        compiled = saved_solver_state["compiled_matrices"]
        if not np.array_equal(np.asarray(saved_solver_state.get("corridor_ids"), np.int64), corridor_ids):
            raise ValueError("solver_continuation_corridor_identity_mismatch")
        full_design, corridor_design = compiled["full_design"], compiled["corridor_design"]
    else:
        full_design = _make_sparse_surface_design(u, v, ku, kv, nu, nv)
        corridor_design = full_design[corridor_ids] if len(corridor_ids) else csr_matrix((0, nu * nv), dtype=np.float64)

    def determinants(flat: np.ndarray) -> np.ndarray:
        du, dv = basis_u @ flat, basis_v @ flat
        return sign * (du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0])

    def corridor_errors(flat: np.ndarray) -> np.ndarray:
        if not len(corridor_ids):
            return np.zeros(0, np.float64)
        return np.linalg.norm(corridor_design @ flat - target_xy[corridor_ids], axis=1)

    continuation_state = saved_solver_state
    starts = [current]
    supplied = positive_start_controls if isinstance(positive_start_controls, (list, tuple)) else [positive_start_controls]
    for seed in (() if continuation_state is not None else supplied):
        if seed is None:
            continue
        candidate = np.asarray(seed, np.float64).reshape(-1, 2).copy()
        if candidate.shape == current.shape and np.all(np.isfinite(candidate)):
            candidate[fixed_ids] = fixed[fixed_ids]
            starts.append(candidate)
    start_scores = []
    start_score_diagnostics = []
    for candidate_index, candidate in enumerate(starts):
        det = determinants(candidate)
        errors = corridor_errors(candidate)
        outside = int(np.count_nonzero(errors > tolerance + 1e-3)) if tolerance is not None else 0
        max_error = float(np.max(errors)) if len(errors) else 0.0
        fold_count = int(np.count_nonzero(det / det_scale <= floor_relative))
        start_scores.append((fold_count, outside, max_error))
        start_score_diagnostics.append({
            "index": int(candidate_index), "fold_count": fold_count,
            "corridor_outside_count": outside, "corridor_max_error_px": max_error,
            "minimum_normalized_jacobian": float(np.min(det / det_scale)),
        })
    # Prefer the positive seed when it reduces folds; among equally safe seeds,
    # choose the one closest to the reliable evidence corridors.
    start_index = 0 if continuation_state is not None else min(
        range(len(starts)), key=lambda i: (start_scores[i][0], start_scores[i][1], start_scores[i][2]),
    )
    start_controls = starts[start_index].copy()
    initial_det = determinants(current) / det_scale - floor_relative
    start_det = determinants(start_controls) / det_scale - floor_relative
    initial_bad = np.flatnonzero(initial_det <= 0.0)
    initial_corridor_error = corridor_errors(current)
    initial_corridor_outside = int(np.count_nonzero(initial_corridor_error > tolerance + 1e-3)) if tolerance is not None else 0
    start_corridor_error = corridor_errors(start_controls)
    start_corridor_outside = int(np.count_nonzero(start_corridor_error > tolerance + 1e-3)) if tolerance is not None else 0
    start_normalized_margin = determinants(start_controls) / det_scale - floor_relative
    restoration_required = bool(np.any(start_normalized_margin <= 1e-8))
    solver_phase = "feasibility_restoration" if restoration_required else "positive_jacobian_optimization"
    phase_transitions: list[dict[str, Any]] = []
    feasibility_restoration_call_count = 0
    feasibility_restoration_converged = False
    if not len(initial_bad) and not initial_corridor_outside and continuation_state is None:
        return current.reshape(np.asarray(controls).shape), {
            "attempted": False, "ok": True, "solver_success": True,
            "reason": "initial_fit_positive_and_inside_corridor",
            "gradient_check": {"passed": True, "skipped": True, "reason": "constrained solve not required"},
            "probe_count": int(len(qu)), "minimum_signed_jacobian": float(np.min(determinants(current))),
            "normalized_minimum_jacobian": float(np.min(determinants(current) / det_scale)),
            "corridor_constraint_count": int(len(corridor_ids)),
            "final_corridor_outside_count": 0,
            "elapsed_s": round(time.perf_counter() - started, 4),
        }

    if continuation_state is not None and "objective_design" in continuation_state["compiled_matrices"]:
        compiled = continuation_state["compiled_matrices"]
        objective_design = compiled["objective_design"]
        objective_target = compiled["objective_target"]
        objective_weights = compiled["objective_weights"]
        objective_scale = float(compiled["objective_scale"])
    else:
        robust_weights = np.maximum(np.asarray(weights, np.float64) * np.asarray(robust, np.float64), 1e-8)
        non_corridor = np.setdiff1d(np.arange(len(target_xy), dtype=np.int64), corridor_ids, assume_unique=False)
        if len(non_corridor) > 1400:
            non_corridor = non_corridor[np.unique(np.rint(np.linspace(0, len(non_corridor) - 1, 1400)).astype(int))]
        objective_ids = np.unique(np.concatenate((non_corridor, corridor_ids)))
        objective_design = full_design[objective_ids]
        objective_target = target_xy[objective_ids]
        objective_weights = robust_weights[objective_ids]
        objective_scale = max(float(np.sum(objective_weights)), 1.0)
    active_jacobian = np.union1d(
        np.union1d(np.flatnonzero(start_det < 0.05), initial_bad), new_probe_ids,
    )
    active_corridor = np.flatnonzero(
        start_corridor_error >= (tolerance - max(1e-3, tolerance * 0.005))
    ) if tolerance is not None else np.zeros(0, np.int64)
    candidate_controls = start_controls.copy()
    violated_corridor = np.flatnonzero(start_corridor_error > tolerance + 1e-3) if tolerance is not None else np.zeros(0, np.int64)
    fixed_conflicts: list[dict[str, Any]] = []
    if len(violated_corridor):
        globally_movable_rows = corridor_design[violated_corridor][:, free_ids].tocsr()
        for row in range(globally_movable_rows.shape[0]):
            begin, end = globally_movable_rows.indptr[row:row + 2]
            if not np.any(np.abs(globally_movable_rows.data[begin:end]) > 1e-12):
                corridor_position = int(violated_corridor[row])
                sample_id = int(corridor_ids[corridor_position])
                fixed_conflicts.append({
                    "kind": "corridor", "sample_id": sample_id,
                    "u": float(np.asarray(u, np.float64)[sample_id]),
                    "v": float(np.asarray(v, np.float64)[sample_id]),
                    "target_xy": target_xy[sample_id].tolist(),
                    "error_px": float(start_corridor_error[corridor_position]),
                    "tolerance_px": float(tolerance),
                })
    fixed_jacobian = np.flatnonzero(start_det <= 0.0)
    if len(fixed_jacobian):
        jacobian_has_movable_support = np.any(
            (np.abs(basis_u[fixed_jacobian][:, free_ids]) > 1e-12)
            | (np.abs(basis_v[fixed_jacobian][:, free_ids]) > 1e-12), axis=1,
        )
        for position in fixed_jacobian[~jacobian_has_movable_support][:20]:
            fixed_conflicts.append({
                "kind": "jacobian", "u": float(qu[position]), "v": float(qv[position]),
                "normalized_margin": float(start_det[position]),
            })
    if fixed_conflicts:
        return start_controls.reshape(np.asarray(controls).shape), {
            "attempted": True, "ok": False, "solver_success": False,
            "reason": "joint_spline_fixed_constraint_conflict",
            "fixed_constraint_conflicts": fixed_conflicts,
            "fixed_constraint_conflict_count": int(len(fixed_conflicts)),
            "initial_fold_probe_count": int(len(initial_bad)),
            "initial_corridor_outside_count": int(initial_corridor_outside),
            "gradient_check": {"passed": False, "skipped": True, "reason": "fixed constraints have no globally movable support"},
            "elapsed_s": round(time.perf_counter() - started, 4),
        }
    initial_support_ids, initial_support_diagnostics = _constraint_surface_control_ids(
        basis_u, basis_v, active_jacobian,
        corridor_design, np.union1d(active_corridor, violated_corridor),
        free_ids, nu, nv, halo=1,
    )
    fold_only_danger = np.union1d(np.flatnonzero(start_det < 0.05), initial_bad)
    fold_only_ids = _local_surface_control_ids(
        basis_u, basis_v, fold_only_danger, free_ids, nu, nv, halo=1,
    ) if len(fold_only_danger) else np.empty(0, np.int64)
    solver_free_ids = free_ids.copy()
    local_control_solve = False
    if len(free_ids) * 2 > 800 and 16 <= len(initial_support_ids) < len(free_ids):
        if len(initial_support_ids) * 2 < 800:
            solver_free_ids = initial_support_ids
            local_control_solve = True
    initial_solver_free_ids = solver_free_ids.copy()
    history: list[dict[str, Any]] = []
    result = None
    deadline = started + float(time_budget_s)
    solver_success = False
    stalled_reason = None
    gradient_check: dict[str, Any] = {"passed": False, "errors": {}, "checks": [], "hessian_errors": {}}
    support_expansion_level = 0
    support_expansions: list[dict[str, Any]] = []
    optimizer_state: dict[str, float] = {}
    solver_calls_before = 0
    if continuation_state is not None:
        start_index = int(continuation_state.get("start_candidate_index", 0))
        candidate_controls = np.asarray(continuation_state["candidate_controls"], np.float64).copy()
        solver_phase = str(continuation_state.get("solver_phase", "positive_jacobian_optimization"))
        restoration_required = solver_phase == "feasibility_restoration"
        feasibility_restoration_call_count = int(continuation_state.get("feasibility_restoration_call_count", 0))
        feasibility_restoration_converged = bool(
            continuation_state.get("feasibility_restoration_converged", False)
        )
        phase_transitions = list(continuation_state.get("phase_transitions", []))
        retained_anchor = continuation_state.get("safe_anchor")
        if retained_anchor is not None:
            start_controls = np.asarray(retained_anchor, np.float64).copy()
        else:
            start_controls = candidate_controls.copy()
        active_jacobian = np.union1d(
            np.asarray(continuation_state["active_jacobian"], np.int64), new_probe_ids,
        )
        active_corridor = np.asarray(continuation_state["active_corridor"], np.int64).copy()
        solver_free_ids = np.asarray(continuation_state["solver_free_ids"], np.int64).copy()
        initial_solver_free_ids = np.asarray(continuation_state["initial_solver_free_ids"], np.int64).copy()
        history = list(continuation_state.get("history", []))
        support_expansions = list(continuation_state.get("support_expansions", []))
        initial_support_diagnostics = dict(continuation_state.get("initial_support_diagnostics", initial_support_diagnostics))
        fold_only_ids = np.asarray(continuation_state.get("fold_only_ids", fold_only_ids), np.int64)
        local_control_solve = bool(continuation_state.get("local_control_solve", local_control_solve))
        optimizer_state = dict(continuation_state.get("optimizer_state", {}))
        solver_calls_before = int(continuation_state.get("optimizer_call_count", 0))
        support_expansion_level = int(continuation_state.get("support_expansion_level", 0))
        start_det = determinants(start_controls) / det_scale - floor_relative
        start_corridor_error = corridor_errors(start_controls)
        start_corridor_outside = int(np.count_nonzero(start_corridor_error > tolerance + 1e-3)) if tolerance is not None else 0
        if len(candidate_controls) != nu * nv or not np.all(np.isfinite(candidate_controls)):
            raise ValueError("solver_continuation_controls_invalid")
        if start_corridor_outside or np.any(start_det <= 1e-8):
            feasible_anchors = []
            anchors = [("retained_candidate", candidate_controls)]
            supplied = positive_start_controls if isinstance(positive_start_controls, (list, tuple)) else [positive_start_controls]
            anchors.extend((f"positive_seed_{index}", seed) for index, seed in enumerate(supplied) if seed is not None)
            for source, anchor_value in anchors:
                anchor = np.asarray(anchor_value, np.float64).reshape(-1, 2).copy()
                if anchor.shape != candidate_controls.shape or not np.all(np.isfinite(anchor)):
                    continue
                anchor[fixed_ids] = fixed[fixed_ids]
                anchor_margin = determinants(anchor) / det_scale - floor_relative
                anchor_error = corridor_errors(anchor)
                anchor_outside = int(np.count_nonzero(anchor_error > tolerance + 1e-3)) if tolerance is not None else 0
                if anchor_outside == 0 and np.all(anchor_margin > 1e-8):
                    feasible_anchors.append((float(np.min(anchor_margin)), source, anchor))
            if not feasible_anchors:
                restoration_required = True
                solver_phase = "feasibility_restoration"
                start_controls = candidate_controls.copy()
                start_det = determinants(start_controls) / det_scale - floor_relative
                start_corridor_error = corridor_errors(start_controls)
                start_corridor_outside = int(np.count_nonzero(
                    start_corridor_error > tolerance + 1e-3
                )) if tolerance is not None else 0
                continuation_state["safe_anchor_source_for_added_probes"] = None
                continuation_state["restoration_reason"] = "new_global_probe_invalidated_all_safe_anchors"
            else:
                _, anchor_source, start_controls = max(feasible_anchors, key=lambda item: item[0])
                start_det = determinants(start_controls) / det_scale - floor_relative
                start_corridor_error = corridor_errors(start_controls)
                start_corridor_outside = int(np.count_nonzero(
                    start_corridor_error > tolerance + 1e-3
                )) if tolerance is not None else 0
                restoration_required = False
                solver_phase = "positive_jacobian_optimization"
                continuation_state["safe_anchor_source_for_added_probes"] = anchor_source
        elif restoration_required:
            # A prior restoration call may have produced a globally safe candidate
            # before its optimizer batch ended. Promote it to the preserved anchor.
            candidate_margin = determinants(candidate_controls) / det_scale - floor_relative
            if np.all(candidate_margin > 1e-8):
                start_controls = candidate_controls.copy()
                restoration_required = False
                solver_phase = "positive_jacobian_optimization"
                phase_transitions.append({
                    "from": "feasibility_restoration", "to": "positive_jacobian_optimization",
                    "reason": "retained_candidate_is_positive_on_all_current_probes",
                    "minimum_normalized_margin": float(np.min(candidate_margin)),
                })
    optimizer_call_count = solver_calls_before
    per_call_limit = min(8, max(0, int(active_solve_budget)), max(0, 8 - solver_calls_before))

    for active_iteration in range(per_call_limit):
        if time.perf_counter() >= deadline:
            stalled_reason = "positive_jacobian_time_budget_exceeded"
            break
        iteration_start_controls = candidate_controls.copy()
        initial_active_margin = determinants(iteration_start_controls)[active_jacobian] / det_scale - floor_relative
        if len(initial_active_margin) and float(np.min(initial_active_margin)) < 1e-8:
            safe_margin = determinants(start_controls)[active_jacobian] / det_scale - floor_relative
            if len(safe_margin) and float(np.min(safe_margin)) >= 1e-8:
                candidate_controls = start_controls.copy()
                iteration_start_controls = candidate_controls.copy()
                initial_active_margin = safe_margin
                restoration_required = False
                solver_phase = "positive_jacobian_optimization"
            elif restoration_required:
                iteration_start_controls = candidate_controls.copy()
            else:
                restoration_required = True
                solver_phase = "feasibility_restoration"
                stalled_reason = None
                phase_transitions.append({
                    "from": "positive_jacobian_optimization", "to": "feasibility_restoration",
                    "reason": "new_active_constraints_have_no_safe_anchor",
                    "minimum_active_margin": float(np.min(initial_active_margin)),
                    "safe_anchor_minimum_margin": float(np.min(safe_margin)) if len(safe_margin) else None,
                })

        # Close the variable support over every active hard constraint before
        # rebuilding any local matrix or asking the optimizer to improve.
        current_det = determinants(candidate_controls) / det_scale - floor_relative
        active_jacobian = np.union1d(active_jacobian, np.flatnonzero(current_det < 0.05))
        current_error = corridor_errors(candidate_controls)
        if tolerance is not None:
            current_bad_corridor = np.flatnonzero(current_error > tolerance + 1e-3)
            required_corridor = np.flatnonzero(
                current_error >= tolerance - max(1e-3, tolerance * 0.005)
            )
            active_corridor = np.union1d(active_corridor, required_corridor)
            if len(current_bad_corridor):
                movable_rows = corridor_design[current_bad_corridor][:, free_ids].tocsr()
                conflict_rows = []
                for row in range(movable_rows.shape[0]):
                    begin, end = movable_rows.indptr[row:row + 2]
                    if not np.any(np.abs(movable_rows.data[begin:end]) > 1e-12):
                        conflict_rows.append(int(current_bad_corridor[row]))
                if conflict_rows:
                    fixed_conflicts = []
                    for corridor_position in conflict_rows[:20]:
                        sample_id = int(corridor_ids[corridor_position])
                        fixed_conflicts.append({
                            "kind": "corridor", "sample_id": sample_id,
                            "u": float(np.asarray(u, np.float64)[sample_id]),
                            "v": float(np.asarray(v, np.float64)[sample_id]),
                            "target_xy": target_xy[sample_id].tolist(),
                            "error_px": float(current_error[corridor_position]),
                            "tolerance_px": float(tolerance),
                        })
                    history.append({
                        "iteration": active_iteration + 1,
                        "fixed_constraint_conflict_count": len(conflict_rows),
                        "fixed_constraint_conflicts": fixed_conflicts,
                        "solver_success": False,
                    })
                    stalled_reason = "joint_spline_fixed_constraint_conflict"
                    break
        required_support, support_diagnostics = _constraint_surface_control_ids(
            basis_u, basis_v, active_jacobian,
            corridor_design, active_corridor,
            free_ids, nu, nv, halo=1,
        )
        expanded_ids = np.union1d(solver_free_ids, required_support)
        if len(free_ids) * 2 > 800 and len(expanded_ids) < len(free_ids) and len(expanded_ids) * 2 >= 800:
            expanded_ids = free_ids.copy()
        if len(expanded_ids) > len(solver_free_ids):
            support_expansions.append({
                "iteration": int(active_iteration + 1),
                "from_control_count": int(len(solver_free_ids)),
                "to_control_count": int(len(expanded_ids)),
                **support_diagnostics,
            })
            solver_free_ids = expanded_ids
            local_control_solve = len(solver_free_ids) < len(free_ids)
        local_violated_rows = corridor_design[violated_corridor][:, solver_free_ids].tocsr() if len(violated_corridor) else csr_matrix((0, len(solver_free_ids)))
        zero_local_support_violated = 0
        for row in range(local_violated_rows.shape[0]):
            begin, end = local_violated_rows.indptr[row:row + 2]
            zero_local_support_violated += int(not np.any(np.abs(local_violated_rows.data[begin:end]) > 1e-12))

        local_ids = np.asarray(solver_free_ids, np.int64)
        local_count = len(local_ids)
        # Rebuild the fixed base only after a possible safe-seed switch.
        base_fixed = candidate_controls.copy()
        base_fixed[fixed_ids] = fixed[fixed_ids]
        bu_local = csr_matrix(basis_u[:, local_ids])
        bv_local = csr_matrix(basis_v[:, local_ids])
        corridor_local = corridor_design[:, local_ids].tocsr() if len(corridor_ids) else csr_matrix((0, local_count))
        reg_local = regularizer[:, local_ids].tocsr()
        objective_local = objective_design[:, local_ids].tocsr()
        weighted_hessian = objective_local.T @ diags(objective_weights) @ objective_local
        control_hessian = weighted_hessian + reg_local.T @ reg_local
        objective_hessian = kron(control_hessian.tocsr(), eye(2, format="csr"), format="csr") / objective_scale
        initial_vector = candidate_controls[local_ids].reshape(-1).copy()
        iteration_start_controls = candidate_controls.copy()

        def unpack(values: np.ndarray) -> np.ndarray:
            out = base_fixed.copy()
            out[local_ids] = np.asarray(values, np.float64).reshape(-1, 2)
            return out

        def objective(values: np.ndarray) -> tuple[float, np.ndarray]:
            flat = unpack(values)
            residual = objective_design @ flat - objective_target
            cost = 0.5 * float(np.sum(objective_weights[:, None] * residual * residual))
            gradient = objective_local.T @ (objective_weights[:, None] * residual)
            penalty_residual = regularizer @ flat
            cost += 0.5 * float(np.sum(penalty_residual * penalty_residual))
            gradient += reg_local.T @ penalty_residual
            return cost / objective_scale, np.asarray(gradient).reshape(-1) / objective_scale

        def determinant_constraint(positions: np.ndarray):
            selected = np.asarray(positions, np.int64)
            bu_sel, bv_sel = bu_local[selected], bv_local[selected]
            bu_global, bv_global = basis_u[selected], basis_v[selected]

            def fun(values: np.ndarray) -> np.ndarray:
                flat = unpack(values)
                du, dv = basis_u[selected] @ flat, basis_v[selected] @ flat
                det = sign * (du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0])
                return det / det_scale - floor_relative

            def jac(values: np.ndarray) -> csr_matrix:
                flat = unpack(values)
                du, dv = basis_u[selected] @ flat, basis_v[selected] @ flat
                rows: list[int] = []
                cols: list[int] = []
                data: list[float] = []
                for row in range(len(selected)):
                    ru = basis_u[selected[row]]
                    rv = basis_v[selected[row]]
                    support = np.union1d(
                        np.flatnonzero(np.abs(ru) > 1e-14),
                        np.flatnonzero(np.abs(rv) > 1e-14),
                    )
                    if not len(support):
                        continue
                    uv = ru[support]
                    vv0 = rv[support]
                    gx = sign * (uv * dv[row, 1] - vv0 * du[row, 1]) / det_scale
                    gy = sign * (vv0 * du[row, 0] - uv * dv[row, 0]) / det_scale
                    local = np.searchsorted(local_ids, support)
                    keep = local < local_count
                    keep &= local_ids[np.minimum(local, local_count - 1)] == support
                    local, gx, gy = local[keep], gx[keep], gy[keep]
                    rows.extend([row] * (2 * len(local)))
                    cols.extend(np.column_stack((2 * local, 2 * local + 1)).reshape(-1).tolist())
                    data.extend(np.column_stack((gx, gy)).reshape(-1).tolist())
                return csr_matrix((data, (rows, cols)), shape=(len(selected), 2 * local_count))

            def hess(values: np.ndarray, multipliers: np.ndarray) -> csr_matrix:
                factor = sign * np.asarray(multipliers, np.float64) / det_scale
                weighted = diags(factor)
                cross = bu_sel.T @ weighted @ bv_sel - bv_sel.T @ weighted @ bu_sel
                coo = cross.tocoo()
                rows = np.concatenate((2 * coo.row, 2 * coo.col + 1))
                cols = np.concatenate((2 * coo.col + 1, 2 * coo.row))
                data = np.concatenate((coo.data, coo.data))
                return csr_matrix((data, (rows, cols)), shape=(2 * local_count, 2 * local_count))

            return fun, jac, hess

        def corridor_constraint(positions: np.ndarray):
            selected = np.asarray(positions, np.int64)
            a = corridor_local[selected]
            ids = corridor_ids[selected]
            targets = target_xy[ids]
            safe_tolerance = max(float(tolerance), 1e-8)
            smooth_radius = max(safe_tolerance * 1e-5, 1e-6)

            def residuals(values: np.ndarray) -> np.ndarray:
                return np.asarray(corridor_design[selected] @ unpack(values) - targets, np.float64)

            def values_from_residual(delta: np.ndarray) -> np.ndarray:
                residual = np.asarray(delta, np.float64)
                radius = np.sqrt(np.sum(residual * residual, axis=1) + smooth_radius * smooth_radius)
                return (safe_tolerance - radius) / safe_tolerance

            def gradient_product_from_residual(
                delta: np.ndarray, multipliers: np.ndarray,
            ) -> np.ndarray:
                residual = np.asarray(delta, np.float64)
                radius = np.sqrt(np.sum(residual * residual, axis=1) + smooth_radius * smooth_radius)
                scale = np.asarray(multipliers, np.float64).reshape(-1) / (safe_tolerance * radius)
                gx = np.asarray(a.T @ (-scale * residual[:, 0]), np.float64).reshape(-1)
                gy = np.asarray(a.T @ (-scale * residual[:, 1]), np.float64).reshape(-1)
                return np.column_stack((gx, gy)).reshape(-1)

            def fun(values: np.ndarray) -> np.ndarray:
                return values_from_residual(residuals(values))

            def jac(values: np.ndarray) -> csr_matrix:
                delta = residuals(values)
                radius = np.sqrt(np.sum(delta * delta, axis=1) + smooth_radius * smooth_radius)
                rows: list[int] = []
                cols: list[int] = []
                data: list[float] = []
                for row in range(len(selected)):
                    ar = a.getrow(row)
                    local = ar.indices
                    gx = -delta[row, 0] * ar.data / (safe_tolerance * radius[row])
                    gy = -delta[row, 1] * ar.data / (safe_tolerance * radius[row])
                    rows.extend([row] * (2 * len(local)))
                    cols.extend(np.column_stack((2 * local, 2 * local + 1)).reshape(-1).tolist())
                    data.extend(np.column_stack((gx, gy)).reshape(-1).tolist())
                return csr_matrix((data, (rows, cols)), shape=(len(selected), 2 * local_count))

            def hess(values: np.ndarray, multipliers: np.ndarray) -> csr_matrix:
                delta = residuals(values)
                radius = np.sqrt(np.sum(delta * delta, axis=1) + smooth_radius * smooth_radius)
                radius3 = radius ** 3
                scale = np.asarray(multipliers, np.float64) / safe_tolerance
                fxx = -scale * (1.0 / radius - delta[:, 0] ** 2 / radius3)
                fyy = -scale * (1.0 / radius - delta[:, 1] ** 2 / radius3)
                fxy = scale * delta[:, 0] * delta[:, 1] / radius3
                hxx = a.T @ diags(fxx) @ a
                hyy = a.T @ diags(fyy) @ a
                hxy = a.T @ diags(fxy) @ a
                masks = (
                    csr_matrix(np.asarray([[1.0, 0.0], [0.0, 0.0]])),
                    csr_matrix(np.asarray([[0.0, 0.0], [0.0, 1.0]])),
                    csr_matrix(np.asarray([[0.0, 1.0], [0.0, 0.0]])),
                    csr_matrix(np.asarray([[0.0, 0.0], [1.0, 0.0]])),
                )
                return (
                    kron(hxx.tocsr(), masks[0], format="csr")
                    + kron(hyy.tocsr(), masks[1], format="csr")
                    + kron(hxy.tocsr(), masks[2], format="csr")
                    + kron(hxy.T.tocsr(), masks[3], format="csr")
                )

            return fun, jac, hess, residuals, values_from_residual, gradient_product_from_residual, smooth_radius

        constraints = []
        jac_fns = None
        if len(active_jacobian):
            jac_fns = determinant_constraint(active_jacobian)
            constraints.append(NonlinearConstraint(
                jac_fns[0], 0.0, np.inf, jac=jac_fns[1], hess=jac_fns[2],
                keep_feasible=not restoration_required,
            ))
        corridor_fns = None
        if len(active_corridor):
            corridor_fns = corridor_constraint(active_corridor)
            constraints.append(NonlinearConstraint(corridor_fns[0], 0.0, np.inf, jac=corridor_fns[1], hess=corridor_fns[2]))

        if jac_fns is not None:
            x0_margin = np.asarray(jac_fns[0](initial_vector), np.float64).reshape(-1)
            if len(x0_margin) and float(np.min(x0_margin)) < 1e-8:
                safe_margin = determinants(start_controls)[active_jacobian] / det_scale - floor_relative
                if len(safe_margin) and float(np.min(safe_margin)) >= 1e-8:
                    candidate_controls = start_controls.copy()
                    base_fixed = candidate_controls.copy()
                    base_fixed[fixed_ids] = fixed[fixed_ids]
                    initial_vector = candidate_controls[local_ids].reshape(-1).copy()
                    iteration_start_controls = candidate_controls.copy()
                    x0_margin = np.asarray(jac_fns[0](initial_vector), np.float64).reshape(-1)
            if len(x0_margin) and float(np.min(x0_margin)) < 0.0 and not restoration_required:
                    minimum_margin_index = int(np.argmin(x0_margin))
                    probe_id = int(active_jacobian[minimum_margin_index])
                    history.append({
                        "iteration": int(active_iteration + 1),
                        "solver_success": False,
                        "stop_decision": "reject_infeasible_optimizer_start_before_scipy",
                        "x0_minimum_active_jacobian_margin": float(np.min(x0_margin)),
                        "x0_infeasible_probe_id": probe_id,
                        "x0_infeasible_probe_uv": [float(qu[probe_id]), float(qv[probe_id])],
                    })
                    stalled_reason = "positive_jacobian_infeasible_optimizer_start"
                    break

        # Check each analytic derivative before allowing it into the optimizer.
        rng = np.random.default_rng(20261008 + active_iteration)
        direction = rng.normal(size=len(initial_vector))
        direction /= max(float(np.linalg.norm(direction)), 1e-12)

        def diagnostic_subset(values: np.ndarray, count: int = 8, largest: bool = False) -> np.ndarray:
            metric = np.asarray(values, np.float64).reshape(-1)
            if len(metric) <= count:
                return np.arange(len(metric), dtype=np.int64)
            spread = np.unique(np.rint(np.linspace(0, len(metric) - 1, count // 2)).astype(np.int64))
            ranked = np.argsort(metric, kind="stable")
            focused = ranked[-(count - len(spread)):] if largest else ranked[:(count - len(spread))]
            return np.sort(np.unique(np.concatenate((spread, focused)))[:count])

        def supported_direction(control_mask: np.ndarray, seed_offset: int) -> np.ndarray:
            scalar_mask = np.repeat(np.asarray(control_mask, bool), 2)
            value = np.random.default_rng(20261008 + active_iteration * 31 + seed_offset).normal(size=len(initial_vector))
            value[~scalar_mask] = 0.0
            norm = float(np.linalg.norm(value))
            if norm <= 1e-12:
                return direction.copy()
            return value / norm

        step = 1e-5
        obj_value, obj_gradient = objective(initial_vector)
        obj_fd = (objective(initial_vector + step * direction)[0] - objective(initial_vector - step * direction)[0]) / (2 * step)
        obj_ad = float(obj_gradient @ direction)
        grad_errors = {
            "objective_relative": float(abs(obj_fd - obj_ad) / max(abs(obj_fd), abs(obj_ad), 1e-6)),
        }
        gradient_probe_ids: dict[str, list[int]] = {}
        if jac_fns is not None and len(active_jacobian):
            jacobian_values = determinants(iteration_start_controls)[active_jacobian] / det_scale - floor_relative
            subset = diagnostic_subset(jacobian_values, largest=False)
            jacobian_positions = active_jacobian[subset]
            jacobian_support = np.any(
                (np.abs(basis_u[jacobian_positions][:, local_ids]) > 1e-12)
                | (np.abs(basis_v[jacobian_positions][:, local_ids]) > 1e-12), axis=0,
            )
            jacobian_direction = supported_direction(jacobian_support, 1)
            gradient_probe_ids["jacobian"] = jacobian_positions.astype(int).tolist()
            jfun, jjac, _ = determinant_constraint(jacobian_positions)
            jfd = (jfun(initial_vector + step * jacobian_direction) - jfun(initial_vector - step * jacobian_direction)) / (2 * step)
            jad = jjac(initial_vector) @ jacobian_direction
            grad_errors["jacobian_relative"] = float(np.linalg.norm(jfd - jad) / max(np.linalg.norm(jfd), np.linalg.norm(jad), 1e-8))
            multipliers = np.ones(len(subset), np.float64)
            hessian = determinant_constraint(jacobian_positions)[2]
            hessian_fd = (
                np.asarray(jjac(initial_vector + step * jacobian_direction).T @ multipliers).reshape(-1)
                - np.asarray(jjac(initial_vector - step * jacobian_direction).T @ multipliers).reshape(-1)
            ) / (2 * step)
            hessian_ad = hessian(initial_vector, multipliers) @ jacobian_direction
            hessian_error = float(
                np.linalg.norm(hessian_fd - hessian_ad)
                / max(np.linalg.norm(hessian_fd), np.linalg.norm(hessian_ad), 1e-8)
            )
            grad_errors["jacobian_hessian_relative"] = hessian_error
        if corridor_fns is not None and len(active_corridor):
            active_errors = corridor_errors(iteration_start_controls)[active_corridor]
            subset = diagnostic_subset(active_errors, largest=True)
            corridor_positions = active_corridor[subset]
            corridor_support = np.zeros(local_count, dtype=bool)
            support_rows = corridor_local[corridor_positions].tocsr()
            if support_rows.nnz:
                corridor_support[np.unique(support_rows.indices[np.abs(support_rows.data) > 1e-12])] = True
            corridor_direction = supported_direction(corridor_support, 2)
            gradient_probe_ids["corridor"] = corridor_positions.astype(int).tolist()
            cfun, cjac, chess, residuals, values_from_residual, gradient_product, smooth_radius = corridor_constraint(corridor_positions)
            multipliers = np.ones(len(subset), np.float64)
            base_residual = residuals(initial_vector)
            local_design = corridor_local[corridor_positions].tocsr()
            local_direction = corridor_direction.reshape(local_count, 2)
            projected_residual_direction = np.column_stack((
                np.asarray(local_design @ local_direction[:, 0]).reshape(-1),
                np.asarray(local_design @ local_direction[:, 1]).reshape(-1),
            ))
            maximum_image_change_per_unit_step = float(np.max(
                np.linalg.norm(projected_residual_direction, axis=1), initial=0.0,
            ))
            if maximum_image_change_per_unit_step > 1e-12:
                corridor_step = min(
                    step,
                    0.01 * smooth_radius / maximum_image_change_per_unit_step,
                )
            else:
                corridor_step = step

            plus_residual = residuals(initial_vector + corridor_step * corridor_direction)
            minus_residual = residuals(initial_vector - corridor_step * corridor_direction)
            projected_plus = base_residual + corridor_step * projected_residual_direction
            projected_minus = base_residual - corridor_step * projected_residual_direction
            residual_projection_error_px = float(max(
                np.max(np.abs(plus_residual - projected_plus), initial=0.0),
                np.max(np.abs(minus_residual - projected_minus), initial=0.0),
            ))
            residual_projection_passed = residual_projection_error_px <= 1e-8

            def corridor_value_fd(current_step: float) -> np.ndarray:
                plus = values_from_residual(base_residual + current_step * projected_residual_direction)
                minus = values_from_residual(base_residual - current_step * projected_residual_direction)
                return (plus - minus) / (2.0 * current_step)

            def corridor_hessian_fd(current_step: float) -> np.ndarray:
                plus = gradient_product(
                    base_residual + current_step * projected_residual_direction, multipliers,
                )
                minus = gradient_product(
                    base_residual - current_step * projected_residual_direction, multipliers,
                )
                return (plus - minus) / (2.0 * current_step)

            corridor_gradient_audit = _adaptive_directional_difference_audit(
                corridor_value_fd, cjac(initial_vector) @ corridor_direction, corridor_step,
            )
            corridor_hessian_audit = _adaptive_directional_difference_audit(
                corridor_hessian_fd,
                chess(initial_vector, multipliers) @ corridor_direction,
                corridor_step,
            )
            grad_errors["corridor_relative"] = float(corridor_gradient_audit.get("relative_error", float("inf")))
            grad_errors["corridor_hessian_relative"] = float(corridor_hessian_audit.get("relative_error", float("inf")))
            gradient_probe_ids["corridor"] = corridor_positions.astype(int).tolist()
            corridor_audit_details = {
                "revision": DERIVATIVE_AUDIT_REVISION,
                "probe_ids": corridor_positions.astype(int).tolist(),
                "tolerance_px": float(tolerance),
                "smooth_radius_px": float(smooth_radius),
                "maximum_image_change_per_unit_step_px": maximum_image_change_per_unit_step,
                "initial_step": float(corridor_step),
                "max_halvings": 6,
                "stability_relative_tolerance": 1e-5,
                "derivative_relative_tolerance": 1e-4,
                "near_zero_absolute_tolerance": 1e-6,
                "residual_projection_error_px": residual_projection_error_px,
                "residual_projection_passed": residual_projection_passed,
                "first_derivative": corridor_gradient_audit,
                "hessian": corridor_hessian_audit,
            }
        else:
            corridor_audit_details = None

        non_corridor_gradient_errors = {
            key: value for key, value in grad_errors.items()
            if key not in ("corridor_relative", "corridor_hessian_relative")
        }
        gradient_ok = all(value <= 1e-4 for value in non_corridor_gradient_errors.values())
        if corridor_audit_details is not None:
            gradient_ok = bool(
                gradient_ok
                and residual_projection_passed
                and corridor_gradient_audit.get("passed")
                and corridor_hessian_audit.get("passed")
            )
        failed_corridor_audit = None
        if corridor_audit_details is not None and not residual_projection_passed:
            failed_corridor_audit = "residual_projection_mismatch"
        elif corridor_audit_details is not None and not corridor_gradient_audit.get("passed"):
            failed_corridor_audit = corridor_gradient_audit.get("failure_class") or "corridor_gradient_audit_failed"
        elif corridor_audit_details is not None and not corridor_hessian_audit.get("passed"):
            failed_corridor_audit = corridor_hessian_audit.get("failure_class") or "corridor_hessian_audit_failed"
        gradient_check = {
            "passed": bool(gradient_ok), "skipped": False,
            "errors": grad_errors,
            "constraint_probe_ids": gradient_probe_ids,
            "relative_tolerance": 1e-4,
            "checks": list(grad_errors),
            "derivative_audit_revision": DERIVATIVE_AUDIT_REVISION,
            "corridor_audit": corridor_audit_details,
            "failure_class": failed_corridor_audit,
        }
        if not gradient_ok:
            stalled_reason = "positive_jacobian_gradient_check_failed"
            history.append({
                "iteration": active_iteration + 1,
                "gradient_errors": grad_errors,
                "failure_stage": "derivative_audit",
                "failure_class": failed_corridor_audit or "non_corridor_derivative_audit_failed",
                "solver_success": False,
            })
            break

        previous_det = determinants(candidate_controls) / det_scale - floor_relative
        previous_error = corridor_errors(candidate_controls)
        deadline_hit = False

        def deadline_callback(_values: np.ndarray, _state: Any = None) -> bool:
            nonlocal deadline_hit
            if time.perf_counter() >= deadline:
                deadline_hit = True
                return True
            return False

        warm_options = {}
        warm_option_map = {
            "tr_radius": "initial_tr_radius",
            "constr_penalty": "initial_constr_penalty",
            "barrier_parameter": "initial_barrier_parameter",
            "barrier_tolerance": "initial_barrier_tolerance",
        }
        for result_key, option_key in warm_option_map.items():
            raw = optimizer_state.get(result_key)
            if raw is not None and np.isfinite(float(raw)) and float(raw) > 0.0:
                warm_options[option_key] = float(raw)
        solver_call_started = time.perf_counter()
        phase_used = solver_phase
        keep_jacobian_feasible = not restoration_required
        try:
            result = minimize(
                objective, initial_vector, jac=True, hess=lambda _x: objective_hessian,
                method="trust-constr", constraints=constraints,
                callback=deadline_callback,
                options={"maxiter": 200, "gtol": 2e-4, "xtol": 1e-7, "barrier_tol": 1e-8,
                         "sparse_jacobian": True, "factorization_method": "AugmentedSystem", "verbose": 0,
                         **warm_options},
            )
        except ValueError as exc:
            if "x0 is infeasible" not in str(exc):
                raise
            initial_jac_margin = (
                np.asarray(jac_fns[0](initial_vector), np.float64).reshape(-1)
                if jac_fns is not None else np.zeros(0, np.float64)
            )
            minimum_margin_index = int(np.argmin(initial_jac_margin)) if len(initial_jac_margin) else -1
            history.append({
                "iteration": int(active_iteration + 1),
                "solver_success": False,
                "stop_decision": "optimizer_rejected_infeasible_initial_point",
                "x0_minimum_active_jacobian_margin": float(np.min(initial_jac_margin)) if len(initial_jac_margin) else None,
                "x0_infeasible_probe_id": int(active_jacobian[minimum_margin_index]) if minimum_margin_index >= 0 else None,
                "x0_infeasible_probe_uv": [float(qu[active_jacobian[minimum_margin_index]]), float(qv[active_jacobian[minimum_margin_index]])] if minimum_margin_index >= 0 else None,
            })
            stalled_reason = "positive_jacobian_optimizer_rejected_infeasible_initial_point"
            break
        optimizer_call_count += 1
        if phase_used == "feasibility_restoration":
            feasibility_restoration_call_count += 1
        optimizer_state = {}
        for result_key in ("tr_radius", "constr_penalty", "barrier_parameter", "barrier_tolerance"):
            raw = getattr(result, result_key, None)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value) and value > 0.0:
                optimizer_state[result_key] = value
        if not np.all(np.isfinite(result.x)):
            stalled_reason = "positive_jacobian_solver_nonfinite"
            break
        candidate_controls = unpack(result.x)
        full_det = determinants(candidate_controls) / det_scale - floor_relative
        full_error = corridor_errors(candidate_controls)
        bad_jac = np.flatnonzero(full_det <= 0.0)
        bad_corridor = np.flatnonzero(full_error > tolerance + 1e-3) if tolerance is not None else np.zeros(0, np.int64)
        newly_folded_jacobian = np.setdiff1d(bad_jac, active_jacobian, assume_unique=False)
        near_jacobian = np.flatnonzero(full_det < 0.05)
        new_jac_candidates = np.setdiff1d(near_jacobian, active_jacobian, assume_unique=False)
        jacobian_constraint_capacity = max(0, 300 - len(active_jacobian))
        if len(new_jac_candidates) > jacobian_constraint_capacity:
            order = np.argsort(full_det[new_jac_candidates], kind="stable")
            new_jac = np.sort(new_jac_candidates[order[:jacobian_constraint_capacity]])
            omitted_jacobian_candidates = int(len(new_jac_candidates) - len(new_jac))
        else:
            new_jac = new_jac_candidates
            omitted_jacobian_candidates = 0
        new_corridor = np.setdiff1d(bad_corridor, active_corridor, assume_unique=False)
        history.append({
            "iteration": len(history) + 1,
            "optimizer_call": optimizer_call_count,
            "batch_call": active_iteration + 1,
            "enforced_corridor_positions": active_corridor.astype(int).tolist(),
            "enforced_corridor_sample_ids": corridor_ids[active_corridor].astype(int).tolist(),
            "enforced_corridor_matrix_rows": int(len(active_corridor)),
            "optimizer_call_elapsed_s": round(time.perf_counter() - solver_call_started, 4),
            "cumulative_elapsed_s": round(time.perf_counter() - started, 4),
            "remaining_solver_deadline_s": max(0.0, float(deadline - time.perf_counter())),
            "shared_time_budget_s": float(time_budget_s),
            "optimizer_options_warm_started": bool(warm_options),
            "optimizer_options_warm_start": warm_options,
            "solver_phase": phase_used,
            "jacobian_keep_feasible": keep_jacobian_feasible,
            "feasibility_restoration_revision": FEASIBILITY_RESTORATION_REVISION,
            "optimizer_state_after_call": optimizer_state.copy(),
            "objective": float(getattr(result, "fun", objective(result.x)[0])),
            "active_jacobian_count": int(len(active_jacobian)),
            "active_corridor_count": int(len(active_corridor)),
            "new_fold_count": int(len(newly_folded_jacobian)),
            "new_jacobian_constraint_count": int(len(new_jac)),
            "omitted_jacobian_candidate_count": omitted_jacobian_candidates,
            "new_corridor_count": int(len(new_corridor)),
            "full_fold_count": int(len(bad_jac)),
            "full_corridor_outside_count": int(len(bad_corridor)),
            "minimum_normalized_jacobian": float(np.min(full_det + floor_relative)),
            "maximum_corridor_error_px": float(np.max(full_error)) if len(full_error) else 0.0,
            "maximum_raw_corridor_violation_px": max(
                0.0, float(np.max(full_error) - tolerance)
            ) if len(full_error) and tolerance is not None else 0.0,
            "maximum_raw_jacobian_violation": max(
                0.0, -float(np.min(full_det))
            ) if len(full_det) else 0.0,
            "solver_success": bool(result.success), "solver_status": int(result.status),
            "solver_message": str(result.message), "iterations": int(getattr(result, "nit", 0)),
            "gradient_errors": grad_errors,
            "free_scalar_count": int(len(local_ids) * 2),
            "local_support_control_count": int(len(local_ids)),
            "active_jacobian_support_control_count": int(support_diagnostics["jacobian_structural_control_count"]),
            "active_corridor_support_control_count": int(support_diagnostics["corridor_structural_control_count"]),
            "zero_local_support_violated_corridor_count": int(zero_local_support_violated),
            "constraint_violation": float(getattr(result, "constr_violation", float("nan"))),
            "optimality": float(getattr(result, "optimality", float("nan"))),
            "trust_region_radius": float(getattr(result, "tr_radius", float("nan"))),
            "barrier_parameter": float(getattr(result, "barrier_parameter", float("nan"))),
            "barrier_tolerance": float(getattr(result, "barrier_tolerance", float("nan"))),
            "constraint_penalty": float(getattr(result, "constr_penalty", float("nan"))),
        })
        globally_positive = bool(np.all(full_det > 0.0))
        if phase_used == "feasibility_restoration" and globally_positive:
            feasibility_restoration_converged = bool(result.success and not deadline_hit)
            restoration_required = False
            solver_phase = "positive_jacobian_optimization"
            start_controls = candidate_controls.copy()
            phase_transitions.append({
                "from": "feasibility_restoration", "to": "positive_jacobian_optimization",
                "optimizer_call": int(optimizer_call_count),
                "restoration_solver_success": bool(result.success),
                "reason": "all_global_jacobian_probes_positive",
                "minimum_normalized_margin": float(np.min(full_det + floor_relative)),
            })
            history[-1]["phase_transition"] = phase_transitions[-1].copy()
        elif phase_used == "feasibility_restoration":
            history[-1]["restoration_still_required"] = True
        if not len(bad_jac) and not len(bad_corridor) and not len(new_jac):
            solver_success = bool(result.success and not deadline_hit and time.perf_counter() < deadline)
            if solver_success:
                history[-1]["stop_decision"] = "converged"
                break
            if deadline_hit or time.perf_counter() >= deadline:
                stalled_reason = "positive_jacobian_time_budget_exceeded"
                history[-1]["stop_decision"] = "deadline"
                break
            if active_iteration + 1 < per_call_limit:
                history[-1]["stop_decision"] = "continue_same_control_net_unconverged"
                continue
            stalled_reason = "positive_jacobian_solver_did_not_converge"
            history[-1]["stop_decision"] = (
                "continue_in_next_batch" if optimizer_call_count < 8
                else "optimizer_call_budget_exhausted"
            )
            break
        if deadline_hit or time.perf_counter() >= deadline:
            stalled_reason = "positive_jacobian_time_budget_exceeded"
            history[-1]["deadline_reached"] = True
            history[-1]["stop_decision"] = "deadline"
            break
        active_jacobian = np.union1d(active_jacobian, new_jac)
        active_corridor = np.union1d(active_corridor, new_corridor)
        history[-1]["new_corridor_positions_added"] = new_corridor.astype(int).tolist()
        history[-1]["new_corridor_sample_ids_added"] = corridor_ids[new_corridor].astype(int).tolist()
        history[-1]["queued_corridor_matrix_rows_for_next_call"] = int(len(active_corridor))
        if len(bad_corridor):
            globally_movable_rows = corridor_design[bad_corridor][:, free_ids].tocsr()
            conflict_positions = []
            for row in range(globally_movable_rows.shape[0]):
                begin, end = globally_movable_rows.indptr[row:row + 2]
                if not np.any(np.abs(globally_movable_rows.data[begin:end]) > 1e-12):
                    conflict_positions.append(int(bad_corridor[row]))
            if conflict_positions:
                fixed_conflicts = []
                for corridor_position in conflict_positions[:20]:
                    sample_id = int(corridor_ids[corridor_position])
                    fixed_conflicts.append({
                        "kind": "corridor", "sample_id": sample_id,
                        "u": float(np.asarray(u, np.float64)[sample_id]),
                        "v": float(np.asarray(v, np.float64)[sample_id]),
                        "target_xy": target_xy[sample_id].tolist(),
                        "error_px": float(full_error[corridor_position]),
                        "tolerance_px": float(tolerance),
                    })
                history[-1]["fixed_constraint_conflict_count"] = len(conflict_positions)
                history[-1]["fixed_constraint_conflicts"] = fixed_conflicts
                stalled_reason = "joint_spline_fixed_constraint_conflict"
                break
        required_support, support_diagnostics = _constraint_surface_control_ids(
            basis_u, basis_v, active_jacobian,
            corridor_design, np.union1d(active_corridor, bad_corridor),
            free_ids, nu, nv, halo=1,
        )
        expanded_ids = np.union1d(solver_free_ids, required_support)
        if len(free_ids) * 2 > 800 and len(expanded_ids) < len(free_ids) and len(expanded_ids) * 2 >= 800:
            expanded_ids = free_ids.copy()
        support_added = len(expanded_ids) > len(solver_free_ids)
        if support_added:
            support_expansions.append({
                "iteration": int(active_iteration + 1),
                "from_control_count": int(len(solver_free_ids)),
                "to_control_count": int(len(expanded_ids)),
                **support_diagnostics,
            })
            solver_free_ids = expanded_ids
            local_control_solve = len(solver_free_ids) < len(free_ids)
        if not len(new_jac) and not len(new_corridor):
            previous_outside = int(np.count_nonzero(previous_error > tolerance + 1e-3)) if tolerance is not None else 0
            previous_max_error = float(np.max(previous_error)) if len(previous_error) else 0.0
            previous_min_det = float(np.min(previous_det)) if len(previous_det) else 0.0
            improving = bool(
                len(bad_corridor) < previous_outside
                or float(np.max(full_error) if len(full_error) else 0.0) < previous_max_error - max(1e-3, float(tolerance or 0.0) * 1e-3)
                or float(np.min(full_det) if len(full_det) else 0.0) > previous_min_det + 1e-5
            )
            if support_added:
                history[-1]["support_expanded_before_retry"] = True
                continue
            if not result.success and improving and active_iteration < 7:
                history[-1]["active_set_unchanged_retry"] = True
                history[-1]["retry_reason"] = "optimizer_budget_reached_while_constraints_still_improving"
                continue
            stalled_reason = "positive_jacobian_active_set_stalled"
            break
        if len(new_jac):
            active_margin = determinants(candidate_controls)[active_jacobian] / det_scale - floor_relative
            if len(active_margin) and float(np.min(active_margin)) < 0.0:
                anchor = iteration_start_controls.copy()
                anchor_margin = determinants(anchor)[active_jacobian] / det_scale - floor_relative
                if not len(anchor_margin) or float(np.min(anchor_margin)) < 0.0:
                    anchor = start_controls.copy()
                    anchor_margin = determinants(anchor)[active_jacobian] / det_scale - floor_relative
                if not len(anchor_margin) or float(np.min(anchor_margin)) < 0.0:
                    if restoration_required:
                        history[-1]["warm_start_recovery"] = "continue_feasibility_restoration"
                        history[-1]["warm_start_anchor_minimum"] = (
                            float(np.min(anchor_margin)) if len(anchor_margin) else None
                        )
                    else:
                        restoration_required = True
                        solver_phase = "feasibility_restoration"
                        history[-1]["warm_start_recovery"] = "restart_feasibility_restoration"
                        history[-1]["warm_start_anchor_minimum"] = (
                            float(np.min(anchor_margin)) if len(anchor_margin) else None
                        )
                else:
                    fraction = 1.0
                    recovered = anchor
                    recovered_margin = anchor_margin
                    for _ in range(48):
                        trial = anchor + fraction * (candidate_controls - anchor)
                        trial[fixed_ids] = fixed[fixed_ids]
                        trial_margin = determinants(trial)[active_jacobian] / det_scale - floor_relative
                        if len(trial_margin) and float(np.min(trial_margin)) >= 1e-8:
                            recovered, recovered_margin = trial, trial_margin
                            break
                        fraction *= 0.5
                    else:
                        fraction = 0.0
                        recovered = anchor
                        recovered_margin = anchor_margin
                    candidate_controls = recovered
                    history[-1]["warm_start_recovery"] = "backtracked_to_active_jacobian_feasible"
                    history[-1]["warm_start_fraction"] = float(fraction)
                    history[-1]["warm_start_minimum_margin"] = float(np.min(recovered_margin)) if len(recovered_margin) else None
        if len(new_jac) or len(new_corridor) or support_added:
            history[-1]["support_expanded_before_retry"] = bool(support_added)
            history[-1]["support_added_jacobian_constraints"] = int(len(new_jac))
            history[-1]["support_added_corridor_constraints"] = int(len(new_corridor))
            history[-1].update(support_diagnostics)
            continue
        if time.perf_counter() >= deadline:
            stalled_reason = "positive_jacobian_time_budget_exceeded"
            break

    final_det = determinants(candidate_controls)
    final_corridor = corridor_errors(candidate_controls)
    bad_final_jac = int(np.count_nonzero(final_det / det_scale <= floor_relative))
    bad_final_corridor = int(np.count_nonzero(final_corridor > tolerance + 1e-3)) if tolerance is not None else 0
    okay = bool(solver_success and bad_final_jac == 0 and bad_final_corridor == 0)
    if not okay and stalled_reason is None:
        if optimizer_call_count >= 8:
            stalled_reason = "positive_jacobian_total_solve_budget_exceeded"
        elif optimizer_call_count - solver_calls_before >= int(active_solve_budget):
            stalled_reason = "positive_jacobian_batch_call_limit_reached"
        else:
            stalled_reason = "positive_jacobian_active_set_limit_exceeded"
    resumable_stops = {
        "positive_jacobian_solver_did_not_converge",
        "positive_jacobian_total_solve_budget_exceeded",
        "positive_jacobian_batch_call_limit_reached",
        "positive_jacobian_active_set_limit_exceeded",
        "positive_jacobian_active_set_stalled",
    }
    # Newly discovered corridor violations must be compiled and solved in the
    # next batch. They do not make a geometrically safe continuation invalid.
    final_bad_corridor_positions = (
        np.flatnonzero(final_corridor > tolerance + 1e-3)
        if tolerance is not None else np.zeros(0, np.int64)
    )
    pending_corridor_rows = np.setdiff1d(
        final_bad_corridor_positions, active_corridor, assume_unique=False,
    )
    continuation_geometry_ready = bool(
        restoration_required
        or (bad_final_jac == 0 and len(pending_corridor_rows) == 0)
    )
    continuation_ready = bool(
        not okay and continuation_geometry_ready
        and optimizer_call_count < 8 and time.perf_counter() < deadline
        and stalled_reason in resumable_stops
    )
    if continuation_ready and history:
        history[-1].setdefault("stop_decision", "continue_in_next_batch")
    if history:
        history[-1]["active_corridor_positions_for_next_batch"] = active_corridor.astype(int).tolist()
        history[-1]["active_corridor_sample_ids_for_next_batch"] = corridor_ids[active_corridor].astype(int).tolist()
        history[-1]["pending_corridor_compile_count"] = int(len(pending_corridor_rows))
        history[-1]["continuation_geometry_ready"] = continuation_geometry_ready
    if continuation_session is not None and optimizer_call_count > solver_calls_before:
        compiled_matrices = {
            "qu": qu, "qv": qv, "basis_u": basis_u, "basis_v": basis_v,
            "full_design": full_design, "corridor_design": corridor_design,
            "objective_design": objective_design, "objective_target": objective_target,
            "objective_weights": objective_weights, "objective_scale": objective_scale,
            "det_scale": det_scale,
        }
        continuation_session["solver_state"] = {
            "ready": continuation_ready,
            "control_shape": [int(nu), int(nv)],
            "u_knots": np.asarray(ku, np.float64).copy(),
            "v_knots": np.asarray(kv, np.float64).copy(),
            "candidate_controls": candidate_controls.copy(),
            "safe_anchor": start_controls.copy() if np.all(
                determinants(start_controls) / det_scale - floor_relative > 1e-8
            ) else None,
            "solver_phase": solver_phase,
            "feasibility_restoration_call_count": int(feasibility_restoration_call_count),
            "feasibility_restoration_converged": bool(feasibility_restoration_converged),
            "phase_transitions": list(phase_transitions),
            "fixed_values": fixed.copy(), "fixed_ids": fixed_ids.copy(), "free_ids": free_ids.copy(),
            "corridor_ids": corridor_ids.copy(),
            "u_samples": np.asarray(u, np.float64).copy(),
            "v_samples": np.asarray(v, np.float64).copy(),
            "target_xy": target_xy.copy(),
            "compiled_matrices": compiled_matrices,
            "additional_probe_grid": None if incoming_probe_grid is None else tuple(
                axis.copy() for axis in incoming_probe_grid
            ),
            "additional_probe_points": incoming_probe_points.copy(),
            "safe_anchor_source_for_added_probes": (
                continuation_state.get("safe_anchor_source_for_added_probes")
                if continuation_state is not None else None
            ),
            "orientation": int(orientation), "corridor_tolerance": tolerance,
            "start_candidate_index": int(start_index),
            "active_jacobian": active_jacobian.copy(),
            "active_corridor": active_corridor.copy(),
            "solver_free_ids": solver_free_ids.copy(),
            "initial_solver_free_ids": initial_solver_free_ids.copy(),
            "history": list(history),
            "support_expansions": list(support_expansions),
            "initial_support_diagnostics": dict(initial_support_diagnostics),
            "fold_only_ids": fold_only_ids.copy(),
            "local_control_solve": bool(local_control_solve),
            "optimizer_state": optimizer_state.copy(),
            "optimizer_call_count": int(optimizer_call_count),
            "support_expansion_level": int(support_expansion_level),
        }
    return candidate_controls.reshape(np.asarray(controls).shape), {
        "attempted": True, "ok": okay, "solver_success": solver_success,
        "actual_optimizer_call_count": int(optimizer_call_count - solver_calls_before),
        "cumulative_optimizer_call_count": int(optimizer_call_count),
        "continuation_ready": continuation_ready,
        "optimizer_converged": bool(solver_success),
        "jacobian_safe": bool(bad_final_jac == 0),
        "corridor_feasible": bool(bad_final_corridor == 0),
        "pending_corridor_compile_count": int(len(pending_corridor_rows)),
        "added_probe_count": int(len(new_probe_ids)),
        "safe_anchor_source_for_added_probes": (
            continuation_state.get("safe_anchor_source_for_added_probes")
            if continuation_state is not None else None
        ),
        "local_support_revision": "constraint-support-v1",
        "reason": (
            "positive_jacobian_and_corridor_satisfied" if okay else
            "positive_jacobian_unresolved" if bad_final_jac else
            "reliable_evidence_corridor_unresolved" if bad_final_corridor else
            stalled_reason
        ),
        "feasibility_restoration_revision": FEASIBILITY_RESTORATION_REVISION,
        "initial_solver_phase": (
            str(history[0].get("solver_phase")) if history else solver_phase
        ),
        "final_solver_phase": solver_phase,
        "feasibility_restoration_required": bool(restoration_required),
        "feasibility_restoration_attempted": bool(feasibility_restoration_call_count),
        "feasibility_restoration_call_count": int(feasibility_restoration_call_count),
        "feasibility_restoration_converged": bool(feasibility_restoration_converged),
        "solver_phase_transitions": phase_transitions,
        "probe_count": int(len(qu)), "initial_fold_probe_count": int(len(initial_bad)),
        "final_fold_probe_count": bad_final_jac,
        "minimum_signed_jacobian": float(np.min(final_det)),
        "normalized_minimum_jacobian": float(np.min(final_det / det_scale)),
        "jacobian_scale": float(det_scale), "minimum_relative_jacobian": floor_relative,
        "corridor_constraint_count": int(len(corridor_ids)),
        "initial_corridor_outside_count": initial_corridor_outside,
        "start_corridor_outside_count": start_corridor_outside,
        "final_corridor_outside_count": bad_final_corridor,
        "final_corridor_max_error_px": float(np.max(final_corridor)) if len(final_corridor) else 0.0,
        "active_jacobian_count": int(len(active_jacobian)),
        "active_corridor_count": int(len(active_corridor)),
        "active_set_history": history,
        "local_support_initial": {
            **initial_support_diagnostics,
            "fold_only_control_count": int(len(fold_only_ids)),
            "selected_control_count": int(len(initial_solver_free_ids)),
            "initial_violated_corridor_count": int(len(violated_corridor)),
            "initial_zero_local_support_violated_count": int(
                sum(
                    not np.any(np.abs(corridor_design[row, initial_solver_free_ids].data) > 1e-12)
                    for row in violated_corridor
                )
            ),
        },
        "local_support_expansions": support_expansions,
        "fixed_constraint_conflict_count": int(len(fixed_conflicts)),
        "local_control_solve": bool(local_control_solve),
        "solver_free_control_count": int(len(solver_free_ids)),
        "solver_free_scalar_count": int(len(solver_free_ids) * 2),
        "start_source": "positive_seed" if start_index > 0 else "fitted_candidate",
        "start_candidate_index": int(start_index),
        "start_candidate_scores": start_score_diagnostics,
        "gradient_check": gradient_check,
        "elapsed_s": round(time.perf_counter() - started, 4),
        "time_budget_s": float(time_budget_s),
    }


def _make_sparse_surface_design(
    u: np.ndarray, v: np.ndarray, ku: np.ndarray, kv: np.ndarray, nu: int, nv: int,
) -> csr_matrix:
    """Build the tensor-product design matrix using only local spline support."""
    bu = BSpline.design_matrix(np.clip(np.asarray(u, np.float64), 0.0, 1.0), ku, DEGREE, extrapolate=False).tocsr()
    bv = BSpline.design_matrix(np.clip(np.asarray(v, np.float64), 0.0, 1.0), kv, DEGREE, extrapolate=False).tocsr()
    row_parts, col_parts, value_parts = [], [], []
    for row in range(len(u)):
        u0, u1 = bu.indptr[row], bu.indptr[row + 1]
        v0, v1 = bv.indptr[row], bv.indptr[row + 1]
        ui, uv = bu.indices[u0:u1], bu.data[u0:u1]
        vi, vv = bv.indices[v0:v1], bv.data[v0:v1]
        if not len(ui) or not len(vi):
            continue
        row_parts.append(np.full(len(ui) * len(vi), row, np.int32))
        col_parts.append((ui[:, None] * int(nv) + vi[None, :]).reshape(-1))
        value_parts.append((uv[:, None] * vv[None, :]).reshape(-1))
    if not row_parts:
        return csr_matrix((len(u), int(nu) * int(nv)), dtype=np.float64)
    return csr_matrix((np.concatenate(value_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
                      shape=(len(u), int(nu) * int(nv)))


def _fit_edge_controls(
    parameter: np.ndarray, points: np.ndarray, count: int, start: np.ndarray, end: np.ndarray,
    weights: np.ndarray | None = None, knots: np.ndarray | None = None,
) -> np.ndarray:
    knots = _open_knots(count) if knots is None else np.asarray(knots, np.float64)
    if len(knots) - DEGREE - 1 != count:
        raise ValueError("edge_knot_control_count_mismatch")
    basis = BSpline.design_matrix(np.clip(parameter, 0.0, 1.0), knots, DEGREE, extrapolate=False).toarray()
    sample_weights = np.ones(len(parameter), np.float64) if weights is None else np.maximum(np.asarray(weights, np.float64), 1e-4)
    fixed = np.zeros((count, 2), np.float64)
    fixed[0], fixed[-1] = start, end
    fixed_ids = np.asarray([0, count - 1])
    free_ids = np.arange(1, count - 1)
    regularizer = _linear_second(count) * np.sqrt(0.05)
    base_mask = sample_weights <= 1.0001
    if not np.any(base_mask):
        base_mask = np.ones(len(parameter), bool)
    base_weight = np.sqrt(sample_weights[base_mask])
    base_basis = csr_matrix(basis[base_mask])
    base_matrix = vstack((
        diags(base_weight) @ base_basis[:, free_ids],
        regularizer[:, free_ids],
    ), format="csr")
    base_controls = fixed.copy()
    for dim in range(2):
        data_rhs = (points[base_mask, dim] - basis[base_mask][:, fixed_ids] @ fixed[fixed_ids, dim]) * base_weight
        reg_rhs = -(regularizer[:, fixed_ids] @ fixed[fixed_ids, dim])
        rhs = np.concatenate((data_rhs, np.asarray(reg_rhs).reshape(-1)))
        base_controls[free_ids, dim] = lsqr(
            base_matrix, rhs, atol=1e-10, btol=1e-10, iter_lim=1000,
        )[0]

    # Apply supported handoff anchors as weighted, tolerance-based corrections
    # around the prepared boundary. Exact interpolation is ill-conditioned when
    # several inserted knots cluster near one shoulder interval.
    correction_basis = csr_matrix(basis[:, free_ids])
    correction_regularizer = _spline_second_derivative_penalty(knots, count)
    correction_lambda = 0.05
    correction_matrix = vstack((
        diags(np.sqrt(sample_weights)) @ correction_basis,
        correction_regularizer[:, free_ids] * np.sqrt(correction_lambda),
    ), format="csr")
    controls = base_controls.copy()
    for dim in range(2):
        residual = points[:, dim] - basis @ base_controls[:, dim]
        data_rhs = residual * np.sqrt(sample_weights)
        reg_rhs = np.zeros(correction_regularizer.shape[0], np.float64)
        rhs = np.concatenate((data_rhs, reg_rhs))
        delta = lsqr(
            correction_matrix, rhs, atol=1e-10, btol=1e-10, iter_lim=1000,
        )[0]
        controls[free_ids, dim] += delta
    return controls


def _fixed_boundary_controls(
    nu: int, nv: int, edge_observations: dict[str, tuple[np.ndarray, ...]], corners: np.ndarray,
    knots: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((nu, nv, 2), np.float64)
    fixed = np.zeros((nu, nv), bool)
    p00, p10, p11, p01 = np.asarray(corners, np.float64)
    values[0, 0] = p00
    values[-1, 0] = p10
    values[-1, -1] = p11
    values[0, -1] = p01
    top_u, top_xy = edge_observations["top"][:2]
    bottom_u, bottom_xy = edge_observations["bottom"][:2]
    left_v, left_xy = edge_observations["left"][:2]
    right_v, right_xy = edge_observations["right"][:2]
    left_weights = edge_observations["left"][2] if len(edge_observations["left"]) > 2 else None
    right_weights = edge_observations["right"][2] if len(edge_observations["right"]) > 2 else None
    ku, kv = (_open_knots(nu), _open_knots(nv)) if knots is None else knots
    top = _fit_edge_controls(top_u, top_xy, nu, p00, p10, knots=ku)
    bottom = _fit_edge_controls(bottom_u, bottom_xy, nu, p01, p11, knots=ku)
    left = _fit_edge_controls(left_v, left_xy, nv, p00, p01, left_weights, kv)
    right = _fit_edge_controls(right_v, right_xy, nv, p10, p11, right_weights, kv)
    values[:, 0], values[:, -1] = top, bottom
    values[0, :], values[-1, :] = left, right
    fixed[:, 0] = fixed[:, -1] = True
    fixed[0, :] = fixed[-1, :] = True
    return values, fixed


def _make_design(u: np.ndarray, v: np.ndarray, ku: np.ndarray, kv: np.ndarray, nu: int, nv: int) -> np.ndarray:
    bu, bv = _basis(u, ku, nu), _basis(v, kv, nv)
    return np.einsum("ni,nj->nij", bu, bv, optimize=True).reshape(len(bu), nu * nv)


def _fit_controls(
    u: np.ndarray, v: np.ndarray, xy: np.ndarray, weights: np.ndarray,
    nu: int, nv: int, smoothness: float, fixed_boundary: tuple[np.ndarray, np.ndarray] | None = None,
    robust_floor: np.ndarray | None = None, corridor_mask: np.ndarray | None = None,
    corridor_tolerance_px: float | None = None, solver_diagnostics: dict[str, Any] | None = None,
    knots: tuple[np.ndarray, np.ndarray] | None = None,
    initial_controls: np.ndarray | None = None,
    coherent_surface: bool = False,
    jacobian_orientation: int = 1,
    positive_start_controls: np.ndarray | None = None,
    jacobian_probe_grid: tuple[np.ndarray, np.ndarray] | None = None,
    jacobian_probe_points: np.ndarray | None = None,
    coherent_time_budget_s: float = 180.0,
    coherent_active_solve_budget: int = 8,
    continuation_session: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ku, kv = (_open_knots(nu), _open_knots(nv)) if knots is None else (
        np.asarray(knots[0], np.float64), np.asarray(knots[1], np.float64),
    )
    if len(ku) - DEGREE - 1 != nu or len(kv) - DEGREE - 1 != nv:
        raise ValueError("surface_knot_control_count_mismatch")
    design = _make_design(u, v, ku, kv, nu, nv)
    weights = np.maximum(np.asarray(weights, np.float64), 1e-4)
    weights /= max(float(np.mean(weights)), 1e-6)
    if coherent_surface:
        regularizer = _surface_curvature_regularizer(ku, kv, nu, nv)
    else:
        du, dv = _linear_second(nu), _linear_second(nv)
        reg_u = kron(du, eye(nv, format="csr"), format="csr")
        reg_v = kron(eye(nu, format="csr"), dv, format="csr")
        reg_uv = kron(du, dv, format="csr")
        regularizer = vstack((reg_u, reg_v, reg_uv), format="csr")
    penalty = csr_matrix(regularizer * np.sqrt(smoothness))
    base = csr_matrix(design)
    if fixed_boundary is None:
        fixed_values = np.zeros((nu * nv, 2), np.float64)
        fixed_mask = np.zeros(nu * nv, bool)
    else:
        fixed_values = np.asarray(fixed_boundary[0], np.float64).reshape(nu * nv, 2)
        fixed_mask = np.asarray(fixed_boundary[1], bool).reshape(nu * nv)
    free_ids, fixed_ids = np.flatnonzero(~fixed_mask), np.flatnonzero(fixed_mask)
    free_design = base[:, free_ids]
    fixed_design = base[:, fixed_ids]
    free_penalty, fixed_penalty = penalty[:, free_ids], penalty[:, fixed_ids]
    robust_floor_values = np.zeros(len(u), np.float64) if robust_floor is None else np.clip(np.asarray(robust_floor, np.float64), 0.0, 1.0)
    if len(robust_floor_values) != len(u):
        raise ValueError("robust_floor must have one value per observation")
    resume_prepared_fit = bool(
        coherent_surface and continuation_session is not None
        and continuation_session.get("prepared_fit")
        and isinstance(continuation_session.get("solver_state"), dict)
        and continuation_session["solver_state"].get("ready")
    )
    if resume_prepared_fit:
        saved_shape = tuple(map(int, continuation_session.get("control_shape", ())))
        saved_u = np.asarray(continuation_session.get("u_knots", []), np.float64)
        saved_v = np.asarray(continuation_session.get("v_knots", []), np.float64)
        if saved_shape != (nu, nv) or not np.array_equal(saved_u, ku) or not np.array_equal(saved_v, kv):
            raise ValueError("fit_continuation_prepared_space_mismatch")
        robust = np.asarray(continuation_session["robust_weights"], np.float64).copy()
        controls = np.asarray(continuation_session["control_points"], np.float64).reshape(nu * nv, 2).copy()
        if len(robust) != len(u) or controls.shape != (nu * nv, 2) or not np.all(np.isfinite(robust)):
            raise ValueError("fit_continuation_prepared_state_invalid")
        controls[fixed_ids] = fixed_values[fixed_ids]
    else:
        robust = np.ones(len(u), np.float64)
        controls = fixed_values.copy() if initial_controls is None else np.asarray(initial_controls, np.float64).reshape(nu * nv, 2).copy()
        controls[fixed_ids] = fixed_values[fixed_ids]
        for _ in range(4):
            weighted = np.sqrt(weights * robust)
            matrix = vstack((diags(weighted) @ free_design, free_penalty), format="csr")
            for dim in range(2):
                data_rhs = (xy[:, dim] - np.asarray(fixed_design @ fixed_values[fixed_ids, dim]).reshape(-1)) * weighted
                reg_rhs = -np.asarray(fixed_penalty @ fixed_values[fixed_ids, dim]).reshape(-1)
                rhs = np.concatenate((data_rhs, reg_rhs))
                controls[free_ids, dim] = lsqr(
                    matrix, rhs, atol=1e-7, btol=1e-7, iter_lim=min(2500, max(300, nu * nv * 4)),
                    x0=controls[free_ids, dim],
                )[0]
            residual = np.linalg.norm(design @ controls - xy, axis=1)
            huber = max(1.0, float(np.median(residual)) * 1.5)
            robust = np.maximum(robust_floor_values, np.minimum(1.0, huber / np.maximum(residual, 1e-6)))

    corridor_ids = np.flatnonzero(np.asarray(corridor_mask, bool)) if corridor_mask is not None else np.zeros(0, np.int64)
    corridor_diag = {
        "attempted": False, "ok": True, "feasible": True,
        "solver_success": None, "solver_status": "initial_fit_within_corridor",
        "sample_count": int(len(corridor_ids)),
    }
    if resume_prepared_fit:
        corridor_diag.update({
            "attempted": True,
            "solver_status": "continuing_existing_feasible_fit",
            "solver_message": "initial_irls_and_corridor_projection_not_repeated",
            "preprocessing_reused": True,
        })
    if len(corridor_ids) and corridor_tolerance_px is not None and free_ids.size and not resume_prepared_fit:
        tolerance = float(corridor_tolerance_px)
        corridor_design = design[corridor_ids]
        current = corridor_design @ controls
        initial_error = np.linalg.norm(current - np.asarray(xy, np.float64)[corridor_ids], axis=1)
        corridor_diag.update({
            "initial_max_error_px": float(np.max(initial_error)),
            "initial_outside_count": int(np.count_nonzero(initial_error > tolerance)),
        })
        if np.any(initial_error > tolerance + 1e-6):
            corridor_diag["attempted"] = True
            free_basis = corridor_design[:, free_ids]
            fixed_part = corridor_design[:, fixed_ids] @ fixed_values[fixed_ids]
            target = np.asarray(xy, np.float64)[corridor_ids]
            effective_weights = weights * robust
            projected_weight = max(float(np.mean(effective_weights)), 1.0) * 10000.0
            projection_iterations = 0
            final_error = initial_error.copy()
            maximum_projection_iterations = 24
            for projection_iterations in range(1, maximum_projection_iterations + 1):
                current = corridor_design @ controls
                delta = current - target
                error = np.linalg.norm(delta, axis=1)
                outside = error > tolerance
                if not np.any(outside):
                    final_error = error
                    break
                projected_target = target.copy()
                projected_target[outside] += delta[outside] * (
                    tolerance / np.maximum(error[outside], 1e-9)
                )[:, None]
                corridor_scale = np.full(len(corridor_ids), np.sqrt(projected_weight), np.float64)
                weighted = np.sqrt(effective_weights)
                matrix = vstack((
                    diags(weighted) @ free_design,
                    free_penalty,
                    diags(corridor_scale) @ csr_matrix(free_basis),
                ), format="csr")
                for dim in range(2):
                    data_rhs = (xy[:, dim] - np.asarray(fixed_design @ fixed_values[fixed_ids, dim]).reshape(-1)) * weighted
                    reg_rhs = -np.asarray(fixed_penalty @ fixed_values[fixed_ids, dim]).reshape(-1)
                    corridor_rhs = (projected_target[:, dim] - fixed_part[:, dim]) * corridor_scale
                    rhs = np.concatenate((data_rhs, reg_rhs, corridor_rhs))
                    controls[free_ids, dim] = lsqr(
                        matrix, rhs, atol=1e-7, btol=1e-7,
                        iter_lim=min(2500, max(300, nu * nv * 3)), x0=controls[free_ids, dim],
                    )[0]
                final_error = np.linalg.norm(corridor_design @ controls - target, axis=1)
                if np.max(final_error) <= tolerance + 1e-3:
                    break
                if projection_iterations in {2, 4, 6}:
                    projected_weight *= 4.0
            corridor_feasible = bool(
                np.all(np.isfinite(controls)) and np.all(np.isfinite(final_error))
                and np.max(final_error) <= tolerance + 1e-3
            )
            corridor_diag.update({
                "ok": corridor_feasible, "feasible": corridor_feasible,
                "solver_status": "sparse_projection_feasible" if corridor_feasible else "sparse_projection_infeasible_or_unconverged",
                "solver_success": corridor_feasible,
                "solver_method": "bounded_sparse_projected_corridor_irls",
                "solver_message": "verified_inside_pixel_corridor" if corridor_feasible else "projection_iteration_limit_or_incompatible_constraints",
                "iterations": int(projection_iterations), "maximum_iterations": maximum_projection_iterations,
                "final_projection_weight": float(projected_weight),
                "final_max_error_px": float(np.max(final_error)),
                "final_outside_count": int(np.count_nonzero(final_error > tolerance + 1e-3)),
            })
    jacobian_diag = {"attempted": False, "ok": True, "reason": "not_requested"}
    if coherent_surface and fixed_boundary is not None and free_ids.size:
        if continuation_session is not None:
            continuation_session.update({
                "prepared_fit": True,
                "robust_weights": robust.copy(),
                "control_points": controls.copy(),
                "control_shape": [int(nu), int(nv)],
                "u_knots": np.asarray(ku, np.float64).copy(),
                "v_knots": np.asarray(kv, np.float64).copy(),
                "preprocessing_skipped_on_resume": bool(resume_prepared_fit),
            })
        boundary_values, boundary_mask = fixed_boundary
        jacobian_solver = (
            _enforce_positive_surface_jacobian_sparse if coherent_surface
            else _enforce_positive_surface_jacobian
        )
        controls, jacobian_diag = jacobian_solver(
            controls, ku, kv, np.asarray(boundary_mask, bool),
            np.asarray(boundary_values, np.float64), u, v, xy, weights, robust,
            penalty, fixed_ids, free_ids, corridor_ids, jacobian_orientation,
            positive_start_controls, jacobian_probe_grid, jacobian_probe_points,
            corridor_tolerance_px, coherent_time_budget_s, coherent_active_solve_budget,
            continuation_session=continuation_session,
        )
    if coherent_surface and len(corridor_ids) and corridor_tolerance_px is not None:
        projection_max = corridor_diag.get("final_max_error_px")
        projection_outside = corridor_diag.get("final_outside_count")
        final_corridor_error = np.linalg.norm(
            design[corridor_ids] @ controls - np.asarray(xy, np.float64)[corridor_ids],
            axis=1,
        )
        final_corridor_max = float(np.max(final_corridor_error))
        final_corridor_outside = int(np.count_nonzero(final_corridor_error > float(corridor_tolerance_px) + 1e-3))
        final_corridor_feasible = bool(
            np.all(np.isfinite(final_corridor_error)) and final_corridor_outside == 0
        )
        corridor_diag.update({
            "projection_stage_max_error_px": projection_max,
            "projection_stage_outside_count": projection_outside,
            "final_max_error_px": final_corridor_max,
            "final_outside_count": final_corridor_outside,
            "ok": final_corridor_feasible,
            "feasible": final_corridor_feasible,
            "feasible_after_positive_jacobian_projection": bool(
                final_corridor_feasible and projection_outside not in (None, 0)
            ),
        })
        _finalize_coherent_solver_status(corridor_diag, jacobian_diag, final_corridor_feasible)
    if solver_diagnostics is not None:
        solver_diagnostics.clear()
        solver_diagnostics.update(corridor_diag)
        solver_diagnostics["positive_jacobian"] = jacobian_diag
        solver_diagnostics["preprocessing_skipped_on_resume"] = bool(resume_prepared_fit)
    if continuation_session is not None:
        continuation_session["control_points"] = controls.copy()
        continuation_session["robust_weights"] = robust.copy()
    spec = {"degree": DEGREE, "u_knots": ku, "v_knots": kv, "control_points": controls.reshape(nu, nv, 2)}
    return spec["control_points"].astype(np.float64), ku.astype(np.float64), kv.astype(np.float64)


def _coherent_boundary_corridor_mask(
    track_ids: np.ndarray, protected_track_ids: set[str],
) -> np.ndarray:
    """Select explicitly trusted boundary observations for hard corridor checks."""
    values = np.asarray(track_ids, dtype=object).reshape(-1)
    if not protected_track_ids:
        return np.zeros(len(values), dtype=bool)
    return np.isin(values, np.asarray(sorted(protected_track_ids), dtype=object))


def _finalize_coherent_solver_status(
    corridor_diag: dict[str, Any], jacobian_diag: dict[str, Any], final_corridor_feasible: bool,
) -> None:
    """Keep the preliminary projection outcome separate from the final joint solve."""
    projection_success = corridor_diag.get("solver_success")
    corridor_diag["projection_stage_solver_success"] = projection_success
    corridor_diag["projection_stage_status"] = corridor_diag.get("solver_status")
    corridor_diag["projection_stage_converged"] = (
        bool(projection_success) if corridor_diag.get("attempted") else None
    )
    jacobian_ok = bool(jacobian_diag.get("ok", True))
    jacobian_converged = jacobian_diag.get("solver_success") is not False
    joint_converged = bool(final_corridor_feasible and jacobian_ok and jacobian_converged)
    corridor_diag["final_joint_solver_converged"] = joint_converged
    corridor_diag["solver_success"] = joint_converged
    if joint_converged:
        corridor_diag["solver_status"] = "final_joint_constraints_converged"
        corridor_diag["solver_message"] = (
            "projection_stage_not_converged_but_final_jacobian_constrained_solve_converged"
            if projection_success is False
            else "final_geometry_and_jacobian_constraints_converged"
        )
    else:
        corridor_diag["solver_status"] = "final_joint_constraints_not_converged"
        corridor_diag["solver_message"] = (
            "final_geometry_remains_outside_pixel_corridor" if not final_corridor_feasible
            else "positive_jacobian_solver_did_not_converge"
        )


def _boundary_polygon_fit(
    basis: np.ndarray,
    points: np.ndarray,
    side_count: int,
    radial_factor: float,
) -> dict[str, Any]:
    """Find a 2D spline fit bounded by a regular-polygon approximation of a disk."""
    basis = np.asarray(basis, np.float64)
    points = np.asarray(points, np.float64).reshape(-1, 2)
    sample_count, control_count = basis.shape
    angle = np.arange(int(side_count), dtype=np.float64) * (2.0 * np.pi / int(side_count))
    normals = np.column_stack((np.cos(angle), np.sin(angle)))
    rows = np.empty((int(side_count) * sample_count, 2 * control_count + 1), np.float64)
    bounds = np.empty(int(side_count) * sample_count, np.float64)
    for index, (normal_x, normal_y) in enumerate(normals):
        start = index * sample_count
        end = start + sample_count
        rows[start:end, :control_count] = normal_x * basis
        rows[start:end, control_count:2 * control_count] = normal_y * basis
        rows[start:end, 2 * control_count] = -float(radial_factor)
        bounds[start:end] = normal_x * points[:, 0] + normal_y * points[:, 1]
    objective = np.zeros(2 * control_count + 1, np.float64)
    objective[-1] = 1.0
    solved = linprog(
        objective,
        A_ub=rows,
        b_ub=bounds,
        bounds=[(None, None)] * (2 * control_count) + [(0.0, None)],
        method="highs",
    )
    if not solved.success or solved.x is None:
        return {
            "ok": False, "solver_status": str(solved.message),
            "side_count": int(side_count), "radial_factor": float(radial_factor),
        }
    fitted = np.column_stack((
        basis @ solved.x[:control_count],
        basis @ solved.x[control_count:2 * control_count],
    ))
    errors = np.linalg.norm(fitted - points, axis=1)
    return {
        "ok": True,
        "side_count": int(side_count),
        "radial_factor": float(radial_factor),
        "polygon_radius_px": float(solved.x[-1]),
        "max_euclidean_error_px": float(np.max(errors)),
        "mean_euclidean_error_px": float(np.mean(errors)),
        "fitted_points": fitted,
    }


def _audit_boundary_spline_space(
    spec: dict[str, Any], edge_observations: dict[str, tuple], tolerance_px: float,
    fixed_corners: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure boundary representability and rank local refinement intervals."""
    degree = int(spec.get("degree", DEGREE))
    controls = np.asarray(spec["control_points"], np.float64)
    results: dict[str, Any] = {}
    all_targets: dict[str, list[dict[str, Any]]] = {"u": [], "v": []}
    for edge, observation in edge_observations.items():
        if edge not in {"left", "right", "top", "bottom"} or len(observation) < 2:
            continue
        parameter = np.asarray(observation[0], np.float64).reshape(-1)
        points = np.asarray(observation[1], np.float64).reshape(-1, 2)
        valid = np.isfinite(parameter) & np.all(np.isfinite(points), axis=1)
        parameter, points = parameter[valid], points[valid]
        order = np.argsort(parameter, kind="stable")
        parameter, points = parameter[order], points[order]
        if len(parameter) < degree + 1:
            results[edge] = {"status": "insufficient_samples", "sample_count": int(len(parameter))}
            continue
        if edge in {"left", "right"}:
            knots = np.asarray(spec["v_knots"], np.float64)
            axis = "v"
            count = controls.shape[1]
        else:
            knots = np.asarray(spec["u_knots"], np.float64)
            axis = "u"
            count = controls.shape[0]
        parameter = np.clip(parameter, 0.0, 1.0)
        basis = BSpline.design_matrix(parameter, knots, degree, extrapolate=False).toarray()
        sample_count = len(parameter)
        variable_count = 2 * count + 2
        matrix = np.zeros((4 * sample_count, variable_count), np.float64)
        bounds = np.empty(4 * sample_count, np.float64)
        matrix[0:sample_count, :count] = basis
        matrix[0:sample_count, count] = -1.0
        bounds[0:sample_count] = points[:, 0]
        matrix[sample_count:2 * sample_count, :count] = -basis
        matrix[sample_count:2 * sample_count, count] = -1.0
        bounds[sample_count:2 * sample_count] = -points[:, 0]
        matrix[2 * sample_count:3 * sample_count, count + 1:2 * count + 1] = basis
        matrix[2 * sample_count:3 * sample_count, 2 * count + 1] = -1.0
        bounds[2 * sample_count:3 * sample_count] = points[:, 1]
        matrix[3 * sample_count:4 * sample_count, count + 1:2 * count + 1] = -basis
        matrix[3 * sample_count:4 * sample_count, 2 * count + 1] = -1.0
        bounds[3 * sample_count:4 * sample_count] = -points[:, 1]
        objective = np.zeros(variable_count, np.float64)
        objective[count] = objective[2 * count + 1] = 1.0
        x_bounds: list[tuple[float | None, float | None]] = [(None, None)] * count
        y_bounds: list[tuple[float | None, float | None]] = [(None, None)] * count
        if fixed_corners is not None:
            corners = np.asarray(fixed_corners, np.float64).reshape(4, 2)
            edge_corner_indices = {
                "left": (0, 3), "right": (1, 2), "top": (0, 1), "bottom": (3, 2),
            }[edge]
            start_corner, end_corner = corners[list(edge_corner_indices)]
            x_bounds[0] = (float(start_corner[0]), float(start_corner[0]))
            x_bounds[-1] = (float(end_corner[0]), float(end_corner[0]))
            y_bounds[0] = (float(start_corner[1]), float(start_corner[1]))
            y_bounds[-1] = (float(end_corner[1]), float(end_corner[1]))
        solved = linprog(
            objective, A_ub=matrix, b_ub=bounds,
            bounds=x_bounds + [(0.0, None)] + y_bounds + [(0.0, None)], method="highs",
        )
        if not solved.success or solved.x is None:
            results[edge] = {
                "status": "audit_solver_failed", "message": str(solved.message),
                "sample_count": int(sample_count), "control_count": int(count),
            }
            continue
        fitted = np.column_stack((basis @ solved.x[:count], basis @ solved.x[count + 1:2 * count + 1]))
        coordinate_fit = fitted
        coordinate_residual = np.abs(coordinate_fit - points)
        lower_bound = float(np.max(np.max(coordinate_residual, axis=1)))
        residual = coordinate_residual
        euclidean_error = np.linalg.norm(residual, axis=1)
        coordinate_fit_euclidean = float(np.max(euclidean_error))
        tolerance = float(tolerance_px)
        euclidean_feasibility: dict[str, Any] = {
            "status": "not_needed",
            "polygon_checks": [],
        }
        selected_fit = coordinate_fit
        selected_euclidean_error = coordinate_fit_euclidean
        if lower_bound > tolerance:
            status = "coordinate_lower_bound_over_tolerance"
            euclidean_feasibility["status"] = "coordinate_lower_bound_proves_failure"
        elif coordinate_fit_euclidean <= tolerance:
            status = "representable"
            euclidean_feasibility["status"] = "coordinate_fit_within_euclidean_tolerance"
        else:
            best_polygon_fit: dict[str, Any] | None = None
            feasible_polygon_fit: dict[str, Any] | None = None
            for side_count in (16, 32, 64):
                inner_fit = _boundary_polygon_fit(
                    basis, points, side_count,
                    float(np.cos(np.pi / float(side_count))),
                )
                inner_record = {key: value for key, value in inner_fit.items() if key != "fitted_points"}
                inner_record["kind"] = "inscribed"
                euclidean_feasibility["polygon_checks"].append(inner_record)
                if not inner_fit.get("ok"):
                    continue
                if best_polygon_fit is None or (
                    inner_fit["max_euclidean_error_px"] < best_polygon_fit["max_euclidean_error_px"]
                ):
                    best_polygon_fit = inner_fit
                if inner_fit["max_euclidean_error_px"] <= tolerance + 1e-9:
                    feasible_polygon_fit = inner_fit
                    break
            if feasible_polygon_fit is not None:
                selected_fit = np.asarray(feasible_polygon_fit["fitted_points"], np.float64)
                residual = np.abs(selected_fit - points)
                euclidean_error = np.linalg.norm(residual, axis=1)
                selected_euclidean_error = float(np.max(euclidean_error))
                status = "representable"
                euclidean_feasibility["status"] = "verified_by_inscribed_polygon_and_exact_distance"
            else:
                if best_polygon_fit is not None and (
                    best_polygon_fit["max_euclidean_error_px"] < selected_euclidean_error
                ):
                    selected_fit = np.asarray(best_polygon_fit["fitted_points"], np.float64)
                    residual = np.abs(selected_fit - points)
                    euclidean_error = np.linalg.norm(residual, axis=1)
                    selected_euclidean_error = float(np.max(euclidean_error))
                outer_fit = _boundary_polygon_fit(basis, points, 64, 1.0)
                outer_record = {key: value for key, value in outer_fit.items() if key != "fitted_points"}
                outer_record["kind"] = "circumscribed"
                euclidean_feasibility["polygon_checks"].append(outer_record)
                if not outer_fit.get("ok"):
                    status = "euclidean_feasibility_unresolved"
                    euclidean_feasibility["status"] = "outer_polygon_solver_failed"
                elif float(outer_fit["polygon_radius_px"]) > tolerance:
                    status = "euclidean_lower_bound_over_tolerance"
                    euclidean_feasibility["status"] = "circumscribed_polygon_proves_failure"
                else:
                    status = "euclidean_feasibility_unresolved"
                    euclidean_feasibility["status"] = "inner_and_outer_bounds_do_not_decide"
        per_sample = np.max(residual, axis=1)
        euclidean_feasibility["selected_fit_max_euclidean_error_px"] = selected_euclidean_error
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc_weights = np.zeros(len(points), np.float64)
        if len(points) > 1:
            arc_weights[0] = 0.5 * segment_lengths[0]
            arc_weights[-1] = 0.5 * segment_lengths[-1]
            if len(points) > 2:
                arc_weights[1:-1] = 0.5 * (segment_lengths[:-1] + segment_lengths[1:])
        if float(np.sum(arc_weights)) <= 1e-12:
            arc_weights.fill(1.0 / max(len(arc_weights), 1))

        unique_knots = np.unique(knots)
        spans = [
            (float(a), float(b))
            for a, b in zip(unique_knots[:-1], unique_knots[1:])
            if b - a > 1e-7
        ]
        span_indices = np.searchsorted(unique_knots, parameter, side="right") - 1
        span_indices = np.clip(span_indices, 0, max(len(spans) - 1, 0))
        interval_records: list[dict[str, Any]] = []
        spacing = 0.15 / max((38 if axis == "u" else 37) - degree, 1)
        for span_index, (span_start, span_end) in enumerate(spans):
            selected = span_indices == span_index
            indices = np.flatnonzero(selected)
            if not len(indices):
                continue
            local_error = per_sample[indices]
            local_weights = arc_weights[indices]
            maximum_ratio = float(np.max(local_error) / max(tolerance, 1e-12))
            integrated_ratio = float(
                np.dot(local_error / max(tolerance, 1e-12), local_weights)
                / max(float(np.sum(arc_weights)), 1e-12)
            )
            local_euclidean_max = float(np.max(euclidean_error[indices]))
            if maximum_ratio <= 1.0 and local_euclidean_max <= tolerance:
                continue
            weighted = local_error * local_weights
            if float(np.sum(weighted)) <= 1e-15:
                target = 0.5 * (span_start + span_end)
            else:
                local_order = np.argsort(parameter[indices], kind="stable")
                sorted_indices = indices[local_order]
                sorted_weights = weighted[local_order]
                median_index = int(np.searchsorted(
                    np.cumsum(sorted_weights), 0.5 * float(np.sum(sorted_weights)), side="left",
                ))
                target = float(parameter[sorted_indices[min(median_index, len(sorted_indices) - 1)]])
            epsilon = min(1e-5, 0.1 * (span_end - span_start))
            target = float(np.clip(target, span_start + epsilon, span_end - epsilon))
            interval = {
                "span": [span_start, span_end],
                "sample_count": int(len(indices)),
                "max_normalized_residual": maximum_ratio,
                "arc_weighted_normalized_residual": integrated_ratio,
                "max_euclidean_error_px": local_euclidean_max,
                "refinement_parameter": target,
                "axis": axis,
                "edge": edge,
            }
            interval_records.append(interval)
        interval_records.sort(
            key=lambda item: (
                -float(item["max_normalized_residual"]),
                -float(item["arc_weighted_normalized_residual"]),
            )
        )
        interval_records = interval_records[:8]
        all_targets[axis].extend(interval_records)
        targets = [float(item["refinement_parameter"]) for item in interval_records]
        results[edge] = {
            "status": status,
            "sample_count": int(sample_count), "control_count": int(count),
            "max_coordinate_error_lower_bound_px": lower_bound,
            "coordinate_lp_euclidean_error_px": coordinate_fit_euclidean,
            "euclidean_error_upper_bound_px": selected_euclidean_error,
            "euclidean_feasibility": euclidean_feasibility,
            "tolerance_px": tolerance,
            "refinement_parameters": targets,
            "worst_parameter": float(parameter[int(np.argmax(per_sample))]),
            "refinement_intervals": interval_records,
            "fixed_endpoint_constraints": fixed_corners is not None,
        }
    for axis in ("u", "v"):
        all_targets[axis].sort(
            key=lambda item: (
                -float(item["max_normalized_residual"]),
                -float(item["arc_weighted_normalized_residual"]),
            )
        )
    u_details = all_targets["u"]
    v_details = all_targets["v"]
    return {
        "edges": results,
        "u_targets": [float(item["refinement_parameter"]) for item in u_details],
        "v_targets": [float(item["refinement_parameter"]) for item in v_details],
        "u_target_details": u_details,
        "v_target_details": v_details,
        "max_lower_bound_px": max((
            float(value["max_coordinate_error_lower_bound_px"])
            for value in results.values() if "max_coordinate_error_lower_bound_px" in value
        ), default=0.0),
        "all_representable": all(
            value.get("status") == "representable"
            for value in results.values() if value.get("status") != "insufficient_samples"
        ),
    }


def _insert_surface_refinement_knots(
    spec: dict[str, Any], *, u_targets: list[float], v_targets: list[float],
    max_u: int, max_v: int, max_each_axis: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Insert local tensor-product knots while preserving the current surface exactly."""
    degree = int(spec.get("degree", DEGREE))
    knots = [np.asarray(spec["u_knots"], np.float64), np.asarray(spec["v_knots"], np.float64)]
    controls = np.asarray(spec["control_points"], np.float64)
    before_shape = controls.shape[:2]
    requested = [u_targets, v_targets]
    limits = [int(max_u), int(max_v)]
    inserted: list[list[float]] = [[], []]
    rejected_by_axis: list[list[float]] = [[], []]

    for axis in range(2):
        axis_knots = knots[axis]
        axis_count = controls.shape[axis]
        budget = min(int(max_each_axis), max(0, limits[axis] - axis_count))
        if budget <= 0:
            continue
        unique = np.unique(axis_knots)
        spans = [(float(a), float(b)) for a, b in zip(unique[:-1], unique[1:]) if b - a > 1e-7]
        minimum_spacing = 0.15 / max(limits[axis] - degree, 1)
        candidates: list[tuple[float, int]] = []
        for request_order, raw_target in enumerate(requested[axis]):
            target = float(np.clip(raw_target, 1e-5, 1.0 - 1e-5))
            nearby_knots = unique[np.abs(unique - target) < minimum_spacing]
            if len(nearby_knots):
                nearest = float(nearby_knots[int(np.argmin(np.abs(nearby_knots - target)))])
                adjacent = [span for span in spans if abs(span[0] - nearest) <= minimum_spacing or abs(span[1] - nearest) <= minimum_spacing]
                if adjacent:
                    a, b = max(adjacent, key=lambda span: span[1] - span[0])
                    target = 0.5 * (a + b)
                else:
                    continue
            if not 1e-5 < target < 1.0 - 1e-5:
                continue
            candidates.append((target, request_order))
        candidates.sort(key=lambda item: item[1])
        accepted_this_round: list[float] = []
        for target, _ in candidates:
            if len(accepted_this_round) >= budget:
                break
            if any(abs(target - value) <= 1e-5 for value in inserted[axis]):
                continue
            if np.any(np.abs(unique - target) < minimum_spacing) or any(
                abs(target - value) < minimum_spacing for value in accepted_this_round
            ):
                rejected_by_axis[axis].append(float(target))
                continue
            spline = BSpline(axis_knots, controls, degree, axis=axis, extrapolate=False)
            spline = spline.insert_knot(target)
            controls = np.moveaxis(np.asarray(spline.c, np.float64), 0, axis)
            axis_knots = np.asarray(spline.t, np.float64)
            knots[axis] = axis_knots
            inserted[axis].append(float(target))
            accepted_this_round.append(float(target))

    candidate = {
        "degree": degree, "u_knots": knots[0], "v_knots": knots[1],
        "control_points": controls,
    }
    probe = np.linspace(0.0, 1.0, 81, dtype=np.float64)
    uu, vv = np.meshgrid(probe, probe)
    before = evaluate_joint_spline(spec, uu.reshape(-1), vv.reshape(-1)).reshape(-1, 2).astype(np.float64)
    after = evaluate_joint_spline(candidate, uu.reshape(-1), vv.reshape(-1)).reshape(-1, 2).astype(np.float64)
    max_error = float(np.max(np.linalg.norm(before - after, axis=1))) if len(before) else 0.0
    return candidate, {
        "before_control_shape": [int(value) for value in before_shape],
        "after_control_shape": [int(value) for value in controls.shape[:2]],
        "inserted_u_knots": inserted[0], "inserted_v_knots": inserted[1],
        "minimum_knot_spacing": [float(0.15 / max(limits[axis] - degree, 1)) for axis in range(2)],
        "rejected_too_close_u_knots": sorted(set(rejected_by_axis[0])),
        "rejected_too_close_v_knots": sorted(set(rejected_by_axis[1])),
        "surface_preservation_max_error_px": max_error,
        "surface_preserved": bool(max_error <= 0.001),
    }


def _insert_exact_surface_knots(spec: dict[str, Any], u_values: list[float], v_values: list[float]) -> dict[str, Any]:
    """Refine a second surface with exactly the same knot insertions."""
    controls = np.asarray(spec["control_points"], np.float64)
    knots = [np.asarray(spec["u_knots"], np.float64), np.asarray(spec["v_knots"], np.float64)]
    for axis, values in enumerate((u_values, v_values)):
        for value in values:
            if np.any(np.abs(knots[axis] - float(value)) <= 1e-10):
                continue
            oriented = np.moveaxis(controls, axis, 0)
            spline = BSpline(knots[axis], oriented, DEGREE, axis=0, extrapolate=False).insert_knot(float(value))
            controls = np.moveaxis(np.asarray(spline.c, np.float64), 0, axis)
            knots[axis] = np.asarray(spline.t, np.float64)
    return {"degree": DEGREE, "u_knots": knots[0], "v_knots": knots[1], "control_points": controls}


def _copy_surface_spec(spec: dict[str, Any] | None) -> dict[str, Any] | None:
    if spec is None:
        return None
    return {
        "degree": int(spec.get("degree", DEGREE)),
        "u_knots": np.asarray(spec["u_knots"], np.float64).copy(),
        "v_knots": np.asarray(spec["v_knots"], np.float64).copy(),
        "control_points": np.asarray(spec["control_points"], np.float64).copy(),
    }


def _surface_spec_preservation_error(before: dict[str, Any], after: dict[str, Any]) -> float:
    probe_u = np.unique(np.concatenate((
        np.linspace(0.0, 1.0, 81, dtype=np.float64),
        np.asarray(before["u_knots"], np.float64),
        np.asarray(after["u_knots"], np.float64),
    )))
    probe_v = np.unique(np.concatenate((
        np.linspace(0.0, 1.0, 81, dtype=np.float64),
        np.asarray(before["v_knots"], np.float64),
        np.asarray(after["v_knots"], np.float64),
    )))
    uu, vv = np.meshgrid(probe_u, probe_v, indexing="ij")
    query_u, query_v = uu.reshape(-1), vv.reshape(-1)
    old = evaluate_joint_spline(before, query_u, query_v).reshape(-1, 2).astype(np.float64)
    new = evaluate_joint_spline(after, query_u, query_v).reshape(-1, 2).astype(np.float64)
    return float(np.max(np.linalg.norm(old - new, axis=1))) if len(old) else 0.0


def _prepare_boundary_spline_space(
    working_spec: dict[str, Any],
    seed_specs: dict[str, dict[str, Any] | None],
    edge_observations: dict[str, tuple],
    tolerance_px: float,
    *,
    source: str,
    max_u: int,
    max_v: int,
    max_rounds: int,
    deadline: float,
    fixed_corners: np.ndarray | None = None,
) -> dict[str, Any]:
    """Refine a safe cold or historical seed until its boundary curves are expressible."""
    started = time.perf_counter()
    specs = {name: _copy_surface_spec(value) for name, value in seed_specs.items()}
    specs["working"] = _copy_surface_spec(working_spec)
    history: list[dict[str, Any]] = []
    round_index = 0
    final_audit: dict[str, Any] = {}
    failure_reason: str | None = None
    while True:
        if time.perf_counter() >= deadline:
            failure_reason = "shared_deadline_reached_during_boundary_preparation"
            break
        final_audit = _audit_boundary_spline_space(
            specs["working"], edge_observations, tolerance_px, fixed_corners=fixed_corners,
        )
        record: dict[str, Any] = {
            "round": int(round_index + 1),
            "control_shape": [int(value) for value in np.asarray(specs["working"]["control_points"]).shape[:2]],
            "audit_before": final_audit,
        }
        if final_audit.get("all_representable"):
            record["status"] = "boundary_space_representable"
            history.append(record)
            return {
                "ok": True, "status": "prepared", "source": source,
                "working_spec": specs["working"],
                "seed_specs": {name: value for name, value in specs.items() if name != "working"},
                "audit": final_audit, "history": history, "rounds_used": int(round_index),
                "elapsed_s": float(time.perf_counter() - started),
            }
        if round_index >= int(max_rounds):
            record["status"] = "preparation_round_limit_exhausted"
            history.append(record)
            failure_reason = "boundary_preparation_round_limit_exhausted"
            break
        u_targets = list(final_audit.get("u_targets", []))
        v_targets = list(final_audit.get("v_targets", []))
        if not u_targets and not v_targets:
            record["status"] = "no_ranked_residual_interval"
            history.append(record)
            failure_reason = "boundary_preparation_has_no_refinement_target"
            break
        refined, refinement = _insert_surface_refinement_knots(
            specs["working"], u_targets=u_targets, v_targets=v_targets,
            max_u=max_u, max_v=max_v, max_each_axis=2,
        )
        record["refinement"] = refinement
        if not refinement.get("surface_preserved"):
            record["status"] = "working_surface_changed_during_knot_insertion"
            history.append(record)
            failure_reason = "boundary_preparation_surface_preservation_failed"
            break
        if refinement.get("after_control_shape") == refinement.get("before_control_shape"):
            record["status"] = "no_legal_local_knot_available"
            history.append(record)
            failure_reason = "boundary_preparation_no_legal_knot_available"
            break
        inserted_u = list(refinement.get("inserted_u_knots", []))
        inserted_v = list(refinement.get("inserted_v_knots", []))
        refined_seeds: dict[str, dict[str, Any] | None] = {}
        seed_errors: dict[str, float] = {}
        for name, seed in specs.items():
            if name == "working":
                continue
            if seed is None:
                refined_seeds[name] = None
                continue
            candidate = _insert_exact_surface_knots(seed, inserted_u, inserted_v)
            preservation_error = _surface_spec_preservation_error(seed, candidate)
            seed_errors[name] = preservation_error
            if preservation_error > 0.001:
                record["seed_preservation_errors_px"] = seed_errors
                record["status"] = "seed_surface_changed_during_knot_insertion"
                history.append(record)
                failure_reason = "boundary_preparation_seed_preservation_failed"
                break
            refined_seeds[name] = candidate
        if failure_reason:
            break
        record["seed_preservation_errors_px"] = seed_errors
        record["status"] = "refined_exactly_and_reaudit_required"
        history.append(record)
        specs.update(refined_seeds)
        specs["working"] = refined
        round_index += 1
    return {
        "ok": False, "status": "failed", "reason": failure_reason,
        "working_spec": specs.get("working"),
        "seed_specs": {name: value for name, value in specs.items() if name != "working"},
        "audit": final_audit, "history": history, "rounds_used": int(round_index),
        "elapsed_s": float(time.perf_counter() - started),
    }


def _joint_curve_arc_positions(
    spec: dict[str, Any],
    fixed_axis: str,
    fixed_value: float,
    varying_axis: str,
    parameters: np.ndarray,
) -> np.ndarray:
    """Integrate exact spline speed from parameter zero to each requested value."""
    values = np.asarray(parameters, np.float64).reshape(-1)
    if fixed_axis == varying_axis or {fixed_axis, varying_axis} != {"u", "v"}:
        raise ValueError("joint_curve_arc_axes_invalid")
    controls = np.asarray(spec["control_points"], np.float64)
    nu, nv = controls.shape[:2]
    fixed_knots = np.asarray(spec[f"{fixed_axis}_knots"], np.float64)
    varying_knots = np.asarray(spec[f"{varying_axis}_knots"], np.float64)
    fixed_basis = _basis(np.asarray([fixed_value], np.float64), fixed_knots, nu if fixed_axis == "u" else nv)[0]
    if fixed_axis == "u":
        def speed(parameter: float) -> float:
            derivative = _basis_derivative(np.asarray([parameter]), varying_knots, nv)[0]
            tangent = np.einsum("i,j,ijc->c", fixed_basis, derivative, controls, optimize=True)
            return float(np.linalg.norm(tangent))
    else:
        def speed(parameter: float) -> float:
            derivative = _basis_derivative(np.asarray([parameter]), varying_knots, nu)[0]
            tangent = np.einsum("i,j,ijc->c", derivative, fixed_basis, controls, optimize=True)
            return float(np.linalg.norm(tangent))
    unique_values = np.unique(np.clip(values, 0.0, 1.0))
    cumulative: dict[float, float] = {0.0: 0.0}
    previous = 0.0
    total = 0.0
    for value in unique_values:
        value = float(value)
        if value > previous:
            breaks = np.unique(np.concatenate((
                np.asarray([previous, value], np.float64),
                varying_knots[(varying_knots > previous) & (varying_knots < value)],
            )))
            for start, end in zip(breaks[:-1], breaks[1:]):
                if end > start:
                    total += float(quad(
                        speed, float(start), float(end), epsabs=1e-8, epsrel=1e-10, limit=100,
                    )[0])
        cumulative[value] = total
        previous = value
    return np.asarray([cumulative[float(value)] for value in np.clip(values, 0.0, 1.0)], np.float64)


def _sample_joint_spline_track(
    track: dict[str, Any],
    spec: dict[str, Any],
    fixed_axis: str,
    fixed_value: float,
    sample_count: int,
) -> dict[str, Any]:
    """Create a candidate polyline with parameters and confidence on the same samples."""
    parameters = np.linspace(0.0, 1.0, max(2, int(sample_count)), dtype=np.float64)
    fixed = np.full_like(parameters, float(fixed_value))
    if fixed_axis == "u":
        points = evaluate_joint_spline(spec, fixed, parameters).reshape(-1, 2)
    elif fixed_axis == "v":
        points = evaluate_joint_spline(spec, parameters, fixed).reshape(-1, 2)
    else:
        raise ValueError("joint_track_fixed_axis_invalid")
    old_parameters = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
    old_confidence = np.asarray(track.get("point_confidence", []), np.float64).reshape(-1)
    updated = {
        **track,
        "polyline": points.tolist(),
        "parameter_values": parameters.tolist(),
        "state": "joint_spline_v2_candidate",
        "order_coord": float(fixed_value),
    }
    if (
        len(old_parameters) == len(old_confidence) and len(old_parameters) >= 2
        and np.all(np.diff(old_parameters) > 0)
        and np.all(np.isfinite(old_confidence))
    ):
        updated["point_confidence"] = np.interp(
            parameters, old_parameters, old_confidence,
        ).tolist()
    elif "point_confidence" in updated:
        updated.pop("point_confidence")
    return updated


def _boundary_parameter_target_xy(record: dict[str, Any]) -> np.ndarray | None:
    for key in ("fitted_target_xy", "handoff_target_xy", "contour_handoff_xy", "endpoint_xy"):
        value = record.get(key)
        if value is None:
            continue
        point = np.asarray(value, np.float64)
        if point.shape == (2,) and np.all(np.isfinite(point)):
            return point
    return None


def _supported_edge_inference(
    chart: dict[str, Any], latitude_source_geometry: dict[int, list[tuple]], row: int, side: str,
) -> dict[str, Any]:
    def rejected(reason: str) -> dict[str, Any]:
        return {"status": "rejected", "verified": False, "reason": reason}

    parameterization = chart.get("boundary_parameterization", {}).get("sides", {}).get(side, {})
    records = {int(item.get("row", -1)): item for item in parameterization.get("rows", [])}
    record = records.get(row)
    if not record or record.get("tier") not in {"unverified", "short_supported_extension"}:
        return rejected("boundary_handoff_not_eligible_for_inference")
    bracket = record.get("inferred_between_rows")
    if not isinstance(bracket, (list, tuple)) or len(bracket) != 2:
        if record.get("tier") != "short_supported_extension":
            return rejected("inference_bracket_missing")
        bracket = [row - 1, row + 1]
    low, high = (int(value) for value in bracket)
    allowed = {"observed_endpoint", "short_supported_extension", "boundary_corner"}
    if low not in records or high not in records or records[low].get("tier") not in allowed or records[high].get("tier") not in allowed:
        return rejected("neighboring_boundary_rows_are_not_reliable")
    sources = latitude_source_geometry.get(row, [])
    if len(sources) != 1:
        return rejected("same_identity_latitude_missing_or_ambiguous")
    _, source_points, source_u, source_supported, _, _ = sources[0]
    direct = np.asarray(source_supported, bool) & np.isfinite(source_u)
    if int(np.count_nonzero(direct)) < 2:
        return rejected("same_identity_color_support_insufficient")
    side_values = np.asarray(source_u, np.float64)[direct]
    direction_ok = bool(np.min(side_values) < 0.5 and np.max(side_values) > 0.12) if side == "left" else bool(np.max(side_values) > 0.5 and np.min(side_values) < 0.88)
    if not direction_ok:
        return rejected("same_identity_observation_does_not_support_edge_direction")
    lower_arc = float(records[low].get("mapped_arc_px", float("nan")))
    upper_arc = float(records[high].get("mapped_arc_px", float("nan")))
    target_arc = float(record.get("mapped_arc_px", float("nan")))
    if not np.all(np.isfinite([lower_arc, target_arc, upper_arc])) or not lower_arc < target_arc < upper_arc:
        return rejected("boundary_handoff_not_bracketed_in_arc_order")
    endpoint = _boundary_parameter_target_xy(record)
    if endpoint is None:
        return rejected("boundary_handoff_target_invalid")
    direct_distance = float(np.min(np.linalg.norm(np.asarray(source_points, np.float64)[direct] - endpoint, axis=1)))
    raw_endpoint = np.asarray(record.get("raw_fragment_endpoint_xy", []), np.float64)
    raw_endpoint_distance = float("inf")
    if record.get("raw_endpoint_color_supported") and raw_endpoint.shape == (2,) and np.all(np.isfinite(raw_endpoint)):
        raw_endpoint_distance = float(np.linalg.norm(raw_endpoint - endpoint))
    endpoint_distance = min(direct_distance, raw_endpoint_distance)
    support_endpoint_source = (
        "color_supported_raw_fragment_endpoint"
        if raw_endpoint_distance <= direct_distance else "continuous_color_supported_samples"
    )
    extension_px = record.get("source_extension_px")
    tangent_limit_px = record.get("short_tangent_limit_px")
    if record.get("tier") == "short_supported_extension":
        if not record.get("contour_handoff_is_virtual") or not record.get("raw_endpoint_color_supported"):
            return rejected("short_extension_lacks_color_supported_virtual_handoff")
        if extension_px is None or tangent_limit_px is None or float(extension_px) > float(tangent_limit_px) + 1e-6:
            return rejected("short_extension_exceeds_tangent_support_limit")
        if endpoint_distance > float(extension_px) + max(1.0, 0.25 * float(record.get("local_boundary_pitch_px") or 0.0)):
            return {
                **rejected("same_identity_observation_too_far_from_handoff"),
                "observation_to_handoff_distance_px": endpoint_distance,
                "raw_endpoint_distance_px": raw_endpoint_distance if np.isfinite(raw_endpoint_distance) else None,
                "continuous_samples_distance_px": direct_distance,
                "extension_length_px": float(extension_px),
            }
    return {
        "status": "inferred_supported", "verified": False,
        "bracket_rows": [low, high], "bracket_evidence": [records[low].get("tier"), records[high].get("tier")],
        "same_identity_observation_count": int(np.count_nonzero(direct)),
        "observed_u_range": [float(np.min(side_values)), float(np.max(side_values))],
        "inferred_endpoint_xy": endpoint.tolist(), "distance_from_direct_observation_px": endpoint_distance,
        "support_endpoint_source": support_endpoint_source,
        "raw_endpoint_distance_px": raw_endpoint_distance if np.isfinite(raw_endpoint_distance) else None,
        "continuous_samples_distance_px": direct_distance,
        "inference_length_px": float(extension_px or endpoint_distance),
        "supporting_boundary_rows": [low, high],
    }


def fit_joint_spline_chart(
    chart: dict[str, Any], rgb: np.ndarray, extracted: dict[str, Any], stroke_width_px: float,
    *, coherent_surface: bool = False, coherent_revision: str | None = None,
    initial_spec: dict[str, Any] | None = None,
    initial_fold_cells: list[tuple[int, int]] | None = None,
    checkpoint_callback: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit one shared tensor-product surface to line evidence and the current surface boundary."""
    fit_started = time.perf_counter()
    fit_deadline = fit_started + 180.0
    geometry_revision = (
        (coherent_revision or COHERENT_SURFACE_REVISION) if coherent_surface
        else str(chart.get("geometry_revision") or LATITUDE_PARAMETER_REVISION)
    )
    if chart.get("status") != "validated":
        return chart, {"ok": False, "reason": "spline_seed_surface_unavailable"}
    us = np.asarray(chart.get("parameter_u", []), np.float64)
    vs = np.asarray(chart.get("parameter_v", []), np.float64)
    if len(us) < 3 or len(vs) < 3 or np.any(np.diff(us) <= 0) or np.any(np.diff(vs) <= 0):
        return chart, {"ok": False, "reason": "spline_parameter_grid_invalid"}
    axis = np.asarray(chart.get("axis", [0.0, 1.0]), np.float64)
    normal = np.asarray(chart.get("normal", [-axis[1], axis[0]]), np.float64)
    s0, s1 = map(float, chart.get("axis_range", [0.0, 0.0]))
    if s1 <= s0:
        return chart, {"ok": False, "reason": "spline_axis_range_invalid"}
    jacobian_probe_grid = (
        (_cell_center_probe_axes(us), _cell_center_probe_axes(vs))
        if coherent_surface else None
    )

    from .surface import _arc_table, _closest_arc, _evidence_envelope, _largest_evidence_region, _project

    evidence, _, stroke = _largest_evidence_region(rgb)
    chart, seed_meridian_diagnostics = _reparameterize_seed_meridians_from_intersections(
        chart, tolerance_px=max(1.0, 0.75 * float(stroke_width_px)),
    )
    if chart is None:
        return {}, {
            "ok": False, "reason": "joint_spline_seed_parameter_correspondence_conflict",
            "seed_parameter_correspondence": {"meridian": seed_meridian_diagnostics},
        }
    chart, seed_latitude_diagnostics = _reparameterize_seed_latitudes_from_intersections(
        chart, tolerance_px=max(1.0, 0.75 * float(stroke_width_px)),
    )
    if chart is None:
        return {}, {
            "ok": False, "reason": "joint_spline_seed_parameter_correspondence_conflict",
            "seed_parameter_correspondence": {
                "meridian": seed_meridian_diagnostics, "latitude": seed_latitude_diagnostics,
            },
        }
    seed_parameter_diagnostics = {
        "ok": bool(seed_meridian_diagnostics.get("ok") and seed_latitude_diagnostics.get("ok")),
        "policy": "reparameterize unchanged seed meridians by crossing V and seed latitudes by crossing U",
        "meridian": seed_meridian_diagnostics,
        "latitude": seed_latitude_diagnostics,
    }
    chart["seed_parameter_correspondence"] = seed_parameter_diagnostics
    if not seed_parameter_diagnostics.get("ok"):
        return chart, {
            "ok": False, "reason": "joint_spline_seed_parameter_correspondence_conflict",
            "seed_parameter_correspondence": seed_parameter_diagnostics,
        }
    _, s_profile, left_t, right_t = _evidence_envelope(evidence, axis.astype(np.float32), normal.astype(np.float32), stroke)
    masks = __import__(__package__ + ".extract", fromlist=["_color_masks"])._color_masks(rgb)
    distances = {family: cv2.distanceTransform((masks[family] == 0).astype(np.uint8), cv2.DIST_L2, 3) for family in ("meridian", "latitude")}
    obs_u: list[np.ndarray] = []
    obs_v: list[np.ndarray] = []
    obs_xy: list[np.ndarray] = []
    obs_w: list[np.ndarray] = []
    obs_family: list[np.ndarray] = []
    obs_track: list[np.ndarray] = []
    obs_row: list[np.ndarray] = []
    edge_observations: dict[str, tuple[np.ndarray, ...]] = {}
    protected_boundary_track_ids: set[str] = set()
    endpoint_evidence_included = {"meridian": 0, "latitude": 0}
    latitude_source_geometry: dict[int, list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    latitude_identity_diagnostics: list[dict[str, Any]] = []
    latitude_parameter_mappings: list[dict[str, Any]] = []
    meridian_parameter_mappings: list[dict[str, Any]] = []
    parameter_conflicts: list[dict[str, Any]] = []
    intersection_identity_diagnostics: list[dict[str, Any]] = []

    hit_map = {(int(hit["meridian"]), int(hit["latitude"])): hit for hit in chart.get("intersections", [])}

    def mapped_arc_values(
        points: np.ndarray, anchors: list[tuple], track_id: str, family: str,
    ) -> np.ndarray | None:
        result, mapping = _map_track_anchors(
            points, anchors, distance_limit_px=max(1.5 * stroke_width_px, 4.0),
            extension_limit_px=max(6.0 * stroke_width_px, 4.0),
        )
        mapping.update({"track_id": track_id, "family": family})
        target = meridian_parameter_mappings if family == "meridian" else latitude_parameter_mappings
        target.append(mapping)
        if mapping.get("status") == "rejected":
            parameter_conflicts.append(mapping)
        return result

    def append(
        points: np.ndarray, u_values: np.ndarray | float, v_values: np.ndarray | float,
        weight: float, family: int = -1, track_id: str = "chart", row_index: int = -1,
    ) -> None:
        xy = np.asarray(points, np.float64).reshape(-1, 2)
        uu = np.broadcast_to(np.asarray(u_values, np.float64), (len(xy),))
        vv = np.broadcast_to(np.asarray(v_values, np.float64), (len(xy),))
        valid = np.isfinite(uu) & np.isfinite(vv) & (uu >= 0) & (uu <= 1) & (vv >= 0) & (vv <= 1)
        if not np.any(valid):
            return
        obs_u.append(uu[valid]); obs_v.append(vv[valid]); obs_xy.append(xy[valid])
        row_weights = np.broadcast_to(np.asarray(weight, np.float64), (len(xy),))
        obs_w.append(row_weights[valid])
        family_values = np.broadcast_to(np.asarray(family, np.int8), (len(xy),))
        obs_family.append(family_values[valid])
        obs_track.append(np.full(int(valid.sum()), str(track_id), dtype=object))
        obs_row.append(np.full(int(valid.sum()), int(row_index), dtype=np.int16))

    # Raw detected tracks carry the strongest local evidence; the repaired chart lines fill unsupported gaps.
    source_map = {int(key): int(value) for key, value in chart.get("source_to_surface_column", {}).items()}
    for source_index, track in enumerate(extracted.get("tracks", {}).get("meridian", [])):
        col = source_map.get(source_index)
        if col is None or not 0 <= col < len(us):
            continue
        raw = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
        points, sample_arc = _sample_track_with_arc(raw)
        anchor_nodes = [
            (np.asarray(hit_map[(col, row)]["xy"], np.float64), vs[row], row in {0, len(vs) - 1})
            for row in range(len(vs)) if (col, row) in hit_map
        ]
        track_id = str(track.get("id", f"m{source_index:02d}"))
        vv = mapped_arc_values(points, anchor_nodes, track_id, "meridian")
        if meridian_parameter_mappings:
            meridian_parameter_mappings[-1].update({"source_track_index": source_index, "surface_column": col})
        if vv is None:
            continue
        px = np.clip(np.rint(points[:, 0]).astype(int), 0, rgb.shape[1] - 1)
        py = np.clip(np.rint(points[:, 1]).astype(int), 0, rgb.shape[0] - 1)
        supported = distances["meridian"][py, px] <= max(stroke_width_px, 1.0)
        arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        endpoint_uncertain = np.minimum(arc, arc[-1] - arc) <= 2.0 * max(stroke_width_px, 1.0)
        endpoint_evidence_included["meridian"] += int(np.count_nonzero(supported & endpoint_uncertain))
        confidence = np.asarray(track.get("point_confidence", []), np.float64)
        base_weight = 12.0 if track.get("state") in {"observed", "color_supported"} else 7.0
        sampled_conf = _sample_track_confidence(track, sample_arc)
        turnback = _isolated_reversal_mask(points)
        supported &= (sampled_conf >= 0.99) & ~turnback
        point_weights = np.where(supported, base_weight, 0.35)
        family_values = np.where(supported, 0, -1)
        append(points, np.full(len(points), us[col]), vv, point_weights, family_values, track_id)

    chart_latitude_s = [float(np.median(np.asarray(track["polyline"], np.float64) @ axis)) for track in chart.get("latitudes", [])]
    source_to_rows: dict[int, list[int]] = {}
    for row, track in enumerate(chart.get("latitudes", [])):
        source_track = track.get("source_track")
        if source_track is not None:
            source_to_rows.setdefault(int(source_track), []).append(row)
    has_source_identity = bool(source_to_rows)
    for source_index, track in enumerate(extracted.get("tracks", {}).get("latitude", [])):
        raw_poly = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
        if len(raw_poly) < 2 or not chart_latitude_s:
            continue
        if has_source_identity:
            candidates = source_to_rows.get(source_index, [])
            if len(candidates) != 1:
                latitude_identity_diagnostics.append({
                    "source_track": source_index, "source_id": track.get("id"),
                    "status": "rejected", "reason": "surface_row_identity_missing" if not candidates else "surface_row_identity_ambiguous",
                    "candidate_rows": candidates,
                })
                continue
            row = candidates[0]
            latitude_identity_diagnostics.append({"source_track": source_index, "source_id": track.get("id"), "row": row, "status": "matched", "method": "preserved_source_track_identity"})
        else:
            raw_s = float(np.median(raw_poly @ axis))
            row_distances = np.abs(np.asarray(chart_latitude_s) - raw_s)
            nearest = np.argsort(row_distances)
            row = int(nearest[0])
            neighbor_steps = [abs(chart_latitude_s[row] - chart_latitude_s[index]) for index in (row - 1, row + 1) if 0 <= index < len(chart_latitude_s)]
            local_pitch = float(np.median(neighbor_steps)) if neighbor_steps else 0.0
            row_tolerance = max(2.0 * stroke_width_px, 0.45 * local_pitch)
            margin = float(row_distances[nearest[1]] - row_distances[nearest[0]]) if len(nearest) > 1 else float("inf")
            if row_distances[row] > row_tolerance or margin < 0.2 * local_pitch:
                latitude_identity_diagnostics.append({
                    "source_track": source_index, "source_id": track.get("id"),
                    "status": "rejected", "reason": "latitude_row_identity_ambiguous",
                    "candidate_rows": [int(value) for value in nearest[:2]],
                    "nearest_margin_px": margin, "local_pitch_px": local_pitch,
                })
                continue
            latitude_identity_diagnostics.append({"source_track": source_index, "source_id": track.get("id"), "row": row, "status": "matched", "method": "unique_axis_position", "nearest_margin_px": margin})
        if row in {0, len(vs) - 1}:
            # The outer rows are the visible-surface limits, not automatically
            # identities for nearby colored lines at the shoulder or bottom roll.
            continue
        points, sample_arc = _sample_track_with_arc(raw_poly)
        anchor_nodes = [
            (np.asarray(hit_map[(col, row)]["xy"], np.float64), us[col], col in {0, len(us) - 1})
            for col in range(len(us)) if (col, row) in hit_map
        ]
        track_id = str(track.get("id", f"w{row:02d}"))
        uu = mapped_arc_values(points, anchor_nodes, track_id, "latitude")
        if latitude_parameter_mappings:
            latitude_parameter_mappings[-1].update({"source_track_index": source_index, "surface_row": row})
        if uu is None:
            continue
        px = np.clip(np.rint(points[:, 0]).astype(int), 0, rgb.shape[1] - 1)
        py = np.clip(np.rint(points[:, 1]).astype(int), 0, rgb.shape[0] - 1)
        color_supported = distances["latitude"][py, px] <= max(stroke_width_px, 1.0)
        sampled_conf = _sample_track_confidence(track, sample_arc)
        turnback = _isolated_reversal_mask(points)
        supported = color_supported & (sampled_conf >= 0.99) & ~turnback
        source_valid = supported & np.isfinite(uu)
        if np.any(source_valid):
            latitude_source_geometry.setdefault(row, []).append((track_id, points, uu, supported, turnback, sampled_conf))
        endpoint_uncertain = np.minimum(sample_arc, sample_arc[-1] - sample_arc) <= 2.0 * max(stroke_width_px, 1.0)
        endpoint_evidence_included["latitude"] += int(np.count_nonzero(supported & endpoint_uncertain))
        base_weight = 10.0 if row in {0, len(vs)-1} else 7.0
        edge_distance = np.minimum(uu, 1.0 - uu)
        edge_gain = 1.0 + 1.5 * np.exp(-edge_distance / 0.08)
        point_weights = np.where(supported, base_weight * edge_gain, 0.35)
        family_values = np.where(supported, 1, -1)
        append(points, uu, np.full(len(points), vs[row]), point_weights, family_values, track_id, row_index=row)
        collocation_points, collocation_u = _latitude_edge_collocation_samples(points, uu, supported)
        if len(collocation_points):
            collocation_px = np.clip(np.rint(collocation_points[:, 0]).astype(int), 0, rgb.shape[1] - 1)
            collocation_py = np.clip(np.rint(collocation_points[:, 1]).astype(int), 0, rgb.shape[0] - 1)
            collocation_supported = distances["latitude"][collocation_py, collocation_px] <= max(stroke_width_px, 1.0)
            collocation_points = collocation_points[collocation_supported]
            collocation_u = collocation_u[collocation_supported]
        if len(collocation_points):
            collocation_edge_distance = np.minimum(collocation_u, 1.0 - collocation_u)
            collocation_weights = base_weight * (1.0 + 1.5 * np.exp(-collocation_edge_distance / 0.08))
            append(
                collocation_points, collocation_u, np.full(len(collocation_points), vs[row]),
                collocation_weights, 1, track_id, row_index=row,
            )

    chart["latitude_identity_diagnostics"] = latitude_identity_diagnostics
    if parameter_conflicts:
        failure = {
            "ok": False, "reason": "joint_spline_parameter_correspondence_conflict",
            "parameter_conflicts": parameter_conflicts,
            "latitude_parameter_mappings": latitude_parameter_mappings,
            "meridian_parameter_mappings": meridian_parameter_mappings,
            "latitude_identity_diagnostics": latitude_identity_diagnostics,
            "intersection_identity_diagnostics": intersection_identity_diagnostics,
        }
        chart.update({"status": "failed", "reason": failure["reason"]})
        return chart, failure

    seed_prior_counts = {"meridian": 0, "latitude": 0}
    if not coherent_surface:
        for col in range(1, len(us) - 1):
            track = chart.get("meridians", [])[col]
            seed_points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            seed_parameter = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(seed_points) < 2:
                continue
            if len(seed_parameter) != len(seed_points):
                seed_parameter = np.linspace(0.0, 1.0, len(seed_points), dtype=np.float64)
            sample_parameter = np.linspace(float(seed_parameter[0]), float(seed_parameter[-1]), max(65, len(seed_points)))
            sampled_points = np.column_stack([
                np.interp(sample_parameter, seed_parameter, seed_points[:, dim]) for dim in range(2)
            ])
            append(
                sampled_points, np.full(len(sampled_points), us[col]), sample_parameter,
                2.0, -1, f"seed-meridian-{col:03d}",
            )
            seed_prior_counts["meridian"] += int(len(sampled_points))
        for row in range(1, len(vs) - 1):
            track = chart.get("latitudes", [])[row]
            seed_points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            seed_parameter = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(seed_points) < 2:
                continue
            if len(seed_parameter) != len(seed_points):
                seed_parameter = np.linspace(0.0, 1.0, len(seed_points), dtype=np.float64)
            sample_parameter = np.linspace(float(seed_parameter[0]), float(seed_parameter[-1]), max(65, len(seed_points)))
            sampled_points = np.column_stack([
                np.interp(sample_parameter, seed_parameter, seed_points[:, dim]) for dim in range(2)
            ])
            append(
                sampled_points, sample_parameter, np.full(len(sampled_points), vs[row]),
                3.0, -1, f"seed-latitude-{row:03d}", row_index=row,
            )
            seed_prior_counts["latitude"] += int(len(sampled_points))

    # Only boundary curves from the seed chart are retained as high weight constraints.
    for col, track in enumerate(chart.get("meridians", [])):
        if col not in {0, len(us) - 1}:
            continue
        points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
        vv = np.asarray(track.get("parameter_values", []), np.float64)
        if len(vv) == len(points):
            side = "left" if col == 0 else "right"
            track_id = f"surface-boundary-{side}"
            append(points, np.full(len(points), us[col]), vv, 30.0, -1, track_id)
            protected_boundary_track_ids.add(track_id)
            edge_observations[side] = (vv, points)
    for row, track in enumerate(chart.get("latitudes", [])):
        if row not in {0, len(vs) - 1}:
            continue
        points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
        uu = np.asarray(track.get("parameter_values", []), np.float64)
        if len(uu) == len(points):
            side = "top" if row == 0 else "bottom"
            track_id = f"surface-boundary-{side}"
            append(points, uu, np.full(len(points), vs[row]), 30.0, -1, track_id)
            protected_boundary_track_ids.add(track_id)
            edge_observations[side] = (uu, points)

    parameterization = chart.get("boundary_parameterization", {}).get("sides", {})
    for side in ("left", "right"):
        if side not in edge_observations or side not in parameterization:
            continue
        base_v, base_xy = edge_observations[side][:2]
        base_weights = np.ones(len(base_v), np.float64)
        anchor_v, anchor_xy, anchor_weights = [], [], []
        for record in parameterization[side].get("rows", []):
            target = _boundary_parameter_target_xy(record)
            if target is None:
                continue
            tier = str(record.get("tier", "unverified"))
            anchor_v.append(float(record["v"]))
            anchor_xy.append(np.asarray(target, np.float64))
            anchor_weights.append(60.0 if tier == "observed_endpoint" else 30.0 if tier == "short_supported_extension" else 3.0)
            if tier in {"observed_endpoint", "short_supported_extension"}:
                protected_boundary_track_ids.add(f"boundary-row-{side}-{tier}")
                append(
                    np.asarray(target, np.float64).reshape(1, 2),
                    0.0 if side == "left" else 1.0,
                    float(record["v"]),
                    60.0 if tier == "observed_endpoint" else 30.0,
                    -1,
                    f"boundary-row-{side}-{tier}",
                    row_index=int(record["row"]),
                )
        if anchor_v:
            edge_observations[side] = (
                np.concatenate((np.asarray(base_v, np.float64), np.asarray(anchor_v, np.float64))),
                np.concatenate((np.asarray(base_xy, np.float64), np.asarray(anchor_xy, np.float64))),
                np.concatenate((base_weights, np.asarray(anchor_weights, np.float64))),
            )

    raw_meridians = extracted.get("tracks", {}).get("meridian", [])
    raw_latitudes = extracted.get("tracks", {}).get("latitude", [])
    for hit in chart.get("intersections", []):
        col, row = int(hit["meridian"]), int(hit["latitude"])
        point = np.asarray(hit["xy"], np.float64).reshape(2)
        latitude_track_id = chart.get("latitudes", [])[row].get("source_track") if row < len(chart.get("latitudes", [])) else None
        meridian_track_id = chart.get("meridians", [])[col].get("source_track") if col < len(chart.get("meridians", [])) else None
        latitude_distance = float("inf")
        meridian_distance = float("inf")
        if latitude_track_id is not None and 0 <= int(latitude_track_id) < len(raw_latitudes):
            latitude_distance = float(_polyline_distances(point[None, :], np.asarray(raw_latitudes[int(latitude_track_id)].get("polyline", []), np.float64))[0])
        if meridian_track_id is not None and 0 <= int(meridian_track_id) < len(raw_meridians):
            meridian_distance = float(_polyline_distances(point[None, :], np.asarray(raw_meridians[int(meridian_track_id)].get("polyline", []), np.float64))[0])
        px = int(np.clip(round(float(point[0])), 0, rgb.shape[1] - 1))
        py = int(np.clip(round(float(point[1])), 0, rgb.shape[0] - 1))
        latitude_color_distance = float(distances["latitude"][py, px])
        meridian_color_distance = float(distances["meridian"][py, px])
        supports = bool(
            hit.get("state") == "observed"
            and latitude_track_id is not None and meridian_track_id is not None
            and latitude_distance <= max(stroke_width_px, 1.0)
            and meridian_distance <= max(stroke_width_px, 1.0)
            and latitude_color_distance <= max(stroke_width_px, 1.0)
            and meridian_color_distance <= max(stroke_width_px, 1.0)
        )
        intersection_identity_diagnostics.append({
            "meridian": col, "latitude": row, "source_state": hit.get("state"),
            "latitude_source_track": latitude_track_id, "meridian_source_track": meridian_track_id,
            "latitude_track_distance_px": latitude_distance, "meridian_track_distance_px": meridian_distance,
            "latitude_color_distance_px": latitude_color_distance, "meridian_color_distance_px": meridian_color_distance,
            "evidence_status": "reliable" if supports else "inferred_or_ambiguous",
        })
        append(point[None, :], us[col], vs[row], 18.0 if supports else 2.0, -1)
    if not obs_xy:
        return chart, {"ok": False, "reason": "spline_observations_empty"}
    u = np.concatenate(obs_u); v = np.concatenate(obs_v); xy = np.concatenate(obs_xy)
    weights = np.concatenate(obs_w); families = np.concatenate(obs_family); track_ids = np.concatenate(obs_track); row_ids = np.concatenate(obs_row)
    if len(xy) < 100:
        return chart, {"ok": False, "reason": "spline_observations_insufficient", "observation_count": int(len(xy))}

    rows, cols = len(vs), len(us)
    nu0 = min(10, max(5, int(math.ceil(cols / 2)) + 2))
    nv0 = min(12, max(5, int(math.ceil(rows / 2)) + 2))
    initial_surface_spec = None
    if coherent_surface and initial_spec is not None:
        try:
            candidate_controls = np.asarray(initial_spec["control_points"], np.float64)
            candidate_ku = np.asarray(initial_spec["u_knots"], np.float64)
            candidate_kv = np.asarray(initial_spec["v_knots"], np.float64)
            candidate_degree = int(initial_spec.get("degree", DEGREE))
            if (
                candidate_degree != DEGREE or candidate_controls.ndim != 3
                or candidate_controls.shape[-1] != 2
                or len(candidate_ku) != candidate_controls.shape[0] + DEGREE + 1
                or len(candidate_kv) != candidate_controls.shape[1] + DEGREE + 1
                or not np.all(np.isfinite(candidate_controls))
                or not np.all(np.isfinite(candidate_ku)) or not np.all(np.isfinite(candidate_kv))
            ):
                raise ValueError("initial_spline_spec_shape_or_knot_mismatch")
            if candidate_controls.shape[0] > 38 or candidate_controls.shape[1] > 37:
                raise ValueError("initial_spline_spec_exceeds_control_grid_ceiling")
            initial_surface_spec = {
                "degree": DEGREE, "u_knots": candidate_ku.copy(), "v_knots": candidate_kv.copy(),
                "control_points": candidate_controls.copy(),
            }
            nu0, nv0 = candidate_controls.shape[:2]
        except (KeyError, TypeError, ValueError) as exc:
            return chart, {"ok": False, "reason": "initial_spline_spec_invalid", "detail": str(exc)}
    nu_max, nv_max = min(38, cols + 26), min(37, rows + 24)
    nu_max, nv_max = max(nu_max, nu0), max(nv_max, nv0)
    reliable_observations = families >= 0
    corridor_mask = np.zeros(len(u), bool)
    # Match edge verification density without starving the narrow edge bands:
    # uniform whole-line sampling otherwise leaves only a handful of edge constraints.
    # Meridian evidence remains in the fit and is guarded against movement below.
    for track_id in np.unique(track_ids[reliable_observations & (families == 1)]):
        indices = np.flatnonzero(reliable_observations & (families == 1) & (track_ids == track_id))
        track_u = u[indices]
        regions = (
            track_u <= 0.12,
            (track_u > 0.12) & (track_u < 0.88),
            track_u >= 0.88,
        )
        for region in regions:
            regional_indices = indices[region]
            count = min(64, len(regional_indices))
            if count:
                selected = regional_indices[np.unique(np.rint(np.linspace(0, len(regional_indices) - 1, count)).astype(int))]
                corridor_mask[selected] = True
    protected_boundary_mask = _coherent_boundary_corridor_mask(
        track_ids, protected_boundary_track_ids,
    ) if coherent_surface else np.zeros(len(track_ids), dtype=bool)
    if coherent_surface and np.any(protected_boundary_mask):
        corridor_mask |= protected_boundary_mask

    best: tuple[dict[str, Any], dict[str, Any]] | None = None
    attempts = []

    def measure_boundary_rows(spec: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        parameterization = chart.get("boundary_parameterization", {})
        sides: dict[str, Any] = {}
        accepted = True
        for side in ("left", "right"):
            edge = parameterization.get("sides", {}).get(side, {})
            side_records = []
            u_value = 0.0 if side == "left" else 1.0
            for record in edge.get("rows", []):
                v_value = float(record["v"])
                expected = _boundary_parameter_target_xy(record)
                if expected is None:
                    accepted = False
                    side_records.append({
                        "row": int(record.get("row", -1)), "tier": str(record.get("tier", "unverified")),
                        "ok": False, "reason": "boundary_handoff_target_missing",
                    })
                    continue
                actual = evaluate_joint_spline(spec, u_value, v_value).reshape(2).astype(np.float64)
                error = float(np.linalg.norm(actual - expected))
                tier = str(record.get("tier", "unverified"))
                limit = float(stroke_width_px if tier != "unverified" else 2.0 * stroke_width_px)
                passed = error <= limit
                accepted &= passed
                side_records.append({"row": int(record["row"]), "tier": tier, "error_px": error, "limit_px": limit, "ok": passed})
            sides[side] = {"rows": side_records, "max_error_px": max((item["error_px"] for item in side_records), default=None)}
        return {"sides": sides, "ok": accepted}, accepted

    def supported_edge_inference(row: int, side: str) -> dict[str, Any] | None:
        return _supported_edge_inference(chart, latitude_source_geometry, row, side)

    def measure_latitude_edge_evidence(fitted_obs: np.ndarray) -> tuple[dict[str, Any], bool]:
        result: dict[str, Any] = {}
        accepted = True
        for row in range(len(vs)):
            sources = latitude_source_geometry.get(row, [])
            sides = {}
            for side, boundary, predicate in (("left", 0.0, lambda values: values <= 0.12), ("right", 1.0, lambda values: values >= 0.88)):
                if row in {0, len(vs) - 1}:
                    sides[side] = {"sample_count": 0, "verified": False, "evidence_status": "surface_boundary", "reason": "outer_row_is_defined_by_visible_surface_boundary", "ok": True}
                    continue
                if len(sources) != 1:
                    reason = "latitude_identity_ambiguous" if sources else "no_supported_edge_track"
                    sides[side] = {"sample_count": 0, "verified": False, "evidence_status": "ambiguous" if sources else "unverified", "reason": reason, "ok": False}
                    accepted = False
                    continue
                _, source_points, source_u, source_supported, source_turnback, source_confidence = sources[0]
                finite = np.isfinite(source_u)
                selected = predicate(np.where(finite, source_u, 0.5)) & finite
                source_indices = np.flatnonzero(selected & source_supported & ~source_turnback)
                source_breaks = np.flatnonzero(np.diff(source_indices) > 1) + 1
                index_runs = [run for run in np.split(source_indices, source_breaks) if len(run) >= 2]
                observed_segments, parameter_segments = _supported_track_segments(
                    source_points, source_u, source_supported, source_turnback,
                    distances["latitude"], edge_predicate=predicate,
                    color_tolerance_px=max(float(stroke_width_px), 1.0), maximum_spacing_px=0.5,
                )
                observed_sample_count = int(sum(len(segment) for segment in observed_segments))
                inference = supported_edge_inference(row, side)
                if observed_sample_count < 2:
                    if inference.get("status") == "inferred_supported":
                        sides[side] = {"sample_count": observed_sample_count, "verified": False, "evidence_status": "inferred_supported", "reason": "edge_endpoint_bounded_by_reliable_rows", "inference": inference, "ok": True}
                        continue
                    sides[side] = {"sample_count": observed_sample_count, "verified": False, "evidence_status": "unverified", "reason": "insufficient_identity_and_color_supported_segment", "inference": inference, "turnback_rejected_count": int(np.count_nonzero(selected & source_turnback)), "inferred_sample_count": int(np.count_nonzero(selected & (source_confidence < 0.99))), "ok": False}
                    accepted = False
                    continue
                if not observed_segments:
                    if inference.get("status") == "inferred_supported":
                        sides[side] = {"sample_count": observed_sample_count, "verified": False, "evidence_status": "inferred_supported", "reason": "edge_endpoint_bounded_by_reliable_rows", "inference": inference, "ok": True}
                        continue
                    sides[side] = {"sample_count": observed_sample_count, "verified": False, "evidence_status": "unverified", "reason": "no_continuous_supported_edge_segment", "inference": inference, "ok": False}
                    accepted = False
                    continue
                fitted_segments = []
                for parameters in parameter_segments:
                    lo, hi = float(np.min(parameters)), float(np.max(parameters))
                    probe_u = np.linspace(lo, hi, 33, dtype=np.float64)
                    probe_xy = evaluate_joint_spline(spec, probe_u, np.full_like(probe_u, vs[row])).reshape(-1, 2)
                    curve_length = float(np.sum(np.linalg.norm(np.diff(probe_xy, axis=0), axis=1)))
                    count = max(2, int(math.ceil(curve_length / 0.25)) + 1)
                    edge_u = np.linspace(lo, hi, count, dtype=np.float64)
                    fitted_segments.append(evaluate_joint_spline(spec, edge_u, np.full_like(edge_u, vs[row])).reshape(-1, 2))
                fitted_edge = np.concatenate(fitted_segments, axis=0)
                observed = np.concatenate(observed_segments, axis=0)
                observed_to_fit = _polyline_distances(observed, fitted_edge)
                fit_to_observed = np.min(np.stack([_polyline_distances(fitted_edge, segment) for segment in observed_segments]), axis=0)
                fit_px = np.clip(np.rint(fitted_edge[:, 0]).astype(int), 0, rgb.shape[1] - 1)
                fit_py = np.clip(np.rint(fitted_edge[:, 1]).astype(int), 0, rgb.shape[0] - 1)
                fit_to_color = distances["latitude"][fit_py, fit_px].astype(np.float64)
                values = np.concatenate((observed_to_fit, fit_to_observed))
                p95, maximum = float(np.percentile(values, 95)), float(np.max(values))
                passed = p95 <= stroke_width_px and maximum <= 2.0 * stroke_width_px
                accepted &= passed
                inferred_gaps = []
                for first, second in zip(index_runs[:-1], index_runs[1:]):
                    gap_start, gap_end = int(first[-1]), int(second[0])
                    inferred_gaps.append({"sample_indices": [gap_start, gap_end], "length_px": float(np.linalg.norm(source_points[gap_end] - source_points[gap_start])), "bracketed_by_same_identity_support": True, "status": "inferred_candidate"})
                sides[side] = {
                    "sample_count": int(len(observed)), "verified": True, "evidence_status": "observed",
                    "supported_segment_count": int(len(index_runs)), "inferred_gaps": inferred_gaps,
                    "turnback_rejected_count": int(np.count_nonzero(selected & source_turnback)),
                    "inferred_sample_count": int(np.count_nonzero(selected & (source_confidence < 0.99))),
                    "p95_px": p95, "max_px": maximum,
                    "observed_to_fit_p95_px": float(np.percentile(observed_to_fit, 95)),
                    "observed_to_fit_max_px": float(np.max(observed_to_fit)),
                    "fit_to_observed_p95_px": float(np.percentile(fit_to_observed, 95)),
                    "fit_to_observed_max_px": float(np.max(fit_to_observed)),
                    "fit_to_color_p95_px": float(np.percentile(fit_to_color, 95)),
                    "fit_to_color_max_px": float(np.max(fit_to_color)), "ok": passed,
                }
            result[str(row)] = sides
        return result, accepted

    def measure_seed_meridian_deviation(spec: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        per_line: list[dict[str, Any]] = []
        all_errors: list[np.ndarray] = []
        all_parameter_errors: list[np.ndarray] = []
        for col, track in enumerate(chart.get("meridians", [])):
            points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            parameters = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(points) < 2:
                continue
            if len(parameters) != len(points):
                parameters = np.linspace(0.0, 1.0, len(points), dtype=np.float64)
            fitted = evaluate_joint_spline(spec, np.full_like(parameters, us[col]), parameters).reshape(-1, 2)
            seed_to_fit = _polyline_distances(points, fitted)
            fit_to_seed = _polyline_distances(fitted, points)
            errors = np.concatenate((seed_to_fit, fit_to_seed))
            parameter_errors = np.linalg.norm(fitted - points, axis=1)
            p95, maximum = float(np.percentile(errors, 95)), float(np.max(errors))
            max_index = int(np.argmax(parameter_errors))
            per_line.append({
                "column": col, "p95_px": p95, "max_px": maximum,
                "max_parameter_v": float(parameters[max_index]),
                "same_parameter_p95_px": float(np.percentile(parameter_errors, 95)),
                "same_parameter_max_px": float(np.max(parameter_errors)),
                "distance_policy": "bidirectional_same_identity_polyline_distance",
            })
            all_errors.append(errors)
            all_parameter_errors.append(parameter_errors)
        errors = np.concatenate(all_errors) if all_errors else np.asarray([], np.float64)
        parameter_errors = np.concatenate(all_parameter_errors) if all_parameter_errors else np.asarray([], np.float64)
        p95 = float(np.percentile(errors, 95)) if len(errors) else float("inf")
        maximum = float(np.max(errors)) if len(errors) else float("inf")
        ok = bool(p95 <= stroke_width_px and maximum <= 2.0 * stroke_width_px)
        return {
            "ok": ok, "scope": "candidate_meridians_vs_same_identity_seed_curve",
            "p95_px": p95, "max_px": maximum, "lines": per_line,
            "same_parameter_error_p95_px": float(np.percentile(parameter_errors, 95)) if len(parameter_errors) else None,
            "same_parameter_error_max_px": float(np.max(parameter_errors)) if len(parameter_errors) else None,
        }, ok

    nu, nv = nu0, nv0
    supported_edge = (families == 1) & (np.minimum(u, 1.0 - u) <= 0.12)
    robust_floor = np.where(supported_edge, 0.65, 0.0)
    if coherent_surface and np.any(protected_boundary_mask):
        robust_floor[protected_boundary_mask] = 0.65
    current_spec: dict[str, Any] | None = initial_surface_spec
    refinement_history: list[dict[str, Any]] = []
    topology_probe_points = np.empty((0, 2), np.float64)
    if initial_surface_spec is not None and initial_fold_cells:
        topology_probe_points = _fold_cell_jacobian_probe_points(
            [[int(row), int(col), "jacobian_fold"] for row, col in initial_fold_cells],
            us, vs, subdivisions=8,
        )
    topology_probe_round = 0
    best_rank: tuple[Any, ...] | None = None
    from .grid import dense_chart
    from .preview import dense_checks

    coherent_seed_controls: np.ndarray | None = None
    coherent_seed_spec: dict[str, Any] | None = None
    coherent_seed_diagnostic: dict[str, Any] = {
        "available": False,
        "reason": "not_requested" if not coherent_surface else "no_positive_seed_yet",
        "initial_candidate_shape": list(initial_surface_spec["control_points"].shape[:2]) if initial_surface_spec else None,
        "initial_candidate_revision": initial_surface_spec.get("geometry_revision") if initial_surface_spec else None,
        "fixed_fold_cells": [[int(row), int(col)] for row, col in (initial_fold_cells or [])],
    }
    if coherent_surface:
        seed_u: list[np.ndarray] = []
        seed_v: list[np.ndarray] = []
        seed_xy: list[np.ndarray] = []
        for col, track in enumerate(chart.get("meridians", [])):
            points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            parameter = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(points) < 2:
                continue
            if len(parameter) != len(points):
                parameter = np.linspace(0.0, 1.0, len(points), dtype=np.float64)
            seed_u.append(np.full(len(points), float(us[col]), np.float64))
            seed_v.append(parameter)
            seed_xy.append(points)
        for row, track in enumerate(chart.get("latitudes", [])):
            points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            parameter = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(points) < 2:
                continue
            if len(parameter) != len(points):
                parameter = np.linspace(0.0, 1.0, len(points), dtype=np.float64)
            seed_u.append(parameter)
            seed_v.append(np.full(len(points), float(vs[row]), np.float64))
            seed_xy.append(points)
        if seed_xy:
            seed_u_values = np.concatenate(seed_u)
            seed_v_values = np.concatenate(seed_v)
            seed_xy_values = np.concatenate(seed_xy)
            seed_corners = np.asarray([
                hit_map[(0, 0)]["xy"], hit_map[(len(us) - 1, 0)]["xy"],
                hit_map[(len(us) - 1, len(vs) - 1)]["xy"], hit_map[(0, len(vs) - 1)]["xy"],
            ], np.float64)
            seed_fixed = _fixed_boundary_controls(nu0, nv0, edge_observations, seed_corners)
            seed_fit_diag: dict[str, Any] = {}
            seed_controls, seed_ku, seed_kv = _fit_controls(
                seed_u_values, seed_v_values, seed_xy_values,
                np.ones(len(seed_xy_values), np.float64), nu0, nv0,
                smoothness=0.05, fixed_boundary=seed_fixed,
                solver_diagnostics=seed_fit_diag,
            )
            seed_spec = {"degree": DEGREE, "u_knots": seed_ku, "v_knots": seed_kv, "control_points": seed_controls}
            seed_chart = {**chart, "geometry_mode": "joint-spline-v2", "joint_spline": seed_spec}
            seed_grid = dense_chart(seed_chart, samples_per_cell=16)
            seed_dense_check = dense_checks(seed_grid)
            probe_u = np.linspace(0.0, 1.0, max(17, 2 * nu0 + 1), dtype=np.float64)
            probe_v = np.linspace(0.0, 1.0, max(17, 2 * nv0 + 1), dtype=np.float64)
            probe_uu, probe_vv = np.meshgrid(probe_u, probe_v)
            q_u, q_v = probe_uu.reshape(-1), probe_vv.reshape(-1)
            b_u, db_u = _basis(q_u, seed_ku, nu0), _basis_derivative(q_u, seed_ku, nu0)
            b_v, db_v = _basis(q_v, seed_kv, nv0), _basis_derivative(q_v, seed_kv, nv0)
            d_u = np.einsum("ni,nj->nij", db_u, b_v, optimize=True).reshape(len(q_u), -1) @ seed_controls.reshape(-1, 2)
            d_v = np.einsum("ni,nj->nij", b_u, db_v, optimize=True).reshape(len(q_u), -1) @ seed_controls.reshape(-1, 2)
            sign = 1.0 if int(chart.get("orientation_sign") or 1) >= 0 else -1.0
            seed_jacobian = sign * (d_u[:, 0] * d_v[:, 1] - d_u[:, 1] * d_v[:, 0])
            seed_valid = bool(seed_dense_check.get("ok") and np.all(seed_jacobian > 1e-8))
            coherent_seed_diagnostic = {
                "available": seed_valid,
                "role": "initialization_only_not_a_fit_target_or_acceptance_baseline",
                "source_sample_count": int(len(seed_xy_values)),
                "dense_topology": seed_dense_check,
                "jacobian_probe_count": int(len(seed_jacobian)),
                "minimum_signed_jacobian": float(np.min(seed_jacobian)),
                "reason": None if seed_valid else "boundary_seed_is_not_a_valid_positive_surface",
            }
            if seed_valid:
                coherent_seed_controls = np.asarray(seed_controls, np.float64).reshape(-1, 2)
                coherent_seed_spec = seed_spec

    def seed_geometry_check(
        candidate_spec: dict[str, Any] | None,
        *,
        samples_per_cell: int = 16,
    ) -> tuple[bool, dict[str, Any]]:
        if candidate_spec is None:
            return False, {"ok": False, "reason": "seed_missing"}
        probe = np.linspace(0.0, 1.0, 49, dtype=np.float64)
        qu, qv = np.meshgrid(probe, probe, indexing="ij")
        qu, qv = qu.reshape(-1), qv.reshape(-1)
        cp = np.asarray(candidate_spec["control_points"], np.float64).reshape(-1, 2)
        nu_seed, nv_seed = np.asarray(candidate_spec["control_points"]).shape[:2]
        du_basis = np.einsum(
            "ni,nj->nij", _basis_derivative(qu, candidate_spec["u_knots"], nu_seed),
            _basis(qv, candidate_spec["v_knots"], nv_seed), optimize=True,
        ).reshape(len(qu), -1)
        dv_basis = np.einsum(
            "ni,nj->nij", _basis(qu, candidate_spec["u_knots"], nu_seed),
            _basis_derivative(qv, candidate_spec["v_knots"], nv_seed), optimize=True,
        ).reshape(len(qu), -1)
        du_values, dv_values = du_basis @ cp, dv_basis @ cp
        sign = 1.0 if int(chart.get("orientation_sign") or 1) >= 0 else -1.0
        determinants = sign * (du_values[:, 0] * dv_values[:, 1] - du_values[:, 1] * dv_values[:, 0])
        probe_ok = bool(np.all(np.isfinite(determinants)) and np.min(determinants) > 1e-8)
        dense_chart_check = dense_checks(dense_chart({
            **chart, "geometry_mode": "joint-spline-v2", "joint_spline": candidate_spec,
        }, samples_per_cell=max(8, int(samples_per_cell))))
        okay = bool(probe_ok and dense_chart_check.get("ok"))
        return okay, {
            "ok": okay, "positive_jacobian_probe": probe_ok,
            "minimum_signed_jacobian": float(np.min(determinants)),
            "probe_count": int(len(determinants)), "dense_topology": dense_chart_check,
        }

    def project_candidate_to_safe_seed(
        candidate_spec: dict[str, Any] | None,
        anchor_spec: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        if candidate_spec is None or anchor_spec is None:
            return None, {"ok": False, "reason": "candidate_or_safe_anchor_missing"}
        candidate_controls = np.asarray(candidate_spec.get("control_points"), np.float64)
        anchor_controls = np.asarray(anchor_spec.get("control_points"), np.float64)
        same_basis = (
            candidate_controls.shape == anchor_controls.shape
            and np.array_equal(np.asarray(candidate_spec.get("u_knots")), np.asarray(anchor_spec.get("u_knots")))
            and np.array_equal(np.asarray(candidate_spec.get("v_knots")), np.asarray(anchor_spec.get("v_knots")))
        )
        if not same_basis or not np.all(np.isfinite(candidate_controls)) or not np.all(np.isfinite(anchor_controls)):
            return None, {"ok": False, "reason": "candidate_and_safe_anchor_basis_mismatch"}

        anchor_ok, anchor_check = seed_geometry_check(anchor_spec, samples_per_cell=64)
        if not anchor_ok:
            return None, {"ok": False, "reason": "safe_anchor_failed_dense_topology", "anchor_check": anchor_check}

        def blend(alpha: float) -> dict[str, Any]:
            return {
                "degree": DEGREE,
                "u_knots": np.asarray(anchor_spec["u_knots"], np.float64).copy(),
                "v_knots": np.asarray(anchor_spec["v_knots"], np.float64).copy(),
                "control_points": anchor_controls + float(alpha) * (candidate_controls - anchor_controls),
            }

        candidate_ok, candidate_check = seed_geometry_check(candidate_spec, samples_per_cell=16)
        if candidate_ok:
            candidate_ok_dense, candidate_dense_check = seed_geometry_check(candidate_spec, samples_per_cell=64)
            if candidate_ok_dense:
                return candidate_spec, {
                    "ok": True, "alpha": 1.0, "method": "candidate_already_safe",
                    "anchor_check": anchor_check, "candidate_check": candidate_dense_check,
                }
        low, high = 0.0, 1.0
        best = anchor_spec
        low_resolution_checks = 0
        for _ in range(14):
            alpha = 0.5 * (low + high)
            trial = blend(alpha)
            okay, _check = seed_geometry_check(trial, samples_per_cell=16)
            low_resolution_checks += 1
            if okay:
                low, best = alpha, trial
            else:
                high = alpha

        alpha = low
        dense_checks_used = 0
        projected_check: dict[str, Any] | None = None
        for _ in range(14):
            trial = blend(alpha)
            okay, projected_check = seed_geometry_check(trial, samples_per_cell=64)
            dense_checks_used += 1
            if okay:
                best = trial
                break
            alpha *= 0.5
        else:
            alpha = 0.0
            best = anchor_spec
            projected_check = anchor_check
            if not anchor_check.get("ok"):
                return None, {"ok": False, "reason": "no_dense_safe_projection", "anchor_check": anchor_check}
        return best, {
            "ok": True, "alpha": float(alpha), "method": "backtracked_candidate_to_dense_safe_seed",
            "low_resolution_checks": int(low_resolution_checks),
            "dense_checks": int(dense_checks_used),
            "anchor_check": anchor_check, "candidate_check": candidate_check,
            "projected_check": projected_check,
        }

    safe_seed_spec = None
    original_safe_seed_spec = None
    safe_seed_check: dict[str, Any] = {"ok": False, "reason": "no_safe_seed_available"}
    for seed_name, seed_spec in (("historical_initial", initial_surface_spec), ("coherent_initialization", coherent_seed_spec)):
        is_safe, check = seed_geometry_check(seed_spec)
        if is_safe:
            safe_seed_spec = {
                "degree": DEGREE, "u_knots": np.asarray(seed_spec["u_knots"], np.float64).copy(),
                "v_knots": np.asarray(seed_spec["v_knots"], np.float64).copy(),
                "control_points": np.asarray(seed_spec["control_points"], np.float64).copy(),
            }
            original_safe_seed_spec = {
                "degree": DEGREE, "u_knots": safe_seed_spec["u_knots"].copy(),
                "v_knots": safe_seed_spec["v_knots"].copy(),
                "control_points": safe_seed_spec["control_points"].copy(),
            }
            safe_seed_check = {"source": seed_name, **check}
            break
        if seed_name == "historical_initial":
            safe_seed_check = {"source": seed_name, **check}

    boundary_space_history: list[dict[str, Any]] = []
    boundary_preparation_rounds_used = 0
    boundary_preparation_elapsed_s = 0.0
    boundary_preparation_failure: dict[str, Any] | None = None
    boundary_preparation_source = (
        "provided_historical_initial_surface" if initial_surface_spec is not None
        else "current_grid_safe_coherent_initialization"
    )
    boundary_preparation_audit: dict[str, Any] = {}
    boundary_preparation_needs_recheck = False
    if coherent_surface:
        working_spec = initial_surface_spec if initial_surface_spec is not None else safe_seed_spec
        if working_spec is None:
            boundary_preparation_failure = {
                "ok": False, "status": "failed", "reason": "no_checked_initial_surface_for_boundary_preparation",
                "source": boundary_preparation_source, "history": [],
            }
        else:
            prepared = _prepare_boundary_spline_space(
                working_spec,
                {
                    "safe_seed": safe_seed_spec,
                    "original_safe_seed": original_safe_seed_spec,
                    "coherent_seed": coherent_seed_spec,
                },
                edge_observations,
                stroke_width_px,
                source=boundary_preparation_source,
                fixed_corners=evaluate_joint_spline(
                    working_spec,
                    np.asarray([0.0, 1.0, 1.0, 0.0], np.float64),
                    np.asarray([0.0, 0.0, 1.0, 1.0], np.float64),
                ).reshape(4, 2),
                max_u=nu_max,
                max_v=nv_max,
                max_rounds=8,
                deadline=fit_deadline,
            )
            boundary_space_history.extend(prepared.get("history", []))
            boundary_preparation_rounds_used = int(prepared.get("rounds_used", 0))
            boundary_preparation_elapsed_s += float(prepared.get("elapsed_s", 0.0))
            boundary_preparation_audit = prepared.get("audit", {})
            if not prepared.get("ok"):
                boundary_preparation_failure = prepared
            else:
                initial_surface_spec = prepared["working_spec"]
                current_spec = prepared["working_spec"]
                refined_seeds = prepared.get("seed_specs", {})
                safe_seed_spec = refined_seeds.get("safe_seed")
                original_safe_seed_spec = refined_seeds.get("original_safe_seed")
                coherent_seed_spec = refined_seeds.get("coherent_seed")
                if coherent_seed_spec is not None:
                    coherent_seed_controls = np.asarray(
                        coherent_seed_spec["control_points"], np.float64,
                    ).reshape(-1, 2)
                nu, nv = np.asarray(current_spec["control_points"]).shape[:2]
        if boundary_preparation_failure is not None:
            chart.update({
                "status": "failed",
                "reason": "joint_spline_boundary_preparation_failed",
                "boundary_preparation_revision": BOUNDARY_PREPARATION_REVISION,
                "boundary_preparation": boundary_preparation_failure,
            })
            return chart, {
                "ok": False,
                "reason": "joint_spline_boundary_preparation_failed",
                "failure_stage": "boundary_preparation",
                "boundary_preparation_revision": BOUNDARY_PREPARATION_REVISION,
                "boundary_preparation": boundary_preparation_failure,
                "boundary_space_history": boundary_space_history,
                "safe_seed_check": safe_seed_check,
                "active_solve_count": 0,
                "active_solve_budget": 8,
                "elapsed_s": float(time.perf_counter() - fit_started),
                "shared_deadline_s": 180.0,
                "deadline_reached": bool(time.perf_counter() >= fit_deadline),
            }

    total_active_solve_count = 0
    outer_solve_count = 0
    solver_continuation_session: dict[str, Any] = {}
    best_safe_rank: tuple | None = None
    while outer_solve_count < 8 and total_active_solve_count < 8 and time.perf_counter() < fit_deadline:
        if coherent_surface and boundary_preparation_needs_recheck:
            if total_active_solve_count >= 8:
                boundary_preparation_failure = {
                    "ok": False, "status": "failed",
                    "reason": "optimizer_call_budget_exhausted_before_boundary_reaudit",
                }
                if attempts:
                    attempts[-1]["boundary_preparation_failure"] = boundary_preparation_failure
                break
            recheck_spec = current_spec if current_spec is not None else safe_seed_spec
            if recheck_spec is None:
                boundary_preparation_failure = {
                    "ok": False, "status": "failed",
                    "reason": "no_checked_seed_for_refined_boundary_space",
                }
                if attempts:
                    attempts[-1]["boundary_preparation_failure"] = boundary_preparation_failure
                break
            prepared = _prepare_boundary_spline_space(
                recheck_spec,
                {
                    "safe_seed": safe_seed_spec,
                    "original_safe_seed": original_safe_seed_spec,
                    "coherent_seed": coherent_seed_spec,
                },
                edge_observations,
                stroke_width_px,
                source="post_fit_refinement_reaudit",
                fixed_corners=evaluate_joint_spline(
                    recheck_spec,
                    np.asarray([0.0, 1.0, 1.0, 0.0], np.float64),
                    np.asarray([0.0, 0.0, 1.0, 1.0], np.float64),
                ).reshape(4, 2),
                max_u=nu_max,
                max_v=nv_max,
                max_rounds=max(0, 8 - boundary_preparation_rounds_used),
                deadline=fit_deadline,
            )
            boundary_space_history.extend(prepared.get("history", []))
            boundary_preparation_rounds_used += int(prepared.get("rounds_used", 0))
            boundary_preparation_elapsed_s += float(prepared.get("elapsed_s", 0.0))
            boundary_preparation_audit = prepared.get("audit", {})
            if not prepared.get("ok"):
                boundary_preparation_failure = prepared
                if attempts:
                    attempts[-1]["boundary_preparation_failure"] = prepared
                break
            current_spec = prepared["working_spec"]
            initial_surface_spec = prepared["working_spec"]
            refined_seeds = prepared.get("seed_specs", {})
            safe_seed_spec = refined_seeds.get("safe_seed")
            original_safe_seed_spec = refined_seeds.get("original_safe_seed")
            coherent_seed_spec = refined_seeds.get("coherent_seed")
            if coherent_seed_spec is not None:
                coherent_seed_controls = np.asarray(
                    coherent_seed_spec["control_points"], np.float64,
                ).reshape(-1, 2)
            nu, nv = np.asarray(current_spec["control_points"]).shape[:2]
            boundary_preparation_needs_recheck = False
        outer_solve_count += 1
        corner_values = np.asarray([hit_map[(0, 0)]["xy"], hit_map[(len(us)-1, 0)]["xy"], hit_map[(len(us)-1, len(vs)-1)]["xy"], hit_map[(0, len(vs)-1)]["xy"]], np.float64)
        warm_knots = None if current_spec is None else (current_spec["u_knots"], current_spec["v_knots"])
        warm_controls = None if current_spec is None else current_spec["control_points"]
        fixed_boundary = _fixed_boundary_controls(nu, nv, edge_observations, corner_values, knots=warm_knots)
        if coherent_surface:
            boundary_values, _ = fixed_boundary
            corner_mask = np.zeros((nu, nv), bool)
            corner_mask[0, 0] = corner_mask[-1, 0] = corner_mask[-1, -1] = corner_mask[0, -1] = True
            fixed_boundary = (boundary_values, corner_mask)
        if coherent_surface and warm_controls is not None:
            fixed_values, fixed_mask = fixed_boundary
            fixed_values = np.asarray(fixed_values, np.float64).copy()
            fixed_mask = np.asarray(fixed_mask, bool)
            warm_values = np.asarray(warm_controls, np.float64).reshape(nu * nv, 2)
            fixed_values.reshape(-1, 2)[fixed_mask.reshape(-1)] = warm_values[fixed_mask.reshape(-1)]
            fixed_boundary = (fixed_values, fixed_mask)
        corridor_solver_diag: dict[str, Any] = {}
        attempt_active_solve_budget = min(1, max(0, 8 - total_active_solve_count)) if coherent_surface else max(0, 8 - total_active_solve_count)
        continuing_same_space = bool(
            solver_continuation_session.get("prepared_fit")
            and isinstance(solver_continuation_session.get("solver_state"), dict)
            and solver_continuation_session["solver_state"].get("ready")
        )
        controls, ku, kv = _fit_controls(
            u, v, xy, weights, nu, nv, smoothness=0.05, fixed_boundary=fixed_boundary,
            robust_floor=robust_floor, corridor_mask=corridor_mask,
            corridor_tolerance_px=stroke_width_px, solver_diagnostics=corridor_solver_diag,
            knots=warm_knots, initial_controls=warm_controls,
            coherent_surface=coherent_surface,
            jacobian_orientation=int(chart.get("orientation_sign") or 1),
            positive_start_controls=(
                [candidate for candidate in (
                    None if safe_seed_spec is None else safe_seed_spec["control_points"],
                    None if original_safe_seed_spec is None else original_safe_seed_spec["control_points"],
                    coherent_seed_controls,
                ) if candidate is not None]
            ),
            jacobian_probe_grid=jacobian_probe_grid,
            jacobian_probe_points=topology_probe_points,
            coherent_time_budget_s=max(0.0, fit_deadline - time.perf_counter()),
            coherent_active_solve_budget=attempt_active_solve_budget,
            continuation_session=solver_continuation_session,
        )
        total_active_solve_count += int(
            corridor_solver_diag.get("positive_jacobian", {}).get("actual_optimizer_call_count", 0)
        )
        spec = {"degree": DEGREE, "u_knots": ku, "v_knots": kv, "control_points": controls}
        topology_chart = dict(chart)
        topology_chart["geometry_mode"] = "joint-spline-v2"
        topology_chart["joint_spline"] = spec
        topology_grid = dense_chart(topology_chart, samples_per_cell=64 if coherent_surface else 8)
        dense_topology = dense_checks(topology_grid)
        fitted_obs = evaluate_joint_spline(spec, u, v).reshape(-1, 2)
        corridor_ids = np.flatnonzero(corridor_mask)
        if len(corridor_ids):
            corridor_errors = np.linalg.norm(fitted_obs[corridor_ids] - xy[corridor_ids], axis=1)
            worst = np.argsort(corridor_errors)[-12:][::-1]
            per_track_offsets: dict[str, dict[int, int]] = {}
            corridor_solver_diag["worst_samples"] = []
            for local_index in worst:
                source_index = int(corridor_ids[local_index])
                track_id = str(track_ids[source_index])
                if track_id not in per_track_offsets:
                    per_track_offsets[track_id] = {
                        int(value): index for index, value in enumerate(np.flatnonzero(track_ids == track_id))
                    }
                family_id = int(families[source_index])
                corridor_solver_diag["worst_samples"].append({
                    "family": "meridian" if family_id == 0 else "latitude" if family_id == 1 else "other",
                    "track_id": track_id,
                    "track_sample_index": per_track_offsets[track_id].get(source_index),
                    "u": float(u[source_index]), "v": float(v[source_index]),
                    "observed_xy": xy[source_index].astype(float).tolist(),
                    "fitted_xy": fitted_obs[source_index].astype(float).tolist(),
                    "error_px": float(corridor_errors[local_index]),
                })
        residual = np.linalg.norm(fitted_obs - xy, axis=1)
        boundary_row_match, boundary_rows_ok = measure_boundary_rows(spec)
        latitude_edge_evidence, latitude_edges_ok = measure_latitude_edge_evidence(fitted_obs)
        meridian_baseline_guard, meridian_baseline_ok = measure_seed_meridian_deviation(spec)
        if coherent_surface:
            meridian_baseline_guard = {
                **meridian_baseline_guard,
                "used_as_fit_prior": False,
                "used_as_acceptance_gate": False,
                "role": "comparison_only_old_seed_curve_is_not_a_target",
            }
            meridian_baseline_ok = True
        evidence_deviation = {}
        for family_id, family in ((0, "meridian"), (1, "latitude")):
            selected = families == family_id
            if not np.any(selected):
                continue
            points = fitted_obs[selected]
            px = np.clip(np.rint(points[:, 0]).astype(int), 0, rgb.shape[1] - 1)
            py = np.clip(np.rint(points[:, 1]).astype(int), 0, rgb.shape[0] - 1)
            values = distances[family][py, px]
            outlier_count = int(np.count_nonzero(values > 2.0 * stroke_width_px))
            family_tracks = track_ids[selected]
            offenders = []
            for track_id in np.unique(family_tracks):
                track_mask = family_tracks == track_id
                track_values = values[track_mask]
                bad = track_values > 2.0 * stroke_width_px
                if not np.any(bad):
                    continue
                bad_indices = np.flatnonzero(bad)
                breaks = np.flatnonzero(np.diff(bad_indices) > 1) + 1
                runs = np.split(bad_indices, breaks)
                offenders.append({
                    "track_id": str(track_id),
                    "outlier_count": int(bad.sum()),
                    "sample_count": int(len(track_values)),
                    "max_distance_px": float(np.max(track_values)),
                    "runs": [{"start": int(run[0]), "end": int(run[-1]), "count": int(len(run))} for run in runs],
                })
            offenders.sort(key=lambda item: (item["outlier_count"], item["max_distance_px"]), reverse=True)
            evidence_deviation[family] = {
                "p95_px": float(np.percentile(values, 95)), "max_px": float(np.max(values)),
                "sample_count": int(selected.sum()), "isolated_outlier_count": outlier_count,
                "isolated_outlier_ratio": float(outlier_count / max(int(selected.sum()), 1)),
                "outlier_tracks": offenders[:8],
            }
        boundary_distances = []
        boundary_edge_metrics = {}
        for edge, observation in edge_observations.items():
            parameter, boundary_xy = observation[:2]
            if edge == "top":
                fitted_edge = evaluate_joint_spline(spec, parameter, np.zeros_like(parameter)).reshape(-1, 2)
            elif edge == "bottom":
                fitted_edge = evaluate_joint_spline(spec, parameter, np.ones_like(parameter)).reshape(-1, 2)
            elif edge == "left":
                fitted_edge = evaluate_joint_spline(spec, np.zeros_like(parameter), parameter).reshape(-1, 2)
            else:
                fitted_edge = evaluate_joint_spline(spec, np.ones_like(parameter), parameter).reshape(-1, 2)
            edge_errors = np.linalg.norm(fitted_edge - boundary_xy, axis=1)
            boundary_distances.extend(edge_errors.tolist())
            boundary_edge_metrics[edge] = {
                "p95_px": float(np.percentile(edge_errors, 95)),
                "max_px": float(np.max(edge_errors)),
            }
        boundary_p95 = float(np.percentile(boundary_distances, 95)) if boundary_distances else float("inf")
        boundary_max = float(np.max(boundary_distances)) if boundary_distances else float("inf")
        attempt = {
            "control_shape": [nu, nv], "observation_residual_p95_px": float(np.percentile(residual, 95)),
            "active_solve_budget_for_attempt": int(attempt_active_solve_budget),
            "continuing_same_control_net": continuing_same_space,
            "fit_preprocessing_skipped_on_resume": bool(corridor_solver_diag.get("preprocessing_skipped_on_resume")),
            "u_knots": np.asarray(ku, np.float64).tolist(),
            "v_knots": np.asarray(kv, np.float64).tolist(),
            "protected_supported_edge_observation_count": int(supported_edge.sum()),
            "protected_supported_edge_robust_floor": 0.65,
            "seed_meridian_prior_weight": 0.0 if coherent_surface else 2.0,
            "coherent_surface": bool(coherent_surface),
            "coherent_seed_initialization": coherent_seed_diagnostic if coherent_surface else None,
            "positive_jacobian_constraint": corridor_solver_diag.get("positive_jacobian", {"ok": True}),
            "regularizer": "parameter_aware_tensor_surface_curvature" if coherent_surface else "control_index_second_difference",
            "reliable_evidence_corridor": corridor_solver_diag,
            "evidence_deviation": evidence_deviation,
            "boundary_fit_error_p95_px": boundary_p95, "boundary_fit_error_max_px": boundary_max,
            "boundary_edge_metrics": boundary_edge_metrics,
            "boundary_row_match": boundary_row_match,
            "latitude_edge_evidence": latitude_edge_evidence,
            "meridian_baseline_guard": meridian_baseline_guard,
            "dense_topology": dense_topology,
        }
        attempt["solver_continuation_revision"] = SOLVER_CONTINUATION_REVISION if coherent_surface else None
        attempts.append(attempt)
        evidence_ok = all(
            value["p95_px"] <= stroke_width_px and value["isolated_outlier_ratio"] <= 0.01
            for value in evidence_deviation.values()
        )
        curve_boundary_ok = boundary_p95 <= stroke_width_px and boundary_max <= 2.0 * stroke_width_px
        constraint_status = {
            "evidence": bool(evidence_ok),
            "boundary_curves": bool(curve_boundary_ok),
            "boundary_rows": bool(boundary_rows_ok),
            "latitude_edges": bool(latitude_edges_ok),
            "meridian_guard": bool(meridian_baseline_ok),
            "dense_topology": bool(dense_topology.get("ok")),
        }
        jacobian_constraint = corridor_solver_diag.get("positive_jacobian", {"ok": True})
        if coherent_surface:
            constraint_status["positive_jacobian"] = bool(jacobian_constraint.get("ok"))
        attempt["constraint_status"] = constraint_status
        limits_ok = (
            corridor_solver_diag.get("ok", True)
            and evidence_ok and curve_boundary_ok and boundary_rows_ok and latitude_edges_ok
            and meridian_baseline_ok and dense_topology.get("ok", False)
        )
        attempt["limits_ok"] = bool(limits_ok)
        solver_converged = (
            corridor_solver_diag.get("solver_success") is not False
            and (not coherent_surface or jacobian_constraint.get("solver_success", True) is not False)
        )
        attempt["solver_converged"] = bool(solver_converged)
        attempt["limits_ok"] = bool(limits_ok and solver_converged)

        # Lack of evidence or ambiguous identity cannot be repaired by increasing model capacity.
        failed_edge_support = [
            {"row": int(row), "side": side, "evidence_status": values.get("evidence_status"), "reason": values.get("reason")}
            for row, sides in latitude_edge_evidence.items()
            for side, values in sides.items()
            if not values.get("ok", True) and values.get("evidence_status") in {"unverified", "ambiguous"}
        ]
        fit_constraints_ok_without_edge_identity = (
            corridor_solver_diag.get("ok", True)
            and evidence_ok and curve_boundary_ok and boundary_rows_ok and meridian_baseline_ok
            and dense_topology.get("ok", False)
            and all(
                values.get("ok", True) or values.get("evidence_status") in {"unverified", "ambiguous"}
                for sides in latitude_edge_evidence.values() for values in sides.values()
            )
        )
        violation_terms = [
            float(attempt["observation_residual_p95_px"]) / max(float(stroke_width_px), 1e-6),
            float(boundary_p95) / max(float(stroke_width_px), 1e-6),
            float(boundary_max) / max(2.0 * float(stroke_width_px), 1e-6),
            float(corridor_solver_diag.get("final_max_error_px", 0.0) or 0.0) / max(float(stroke_width_px), 1e-6),
        ]
        if not coherent_surface:
            violation_terms.extend((
                float(meridian_baseline_guard.get("p95_px", 0.0)) / max(float(stroke_width_px), 1e-6),
                float(meridian_baseline_guard.get("max_px", 0.0)) / max(2.0 * float(stroke_width_px), 1e-6),
            ))
        violation_terms.extend(float(value["p95_px"]) / max(float(stroke_width_px), 1e-6) for value in evidence_deviation.values())
        violation_terms.extend(float(value.get("p95_px", 0.0)) / max(float(stroke_width_px), 1e-6) for sides in latitude_edge_evidence.values() for value in sides.values() if value.get("evidence_status") == "observed")
        violation_terms.extend(float(row.get("error_px", 0.0)) / max(float(row.get("limit_px", stroke_width_px)), 1e-6) for sides in boundary_row_match.get("sides", {}).values() for row in sides.get("rows", []))
        if not dense_topology.get("ok", False):
            topology_failures = max(
                len(dense_topology.get("lost_source_cells", [])),
                len(dense_topology.get("rejected_cells", [])),
            )
            violation_terms.append(1.0 + topology_failures / max(int(np.asarray(chart["cell_mask"], bool).sum()), 1))
        attempt["selection_violation_score"] = float(max(violation_terms, default=0.0) + (0.0 if solver_converged else 10.0) + min(len(failed_edge_support), 100) * 0.01)
        rejected_cells = dense_topology.get("rejected_cells", [])
        fold_count = sum(
            len(cell) >= 3 and cell[2] in {"jacobian_fold", "jacobian_degenerate", "orientation_mismatch"}
            for cell in rejected_cells
        )
        overlap_count = len(dense_topology.get("nonadjacent_overlap", {}).get("overlap_pairs", []))
        other_failure_count = (
            sum(not bool(value) for value in constraint_status.values())
            + int(not bool(corridor_solver_diag.get("ok", True)))
            + int(not solver_converged)
            + int(not dense_topology.get("ok", False) and fold_count == 0 and overlap_count == 0)
        )
        selection_rank = (
            0 if bool(attempt["limits_ok"]) else 1,
            int(fold_count), int(overlap_count), int(other_failure_count),
            float(max(violation_terms, default=0.0)),
        )
        attempt["selection_rank"] = list(selection_rank)
        attempt["candidate_geometry_counts"] = {
            "fold_or_degenerate_cells": int(fold_count), "nonadjacent_overlap_pairs": int(overlap_count),
            "other_failed_constraint_groups": int(other_failure_count),
        }
        if best_rank is None or selection_rank < best_rank:
            best = (spec, attempt)
            best_rank = selection_rank
            if checkpoint_callback is not None:
                try:
                    checkpoint_callback("best_candidate", spec, attempt, selection_rank)
                except Exception as checkpoint_error:
                    attempt["checkpoint_error"] = f"{type(checkpoint_error).__name__}: {checkpoint_error}"
        if checkpoint_callback is not None:
            try:
                checkpoint_callback("last_trial", spec, attempt, selection_rank)
            except Exception as checkpoint_error:
                attempt["checkpoint_error"] = f"{type(checkpoint_error).__name__}: {checkpoint_error}"
        if dense_topology.get("ok") and jacobian_constraint.get("ok", True):
            if best_safe_rank is None or selection_rank < best_safe_rank:
                safe_seed_spec = {
                    "degree": DEGREE, "u_knots": np.asarray(ku, np.float64).copy(),
                    "v_knots": np.asarray(kv, np.float64).copy(),
                    "control_points": np.asarray(controls, np.float64).copy(),
                }
                best_safe_rank = selection_rank
        if attempt["limits_ok"]:
            break
        fold_probe_added = False
        if coherent_surface:
            folded_cells = [
                cell for cell in dense_topology.get("rejected_cells", [])
                if len(cell) >= 3 and cell[2] == "jacobian_fold"
            ]
            if folded_cells:
                base_resolution = min(8, max(2, int(topology_grid.get("samples_per_cell", 8))))
                resolution = min(32, base_resolution * (2 ** topology_probe_round))
                proposed = _fold_cell_jacobian_probe_points(
                    folded_cells, us, vs, resolution,
                )
                known = {tuple(np.round(point, 12)) for point in topology_probe_points}
                added = np.asarray([
                    point for point in proposed
                    if tuple(np.round(point, 12)) not in known
                ], np.float64).reshape(-1, 2)
                attempt["dense_fold_probe_feedback"] = {
                    "folded_cells": [[int(item[0]), int(item[1])] for item in folded_cells],
                    "resolution_per_axis": int(resolution),
                    "probe_points_added": int(len(added)),
                }
                if len(added) and topology_probe_round < 3:
                    topology_probe_points = np.concatenate((topology_probe_points, added), axis=0)
                    topology_probe_round += 1
                    fold_probe_added = True
                    attempt["dense_fold_probe_feedback"]["feedback_round"] = topology_probe_round
                else:
                    attempt["refinement_stopped"] = "dense_fold_remains_after_adaptive_jacobian_constraints"
        non_topology_constraints_ok = (
            bool(corridor_solver_diag.get("ok", True)) and evidence_ok and curve_boundary_ok
            and boundary_rows_ok and latitude_edges_ok and meridian_baseline_ok and solver_converged
        )
        if non_topology_constraints_ok and not dense_topology.get("ok", False):
            attempt["refinement_stopped"] = "dense_topology_failure_requires_surface_constraint"
        if coherent_surface and not jacobian_constraint.get("ok", False):
            attempt["refinement_stopped"] = str(jacobian_constraint.get("reason") or "positive_jacobian_constraint_failed")
        if failed_edge_support and fit_constraints_ok_without_edge_identity:
            # Keep the best geometrically feasible fit and report only the
            # evidence gap; refining cannot manufacture missing identity data.
            attempt["refinement_blocked_by_evidence"] = failed_edge_support
            attempt["refinement_stopped"] = "unsupported_or_ambiguous_evidence_only"
            if not fold_probe_added:
                break

        u_targets: list[float] = []
        v_targets: list[float] = []
        if coherent_surface:
            same_prepared_knots = bool(
                boundary_preparation_audit
                and np.array_equal(
                    np.asarray(spec["u_knots"], np.float64),
                    np.asarray((current_spec or {}).get("u_knots", []), np.float64),
                )
                and np.array_equal(
                    np.asarray(spec["v_knots"], np.float64),
                    np.asarray((current_spec or {}).get("v_knots", []), np.float64),
                )
            )
            boundary_space_audit = (
                boundary_preparation_audit if same_prepared_knots
                else _audit_boundary_spline_space(spec, edge_observations, stroke_width_px)
            )
        else:
            boundary_space_audit = {}
        attempt["boundary_spline_space_after_fit"] = boundary_space_audit
        u_targets.extend(boundary_space_audit.get("u_targets", []))
        v_targets.extend(boundary_space_audit.get("v_targets", []))
        for row, sides in latitude_edge_evidence.items():
            for side, values in sides.items():
                if values.get("ok", True) or values.get("evidence_status") != "observed":
                    continue
                if float(values.get("p95_px", 0.0)) > stroke_width_px or float(values.get("max_px", 0.0)) > 2.0 * stroke_width_px:
                    for source in latitude_source_geometry.get(int(row), []):
                        source_u = np.asarray(source[2], np.float64)
                        selected = np.isfinite(source_u) & ((source_u <= 0.12) if side == "left" else (source_u >= 0.88))
                        u_targets.extend(source_u[selected].tolist())
                    v_targets.append(float(vs[int(row)]))
        if not boundary_rows_ok or not meridian_baseline_ok:
            for line in meridian_baseline_guard.get("lines", []):
                if float(line.get("p95_px", 0.0)) > stroke_width_px or float(line.get("max_px", 0.0)) > 2.0 * stroke_width_px:
                    v_targets.append(float(line.get("max_parameter_v", 0.5)))
            for side in ("left", "right"):
                for row in boundary_row_match.get("sides", {}).get(side, {}).get("rows", []):
                    if not row.get("ok"):
                        v_targets.append(float(vs[int(row["row"])]))
        for family, values in evidence_deviation.items():
            if values["p95_px"] <= stroke_width_px and values["isolated_outlier_ratio"] <= 0.01:
                continue
            if family == "latitude":
                u_targets.extend(u[(families == 1) & (residual > stroke_width_px)].tolist())
            else:
                v_targets.extend(v[(families == 0) & (residual > stroke_width_px)].tolist())
        boundary_corridor_samples = []
        for sample in corridor_solver_diag.get("worst_samples", []):
            if float(sample.get("error_px", 0.0)) <= stroke_width_px:
                continue
            sample_track_id = str(sample.get("track_id", ""))
            if sample_track_id in {
                "surface-boundary-left", "surface-boundary-right",
                "surface-boundary-top", "surface-boundary-bottom",
            }:
                boundary_corridor_samples.append({
                    "track_id": sample_track_id,
                    "side": sample_track_id.rsplit("-", 1)[-1],
                    "u": float(sample["u"]), "v": float(sample["v"]),
                    "error_px": float(sample["error_px"]),
                    "route": "same_control_net_corridor_continuation",
                })
            elif sample.get("family") == "latitude":
                u_targets.append(float(sample["u"]))
            elif sample.get("family") == "meridian":
                v_targets.append(float(sample["v"]))
        attempt["boundary_corridor_sample_routing"] = boundary_corridor_samples
        for edge, values in boundary_edge_metrics.items():
            if values["p95_px"] <= stroke_width_px and values["max_px"] <= 2.0 * stroke_width_px:
                continue
            if edge in {"top", "bottom"}:
                u_targets.extend(np.asarray(edge_observations[edge][0], np.float64).tolist())
            else:
                v_targets.extend(np.asarray(edge_observations[edge][0], np.float64).tolist())

        if not u_targets and not v_targets:
            attempt["refinement_blocked_by_evidence"] = failed_edge_support
            attempt["refinement_stopped"] = (
                "unsupported_or_ambiguous_evidence_only" if failed_edge_support
                else "no_local_fit_residual_targets"
            )
            jacobian_status = corridor_solver_diag.get("positive_jacobian", {})
            probe_update_state = solver_continuation_session.get("solver_state")
            can_continue_global_probe = bool(
                fold_probe_added
                and (jacobian_status.get("ok") or jacobian_status.get("continuation_ready"))
                and isinstance(probe_update_state, dict)
                and total_active_solve_count < 8
                and time.perf_counter() < fit_deadline
            )
            if can_continue_global_probe:
                # The current fit solved every old probe. Keep its optimizer state
                # and let the next call validate the newly discovered dense probes;
                # that call can re-enter restoration if they invalidate this anchor.
                probe_update_state["ready"] = True
                probe_update_state["pending_global_probe_update"] = True
                current_spec = spec
                attempt["continuation_decision"] = "add_global_fold_probes_continue_same_control_net"
                attempt["continuation_remaining_calls"] = int(8 - total_active_solve_count)
                continue
            if fold_probe_added:
                attempt["continuation_decision"] = (
                    "stop_no_safe_anchor_for_added_global_fold_probes"
                    if jacobian_status.get("reason") == "positive_jacobian_no_safe_anchor_for_added_probe"
                    else "stop_global_fold_probe_solver_not_resumable"
                )
                solver_continuation_session.clear()
                break
            jacobian_status = corridor_solver_diag.get("positive_jacobian", {})
            if (jacobian_status.get("continuation_ready")
                    and total_active_solve_count < 8
                    and time.perf_counter() < fit_deadline):
                current_spec = spec
                attempt["continuation_decision"] = "continue_same_control_net_with_remaining_budget"
                attempt["continuation_remaining_calls"] = int(8 - total_active_solve_count)
                continue
            if time.perf_counter() >= fit_deadline:
                attempt["continuation_decision"] = "stop_deadline"
            elif total_active_solve_count >= 8:
                attempt["continuation_decision"] = "stop_total_call_budget_exhausted"
            elif jacobian_status.get("reason") == "joint_spline_fixed_constraint_conflict":
                attempt["continuation_decision"] = "stop_fixed_constraint_conflict"
            elif int(jacobian_status.get("final_corridor_outside_count", 0)) > 0:
                attempt["continuation_decision"] = "stop_corridor_unresolved_not_resumable"
            elif jacobian_status.get("solver_success") is False:
                attempt["continuation_decision"] = "stop_solver_not_resumable"
            solver_continuation_session.clear()
            break

        if total_active_solve_count >= 8:
            attempt["refinement_deferred"] = "active_solve_budget_exhausted_before_required_refit"
            attempt["refinement_stopped"] = "local_refinement_not_applied_without_refit_budget"
            break

        refined_spec, refinement = _insert_surface_refinement_knots(
            spec, u_targets=u_targets, v_targets=v_targets, max_u=nu_max, max_v=nv_max,
        )
        solver_continuation_session.clear()
        if coherent_surface and coherent_seed_spec is not None and refinement.get("surface_preserved"):
            coherent_seed_spec = _insert_exact_surface_knots(
                coherent_seed_spec,
                refinement.get("inserted_u_knots", []),
                refinement.get("inserted_v_knots", []),
            )
            coherent_seed_controls = np.asarray(coherent_seed_spec["control_points"], np.float64).reshape(-1, 2)
        if safe_seed_spec is not None and refinement.get("surface_preserved"):
            safe_seed_spec = _insert_exact_surface_knots(
                safe_seed_spec, refinement.get("inserted_u_knots", []), refinement.get("inserted_v_knots", []),
            )
        if original_safe_seed_spec is not None and refinement.get("surface_preserved"):
            original_safe_seed_spec = _insert_exact_surface_knots(
                original_safe_seed_spec, refinement.get("inserted_u_knots", []), refinement.get("inserted_v_knots", []),
            )
        refinement["reason"] = "localized_fit_residual"
        refinement["blocked_by_evidence"] = failed_edge_support
        refinement_history.append(refinement)
        if not refinement.get("surface_preserved"):
            attempt["refinement_rejected"] = "knot_insertion_changed_surface"
            break
        next_shape = refinement["after_control_shape"]
        if next_shape == [nu, nv]:
            attempt["refinement_stopped"] = "no_local_refinement_knot_available"
            jacobian_status = corridor_solver_diag.get("positive_jacobian", {})
            probe_update_state = solver_continuation_session.get("solver_state")
            can_continue_global_probe = bool(
                fold_probe_added
                and (jacobian_status.get("ok") or jacobian_status.get("continuation_ready"))
                and isinstance(probe_update_state, dict)
                and total_active_solve_count < 8
                and time.perf_counter() < fit_deadline
            )
            if can_continue_global_probe:
                probe_update_state["ready"] = True
                probe_update_state["pending_global_probe_update"] = True
                current_spec = spec
                attempt["continuation_decision"] = "add_global_fold_probes_continue_same_control_net"
                attempt["continuation_remaining_calls"] = int(8 - total_active_solve_count)
                continue
            if fold_probe_added:
                attempt["continuation_decision"] = (
                    "stop_no_safe_anchor_for_added_global_fold_probes"
                    if jacobian_status.get("reason") == "positive_jacobian_no_safe_anchor_for_added_probe"
                    else "stop_global_fold_probe_solver_not_resumable"
                )
                solver_continuation_session.clear()
                break
            break
        nu, nv = map(int, next_shape)
        if safe_seed_spec is None:
            attempt["refinement_stopped"] = "no_validated_safe_seed_for_refined_restart"
            break
        if coherent_surface:
            boundary_preparation_needs_recheck = True
        if fold_probe_added:
            projected_spec, projection = project_candidate_to_safe_seed(refined_spec, safe_seed_spec)
            attempt["safe_recovery_projection"] = projection
            if projected_spec is not None:
                safe_seed_spec = projected_spec
        current_spec = safe_seed_spec

    solver_run_diagnostics = {
        "solver_revision": "continuation-v1" if coherent_surface else None,
        "solver_continuation_revision": SOLVER_CONTINUATION_REVISION if coherent_surface else None,
        "boundary_preparation_revision": BOUNDARY_PREPARATION_REVISION if coherent_surface else None,
        "boundary_preparation": {
            "status": (
                "failed" if boundary_preparation_failure is not None else
                "passed" if coherent_surface and boundary_preparation_audit.get("all_representable") else
                "not_used"
            ),
            "source": boundary_preparation_source if coherent_surface else None,
            "rounds_used": int(boundary_preparation_rounds_used),
            "final_audit": boundary_preparation_audit,
            "failure": boundary_preparation_failure,
            "max_rounds": 8,
            "elapsed_s": float(boundary_preparation_elapsed_s),
        },
        "boundary_space_history": boundary_space_history,
        "safe_seed_check": safe_seed_check,
        "original_safe_seed_preserved": original_safe_seed_spec is not None,
        "outer_solve_count": int(outer_solve_count),
        "active_solve_count": int(total_active_solve_count),
        "active_solve_budget": 8,
        "elapsed_s": float(time.perf_counter() - fit_started),
        "shared_deadline_s": 180.0,
        "deadline_reached": bool(time.perf_counter() >= fit_deadline),
        "selected_rank": list(best_rank) if best_rank is not None else None,
        "last_trial": attempts[-1] if attempts else None,
    }
    if best is None:
        failure_reason = (
            "joint_spline_boundary_preparation_failed"
            if boundary_preparation_failure is not None
            else "joint_spline_no_candidate_before_deadline"
        )
        chart.update({"status": "failed", "reason": failure_reason})
        return chart, {
            "ok": False, "reason": failure_reason,
            "failure_stage": "boundary_preparation" if boundary_preparation_failure is not None else "fit",
            **solver_run_diagnostics,
        }

    assert best is not None
    spec, selected_attempt = best
    boundary_row_match = selected_attempt["boundary_row_match"]
    latitude_edge_evidence = selected_attempt["latitude_edge_evidence"]
    # Keep the rejected fit visible as a diagnostic candidate; never treat it as accepted geometry.
    samples = max(33, (rows - 1) * 8 + 1, (cols - 1) * 8 + 1)
    stage3_source_tracks = {
        "meridians": [
            {
                "id": str(track.get("id", index)),
                "polyline": np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2).tolist(),
                "parameter_values": np.asarray(track.get("parameter_values", []), np.float64).reshape(-1).tolist(),
                "point_confidence": np.asarray(track.get("point_confidence", []), np.float64).reshape(-1).tolist(),
            }
            for index, track in enumerate(chart.get("meridians", []))
        ],
        "latitudes": [
            {
                "id": str(track.get("id", index)),
                "polyline": np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2).tolist(),
                "parameter_values": np.asarray(track.get("parameter_values", []), np.float64).reshape(-1).tolist(),
                "point_confidence": np.asarray(track.get("point_confidence", []), np.float64).reshape(-1).tolist(),
            }
            for index, track in enumerate(chart.get("latitudes", []))
        ],
        "intersections": [dict(hit) for hit in chart.get("intersections", [])],
    }
    meridians = []
    for col, value in enumerate(us):
        meridians.append(_sample_joint_spline_track(
            chart["meridians"][col], spec, "u", float(value), samples,
        ))
    latitudes = []
    for row, value in enumerate(vs):
        latitudes.append(_sample_joint_spline_track(
            chart["latitudes"][row], spec, "v", float(value), samples,
        ))
    meridian_arcs = {
        col: _joint_curve_arc_positions(spec, "u", float(us[col]), "v", vs)
        for col in range(len(us))
    }
    latitude_arcs = {
        row: _joint_curve_arc_positions(spec, "v", float(vs[row]), "u", us)
        for row in range(len(vs))
    }
    intersections = []
    for hit in chart.get("intersections", []):
        updated = dict(hit)
        col, row = int(hit["meridian"]), int(hit["latitude"])
        point = evaluate_joint_spline(spec, us[col], vs[row]).reshape(2)
        updated["source_xy"] = hit.get("xy")
        updated["source_s_mer"] = hit.get("s_mer")
        updated["source_s_weft"] = hit.get("s_weft")
        updated["xy"] = point.tolist()
        updated["s_mer"] = float(meridian_arcs[col][row])
        updated["s_weft"] = float(latitude_arcs[row][col])
        updated["geometry_source"] = "joint_spline_candidate_surface"
        intersections.append(updated)
    chart.update({
        "stage3_source_tracks": stage3_source_tracks,
        "meridians": meridians, "latitudes": latitudes, "intersections": intersections,
        "joint_spline": spec, "joint_spline_candidate": True,
        "boundary_preparation_revision": BOUNDARY_PREPARATION_REVISION,
    })
    if not boundary_row_match.get("ok"):
        failed_rows = [
            {"side": side, **row}
            for side, side_record in boundary_row_match.get("sides", {}).items()
            for row in side_record.get("rows", []) if not row.get("ok")
        ]
        failure = {
            "ok": False, "reason": "joint_spline_boundary_row_match_exceeded",
            "failed_rows": failed_rows, "attempts": attempts,
            "selected_control_shape": selected_attempt["control_shape"],
            "selected_violation_score": selected_attempt["selection_violation_score"],
            "refinement_history": refinement_history,
            "boundary_row_match": boundary_row_match,
            "latitude_edge_evidence": latitude_edge_evidence,
            "boundary_edge_metrics": selected_attempt["boundary_edge_metrics"],
            "meridian_baseline_guard": selected_attempt["meridian_baseline_guard"],
            "evidence_deviation": selected_attempt["evidence_deviation"],
            "latitude_identity_diagnostics": latitude_identity_diagnostics,
            "seed_parameter_correspondence": seed_parameter_diagnostics,
            "latitude_parameter_mappings": latitude_parameter_mappings,
            "meridian_parameter_mappings": meridian_parameter_mappings,
            "intersection_identity_diagnostics": intersection_identity_diagnostics,
            "boundary_parameterization": chart.get("boundary_parameterization"),
            **solver_run_diagnostics,
        }
        chart.update({"status": "failed", "reason": failure["reason"], "joint_spline": spec})
        return chart, failure
    failed_edge_rows = [
        {"row": int(row), "side": side, **values}
        for row, sides in latitude_edge_evidence.items()
        for side, values in sides.items() if not values.get("ok", True)
    ]
    if failed_edge_rows:
        failure = {
            "ok": False, "reason": "joint_spline_latitude_edge_evidence_exceeded",
            "failed_rows": failed_edge_rows, "attempts": attempts,
            "selected_control_shape": selected_attempt["control_shape"],
            "selected_violation_score": selected_attempt["selection_violation_score"],
            "refinement_history": refinement_history,
            "latitude_edge_evidence": latitude_edge_evidence,
            "latitude_identity_diagnostics": latitude_identity_diagnostics,
            "seed_parameter_correspondence": seed_parameter_diagnostics,
            "latitude_parameter_mappings": latitude_parameter_mappings,
            "meridian_parameter_mappings": meridian_parameter_mappings,
            "intersection_identity_diagnostics": intersection_identity_diagnostics,
            "boundary_parameterization": chart.get("boundary_parameterization"),
            **solver_run_diagnostics,
        }
        chart.update({"status": "failed", "reason": failure["reason"], "joint_spline": spec})
        return chart, failure
    if selected_attempt["boundary_fit_error_p95_px"] > stroke_width_px or selected_attempt["boundary_fit_error_max_px"] > 2.0 * stroke_width_px:
        failure = {
            "ok": False, "reason": "joint_spline_boundary_fit_exceeded",
            "selected_control_shape": selected_attempt["control_shape"], "attempts": attempts,
            "selected_violation_score": selected_attempt["selection_violation_score"],
            "refinement_history": refinement_history,
            "boundary_fit_error_p95_px": selected_attempt["boundary_fit_error_p95_px"],
            "boundary_fit_error_max_px": selected_attempt["boundary_fit_error_max_px"],
            "latitude_identity_diagnostics": latitude_identity_diagnostics,
            "seed_parameter_correspondence": seed_parameter_diagnostics,
            "latitude_parameter_mappings": latitude_parameter_mappings,
            "meridian_parameter_mappings": meridian_parameter_mappings,
            "intersection_identity_diagnostics": intersection_identity_diagnostics,
            "boundary_parameterization": chart.get("boundary_parameterization"),
            **solver_run_diagnostics,
        }
        chart.update({"status": "failed", "reason": failure["reason"], "joint_spline": spec})
        return chart, failure
    if not selected_attempt.get("dense_topology", {}).get("ok", False):
        failure = {
            "ok": False, "reason": "joint_spline_dense_topology_exceeded",
            "selected_control_shape": selected_attempt["control_shape"],
            "selected_violation_score": selected_attempt["selection_violation_score"],
            "dense_topology": selected_attempt.get("dense_topology"),
            "constraint_status": selected_attempt.get("constraint_status"),
            "attempts": attempts, "refinement_history": refinement_history,
            "latitude_edge_evidence": latitude_edge_evidence,
            "latitude_identity_diagnostics": latitude_identity_diagnostics,
            "latitude_parameter_mappings": latitude_parameter_mappings,
            "meridian_parameter_mappings": meridian_parameter_mappings,
            "intersection_identity_diagnostics": intersection_identity_diagnostics,
            "meridian_baseline_guard": selected_attempt["meridian_baseline_guard"],
            "boundary_row_match": boundary_row_match,
            "seed_parameter_correspondence": seed_parameter_diagnostics,
            "boundary_parameterization": chart.get("boundary_parameterization"),
            **solver_run_diagnostics,
        }
        chart.update({"status": "failed", "reason": failure["reason"], "joint_spline": spec})
        return chart, failure
    # Dense curves and all intersections above come from the same analytic surface.
    cell_mask = np.asarray(chart["cell_mask"], bool)
    areas = []
    cell_status = []
    hit_map = {(int(item["meridian"]), int(item["latitude"])): item for item in intersections}
    for row in range(rows - 1):
        for col in range(cols - 1):
            corners = np.asarray([hit_map[(col,row)]["xy"], hit_map[(col+1,row)]["xy"], hit_map[(col+1,row+1)]["xy"], hit_map[(col,row+1)]["xy"]], np.float64)
            area = float(0.5 * np.sum(corners[:, 0] * np.roll(corners[:, 1], -1) - corners[:, 1] * np.roll(corners[:, 0], -1)))
            areas.append(area)
            cell_status.append({"row": row, "col": col, "ok": bool(cell_mask[row, col]), "area": area, "reason": None})
    nonzero = np.asarray(areas)[np.abs(areas) > 1e-5]
    orientation = int(np.sign(np.median(nonzero))) if len(nonzero) else 0
    if orientation == 0 or np.any(np.sign(nonzero) != orientation):
        index = int(np.flatnonzero(np.sign(np.asarray(areas)) != orientation)[0]) if len(nonzero) else 0
        failure = {"ok": False, "reason": "joint_spline_cell_orientation_conflict", "cell": [index // (cols - 1), index % (cols - 1)], "attempts": attempts}
        chart.update({"status": "failed", "reason": failure["reason"], "joint_spline": spec})
        return chart, failure

    for track in (*meridians, *latitudes):
        track["state"] = "joint_spline_v2"
    chart.update({"meridians": meridians, "latitudes": latitudes, "intersections": intersections, "cell_status": cell_status, "orientation_sign": orientation, "joint_spline": spec, "joint_spline_candidate": False, "geometry_mode": "joint-spline-v2", "geometry_revision": geometry_revision})
    if coherent_surface and not selected_attempt.get("positive_jacobian_constraint", {}).get("ok", False):
        selected_solver_state = selected_attempt.get("positive_jacobian_constraint", {})
        if int(selected_solver_state.get("final_fold_probe_count", 0)) > 0:
            failure_reason = "coherent_surface_positive_jacobian_unresolved"
        elif int(selected_solver_state.get("final_corridor_outside_count", 0)) > 0:
            failure_reason = "coherent_surface_reliable_evidence_corridor_unresolved"
        else:
            failure_reason = "coherent_surface_solver_not_converged"
        failure = {
            "ok": False, "reason": failure_reason,
            "positive_jacobian_constraint": selected_attempt.get("positive_jacobian_constraint"),
            "attempts": attempts, "selected_control_shape": selected_attempt["control_shape"],
            "refinement_history": refinement_history,
        }
        chart.update({"status": "rejected", "reason": failure["reason"], "joint_spline": spec})
        return chart, failure
    source_deviation = selected_attempt["evidence_deviation"]
    meridian_baseline_guard = selected_attempt.get("meridian_baseline_guard", {"ok": False, "reason": "missing_guard"})
    if not coherent_surface and not meridian_baseline_guard.get("ok"):
        failure = {
            "ok": False, "reason": "joint_spline_meridian_baseline_degraded",
            "selected_control_shape": selected_attempt["control_shape"],
            "meridian_baseline_guard": meridian_baseline_guard,
            "attempts": attempts,
        }
        chart.update({"status": "failed", "reason": failure["reason"]})
        return chart, failure
    corridor_result = selected_attempt.get("reliable_evidence_corridor", {})
    if not corridor_result.get("ok", True):
        failure = {
            "ok": False, "reason": "joint_spline_reliable_evidence_constraint_failed",
            "reliable_evidence_corridor": corridor_result, "attempts": attempts,
            "selected_control_shape": selected_attempt["control_shape"],
            "latitude_parameter_mappings": latitude_parameter_mappings,
            "meridian_parameter_mappings": meridian_parameter_mappings,
            "intersection_identity_diagnostics": intersection_identity_diagnostics,
        }
        chart.update({"status": "failed", "reason": failure["reason"]})
        return chart, failure
    if any(value["p95_px"] > stroke_width_px or value["isolated_outlier_ratio"] > 0.01 for value in source_deviation.values()):
        failure = {"ok": False, "reason": "joint_spline_evidence_corridor_exceeded", "attempts": attempts, "selected_control_shape": selected_attempt["control_shape"], "evidence_deviation": source_deviation}
        chart.update({"status": "failed", "reason": failure["reason"]})
        return chart, failure

    fitted = evaluate_joint_spline(spec, u, v).reshape(-1, 2)
    residual = np.linalg.norm(fitted - xy, axis=1)
    diagnostics = {
        "ok": True, "mode": "joint-spline-v2", "geometry_revision": geometry_revision, "degree": DEGREE,
        **solver_run_diagnostics,
        "control_shape": list(spec["control_points"].shape[:2]), "observation_count": int(len(xy)),
        "coherent_surface": bool(coherent_surface),
        "surface_fit_policy": "raw source tracks and image-derived boundary; no interior seed-curve prior" if coherent_surface else "raw source tracks with low-weight seed-curve prior",
        "coherent_seed_initialization": coherent_seed_diagnostic if coherent_surface else None,
        "strong_evidence_corridor_px": float(stroke_width_px), "evidence_deviation": source_deviation,
        "isolated_outlier_policy": "samples beyond two local widths are counted and the robust fit downweights them; at most one percent per line family is tolerated",
        "raw_track_endpoint_policy": "color-supported endpoint samples inside the crossing-bracketed span retain their normal line-family weight; unsupported samples remain low-weight",
        "latitude_identity_diagnostics": latitude_identity_diagnostics,
        "latitude_parameter_mappings": latitude_parameter_mappings,
        "meridian_parameter_mappings": meridian_parameter_mappings,
        "intersection_identity_diagnostics": intersection_identity_diagnostics,
        "seed_parameter_correspondence": seed_parameter_diagnostics,
        "parameter_correspondence_policy": "bounded_signed_arc_for_boundary_anchors; raw_fragment_endpoints_keep_interior_parameters",
        "local_turnback_rejections": int(sum(np.count_nonzero(item[4]) for tracks in latitude_source_geometry.values() for item in tracks)),
        "boundary_endpoint_observations_included": endpoint_evidence_included,
        "boundary_parameterization": chart.get("boundary_parameterization"),
        "seed_curve_prior_sample_count": seed_prior_counts,
        "dense_topology": selected_attempt.get("dense_topology"),
        "boundary_row_match": boundary_row_match,
        "latitude_edge_evidence": latitude_edge_evidence,
        "meridian_baseline_guard": meridian_baseline_guard,
        "boundary_fit_error_p95_px": selected_attempt["boundary_fit_error_p95_px"],
        "boundary_fit_error_max_px": selected_attempt["boundary_fit_error_max_px"],
        "fit_residual_p50_px": float(np.percentile(residual, 50)), "fit_residual_p95_px": float(np.percentile(residual, 95)),
        "attempts": attempts, "shared_surface": True, "boundary_observations_fixed": True,
        "refinement_history": refinement_history,
        "boundary_tolerance_p95_px": float(stroke_width_px), "boundary_tolerance_max_px": float(2 * stroke_width_px),
    }
    chart["quality"] = {**chart.get("quality", {}), "geometry_mode": "joint-spline-v2", "geometry_revision": geometry_revision}
    return chart, diagnostics
