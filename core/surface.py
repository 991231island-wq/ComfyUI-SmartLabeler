from __future__ import annotations

import math
import time
import copy
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from .extract import NEAR_LINE_ASSOCIATION_REVISION, _color_masks

WHOLE_LATITUDE_TREND_REVISION = "whole-line-trend-v6"
PRIMARY_LATITUDE_RECOVERY_REVISION = "primary-latitude-v1"
HANDOFF_CONSISTENCY_REVISION = "edge-intersection-support-v1"
CORNER_AWARE_HANDOFF_REVISION = "corner-aware-handoff-v1"
WHOLE_LATITUDE_TREND_LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
WHOLE_LATITUDE_TREND_LAMBDA = 1e-4
WHOLE_LATITUDE_TREND_SCREEN_LAMBDA = 1.0
WHOLE_LATITUDE_TREND_CONTROL_GRID = (8, 12, 16)
WHOLE_LATITUDE_TREND_CONTROL_POINTS = 16
WHOLE_LATITUDE_TREND_SCREEN_CONTROL_POINTS = 12
POST_FIT_EXTERIOR_POLICIES = frozenset({
    "drop-post-fit-exterior-v2", "drop-post-fit-exterior-v3",
})


def _unit(value: np.ndarray, fallback: tuple[float, float]) -> np.ndarray:
    value = np.asarray(value, np.float32).reshape(2)
    norm = float(np.linalg.norm(value))
    return value / norm if norm > 1e-6 else np.asarray(fallback, np.float32)


def _sample_piecewise_parameters(knots: np.ndarray, samples_per_interval: int) -> np.ndarray:
    values = np.asarray(knots, np.float32).reshape(-1)
    if len(values) < 2 or np.any(~np.isfinite(values)) or np.any(np.diff(values) <= 0):
        raise ValueError("piecewise parameter knots must be finite and strictly increasing")
    samples = [np.linspace(values[i], values[i + 1], samples_per_interval, endpoint=False)
               for i in range(len(values) - 1)]
    return np.unique(np.concatenate(samples + [np.asarray([values[-1]], np.float32)]))


def _project(points: np.ndarray, axis: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, np.float32).reshape(-1, 2)
    return points @ axis, points @ normal


def _audit_shared_meridian_spacing(
    meridians: list[dict[str, Any]],
    median_u: list[float],
    axis: np.ndarray,
    normal: np.ndarray,
    s_profile: np.ndarray,
    left_t: np.ndarray,
    right_t: np.ndarray,
    s_top: float,
    s_bottom: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit order and spacing only at fine scan positions directly seen on both tracks."""
    ordered = np.argsort(np.asarray(median_u, np.float64), kind="stable")
    report: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    axis64 = np.asarray(axis, np.float64).reshape(2)
    normal64 = np.asarray(normal, np.float64).reshape(2)

    def normalized_u(point: np.ndarray) -> float:
        s = float(np.dot(point, axis64))
        t = float(np.dot(point, normal64))
        left = float(np.interp(s, s_profile, left_t))
        right = float(np.interp(s, s_profile, right_t))
        return float((t - left) / max(right - left, 1.0))

    for left_index, right_index in zip(ordered[:-1], ordered[1:]):
        left_track, right_track = meridians[int(left_index)], meridians[int(right_index)]
        left_obs = left_track.get("fine_observations")
        right_obs = right_track.get("fine_observations")
        def direct_observations_by_bin(observations: list[dict[str, Any]] | None):
            grouped: dict[int, list[dict[str, Any]]] = {}
            for item in observations or []:
                if item.get("state") == "direct" and item.get("fine_bin") is not None:
                    grouped.setdefault(int(item["fine_bin"]), []).append(item)
            duplicates = sorted(index for index, records in grouped.items() if len(records) > 1)
            unique = {index: records[0] for index, records in grouped.items() if len(records) == 1}
            return unique, duplicates

        left_by_bin, left_duplicate_bins = direct_observations_by_bin(left_obs)
        right_by_bin, right_duplicate_bins = direct_observations_by_bin(right_obs)
        common_bins = sorted(set(left_by_bin) & set(right_by_bin))
        shared: list[dict[str, Any]] = []
        same_physical_observation_bins: list[int] = []
        missing_physical_identity_bins: list[int] = []
        for fine_bin in common_bins:
            lo, ro = left_by_bin[fine_bin], right_by_bin[fine_bin]
            left_observation_id = lo.get("observation_id")
            right_observation_id = ro.get("observation_id")
            if not left_observation_id or not right_observation_id:
                missing_physical_identity_bins.append(int(fine_bin))
            elif str(left_observation_id) == str(right_observation_id):
                same_physical_observation_bins.append(int(fine_bin))
            lp = np.asarray(lo["xy"], np.float64).reshape(2)
            rp = np.asarray(ro["xy"], np.float64).reshape(2)
            ls = float(lo["scan_value_px"])
            rs = float(ro["scan_value_px"])
            if not (s_top <= ls <= s_bottom and s_top <= rs <= s_bottom):
                continue
            # The sampler's scan coordinate is shared by construction for the
            # same fine bin. Reject malformed records; never interpolate or
            # extrapolate a missing identity at this location.
            if abs(ls - rs) > 1e-9:
                continue
            lp = axis64 * ls + normal64 * float(np.dot(lp, normal64))
            rp = axis64 * rs + normal64 * float(np.dot(rp, normal64))
            shared.append({
                "fine_bin": int(fine_bin),
                "scan_value_px": float(0.5 * (ls + rs)),
                "left_xy": lp.tolist(),
                "right_xy": rp.tolist(),
                "left_observation_id": left_observation_id,
                "right_observation_id": right_observation_id,
                "left_source_fragments": lo.get("source_fragments", []),
                "right_source_fragments": ro.get("source_fragments", []),
                "gap_u": normalized_u(rp) - normalized_u(lp),
                "distance_px": float(np.linalg.norm(rp - lp)),
            })
        shared_gaps = np.asarray([item["gap_u"] for item in shared], np.float64)
        distances = np.asarray([item["distance_px"] for item in shared], np.float64)
        required_shared = max(5, int(np.ceil(0.25 * min(len(left_by_bin), len(right_by_bin)))) )
        common_count = len(shared)
        global_gap = float(median_u[int(right_index)] - median_u[int(left_index)])
        shared_gap = float(np.median(shared_gaps)) if common_count else None
        nonpositive = int(np.count_nonzero(shared_gaps <= 0.0)) if common_count else 0
        source_overlap = any(
            set(item["left_source_fragments"]) & set(item["right_source_fragments"])
            for item in shared
        )
        record = {
            "left_id": str(left_track.get("id", left_index)),
            "right_id": str(right_track.get("id", right_index)),
            "global_median_u_gap": global_gap,
            "common_direct_bins": common_count,
            "required_common_bins": required_shared,
            "shared_median_u_gap": shared_gap,
            "shared_min_u_gap": float(np.min(shared_gaps)) if common_count else None,
            "shared_max_u_gap": float(np.max(shared_gaps)) if common_count else None,
            "nonpositive_order_samples": nonpositive,
            "comparison": "exact_shared_fine_observation",
            "shared_median_xy_distance_px": float(np.median(distances)) if common_count else None,
            "shared_source_component": bool(source_overlap),
            "shared_samples": shared,
            "left_direct_count": len(left_by_bin),
            "right_direct_count": len(right_by_bin),
            "left_duplicate_direct_bins": left_duplicate_bins,
            "right_duplicate_direct_bins": right_duplicate_bins,
            "same_physical_observation_bins": same_physical_observation_bins,
            "missing_physical_identity_bins": missing_physical_identity_bins,
        }
        if left_duplicate_bins or right_duplicate_bins:
            record["classification"] = "multiple_direct_intervals_same_track_scan"
            failures.append(record.copy())
        elif same_physical_observation_bins:
            record["classification"] = "same_physical_interval_assigned_to_multiple_tracks"
            failures.append(record.copy())
        elif missing_physical_identity_bins:
            record["classification"] = "missing_physical_observation_identity"
            failures.append(record.copy())
        elif common_count >= required_shared:
            if nonpositive >= max(3, int(np.ceil(0.1 * common_count))):
                record["classification"] = "identity_order_conflict"
                failures.append(record.copy())
            elif nonpositive > 0:
                record["classification"] = "localized_identity_order_ambiguity"
                failures.append(record.copy())
            elif shared_gap is not None and shared_gap < 0.008:
                if source_overlap and float(np.median(distances)) <= 2.0:
                    classification = "duplicate_track_support"
                elif float(np.median(distances)) > 2.0 and not source_overlap:
                    classification = "genuine_close_independent_tracks"
                else:
                    classification = "ambiguous_track_identity"
                record["classification"] = classification
                failures.append(record.copy())
            else:
                record["classification"] = "ordered_distinct_tracks"
        elif global_gap < 0.008:
            record["classification"] = "insufficient_common_support_near_median_gap"
            failures.append(record.copy())
        elif common_count:
            record["classification"] = "insufficient_common_support"
        elif left_obs is None or right_obs is None:
            record["classification"] = "missing_direct_observation_provenance"
            failures.append(record.copy())
        else:
            record["classification"] = "no_common_direct_support"
        report.append(record)
    return report, failures

def _latitude_source_endpoints(polyline: np.ndarray, normal: np.ndarray) -> dict[str, list[float]]:
    """Return cross-axis endpoints; the bottle axis itself is the vertical direction."""
    points = np.asarray(polyline, np.float32).reshape(-1, 2)
    cross = points @ np.asarray(normal, np.float32).reshape(2)
    return {
        "left": points[int(np.argmin(cross))].astype(float).tolist(),
        "right": points[int(np.argmax(cross))].astype(float).tolist(),
    }


def _latitude_parameter_values_from_meridians(
    polyline: np.ndarray, meridians: list[dict[str, Any]], us: np.ndarray,
    v: float, normal: np.ndarray, diagnostics: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Map a fitted latitude's arc length to its nonuniform meridian identities."""
    points = np.asarray(polyline, np.float64).reshape(-1, 2)
    u_knots = np.asarray(us, np.float64).reshape(-1)
    if len(points) < 3 or len(meridians) != len(u_knots) or len(u_knots) < 3:
        if diagnostics is not None:
            diagnostics.update({"reason": "invalid_curve_or_column_count"})
        return None
    column_points = []
    for track in meridians:
        curve = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
        curve_v = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
        if len(curve) < 2 or len(curve_v) != len(curve) or np.any(np.diff(curve_v) <= 0.0):
            if diagnostics is not None:
                diagnostics.update({"reason": "meridian_parameter_samples_invalid", "surface_column": len(column_points)})
            return None
        column_points.append(np.asarray([
            np.interp(float(v), curve_v, curve[:, dim]) for dim in range(2)
        ], np.float64))
    column_points = np.asarray(column_points, np.float64)
    # The contour handoffs define the outer U anchors. Interior columns retain
    # their identity, even when the bottle's image-space normal projection bends.
    column_points[0], column_points[-1] = points[0], points[-1]
    _, point_arc = _arc_table(points.astype(np.float32))
    point_arc = np.asarray(point_arc, np.float64)
    if not np.isfinite(point_arc[-1]) or point_arc[-1] <= 1e-6:
        if diagnostics is not None:
            diagnostics.update({"reason": "latitude_arc_length_unavailable"})
        return None
    sample_count = max(len(points), min(4097, int(math.ceil(float(point_arc[-1]) / 0.125)) + 1))
    sample_arc = np.linspace(0.0, float(point_arc[-1]), sample_count, dtype=np.float64)
    sample_xy = np.column_stack([
        np.interp(sample_arc, point_arc, points[:, dimension]) for dimension in range(2)
    ])
    interior_points = column_points[1:-1]
    independent_arc = [0.0]
    independent_distance = [0.0]
    for point in interior_points:
        arc, distance, _ = _closest_arc(points.astype(np.float32), point.astype(np.float32))
        independent_arc.append(arc)
        independent_distance.append(distance)
    independent_arc.append(float(point_arc[-1]))
    independent_distance.append(0.0)
    independent_arc = np.asarray(independent_arc, np.float64)
    order_tolerance_px = max(0.5, float(point_arc[-1]) * 1e-5)
    if np.any(np.diff(independent_arc) < -order_tolerance_px):
        if diagnostics is not None:
            diagnostics.update({
                "reason": "latitude_column_order_conflict",
                "column_arc_px": independent_arc.tolist(), "column_u": u_knots.tolist(),
                "column_projection_distance_px": independent_distance,
                "latitude_arc_length_px": float(point_arc[-1]),
                "independent_order_violation_px": float(max(0.0, -float(np.min(np.diff(independent_arc))))),
            })
        return None
    if len(interior_points) >= sample_count - 1:
        if diagnostics is not None:
            diagnostics.update({
                "reason": "latitude_column_order_conflict",
                "column_arc_px": [],
                "column_u": u_knots.tolist(),
                "column_projection_distance_px": [],
                "latitude_arc_length_px": float(point_arc[-1]),
                "available_ordered_samples": sample_count - 2,
            })
        return None
    distance_sq = np.sum((interior_points[:, None, :] - sample_xy[None, :, :]) ** 2, axis=2)
    interior_count = len(interior_points)
    back = np.full((interior_count, sample_count), -1, np.int32)
    previous = np.full(sample_count, np.inf, np.float64)
    first_max = sample_count - interior_count - 1
    previous[1:first_max + 1] = distance_sq[0, 1:first_max + 1]
    for anchor_index in range(1, interior_count):
        prefix_value = np.minimum.accumulate(previous)
        prefix_index = np.empty(sample_count, np.int32)
        best = 0
        for sample_index in range(sample_count):
            if previous[sample_index] < previous[best]:
                best = sample_index
            prefix_index[sample_index] = best
        current = np.full(sample_count, np.inf, np.float64)
        low = anchor_index + 1
        high = sample_count - interior_count + anchor_index - 1
        indices = np.arange(low, high + 1, dtype=np.int32)
        predecessors = prefix_index[indices - 1]
        current[indices] = distance_sq[anchor_index, indices] + prefix_value[indices - 1]
        back[anchor_index, indices] = predecessors
        previous = current
    last_index = int(np.argmin(previous))
    selected_indices = np.empty(interior_count, np.int32)
    selected_indices[-1] = last_index
    for anchor_index in range(interior_count - 1, 0, -1):
        selected_indices[anchor_index - 1] = back[anchor_index, selected_indices[anchor_index]]
    anchor_arc = np.concatenate([[0.0], sample_arc[selected_indices], [float(point_arc[-1])]])
    projected_interior = sample_xy[selected_indices]
    anchor_distances = np.concatenate([
        [0.0], np.linalg.norm(interior_points - projected_interior, axis=1), [0.0],
    ])
    if np.all(np.diff(independent_arc) > 1e-3):
        anchor_arc = independent_arc
        anchor_distances = np.asarray(independent_distance, np.float64)
    minimum_arc_step = max(1e-3, float(point_arc[-1]) * 1e-6)
    if not np.all(np.isfinite(anchor_arc)) or np.any(np.diff(anchor_arc) <= minimum_arc_step):
        if diagnostics is not None:
            diagnostics.update({
                "reason": "latitude_column_order_conflict",
                "column_arc_px": anchor_arc.tolist(), "column_u": u_knots.tolist(),
                "column_projection_distance_px": anchor_distances.tolist(),
                "latitude_arc_length_px": float(point_arc[-1]),
            })
        return None
    mapped = PchipInterpolator(anchor_arc, u_knots, extrapolate=False)(point_arc)
    if not np.all(np.isfinite(mapped)) or np.any(np.diff(mapped) <= 0.0):
        if diagnostics is not None:
            diagnostics.update({
                "reason": "latitude_parameter_order_conflict",
                "column_arc_px": anchor_arc.tolist(),
                "column_u": u_knots.tolist(),
                "column_projection_distance_px": anchor_distances.tolist(),
            })
        return None
    if diagnostics is not None:
        diagnostics.update({
            "reason": None, "method": "nonuniform_meridian_identity_anchors_on_latitude_arc",
            "column_arc_px": anchor_arc.tolist(), "column_u": u_knots.tolist(),
            "column_projection_distance_px": anchor_distances.tolist(),
            "max_column_projection_distance_px": float(max(anchor_distances, default=0.0)),
            "latitude_arc_length_px": float(point_arc[-1]),
        })
    return mapped.astype(np.float32)


def _insert_curve_parameter_knot(
    polyline: np.ndarray, parameters: np.ndarray, target: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    points = np.asarray(polyline, np.float32).reshape(-1, 2)
    values = np.asarray(parameters, np.float32).reshape(-1)
    if len(points) != len(values) or len(points) < 2 or np.any(np.diff(values) <= 0.0):
        return None
    index = int(np.searchsorted(values, float(target), side="left"))
    if index < len(values) and abs(float(values[index]) - float(target)) <= 1e-7:
        values[index] = float(target)
        return points, values
    if index <= 0 or index >= len(values):
        return None
    fraction = float((float(target) - float(values[index - 1])) / max(float(values[index] - values[index - 1]), 1e-12))
    point = points[index - 1].astype(np.float64) * (1.0 - fraction) + points[index].astype(np.float64) * fraction
    points = np.insert(points, index, point.astype(np.float32), axis=0)
    values = np.insert(values, index, np.float32(target))
    return points, values


def _largest_evidence_region(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    masks = _color_masks(rgb)
    evidence = ((masks["meridian"] > 0) | (masks["latitude"] > 0)).astype(np.uint8)
    distance = cv2.distanceTransform(evidence, cv2.DIST_L2, 3)
    peaks = distance[(distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 1e-4) & (distance > 0)]
    stroke = float(np.clip(2.0 * np.median(peaks) if peaks.size else 2.0, 1.5, 8.0))
    close_size = int(np.clip(round(stroke * 2 + 3), 5, 11))
    if close_size % 2 == 0:
        close_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    closed = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    if count < 2:
        return evidence, np.zeros_like(evidence), stroke
    component_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = (labels == component_id).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return evidence, np.zeros_like(evidence), stroke
    contour = max(contours, key=cv2.contourArea)
    target = np.zeros_like(evidence)
    cv2.drawContours(target, [contour], -1, 1, thickness=cv2.FILLED)
    return evidence, target, stroke


def _evidence_envelope(evidence: np.ndarray, axis: np.ndarray, normal: np.ndarray, stroke: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    support = cv2.dilate(evidence, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    ys, xs = np.where(support > 0)
    points = np.column_stack([xs, ys]).astype(np.float32)
    scan, cross = _project(points, axis, normal)
    s_profile, left_t = _profile(points, scan, cross, mode="min", smooth=max(2.0, stroke * 0.75))
    _, right_t = _profile(points, scan, cross, mode="max", smooth=max(2.0, stroke * 0.75))
    h, w = evidence.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    pixel = np.column_stack([xx.ravel(), yy.ravel()])
    ps, pt = _project(pixel, axis, normal)
    left = np.interp(ps, s_profile, left_t)
    right = np.interp(ps, s_profile, right_t)
    target = ((ps >= s_profile[0]) & (ps <= s_profile[-1]) & (pt >= left) & (pt <= right)).reshape(h, w).astype(np.uint8)
    return target, s_profile, left_t, right_t


def _profile(points: np.ndarray, coord: np.ndarray, value: np.ndarray, *, mode: str = "mean", smooth: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Robust 1-D profile from contour samples, with short empty bins interpolated."""
    order = np.argsort(coord, kind="stable")
    x, y = coord[order], value[order]
    lo, hi = float(x.min()), float(x.max())
    bins = np.arange(lo, hi + 1.0, 1.0, dtype=np.float32)
    if len(bins) < 2:
        return np.asarray([lo, hi], np.float32), np.asarray([float(np.median(y))] * 2, np.float32)
    idx = np.clip(np.rint(x - lo).astype(int), 0, len(bins) - 1)
    if mode == "min":
        values = np.full(len(bins), np.inf, np.float32)
        np.minimum.at(values, idx, y)
        good = np.isfinite(values)
    elif mode == "max":
        values = np.full(len(bins), -np.inf, np.float32)
        np.maximum.at(values, idx, y)
        good = np.isfinite(values)
    else:
        sums = np.bincount(idx, weights=y, minlength=len(bins))
        counts = np.bincount(idx, minlength=len(bins))
        values = np.full(len(bins), np.nan, np.float32)
        good = counts > 0
        values[good] = sums[good] / counts[good]
    values = np.interp(np.arange(len(bins)), np.flatnonzero(good), values[good])
    if smooth > 0:
        values = gaussian_filter1d(values.astype(np.float64), sigma=smooth, mode="nearest")
    return bins, values.astype(np.float32)


def _interp_extrap(x: float | np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    values = np.asarray(x, np.float32)
    result = np.interp(values, xp, fp)
    left = values < xp[0]
    right = values > xp[-1]
    if np.any(left):
        slope = (fp[1] - fp[0]) / max(float(xp[1] - xp[0]), 1e-6)
        result[left] = fp[0] + (values[left] - xp[0]) * slope
    if np.any(right):
        slope = (fp[-1] - fp[-2]) / max(float(xp[-1] - xp[-2]), 1e-6)
        result[right] = fp[-1] + (values[right] - xp[-1]) * slope
    return result


def _line_by_cross(track: dict[str, Any], axis: np.ndarray, normal: np.ndarray, q: np.ndarray) -> np.ndarray:
    poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
    if len(poly) < 2:
        return np.zeros((len(q), 2), np.float32)
    s, t = _project(poly, axis, normal)
    order = np.argsort(t, kind="stable")
    t, s = t[order], s[order]
    unique, inverse = np.unique(np.round(t, 2), return_inverse=True)
    sums = np.bincount(inverse, weights=s)
    counts = np.bincount(inverse)
    vals = sums / np.maximum(counts, 1)
    return axis[None, :] * np.interp(q, unique, vals)[:, None] + normal[None, :] * q[:, None]


def _boundary_latitude(
    track: dict[str, Any], axis: np.ndarray, normal: np.ndarray,
    s_profile: np.ndarray, left_t: np.ndarray, right_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Trim a latitude to its two evidence-envelope intersections."""
    poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
    if len(poly) < 3:
        return None
    scan, cross = _project(poly, axis, normal)
    order = np.argsort(cross, kind="stable")
    scan, cross = scan[order], cross[order]
    left = np.interp(scan, s_profile, left_t)
    right = np.interp(scan, s_profile, right_t)
    li, ri = int(np.argmin(np.abs(cross - left))), int(np.argmin(np.abs(right - cross)))
    if ri - li < 2:
        return None
    s0, s1 = float(scan[li]), float(scan[ri])
    t0 = float(np.interp(s0, s_profile, left_t))
    t1 = float(np.interp(s1, s_profile, right_t))
    width = float(np.interp((s0 + s1) * 0.5, s_profile, right_t - left_t))
    if width <= 1 or (t1 - t0) < width * 0.55:
        return None
    trimmed_s = scan[li:ri + 1].copy()
    trimmed_t = cross[li:ri + 1].copy()
    trimmed_s[0], trimmed_t[0] = s0, t0
    trimmed_s[-1], trimmed_t[-1] = s1, t1
    unique_t, unique_idx = np.unique(np.round(trimmed_t, 2), return_index=True)
    if len(unique_t) < 3:
        return None
    return unique_t.astype(np.float32), trimmed_s[unique_idx].astype(np.float32), np.asarray([
        axis * s0 + normal * t0, axis * s1 + normal * t1,
    ], np.float32)


def _harmonic_residuals(anchors: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    residual = np.zeros((rows, cols, 2), np.float32)
    fixed = np.zeros((rows, cols), bool)
    for row, col, delta in anchors:
        r, c = int(row), int(col)
        if 0 <= r < rows and 0 <= c < cols:
            residual[r, c] = delta
            fixed[r, c] = True
    if not np.any(fixed):
        return residual
    for _ in range(260):
        before = residual.copy()
        residual[1:-1, 1:-1] = 0.25 * (
            residual[:-2, 1:-1] + residual[2:, 1:-1]
            + residual[1:-1, :-2] + residual[1:-1, 2:]
        )
        residual[fixed] = before[fixed]
    return residual


def _arc_table(polyline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(polyline, np.float32).reshape(-1, 2)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return points, np.concatenate([[0.0], np.cumsum(lengths)]).astype(np.float32)


def _closest_arc(polyline: np.ndarray, point: np.ndarray) -> tuple[float, float, np.ndarray]:
    points, arc = _arc_table(polyline)
    starts, delta = points[:-1], np.diff(points, axis=0)
    denom = np.maximum(np.sum(delta * delta, axis=1), 1e-8)
    fraction = np.clip(np.sum((np.asarray(point, np.float32) - starts) * delta, axis=1) / denom, 0.0, 1.0)
    projected = starts + fraction[:, None] * delta
    distances = np.linalg.norm(projected - point, axis=1)
    index = int(np.argmin(distances))
    return float(arc[index] + fraction[index] * (arc[index + 1] - arc[index])), float(distances[index]), projected[index]


def _sample_arc_interval(polyline: np.ndarray, start: float, end: float, count: int) -> np.ndarray:
    points, arc = _arc_table(polyline)
    targets = np.linspace(float(start), float(end), int(count), dtype=np.float32)
    return np.column_stack([np.interp(targets, arc, points[:, dim]) for dim in range(2)]).astype(np.float32)


def _arc_interval_sample_count(start: float, end: float, max_spacing: float = 0.5,
                               minimum_count: int = 9) -> int:
    if not math.isfinite(float(start)) or not math.isfinite(float(end)):
        raise ValueError("arc_interval_parameters_must_be_finite")
    if not math.isfinite(float(max_spacing)) or float(max_spacing) <= 0.0:
        raise ValueError("arc_interval_max_spacing_must_be_positive")
    return max(int(minimum_count), int(math.ceil(abs(float(end) - float(start)) /
                                                 float(max_spacing))) + 1)


def _merge_parameter_intervals(intervals: list[list[float]], tolerance: float = 1e-9) -> list[list[float]]:
    cleaned = []
    for interval in intervals:
        if len(interval) != 2:
            continue
        low, high = sorted((float(interval[0]), float(interval[1])))
        if not math.isfinite(low) or not math.isfinite(high) or high - low <= tolerance:
            continue
        cleaned.append([low, high])
    merged: list[list[float]] = []
    for low, high in sorted(cleaned):
        if merged and low <= merged[-1][1] + tolerance:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return merged


def _parameter_intervals_from_segments(segment_mask: np.ndarray,
                                       parameters: np.ndarray) -> list[list[float]]:
    mask = np.asarray(segment_mask, bool).reshape(-1)
    values = np.asarray(parameters, np.float64).reshape(-1)
    if len(values) != len(mask) + 1 or np.any(~np.isfinite(values)):
        return []
    return _merge_parameter_intervals([
        [float(values[index]), float(values[index + 1])]
        for index in np.flatnonzero(mask)
    ])


def _subtract_parameter_intervals(intervals: list[list[float]],
                                  subtractors: list[list[float]]) -> list[list[float]]:
    result: list[list[float]] = []
    removals = _merge_parameter_intervals(subtractors)
    for low, high in _merge_parameter_intervals(intervals):
        cursor = low
        for remove_low, remove_high in removals:
            if remove_high <= cursor + 1e-9:
                continue
            if remove_low >= high - 1e-9:
                break
            if remove_low > cursor + 1e-9:
                result.append([cursor, min(remove_low, high)])
            cursor = max(cursor, remove_high)
            if cursor >= high - 1e-9:
                break
        if cursor < high - 1e-9:
            result.append([cursor, high])
    return result


def _curve_arc_length_between_u(polyline: np.ndarray, parameters: np.ndarray,
                                u0: float, u1: float,
                                max_spacing: float = 0.5) -> dict[str, Any]:
    points = np.asarray(polyline, np.float64).reshape(-1, 2)
    values = np.asarray(parameters, np.float64).reshape(-1)
    if (len(points) < 2 or len(points) != len(values) or np.any(~np.isfinite(points)) or
            np.any(~np.isfinite(values)) or np.any(np.diff(values) <= 0.0) or
            not math.isfinite(float(max_spacing)) or float(max_spacing) <= 0.0):
        return {"ok": False, "reason": "candidate_curve_parameterization_invalid"}
    low, high = sorted((float(u0), float(u1)))
    low = max(low, float(values[0]))
    high = min(high, float(values[-1]))
    if high <= low + 1e-12:
        return {"ok": True, "arc_length_px": 0.0, "sample_count": 1,
                "max_sample_spacing_px": 0.0}
    total = 0.0
    sample_count = 1
    realized_spacing = 0.0
    for index in range(len(values) - 1):
        segment_low = max(low, float(values[index]))
        segment_high = min(high, float(values[index + 1]))
        if segment_high <= segment_low + 1e-12:
            continue
        denominator = float(values[index + 1] - values[index])
        start_fraction = (segment_low - float(values[index])) / denominator
        end_fraction = (segment_high - float(values[index])) / denominator
        start_point = points[index] + start_fraction * (points[index + 1] - points[index])
        end_point = points[index] + end_fraction * (points[index + 1] - points[index])
        length = float(np.linalg.norm(end_point - start_point))
        subdivisions = max(1, int(math.ceil(length / float(max_spacing))))
        total += length
        sample_count += subdivisions
        realized_spacing = max(realized_spacing, length / subdivisions)
    return {"ok": True, "arc_length_px": float(total), "sample_count": int(sample_count),
            "max_sample_spacing_px": float(realized_spacing)}


def _measure_post_fit_latitude_completeness(
    track: dict[str, Any], audited_intervals_u: list[list[float]],
    fit_intervals_u: list[list[float]], *, left_join_u: float,
    right_join_u: float, stroke: float,
) -> dict[str, Any]:
    polyline = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
    parameters = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
    audited = _merge_parameter_intervals(audited_intervals_u)
    fitted = _merge_parameter_intervals(fit_intervals_u)
    if not audited:
        return {"ok": False, "reason": "audited_observation_coverage_missing"}
    if (len(polyline) < 2 or len(polyline) != len(parameters) or
            np.any(np.diff(parameters) <= 0.0) or np.any(~np.isfinite(parameters))):
        return {"ok": False, "reason": "final_candidate_parameterization_invalid"}
    domain_low, domain_high = float(parameters[0]), float(parameters[-1])
    observed_low = float(audited[0][0])
    observed_high = float(audited[-1][1])
    external_ranges = {
        "left": ([domain_low, observed_low] if observed_low > domain_low else []),
        "right": ([observed_high, domain_high] if observed_high < domain_high else []),
    }
    internal_ranges = [[float(first[1]), float(second[0])]
                       for first, second in zip(audited, audited[1:])
                       if float(second[0]) > float(first[1]) + 1e-9]
    reconstruction_ranges = _subtract_parameter_intervals(audited, fitted)
    terminal_reconstruction = {
        "left": [[low, min(high, float(left_join_u))]
                 for low, high in reconstruction_ranges
                 if low < float(left_join_u) - 1e-9 and min(high, float(left_join_u)) > low + 1e-9],
        "right": [[max(low, float(right_join_u)), high]
                  for low, high in reconstruction_ranges
                  if high > float(right_join_u) + 1e-9 and high > max(low, float(right_join_u)) + 1e-9],
    }
    other_reconstruction = _subtract_parameter_intervals(
        reconstruction_ranges,
        [[domain_low, float(left_join_u)], [float(right_join_u), domain_high]],
    )

    def measure_ranges(ranges: list[list[float]], spacing: float) -> dict[str, Any]:
        intervals = [_curve_arc_length_between_u(polyline, parameters, low, high, spacing)
                     for low, high in ranges]
        failed = next((item for item in intervals if not item.get("ok")), None)
        if failed:
            return failed
        return {"ok": True,
                "intervals": [{"u_range": [float(low), float(high)], **measurement}
                              for (low, high), measurement in zip(ranges, intervals)],
                "total_length_px": float(sum(item["arc_length_px"] for item in intervals)),
                "max_interval_length_px": float(max((item["arc_length_px"] for item in intervals), default=0.0)),
                "sample_count": int(sum(item["sample_count"] for item in intervals)),
                "max_sample_spacing_px": float(max((item["max_sample_spacing_px"] for item in intervals), default=0.0))}

    def converged_measure(ranges: list[list[float]]) -> dict[str, Any]:
        coarse = measure_ranges(ranges, 0.5)
        fine = measure_ranges(ranges, 0.25)
        if not coarse.get("ok") or not fine.get("ok"):
            return {"ok": False, "coarse": coarse, "fine": fine}
        delta = abs(float(coarse["total_length_px"]) - float(fine["total_length_px"]))
        scale = max(float(coarse["total_length_px"]), float(fine["total_length_px"]), 1e-9)
        return {"ok": True, "coarse": coarse, "fine": fine, "change_fraction": float(delta / scale),
                "converged": bool(delta <= 0.05 * scale + 1e-9)}

    external = {side: converged_measure([interval] if interval else [])
                for side, interval in external_ranges.items()}
    internal = [converged_measure([interval]) for interval in internal_ranges]
    reconstruction = {side: converged_measure(ranges)
                      for side, ranges in terminal_reconstruction.items()}
    other_reconstruction_measure = converged_measure(other_reconstruction)
    all_measurements = [*external.values(), *internal, *reconstruction.values(), other_reconstruction_measure]
    converged = all(item.get("ok") and item.get("converged", False) for item in all_measurements)
    external_lengths = {
        side: float(value.get("fine", {}).get("total_length_px", 0.0))
        for side, value in external.items()
    }
    internal_lengths = [float(value.get("fine", {}).get("total_length_px", 0.0))
                        for value in internal]
    return {
        "ok": bool(converged),
        "reason": None if converged else "post_fit_arc_measurement_not_converged",
        "measurement": "final_saved_candidate_polyline_in_actual_U_domain",
        "sample_spacing_px_max": 0.5,
        "refinement_sample_spacing_px": 0.25,
        "audited_observation_support_intervals_u": audited,
        "fit_support_intervals_u": fitted,
        "terminal_reconstruction_ranges_u": terminal_reconstruction,
        "terminal_reconstruction_length_px": {
            side: float(value.get("fine", {}).get("total_length_px", 0.0))
            for side, value in reconstruction.items()
        },
        "other_reconstruction_length_px": float(
            other_reconstruction_measure.get("fine", {}).get("total_length_px", 0.0)),
        "internal_missing_ranges_u": internal_ranges,
        "internal_missing_length_px_by_interval": internal_lengths,
        "external_missing_length_px_by_side": external_lengths,
        "maximum_internal_missing_length_px": float(max(internal_lengths, default=0.0)),
        "maximum_external_missing_length_px": float(max(external_lengths.values(), default=0.0)),
        "stroke_width_px": float(stroke),
        "long_exterior_limit_px": float(6.0 * float(stroke)),
        "external_measurements": external,
        "internal_measurements": internal,
        "terminal_reconstruction_measurements": reconstruction,
        "other_reconstruction_measurement": other_reconstruction_measure,
    }


def _hermite_segment(t: np.ndarray, p0: np.ndarray, p1: np.ndarray,
                     m0: np.ndarray, m1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(t, np.float64).reshape(-1, 1)
    t2, t3 = values * values, values * values * values
    h00, h10 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + values
    h01, h11 = -2 * t3 + 3 * t2, t3 - t2
    d00, d10 = 6 * t2 - 6 * values, 3 * t2 - 4 * values + 1
    d01, d11 = -6 * t2 + 6 * values, 3 * t2 - 2 * values
    dd00, dd10 = 12 * values - 6, 6 * values - 4
    dd01, dd11 = -12 * values + 6, 6 * values - 2
    p0, p1, m0, m1 = (np.asarray(value, np.float64).reshape(1, 2) for value in (p0, p1, m0, m1))
    points = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
    first = d00 * p0 + d10 * m0 + d01 * p1 + d11 * m1
    second = dd00 * p0 + dd10 * m0 + dd01 * p1 + dd11 * m1
    return points, first, second


def _confidence_at_parameters(source_u: np.ndarray, source_confidence: np.ndarray,
                              target_u: np.ndarray, inferred_confidence: float = 0.65) -> np.ndarray:
    source_u = np.asarray(source_u, np.float64).reshape(-1)
    source_confidence = np.asarray(source_confidence, np.float64).reshape(-1)
    target_u = np.asarray(target_u, np.float64).reshape(-1)
    if len(source_u) != len(source_confidence) or np.any(np.diff(source_u) <= 0.0):
        raise ValueError("confidence parameters must be aligned and strictly increasing")
    result = np.full(len(target_u), float(inferred_confidence), np.float64)
    for index, value in enumerate(target_u):
        source_index = int(np.argmin(np.abs(source_u - value)))
        if abs(float(source_u[source_index]) - float(value)) <= 1e-7:
            result[index] = source_confidence[source_index]
    return result.astype(np.float32)


def _project_points_to_parameterized_polyline(
    points: np.ndarray, polyline: np.ndarray, parameter_values: np.ndarray, stroke: float,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Project ordered samples using physical arc neighborhoods, not segment ids."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    polyline = np.asarray(polyline, np.float64).reshape(-1, 2)
    parameter_values = np.asarray(parameter_values, np.float64).reshape(-1)
    if (len(points) == 0 or len(polyline) < 2 or len(parameter_values) != len(polyline)
            or not np.all(np.isfinite(points)) or not np.all(np.isfinite(polyline))
            or not np.all(np.isfinite(parameter_values))
            or np.any(np.diff(parameter_values) <= 0.0)):
        return None, {"ok": False, "reason": "invalid_projection_input"}

    starts = polyline[:-1]
    deltas = np.diff(polyline, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    keep = lengths > 1e-9
    if not np.any(keep):
        return None, {"ok": False, "reason": "degenerate_projection_curve"}
    starts, deltas, lengths = starts[keep], deltas[keep], lengths[keep]
    original_indices = np.flatnonzero(keep)
    denom = lengths * lengths
    arc_starts = np.concatenate(([0.0], np.cumsum(lengths[:-1])))
    tie_tolerance = max(0.1, 0.05 * float(stroke))
    local_span = max(float(stroke), 1e-6)
    candidate_rows: list[list[tuple[float, float, float]]] = []

    for point in points:
        fractions = np.clip(np.sum((point - starts) * deltas, axis=1) / denom, 0.0, 1.0)
        feet = starts + fractions[:, None] * deltas
        distances = np.linalg.norm(feet - point[None, :], axis=1)
        eligible = np.flatnonzero(distances <= float(np.min(distances)) + tie_tolerance + 1e-12)
        arcs = arc_starts[eligible] + fractions[eligible] * lengths[eligible]
        order = np.argsort(arcs, kind="stable")
        groups: list[list[int]] = []
        previous_arc = None
        for sorted_index in order:
            index = int(eligible[sorted_index])
            arc_value = float(arc_starts[index] + fractions[index] * lengths[index])
            if groups and previous_arc is not None:
                if arc_value - previous_arc <= local_span + 1e-9:
                    groups[-1].append(index)
                    previous_arc = arc_value
                    continue
            groups.append([index])
            previous_arc = arc_value
        row: list[tuple[float, float, float]] = []
        for group in groups:
            best_index = min(group, key=lambda index: (float(distances[index]), int(original_indices[index])))
            arc_value = float(arc_starts[best_index] + fractions[best_index] * lengths[best_index])
            segment = int(original_indices[best_index])
            u_value = float(parameter_values[segment] * (1.0 - fractions[best_index])
                            + parameter_values[segment + 1] * fractions[best_index])
            row.append((arc_value, float(distances[best_index]), u_value))
        candidate_rows.append(sorted(row, key=lambda item: item[0]))

    # Keep the two best monotone paths per local foot. This lets neighboring
    # source samples disambiguate a branch without allowing curve tessellation
    # to create artificial alternatives.
    states: list[list[tuple[float, tuple[int, ...]]]] = [
        [(distance, (index,))] for index, (_, distance, _) in enumerate(candidate_rows[0])
    ]
    if not states:
        return None, {"ok": False, "reason": "projection_has_no_local_foot"}
    for row_index in range(1, len(candidate_rows)):
        previous_row = candidate_rows[row_index - 1]
        current_row = candidate_rows[row_index]
        next_states: list[list[tuple[float, tuple[int, ...]]]] = []
        for current_index, (current_arc, current_distance, _) in enumerate(current_row):
            options: list[tuple[float, tuple[int, ...]]] = []
            for previous_index, prior_states in enumerate(states):
                if previous_row[previous_index][0] > current_arc + 1e-8:
                    continue
                options.extend((score + current_distance, path + (current_index,))
                               for score, path in prior_states)
            options.sort(key=lambda item: (item[0], item[1]))
            next_states.append(options[:2])
        states = next_states
        if not any(states):
            return None, {"ok": False, "reason": "projection_has_no_monotone_path"}

    ranked = sorted((state for row in states for state in row), key=lambda item: (item[0], item[1]))
    if not ranked:
        return None, {"ok": False, "reason": "projection_has_no_monotone_path"}
    best_score, best_path = ranked[0]
    ambiguous = False
    second_score = None
    for score, path in ranked[1:]:
        if len(path) != len(best_path):
            continue
        split = any(abs(candidate_rows[index][path[index]][0]
                        - candidate_rows[index][best_path[index]][0]) > local_span
                    for index in range(len(path)))
        if split:
            second_score = float(score)
            ambiguous = (score - best_score) / max(1, len(points)) <= tie_tolerance
            break
    if ambiguous:
        return None, {
            "ok": False, "reason": "projection_has_distinct_monotone_branches",
            "best_mean_distance_px": float(best_score / len(points)),
            "second_mean_distance_px": float(second_score / len(points)),
        }
    mapped = np.asarray([candidate_rows[index][choice][2] for index, choice in enumerate(best_path)], np.float64)
    nearest = np.asarray([candidate_rows[index][choice][1] for index, choice in enumerate(best_path)], np.float64)
    return mapped, {
        "ok": True, "method": "monotone_physical_arc_projection",
        "ambiguous_count": 0, "max_nearest_distance_px": float(np.max(nearest)),
        "mean_distance_px": float(best_score / len(points)),
        "tie_tolerance_px": float(tie_tolerance), "local_arc_span_px": float(local_span),
    }


def _fit_whole_line_trend_reference(
    source_track: dict[str, Any], latitude_mask: np.ndarray,
    axis: np.ndarray, normal: np.ndarray, stroke: float,
    column_u: np.ndarray, column_t: np.ndarray,
    left_join_u: float, right_join_u: float,
    parameterized_core_track: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit a sparse whole-line reference; extrapolation is deliberately separate."""
    points = np.asarray(source_track.get("polyline", []), np.float64).reshape(-1, 2)
    confidence = np.asarray(source_track.get("point_confidence", []), np.float64).reshape(-1)
    if len(confidence) != len(points):
        confidence = np.ones(len(points), np.float64)
    if len(points) < 5 or not np.isfinite(stroke) or stroke <= 0:
        return {"ok": False, "reason": "whole_line_source_too_short"}

    point_supported = np.asarray([
        _point_supported(latitude_mask, point, max(1.5, float(stroke) * 0.55))
        for point in points
    ], bool)
    eligible = (confidence >= 0.9) & point_supported
    scan_bins = [int(value) for value in source_track.get("scan_bins", [])]
    has_bins = len(scan_bins) == len(points)
    inferred_pairs = {
        tuple(sorted((int(pair[0]), int(pair[1]))))
        for pair in source_track.get("inferred_gaps", []) if len(pair) == 2
    }
    point_tolerance = max(1.5, float(stroke) * 0.55)
    distance_to_color = distance_transform_edt(np.asarray(latitude_mask) == 0)
    step_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    adjacent = [
        float(step_lengths[index]) for index in range(len(step_lengths))
        if eligible[index] and eligible[index + 1]
        and (not has_bins or abs(scan_bins[index + 1] - scan_bins[index]) == 1)
    ]
    expected_step = float(np.median(adjacent)) if adjacent else max(float(stroke), 1.0)
    max_step = max(float(stroke) * 2.0, expected_step * 2.5)
    reliable_segments = np.zeros(max(0, len(points) - 1), bool)
    segment_fit_weights = np.zeros(max(0, len(points) - 1), np.float64)
    segment_diagnostics = []
    for index, length in enumerate(step_lengths):
        bin_delta = abs(scan_bins[index + 1] - scan_bins[index]) if has_bins else 1
        source_gap = has_bins and tuple(sorted((scan_bins[index], scan_bins[index + 1]))) in inferred_pairs
        path_support = (_sampled_scan_path_color_support(
            distance_to_color, points, scan_bins, index, point_tolerance
        ) if has_bins else _sampled_segment_color_support(
            distance_to_color, points[index], points[index + 1], point_tolerance
        ))
        within_step = float(length) <= max_step
        direct_path = bool(
            not source_gap and bin_delta == 1 and eligible[index] and eligible[index + 1]
            and within_step and path_support["supported"]
        )
        recovered_path = bool(
            has_bins and 1 <= bin_delta <= 2 and
            confidence[index] >= 0.9 and confidence[index + 1] >= 0.9 and
            within_step and (path_support["supported"] or path_support["weakly_supported"])
        )
        reliable_segments[index] = direct_path or recovered_path
        if direct_path:
            segment_fit_weights[index] = 1.0
            state = "direct_color_supported_path"
            reason = "consecutive_scan_bins_and_continuous_color_path"
        elif recovered_path:
            segment_fit_weights[index] = 0.65
            state = "image_supported_short_connection"
            reason = ("one_scan_bin_skipped_or_endpoint_sample_weak_but_color_path_continuous"
                      if path_support["supported"] else
                      "weak_color_dropout_within_one_stroke_kept_as_inferred_path")
        else:
            state = "inferred_or_rejected"
            reason = "long_scan_gap_or_color_path_not_continuous_or_step_too_long"
        segment_diagnostics.append({
            "index": index,
            "state": state,
            "length_px": float(length), "scan_bin_delta": int(bin_delta),
            "source_gap_declared": bool(source_gap), "reason": reason,
            "color_path_support": path_support,
        })
    reliable = np.zeros(len(points), bool)
    segment_arc_weight = np.zeros(max(0, len(points) - 1), np.float64)
    if len(reliable_segments):
        reliable[:-1] |= reliable_segments
        reliable[1:] |= reliable_segments
        segment_arc_weight[reliable_segments] = step_lengths[reliable_segments]
    # Point evidence and path-link evidence are separate: a colored, assigned
    # endpoint remains a fit observation even when its adjacent link is not
    # trustworthy. It does not extend the audited continuous coverage interval.
    point_only = eligible & ~reliable
    reliable |= eligible
    if np.count_nonzero(reliable) < 5:
        return {"ok": False, "reason": "whole_line_reliable_support_insufficient",
                "reliable_point_count": int(np.count_nonzero(reliable)),
                "source_segments": segment_diagnostics}

    t_all = points @ np.asarray(normal, np.float64)
    s_all = points @ np.asarray(axis, np.float64)
    arc_weight_all = np.zeros(len(points), np.float64)
    if len(points) > 1:
        weighted_segment_arc = segment_arc_weight * segment_fit_weights
        arc_weight_all[:-1] += 0.5 * weighted_segment_arc
        arc_weight_all[1:] += 0.5 * weighted_segment_arc
    isolated_point_weight = max(0.5 * expected_step, 0.5 * float(stroke))
    arc_weight_all[point_only] = isolated_point_weight * np.maximum(confidence[point_only], 0.1)
    source_indices = np.flatnonzero(reliable)
    path_t = t_all[source_indices]
    path_delta = np.diff(path_t)
    nonzero_delta = path_delta[np.abs(path_delta) > 0.02]
    path_direction = float(np.sign(np.median(nonzero_delta))) if len(nonzero_delta) else 0.0
    backtrack_px = float(np.sum(np.maximum(-path_direction * path_delta, 0.0))) if path_direction else float("inf")
    if path_direction == 0.0 or backtrack_px > max(0.5 * float(stroke), 0.5):
        return {"ok": False, "reason": "whole_line_source_path_not_single_valued",
                "reliable_point_count": int(len(source_indices)),
                "normal_coordinate_backtrack_px": backtrack_px}
    order = source_indices[np.argsort(t_all[source_indices], kind="stable")]

    # Collapse only effectively identical normal coordinates; keep every source index.
    groups: list[list[int]] = []
    for index in order.tolist():
        if groups and float(t_all[index] - t_all[groups[-1][-1]]) <= 0.02:
            groups[-1].append(index)
        else:
            groups.append([index])
    group_t, group_s, group_w, group_ids = [], [], [], []
    for group in groups:
        weights = arc_weight_all[group] * np.maximum(confidence[group], 0.1)
        if float(np.sum(weights)) <= 1e-9:
            weights = np.maximum(confidence[group], 0.1)
        group_t.append(float(np.average(t_all[group], weights=weights)))
        group_s.append(float(np.average(s_all[group], weights=weights)))
        group_w.append(float(np.sum(weights)))
        group_ids.append(group)
    t = np.asarray(group_t, np.float64)
    s = np.asarray(group_s, np.float64)
    arc_weights = np.asarray(group_w, np.float64)
    if len(t) < 5 or np.any(np.diff(t) <= 1e-5) or float(np.ptp(t)) <= float(stroke):
        return {"ok": False, "reason": "whole_line_parameter_domain_invalid",
                "unique_support_count": int(len(t)), "source_segments": segment_diagnostics}

    columns_u = np.asarray(column_u, np.float64).reshape(-1)
    columns_t = np.asarray(column_t, np.float64).reshape(-1)
    if (len(columns_u) != len(columns_t) or len(columns_u) < 3 or
            np.any(~np.isfinite(columns_u)) or np.any(~np.isfinite(columns_t)) or
            np.any(np.diff(columns_u) <= 0)):
        return {"ok": False, "reason": "whole_line_column_mapping_invalid"}

    # A bottle shoulder may make the projection of ordered meridians onto one
    # image axis locally non-monotone. Use the frozen row's actual U curve to
    # assign each observation to its same-identity parameter position instead
    # of rejecting a valid chart or sorting the projected columns.
    parameter_projection = {"method": "normal_coordinate_fallback", "ambiguous_count": 0}
    source_u_all = None
    stored_source_u = np.asarray(source_track.get("parameter_values", []), np.float64).reshape(-1)
    if (len(stored_source_u) == len(points) and np.all(np.isfinite(stored_source_u)) and
            np.all(np.diff(stored_source_u) > 0.0)):
        source_u_all = stored_source_u
        parameter_projection = {
            "method": "recovered_track_normal_coordinate_mapping",
            "ambiguous_count": 0,
        }
    if source_u_all is None and parameterized_core_track is not None:
        core_poly = np.asarray(parameterized_core_track.get("polyline", []), np.float64).reshape(-1, 2)
        core_u = np.asarray(parameterized_core_track.get("parameter_values", []), np.float64).reshape(-1)
        if len(core_poly) >= 2 and len(core_poly) == len(core_u) and np.all(np.diff(core_u) > 0):
            mapped, projection_diag = _project_points_to_parameterized_polyline(
                points, core_poly, core_u, float(stroke),
            )
            if mapped is None:
                return {"ok": False, "reason": "whole_line_core_parameter_projection_ambiguous",
                        "ambiguous_source_point_count": int(projection_diag.get("ambiguous_count", 1)),
                        "parameter_projection": projection_diag}
            source_u_all = np.asarray(mapped, np.float64)
            parameter_projection = {
                **projection_diag,
            }
        else:
            return {"ok": False, "reason": "whole_line_frozen_row_parameterization_invalid"}

    if source_u_all is None:
        column_order = np.argsort(columns_t, kind="stable")
        sorted_column_t = columns_t[column_order]
        if np.any(np.diff(sorted_column_t) <= 1e-5):
            return {"ok": False, "reason": "whole_line_column_projection_ambiguous",
                    "column_t": columns_t.tolist()}
        sorted_column_u = columns_u[column_order]
        source_u_all = np.interp(t_all, sorted_column_t, sorted_column_u)
        parameter_projection = {"method": "normal_coordinate_fallback", "ambiguous_count": 0}
    group_u = np.asarray([
        float(np.average(source_u_all[group], weights=np.maximum(arc_weight_all[group], 1e-6)))
        for group in group_ids
    ], np.float64)

    t_origin = float(t[0])
    t_span = float(t[-1] - t[0])
    s_origin = float(np.average(s, weights=np.maximum(arc_weights, 1e-6)))
    x = (t - t_origin) / t_span
    y = (s - s_origin) / float(stroke)
    base_weights = arc_weights / max(float(np.sum(arc_weights)), 1e-12)

    def fit_sparse(values: np.ndarray, retained: np.ndarray, control_count: int, lam: float):
        selected = np.flatnonzero(retained)
        if len(selected) < max(5, control_count):
            raise ValueError("whole_line_fit_support_insufficient_for_control_net")
        internal = np.linspace(0.0, 1.0, control_count - 2, dtype=np.float64)[1:-1]
        knots = np.concatenate((np.zeros(4), internal, np.ones(4)))
        basis = BSpline(knots, np.eye(control_count, dtype=np.float64), 3, axis=0)
        design = np.asarray(basis(x[selected]), np.float64)
        q, q_weight = np.polynomial.legendre.leggauss(max(48, control_count * 8))
        q = 0.5 * (q + 1.0)
        q_weight = 0.5 * q_weight
        second_design = np.asarray(basis.derivative(2)(q), np.float64)
        # L^2 integral(kappa^2 ds) is dimensionless. In normalized (x, y)
        # coordinates this contributes (stroke / t_span)^2 times the
        # second-derivative Gram matrix in the low-slope graph approximation.
        penalty_scale = (float(stroke) / max(float(t_span), 1e-12)) ** 2
        penalty = penalty_scale * (second_design.T @ (q_weight[:, None] * second_design))
        fit_weights = np.maximum(np.asarray(values, np.float64)[selected], 1e-12)
        normal_matrix = design.T @ (fit_weights[:, None] * design) + float(lam) * penalty
        normal_rhs = design.T @ (fit_weights * y[selected])
        normal_matrix += np.eye(control_count, dtype=np.float64) * 1e-12
        coefficients = np.linalg.solve(normal_matrix, normal_rhs)
        return BSpline(knots, coefficients, 3, extrapolate=False)

    try:
        # Coarse whole-line fit identifies sparse terminal kinks without using
        # the old endpoint-local tangent or an extrapolated spline polynomial.
        screening = fit_sparse(base_weights, np.ones(len(t), bool),
                               WHOLE_LATITUDE_TREND_SCREEN_CONTROL_POINTS,
                               WHOLE_LATITUDE_TREND_SCREEN_LAMBDA)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {"ok": False, "reason": "whole_line_screening_fit_failed", "detail": str(exc)}
    # Screen in fixed physical steps so the same path gets the same decision
    # regardless of how densely its source polyline was sampled.
    screen_t = np.arange(float(t[0]), float(t[-1]), 0.5, dtype=np.float64)
    if not len(screen_t) or float(t[-1]) - float(screen_t[-1]) > 1e-8:
        screen_t = np.append(screen_t, float(t[-1]))
    screen_x = (screen_t - t_origin) / t_span
    observed_s = np.interp(screen_t, t, s)
    fitted_s = s_origin + float(stroke) * np.asarray(screening(screen_x), np.float64)
    screen_residual_px = observed_s - fitted_s
    screen_slope = (float(stroke) / t_span) * screening.derivative()(screen_x)
    normal_residual_px = np.abs(screen_residual_px) / np.sqrt(1.0 + screen_slope * screen_slope)
    screen_u = np.interp(screen_t, t, group_u)
    terminal_screen = (screen_u <= float(left_join_u) + 1e-9) | (screen_u >= float(right_join_u) - 1e-9)
    terminal = (group_u <= float(left_join_u) + 1e-9) | (group_u >= float(right_join_u) - 1e-9)
    source_terminal = (source_u_all <= float(left_join_u) + 1e-9) | (source_u_all >= float(right_join_u) - 1e-9)
    group_screen_residual = (s - (s_origin + float(stroke) * screening(x))) / np.sqrt(
        1.0 + ((float(stroke) / t_span) * screening.derivative()(x)) ** 2
    )
    outlier_candidates = terminal & (np.abs(group_screen_residual) > 2.0 * float(stroke))

    # A coherent run with one-sided residuals remains real curvature. Only a
    # short, abruptly bounded terminal kink is excluded from the reference.
    excluded_groups = np.zeros(len(t), bool)
    candidate_indices = np.flatnonzero(terminal_screen & (normal_residual_px > 2.0 * float(stroke)))
    runs: list[list[int]] = []
    for index in candidate_indices.tolist():
        if not runs or index > runs[-1][-1] + 1:
            runs.append([index])
        else:
            runs[-1].append(index)
    run_decisions = []
    screen_step_arc = np.hypot(np.diff(screen_t), np.diff(observed_s))
    screen_arc = np.concatenate(([0.0], np.cumsum(screen_step_arc)))
    for run in runs:
        signs = np.sign(screen_residual_px[run])
        sign_changes = int(np.count_nonzero(signs[1:] != signs[:-1])) if len(signs) > 1 else 0
        boundary_jumps = []
        if run[0] > 0:
            boundary_jumps.append(abs(float(screen_residual_px[run[0]] - screen_residual_px[run[0] - 1])))
        if run[-1] + 1 < len(screen_residual_px):
            boundary_jumps.append(abs(float(screen_residual_px[run[-1]] - screen_residual_px[run[-1] + 1])))
        abrupt_boundary = bool(boundary_jumps and max(boundary_jumps) > max(0.75 * float(stroke), 1.0))
        touches_support_end = run[0] == 0 or run[-1] == len(screen_t) - 1
        run_start_t = max(float(t[0]), float(screen_t[run[0]]) - 0.25)
        run_end_t = min(float(t[-1]), float(screen_t[run[-1]]) + 0.25)
        run_length_px = float(screen_arc[run[-1]] - screen_arc[run[0]])
        if run[-1] + 1 < len(screen_t):
            run_length_px += float(screen_arc[run[-1] + 1] - screen_arc[run[-1]]) * 0.5
        if run[0] > 0:
            run_length_px += float(screen_arc[run[0]] - screen_arc[run[0] - 1]) * 0.5
        screen_arc_endpoint_tolerance = 0.25  # Half the fixed 0.5 px screen-sample interval.
        sparse_kink = run_length_px <= 6.0 * float(stroke) + screen_arc_endpoint_tolerance and (
            sign_changes >= 2 or abrupt_boundary or touches_support_end
        )
        source_window = max(2.0 * float(stroke), run_length_px)
        source_near_run = np.flatnonzero(
            (t_all >= run_start_t - source_window) &
            (t_all <= run_end_t + source_window)
        )
        coherent_color_segments = 0
        if len(source_near_run) >= 3:
            ordered_source = np.sort(source_near_run)
            for first_source, second_source in zip(ordered_source[:-1], ordered_source[1:]):
                if (second_source == first_source + 1 and
                        reliable_segments[int(first_source)] and
                        t_all[first_source] <= run_end_t + source_window and
                        t_all[second_source] >= run_start_t - source_window):
                    coherent_color_segments += 1
        terminal_color_run = bool(
            touches_support_end and len(source_near_run) >= 3 and
            coherent_color_segments >= 2
        )
        if terminal_color_run:
            sparse_kink = False
        if sparse_kink:
            excluded_groups |= (t >= run_start_t) & (t <= run_end_t) & terminal
        run_decisions.append({
            "screen_sample_indices": run, "sample_step_px": 0.5,
            "normal_coordinate_range_px": [run_start_t, run_end_t],
            "physical_arc_length_px": run_length_px,
            "arc_length_sampling_tolerance_px": screen_arc_endpoint_tolerance,
            "sign_changes": sign_changes,
            "boundary_residual_jump_px": max(boundary_jumps) if boundary_jumps else None,
            "abrupt_boundary": abrupt_boundary, "touches_support_end": touches_support_end,
            "screen_residuals_px": [float(screen_residual_px[index]) for index in run],
            "nearby_source_point_count": int(len(source_near_run)),
            "continuous_color_supported_segment_count": int(coherent_color_segments),
            "preserved_terminal_color_run": terminal_color_run,
            "decision": "excluded_terminal_outlier" if sparse_kink else "retained_coherent_deviation",
        })

    retained = ~excluded_groups
    robust_weights = base_weights.copy()
    spline = None
    try:
        for iteration in range(8):
            spline = fit_sparse(robust_weights, retained, WHOLE_LATITUDE_TREND_CONTROL_POINTS,
                                WHOLE_LATITUDE_TREND_LAMBDA)
            residual = (y - spline(x)) * float(stroke)
            slope = (float(stroke) / t_span) * spline.derivative()(x)
            normal_residual_strokes = np.abs(residual) / np.sqrt(1.0 + slope * slope) / float(stroke)
            values = residual[retained]
            huber = np.minimum(1.0, 1.5 / np.maximum(normal_residual_strokes, 1e-9))
            updated_weights = base_weights * huber
            updated_weights /= max(float(np.sum(updated_weights)), 1e-12)
            if np.max(np.abs(updated_weights - robust_weights)) <= 1e-5:
                robust_weights = updated_weights
                break
            robust_weights = updated_weights
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {"ok": False, "reason": "whole_line_robust_fit_failed", "detail": str(exc),
                "excluded_group_count": int(np.count_nonzero(excluded_groups))}
    if spline is None:
        return {"ok": False, "reason": "whole_line_robust_fit_missing"}

    def evaluate_s(query_t: np.ndarray | float) -> np.ndarray:
        query = np.asarray(query_t, np.float64)
        if np.any(query < t[0] - 1e-8) or np.any(query > t[-1] + 1e-8):
            raise ValueError("whole_line_reference_evaluation_outside_observed_support")
        query_x = np.clip((query - t_origin) / t_span, 0.0, 1.0)
        return s_origin + float(stroke) * np.asarray(spline(query_x), np.float64)

    def derivative_s(query_t: np.ndarray | float, order: int = 1) -> np.ndarray:
        query = np.asarray(query_t, np.float64)
        if np.any(query < t[0] - 1e-8) or np.any(query > t[-1] + 1e-8):
            raise ValueError("whole_line_reference_derivative_outside_observed_support")
        query_x = np.clip((query - t_origin) / t_span, 0.0, 1.0)
        return (float(stroke) / (t_span ** int(order))) * np.asarray(spline.derivative(order)(query_x), np.float64)

    def curvature(query_t: np.ndarray | float) -> np.ndarray:
        slope = derivative_s(query_t, 1)
        second = derivative_s(query_t, 2)
        return second / np.power(1.0 + slope * slope, 1.5)

    excluded_group_source = {source_index for group_index in np.flatnonzero(excluded_groups)
                             for source_index in group_ids[int(group_index)]}
    excluded_source = sorted(excluded_group_source)
    retained_source = sorted({source_index for group_index in np.flatnonzero(retained)
                              for source_index in group_ids[int(group_index)]})
    source_candidate_set = {source_index for group_index in np.flatnonzero(outlier_candidates)
                            for source_index in group_ids[int(group_index)]}
    retained_segment_mask = reliable_segments.copy()
    for source_index in excluded_source:
        if 0 <= source_index < len(retained_segment_mask):
            retained_segment_mask[source_index] = False
        if 0 < source_index <= len(retained_segment_mask):
            retained_segment_mask[source_index - 1] = False
    audited_observation_support_intervals_u = _parameter_intervals_from_segments(
        reliable_segments, source_u_all
    )
    fit_support_intervals_u = _parameter_intervals_from_segments(
        retained_segment_mask, source_u_all
    )
    support_intervals_t: list[list[float]] = []
    raw_support_intervals_t: list[list[float]] = []
    for index in np.flatnonzero(retained_segment_mask):
        low, high = sorted((float(t_all[index]), float(t_all[index + 1])))
        if high - low <= 1e-8:
            continue
        raw_support_intervals_t.append([low, high])
    for low, high in sorted(raw_support_intervals_t):
        if support_intervals_t and low <= support_intervals_t[-1][1] + max(0.1, float(stroke) * 0.05):
            support_intervals_t[-1][1] = max(support_intervals_t[-1][1], high)
        else:
            support_intervals_t.append([low, high])
    support_arc_length = float(np.sum(step_lengths[retained_segment_mask]))
    if not support_intervals_t or support_arc_length <= 1e-8:
        return {"ok": False, "reason": "whole_line_reliable_support_intervals_empty",
                "excluded_source_indices": excluded_source}
    internal_support_gaps = []
    for (_, previous_high), (next_low, _) in zip(support_intervals_t, support_intervals_t[1:]):
        if next_low <= previous_high + 1e-8:
            continue
        gap_t = np.linspace(previous_high, next_low,
                            max(3, int(math.ceil((next_low - previous_high) / 0.1)) + 1),
                            dtype=np.float64)
        gap_speed = np.sqrt(1.0 + np.asarray(derivative_s(gap_t, 1), np.float64) ** 2)
        gap_length = float(np.sum(0.5 * (gap_speed[:-1] + gap_speed[1:]) * np.diff(gap_t)))
        internal_support_gaps.append({
            "t_range": [float(previous_high), float(next_low)],
            "arc_length_px": gap_length,
            "source": "whole_line_reference_between_reliable_support_intervals",
            "inferred": True,
        })
    support_t_range = [float(support_intervals_t[0][0]), float(support_intervals_t[-1][1])]
    source_residual_px = np.full(len(points), np.nan, np.float64)
    source_normal_residual_px = np.full(len(points), np.nan, np.float64)
    source_x = np.clip((t_all - t_origin) / t_span, 0.0, 1.0)
    source_slope = (float(stroke) / t_span) * spline.derivative()(source_x)
    source_residual_px = (s_all - evaluate_s(np.clip(t_all, t[0], t[-1])))
    source_normal_residual_px = np.abs(source_residual_px) / np.sqrt(1.0 + source_slope * source_slope)
    return {
        "ok": True, "evaluate_s": evaluate_s, "derivative_s": derivative_s,
        "curvature": curvature,
        "spline": spline, "source_points": points, "source_indices": source_indices,
        "reliable_source_mask": reliable, "excluded_source_indices": excluded_source,
        "retained_source_indices": retained_source, "source_t": t_all,
        "source_s": s_all, "source_u": source_u_all,
        "point_only_source_indices": [int(index) for index in np.flatnonzero(point_only)],
        "group_t": t, "group_s": s, "group_u": group_u, "group_source_indices": group_ids,
        "support_t_range": support_t_range,
        "support_intervals_t": support_intervals_t,
        "audited_observation_support_intervals_u": audited_observation_support_intervals_u,
        "fit_support_intervals_u": fit_support_intervals_u,
        "audited_observation_support_source_segment_indices": [
            int(index) for index in np.flatnonzero(reliable_segments)
        ],
        "internal_support_gaps": internal_support_gaps,
        "support_arc_length_px": support_arc_length,
        "observed_support_arc_length_px": support_arc_length,
        "source_segments": segment_diagnostics,
        "diagnostics": {
            "fit": "scipy.BSpline_sparse_control_arc_length_huber",
            "control_points": int(WHOLE_LATITUDE_TREND_CONTROL_POINTS),
            "control_grid": list(WHOLE_LATITUDE_TREND_CONTROL_GRID),
            "smoothness_weight": float(WHOLE_LATITUDE_TREND_LAMBDA),
            "weight_grid": list(WHOLE_LATITUDE_TREND_LAMBDA_GRID),
            "control_selection": "smallest_synthetic_pass_locked",
            "weight_selection": "smallest_pass_for_locked_control_grid",
            "screening_weight": float(WHOLE_LATITUDE_TREND_SCREEN_LAMBDA),
            "screening_control_points": int(WHOLE_LATITUDE_TREND_SCREEN_CONTROL_POINTS),
            "robust_iterations": int(iteration + 1),
            "reliable_point_count": int(np.count_nonzero(reliable)),
            "group_count": int(len(t)),
            "excluded_source_indices": excluded_source,
            "excluded_source_points_xy": points[excluded_source].tolist() if excluded_source else [],
            "terminal_outlier_candidate_source_indices": sorted(source_candidate_set),
            "terminal_outlier_candidate_points_xy": points[sorted(source_candidate_set)].tolist() if source_candidate_set else [],
            "terminal_source_residuals_px": [
                {"source_index": int(index), "normal_residual_px": float(source_normal_residual_px[index]),
                 "parameter_u": float(source_u_all[index]), "candidate": bool(index in source_candidate_set)}
                for index in range(len(points)) if source_terminal[index]
            ],
            "source_point_dispositions": [
                {"source_index": int(index),
                 "state": "excluded_terminal_outlier" if index in excluded_source else
                         "retained_coherent_terminal_deviation" if index in source_candidate_set and index in retained_source else
                         "terminal_candidate_unfit_by_segment_support" if index in source_candidate_set else
                         "direct_point_only_color_observation_no_link" if index in point_only and index in retained_source else
                         "fit_support" if index in retained_source else
                         "weak_or_color_unsupported" if not eligible[index] else
                         "segment_gap_or_discontinuous"}
                for index in range(len(points))
            ],
            "weak_or_discontinuous_source_indices": [
                int(index) for index in range(len(points)) if index not in retained_source and index not in excluded_source
            ],
            "point_only_source_indices": [int(index) for index in np.flatnonzero(point_only)],
            "terminal_outlier_threshold_px": float(2.0 * stroke),
            "terminal_outlier_runs": run_decisions,
            "continuous_deviations_preserved": True,
            "extrapolation": "disabled_for_reference; controlled_curvature_integrator_required",
            "support_t_range": support_t_range,
            "support_intervals_t": support_intervals_t,
            "audited_observation_support_intervals_u": audited_observation_support_intervals_u,
            "fit_support_intervals_u": fit_support_intervals_u,
            "audited_observation_support_source_segment_indices": [
                int(index) for index in np.flatnonzero(reliable_segments)
            ],
            "internal_support_gaps": internal_support_gaps,
            "support_arc_length_px": support_arc_length,
            "observed_support_arc_length_px": support_arc_length,
            "source_segments": segment_diagnostics,
            "parameter_projection": parameter_projection,
        },
    }


def _fit_endpoint_quadratic(source_track: dict[str, Any], side: str, mask: np.ndarray,
                            normal: np.ndarray, stroke: float) -> dict[str, Any]:
    """Measure one latitude end without allowing a bad adjacent segment to erase it."""
    points = np.asarray(source_track.get("polyline", []), np.float64).reshape(-1, 2)
    confidence = np.asarray(source_track.get("point_confidence", []), np.float64).reshape(-1)
    if len(confidence) != len(points):
        confidence = np.ones(len(points), np.float64)
    if len(points) < 3 or side not in {"left", "right"}:
        return {"ok": False, "reason": "endpoint_source_too_short",
                "source_point_count": int(len(points))}

    if float(points[0] @ normal) > float(points[-1] @ normal):
        points, confidence = points[::-1].copy(), confidence[::-1].copy()
    cross = points @ np.asarray(normal, np.float64)
    endpoint_index = 0 if side == "left" else len(points) - 1
    extreme_index = int(np.argmin(cross) if side == "left" else np.argmax(cross))
    if extreme_index != endpoint_index:
        return {"ok": False, "reason": "source_endpoint_not_at_path_end",
                "side": side, "endpoint_index": endpoint_index,
                "cross_axis_extreme_index": extreme_index}

    _, arc = _arc_table(points.astype(np.float32))
    arc = np.asarray(arc, np.float64)
    endpoint_arc = float(arc[endpoint_index])
    signed_arc = arc - endpoint_arc
    point_supported = np.asarray([
        _point_supported(mask, point, max(1.0, 0.75 * float(stroke))) for point in points
    ], bool)
    direct = (confidence >= 0.9) & point_supported
    if not direct[endpoint_index]:
        return {"ok": False, "reason": "raw_endpoint_color_unsupported",
                "raw_endpoint_xy": points[endpoint_index].tolist(),
                "raw_endpoint_confidence": float(confidence[endpoint_index]),
                "raw_endpoint_nearby_color_supported": bool(point_supported[endpoint_index])}

    base_window = max(6.0, 4.0 * float(stroke))

    def fit_window(window: float) -> dict[str, Any] | None:
        indices = np.flatnonzero(direct & (np.abs(signed_arc) <= window + 1e-9))
        if len(indices) < 3:
            return None
        q = signed_arc[indices]
        scale = max(float(np.max(np.abs(q))), 1.0)
        z = q / scale
        design = np.column_stack((np.ones(len(z)), z, z * z))
        coefficients = np.linalg.lstsq(design, points[indices], rcond=None)[0]
        fitted = design @ coefficients
        residual = np.linalg.norm(fitted - points[indices], axis=1)
        return {
            "window_px": float(window), "indices": indices,
            "coefficients": coefficients, "scale": scale,
            "tangent": coefficients[1] / scale,
            "curvature_coefficient": coefficients[2] / (scale * scale),
            "fit_residual_p95_px": float(np.percentile(residual, 95)),
            "support_count": int(len(indices)),
        }

    short_fit = fit_window(base_window)
    expanded_fit = fit_window(2.0 * base_window)
    long_fit = expanded_fit if expanded_fit is not None else short_fit
    used_window = float(long_fit["window_px"]) if long_fit is not None else 2.0 * base_window
    if long_fit is None:
        return {"ok": False, "reason": "endpoint_tangent_support_below_three_points",
                "raw_endpoint_xy": points[endpoint_index].tolist(),
                "base_window_px": base_window, "expanded_window_px": 2.0 * base_window,
                "base_window_support_count": int(np.count_nonzero(direct & (np.abs(signed_arc) <= base_window))),
                "expanded_window_support_count": int(np.count_nonzero(direct & (np.abs(signed_arc) <= 2.0 * base_window))),
                "rejected_adjacent_points": [
                    {"xy": points[i].tolist(), "confidence": float(confidence[i]),
                     "color_supported": bool(point_supported[i])}
                    for i in range(len(points)) if abs(float(signed_arc[i])) <= 2.0 * base_window and not direct[i]
                ]}

    tangent = np.asarray(long_fit["tangent"], np.float64)
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm <= 1e-8:
        return {"ok": False, "reason": "endpoint_tangent_zero_speed",
                "raw_endpoint_xy": points[endpoint_index].tolist(),
                "support_count": long_fit["support_count"]}
    tangent /= tangent_norm
    if float(tangent @ normal) <= 0.05:
        return {"ok": False, "reason": "endpoint_tangent_direction_ambiguous",
                "raw_endpoint_xy": points[endpoint_index].tolist(),
                "tangent": tangent.tolist(), "transverse_progress": float(tangent @ normal)}

    return {
        "ok": True, "side": side, "raw_endpoint_xy": points[endpoint_index].tolist(),
        "raw_endpoint_index": int(endpoint_index), "source_points": points,
        "source_confidence": confidence, "source_point_supported": point_supported,
        "source_arc": arc, "signed_arc": signed_arc, "direct_mask": direct,
        "tangent": tangent, "quadratic": long_fit,
        "short_quadratic": short_fit,
        "base_window_px": float(base_window), "used_window_px": float(used_window),
        "window_comparison": (
            "short_and_expanded_available" if short_fit is not None and expanded_fit is not None else
            "short_window_had_fewer_than_three_points" if short_fit is None else
            "expanded_window_had_fewer_than_three_points"
        ),
        "rejected_adjacent_points": [
            {"xy": points[i].tolist(), "confidence": float(confidence[i]),
             "color_supported": bool(point_supported[i]),
             "signed_arc_px": float(signed_arc[i])}
            for i in range(len(points)) if abs(float(signed_arc[i])) <= 2.0 * base_window and not direct[i]
        ],
    }


def _trace_quadratic_to_contour(measurement: dict[str, Any], side: str, edge: np.ndarray,
                                normal: np.ndarray, stroke: float) -> dict[str, Any]:
    endpoint = np.asarray(measurement["raw_endpoint_xy"], np.float64)
    quadratic = measurement["quadratic"]
    coefficients = np.asarray(quadratic["coefficients"], np.float64)
    scale = float(quadratic["scale"])
    direction_sign = -1.0 if side == "left" else 1.0
    maximum_length = 6.0 * float(stroke)

    def trace(fit: dict[str, Any]) -> dict[str, Any]:
        coeff = np.asarray(fit["coefficients"], np.float64)
        fit_scale = float(fit["scale"])
        distances = np.linspace(0.0, maximum_length,
                                max(2, int(math.ceil(maximum_length / 0.2)) + 1), dtype=np.float64)
        q = direction_sign * distances
        z = q / fit_scale
        xy = coeff[0] + z[:, None] * coeff[1] + (z * z)[:, None] * coeff[2]
        derivative = (coeff[1][None, :] + 2.0 * z[:, None] * coeff[2]) / fit_scale
        hits = _polyline_intersections(xy.astype(np.float32), np.asarray(edge, np.float32))
        hits = [item for item in hits if -1e-6 <= float(item["s_first"]) <= maximum_length + 0.25]
        if len(hits) != 1:
            nearest = min((_closest_arc(edge, point.astype(np.float32)) for point in xy),
                          key=lambda item: item[1])
            return {"ok": False,
                    "reason": "contour_intersection_missing" if not hits else "contour_intersection_ambiguous",
                    "candidate_count": int(len(hits)),
                    "candidate_hits": [{"xy": np.asarray(item["xy"]).tolist(),
                                        "extension_arc_px": float(item["s_first"]),
                                        "contour_arc_px": float(item["s_second"])} for item in hits],
                    "nearest_contour_distance_px": float(nearest[1]),
                    "nearest_extension_point_xy": np.asarray(nearest[2]).tolist(),
                    "sample_xy": xy.tolist()}
        hit = hits[0]
        hit_xy = np.asarray(hit["xy"], np.float64)
        extension_arc = float(hit["s_first"])
        tested = distances <= extension_arc + 0.25
        progress = derivative[tested] @ np.asarray(normal, np.float64)
        if not len(progress) or np.any(progress <= 1e-4):
            bad_index = int(np.flatnonzero(progress <= 1e-4)[0]) if len(progress) else 0
            return {"ok": False, "reason": "extension_direction_reverses",
                    "extension_distance_at_reversal_px": float(distances[np.flatnonzero(tested)[bad_index]]) if len(progress) else None,
                    "transverse_derivative_at_reversal": float(progress[bad_index]) if len(progress) else None,
                    "candidate_xy": hit_xy.tolist()}
        return {"ok": True, "xy": hit_xy, "contour_arc_px": float(hit["s_second"]),
                "extension_arc_px": extension_arc,
                "extension_chord_px": float(np.linalg.norm(hit_xy - endpoint)),
                "candidate_count": 1, "sample_xy": xy.tolist()}

    chosen = trace(quadratic)
    if not chosen["ok"]:
        return chosen
    if measurement.get("short_quadratic") is not None:
        short = trace(measurement["short_quadratic"])
        if not short["ok"]:
            return {"ok": False, "reason": "handoff_direction_window_unstable",
                    "short_window_result": {key: value for key, value in short.items() if key != "sample_xy"},
                    "long_window_result": {key: value for key, value in chosen.items() if key != "sample_xy"}}
        disagreement = float(np.linalg.norm(np.asarray(short["xy"]) - np.asarray(chosen["xy"])))
        if disagreement > float(stroke):
            return {"ok": False, "reason": "handoff_direction_window_unstable",
                    "short_long_handoff_delta_px": disagreement,
                    "stability_limit_px": float(stroke),
                    "short_window_xy": np.asarray(short["xy"]).tolist(),
                    "long_window_xy": np.asarray(chosen["xy"]).tolist()}
        chosen["short_long_handoff_delta_px"] = disagreement
    else:
        chosen["short_long_handoff_delta_px"] = None
        chosen["window_comparison"] = measurement["window_comparison"]
    outward = np.asarray(measurement["tangent"], np.float64) * (-1.0 if side == "left" else 1.0)
    displacement = np.asarray(chosen["xy"], np.float64) - endpoint
    if float(displacement @ outward) <= 0.0:
        return {"ok": False, "reason": "contour_hit_is_behind_source_endpoint",
                "outward_progress_px": float(displacement @ outward),
                "raw_endpoint_xy": endpoint.tolist(), "candidate_xy": np.asarray(chosen["xy"]).tolist()}
    chosen["tangent"] = np.asarray(measurement["tangent"], np.float64).tolist()
    chosen["raw_endpoint_xy"] = endpoint.tolist()
    chosen["maximum_extension_px"] = maximum_length
    return chosen


def _construct_single_handoff_segment(
    track: dict[str, Any], source_track: dict[str, Any], handoff: dict[str, Any], *,
    side: str, endpoint_u: float, join_u: float, stroke: float,
    meridians: list[dict[str, Any]], us: np.ndarray, v: float, normal: np.ndarray,
) -> dict[str, Any]:
    poly = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
    params = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
    if len(params) != len(poly):
        recovered = _latitude_parameter_values_from_meridians(
            poly, meridians, us, float(v), normal, {}
        )
        if recovered is None:
            return {"ok": False, "reason": "handoff_curve_parameter_recovery_failed",
                    "point_count": int(len(poly)), "parameter_count": int(len(params))}
        params = np.asarray(recovered, np.float64)
    if (len(poly) < 3 or np.any(~np.isfinite(params)) or np.any(np.diff(params) <= 0.0)
            or abs(float(params[0]) - float(us[0])) > 1e-6
            or abs(float(params[-1]) - float(us[-1])) > 1e-6):
        return {"ok": False, "reason": "handoff_curve_parameters_invalid",
                "parameter_endpoints": [float(params[0]), float(params[-1])] if len(params) else [],
                "visible_u_domain": [float(us[0]), float(us[-1])]}
    inserted = _insert_curve_parameter_knot(poly.astype(np.float32), params.astype(np.float32), join_u)
    if inserted is None:
        return {"ok": False, "reason": "handoff_inner_join_parameter_unavailable",
                "join_u": float(join_u)}
    poly, params = np.asarray(inserted[0], np.float64), np.asarray(inserted[1], np.float64)
    join_idx = int(np.argmin(np.abs(params - float(join_u))))
    if abs(float(params[join_idx]) - float(join_u)) > 1e-6:
        return {"ok": False, "reason": "handoff_inner_join_not_sampled"}
    interpolator = PchipInterpolator(params, poly, axis=0, extrapolate=False)
    join_xy = np.asarray(interpolator(float(join_u)), np.float64).reshape(2)
    join_du = np.asarray(interpolator.derivative()(float(join_u)), np.float64).reshape(2)
    endpoint_xy = np.asarray(handoff["xy"], np.float64).reshape(2)
    tangent = np.asarray(handoff["tangent"], np.float64).reshape(2)
    tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
    span_u = abs(float(join_u) - float(endpoint_u))
    if span_u <= 1e-8:
        return {"ok": False, "reason": "handoff_transition_u_span_invalid"}

    source_points = np.asarray(source_track.get("polyline", []), np.float64).reshape(-1, 2)
    source_conf = np.asarray(source_track.get("point_confidence", []), np.float64).reshape(-1)
    if len(source_conf) != len(source_points):
        source_conf = np.ones(len(source_points), np.float64)
    if len(source_points) < 2:
        return {"ok": False, "reason": "handoff_source_track_too_short"}
    if float(source_points[0] @ normal) > float(source_points[-1] @ normal):
        source_points, source_conf = source_points[::-1].copy(), source_conf[::-1].copy()
    _, source_arc = _arc_table(source_points.astype(np.float32))
    source_arc = np.asarray(source_arc, np.float64)
    endpoint_index = 0 if side == "left" else len(source_points) - 1
    endpoint_source_arc = float(source_arc[endpoint_index])
    join_source_arc, join_source_distance, _ = _closest_arc(source_points.astype(np.float32), join_xy.astype(np.float32))
    reference_length = abs(float(join_source_arc) - endpoint_source_arc) + float(handoff["extension_arc_px"])
    reference_length = max(reference_length, float(stroke), 1e-3)

    if side == "left":
        transition = (params >= float(endpoint_u) - 1e-8) & (params <= float(join_u) + 1e-8)
        t = np.clip((params[transition] - float(endpoint_u)) / span_u, 0.0, 1.0)
        p0, p1 = endpoint_xy, join_xy
        m0, m1 = tangent * reference_length, join_du * span_u
    else:
        transition = (params >= float(join_u) - 1e-8) & (params <= float(endpoint_u) + 1e-8)
        t = np.clip((params[transition] - float(join_u)) / span_u, 0.0, 1.0)
        p0, p1 = join_xy, endpoint_xy
        m0, m1 = join_du * span_u, tangent * reference_length
    if int(np.count_nonzero(transition)) < 3:
        return {"ok": False, "reason": "handoff_transition_samples_insufficient"}
    replacement, derivative_t, _ = _hermite_segment(t, p0, p1, m0, m1)
    replacement = np.asarray(replacement, np.float64).reshape(-1, 2)

    direct_indices = np.asarray(handoff.get("_direct_source_indices", []), np.int64)
    source_records = handoff.get("_direct_source_points_xy", [])
    direct_points_all = np.asarray(source_records, np.float64).reshape(-1, 2) if source_records else np.empty((0, 2))
    if len(direct_indices) != len(direct_points_all):
        return {"ok": False, "reason": "handoff_direct_evidence_alignment_invalid"}
    direct_arc_all = source_arc[direct_indices] if len(direct_indices) else np.empty(0, np.float64)
    direct_range = (direct_arc_all >= min(endpoint_source_arc, join_source_arc) - 1e-8) & (
        direct_arc_all <= max(endpoint_source_arc, join_source_arc) + 1e-8
    )
    direct_points = direct_points_all[direct_range]
    direct_indices = direct_indices[direct_range]
    transition_curve = replacement
    residuals = np.asarray([_closest_arc(transition_curve.astype(np.float32), point.astype(np.float32))[1]
                            for point in direct_points], np.float64)
    max_residual = float(np.max(residuals)) if len(residuals) else 0.0
    if max_residual > float(stroke) + 1e-6:
        return {"ok": False, "reason": "handoff_direct_evidence_corridor_exceeded",
                "maximum_direct_residual_px": max_residual,
                "direct_corridor_px": float(stroke),
                "direct_source_indices": direct_indices.tolist(),
                "join_source_distance_px": float(join_source_distance)}

    updated = poly.copy()
    updated[transition] = replacement
    updated_params = params.copy()
    if side == "left":
        updated[0] = endpoint_xy
        updated[join_idx] = join_xy
    else:
        updated[-1] = endpoint_xy
        updated[join_idx] = join_xy
    lat = {**track, "polyline": updated.astype(np.float32).tolist(),
           "parameter_values": updated_params.astype(np.float32).tolist(),
           "latitude_edge_revision": "single-handoff-v2"}
    # Derivatives are exact by Hermite construction; this explicit check guards
    # against endpoint/index mistakes while preserving the untouched middle.
    join_derivative_t = np.asarray(derivative_t[0 if side == "right" else -1], np.float64)
    expected_join_derivative_t = join_du * span_u
    if side == "left":
        join_derivative_t = np.asarray(derivative_t[-1], np.float64)
    else:
        join_derivative_t = np.asarray(derivative_t[0], np.float64)
    derivative_error = float(np.linalg.norm(join_derivative_t - expected_join_derivative_t) /
                             max(float(np.linalg.norm(expected_join_derivative_t)), 1e-8))
    return {"ok": True, "track": lat,
            "diagnostics": {"join_u": float(join_u), "join_xy": join_xy.tolist(),
                            "endpoint_u": float(endpoint_u), "endpoint_xy": endpoint_xy.tolist(),
                            "endpoint_tangent": tangent.tolist(),
                            "transition_u": [min(float(endpoint_u), float(join_u)), max(float(endpoint_u), float(join_u))],
                            "source_to_join_distance_px": float(join_source_distance),
                            "reference_arc_length_px": float(reference_length),
                            "maximum_direct_residual_px": max_residual,
                            "join_derivative_relative_error": derivative_error,
                            "construction": "single_cubic_hermite"}}


def _construct_single_handoff_latitudes(
    latitudes: list[dict[str, Any]], meridians: list[dict[str, Any]], source_latitudes: list[dict[str, Any]],
    row_diagnostics: list[dict[str, Any]], us: np.ndarray, vs: np.ndarray,
    latitude_mask: np.ndarray, stroke: float, normal: np.ndarray,
) -> dict[str, Any]:
    """Resolve all boundary targets first, then construct each edge exactly once."""
    report: dict[str, Any] = {"revision": "single-handoff-v2", "ok": False,
                              "target_source": "raw_track_quadratic_and_fixed_contour",
                              "sides": {}, "failures": [],
                              "timings_s": {"evidence_review_s": 0.0,
                                            "contour_intersection_s": 0.0,
                                            "hermite_construction_s": 0.0}}
    repair_by_row = {int(item["row"]): item for item in row_diagnostics}
    pending: dict[tuple[str, int], dict[str, Any]] = {}
    for side, meridian_index, endpoint_index, join_index in (
        ("left", 0, 0, 2), ("right", -1, -1, -3),
    ):
        edge_track = meridians[meridian_index]
        edge = np.asarray(edge_track.get("polyline", []), np.float32).reshape(-1, 2)
        edge_points, edge_arc = _arc_table(edge)
        if len(edge_points) < 2 or float(edge_arc[-1]) <= 1e-6:
            report["failures"].append({"side": side, "reason": "side_contour_unavailable"})
            continue
        total_arc = float(edge_arc[-1])
        side_records = []
        for row, track in enumerate(latitudes):
            if row in {0, len(latitudes) - 1}:
                endpoint = np.asarray(track["polyline"][endpoint_index], np.float64)
                expected = edge_points[0 if row == 0 else -1].astype(np.float64)
                residual = float(np.linalg.norm(endpoint - expected))
                item = {"row": row, "v": float(vs[row]), "ok": residual <= 1e-3,
                        "tier": "fixed_corner", "reason": None if residual <= 1e-3 else "fixed_corner_mismatch",
                        "xy": expected, "arc_px": 0.0 if row == 0 else total_arc,
                        "source_endpoint_xy": endpoint.tolist(), "corner_residual_px": residual,
                        "extension_arc_px": 0.0, "side": side}
                if not item["ok"]:
                    report["failures"].append({"side": side, "row": row, "reason": item["reason"],
                                               "corner_residual_px": residual})
                side_records.append(item)
                pending[(side, row)] = item
                continue

            row_diag = repair_by_row.get(row, {})
            source_index = int(row_diag.get("source_track", track.get("source_track", row)))
            if not 0 <= source_index < len(source_latitudes):
                item = {"row": row, "side": side, "ok": False,
                        "reason": "source_track_identity_missing", "source_track": source_index}
                report["failures"].append(item)
                side_records.append(item)
                pending[(side, row)] = item
                continue
            phase_started = time.perf_counter()
            measurement = _fit_endpoint_quadratic(source_latitudes[source_index], side,
                                                  latitude_mask, normal, stroke)
            report["timings_s"]["evidence_review_s"] += time.perf_counter() - phase_started
            if not measurement.get("ok"):
                item = {"row": row, "side": side, "ok": False,
                        "reason": measurement.get("reason"), "source_track": source_index,
                        "measurement": {key: value for key, value in measurement.items()
                                        if not isinstance(value, np.ndarray)}}
                report["failures"].append(item)
                side_records.append(item)
                pending[(side, row)] = item
                continue
            phase_started = time.perf_counter()
            hit = _trace_quadratic_to_contour(measurement, side, edge, normal, stroke)
            report["timings_s"]["contour_intersection_s"] += time.perf_counter() - phase_started
            if not hit.get("ok"):
                item = {"row": row, "side": side, "ok": False,
                        "reason": hit.get("reason"), "source_track": source_index,
                        "measurement": {key: value for key, value in measurement.items()
                                        if not isinstance(value, np.ndarray)},
                        "hit_diagnostics": {key: value for key, value in hit.items()
                                            if key not in {"sample_xy"}}}
                report["failures"].append(item)
                side_records.append(item)
                pending[(side, row)] = item
                continue
            direct_indices = np.flatnonzero(measurement["direct_mask"])
            item = {
                "row": row, "v": float(vs[row]), "side": side, "ok": True,
                "tier": "direct_contour_hit" if float(hit["extension_arc_px"]) <= 0.25 else "supported_inference",
                "reason": None, "source_track": source_index,
                "source_endpoint_xy": measurement["raw_endpoint_xy"],
                "xy": np.asarray(hit["xy"], np.float64), "arc_px": float(hit["contour_arc_px"]),
                "extension_arc_px": float(hit["extension_arc_px"]),
                "extension_chord_px": float(hit["extension_chord_px"]),
                "maximum_extension_px": float(hit["maximum_extension_px"]),
                "tangent": measurement["tangent"],
                "quadratic_coefficient": np.asarray(measurement["quadratic"]["curvature_coefficient"]).tolist(),
                "base_window_px": float(measurement["base_window_px"]),
                "used_window_px": float(measurement["used_window_px"]),
                "window_comparison": hit.get("window_comparison", measurement["window_comparison"]),
                "short_long_handoff_delta_px": hit.get("short_long_handoff_delta_px"),
                "support_count": int(measurement["quadratic"]["support_count"]),
                "fit_residual_p95_px": float(measurement["quadratic"]["fit_residual_p95_px"]),
                "rejected_adjacent_points": measurement["rejected_adjacent_points"],
                "_direct_source_indices": direct_indices.tolist(),
                "_direct_source_points_xy": measurement["source_points"][direct_indices].tolist(),
                "_measurement": measurement,
            }
            side_records.append({key: value for key, value in item.items() if not key.startswith("_")})
            pending[(side, row)] = item

        arcs = [float(pending[(side, row)]["arc_px"]) for row in range(len(latitudes))
                if pending[(side, row)].get("ok")]
        if len(arcs) == len(latitudes):
            min_step = max(0.25, 0.1 * float(stroke))
            differences = np.diff(arcs)
            for row, delta in enumerate(differences, start=1):
                if delta <= min_step:
                    failure = {"side": side, "row": row,
                               "reason": "handoff_row_order_conflict",
                               "previous_arc_px": arcs[row - 1], "current_arc_px": arcs[row],
                               "minimum_step_px": min_step}
                    report["failures"].append(failure)
                    pending[(side, row)]["ok"] = False
                    pending[(side, row)]["reason"] = failure["reason"]
            for row in range(1, len(latitudes) - 1):
                left_gap, right_gap = arcs[row] - arcs[row - 1], arcs[row + 1] - arcs[row]
                allowed = 0.5 * min(left_gap, right_gap)
                item = pending[(side, row)]
                item["half_neighbor_spacing_limit_px"] = float(allowed)
                if float(item.get("extension_arc_px", 0.0)) > allowed + 1e-6:
                    failure = {"side": side, "row": row,
                               "reason": "extension_exceeds_half_neighbor_spacing",
                               "extension_arc_px": float(item["extension_arc_px"]),
                               "allowed_px": float(allowed)}
                    report["failures"].append(failure)
                    item["ok"] = False
                    item["reason"] = failure["reason"]
        report["sides"][side] = {"rows": side_records}

    if report["failures"]:
        report["reason"] = "single_handoff_evidence_or_order_failed"
        return report

    for side, meridian_index, endpoint_index, join_index in (
        ("left", 0, 0, 2), ("right", -1, -1, -3),
    ):
        join_u = float(us[join_index])
        endpoint_u = float(us[0] if side == "left" else us[-1])
        for row in range(1, len(latitudes) - 1):
            item = pending[(side, row)]
            measurement = item.pop("_measurement")
            source_index = int(item["source_track"])
            phase_started = time.perf_counter()
            constructed = _construct_single_handoff_segment(
                latitudes[row], source_latitudes[source_index], item,
                side=side, endpoint_u=endpoint_u, join_u=join_u, stroke=stroke,
                meridians=meridians, us=us, v=float(vs[row]), normal=normal,
            )
            report["timings_s"]["hermite_construction_s"] += time.perf_counter() - phase_started
            if not constructed.get("ok"):
                failure = {"side": side, "row": row, "reason": constructed.get("reason"),
                           "construction_diagnostics": {key: value for key, value in constructed.items()
                                                         if key not in {"ok", "track"}}}
                report["failures"].append(failure)
                item["ok"] = False
                item["reason"] = failure["reason"]
                continue
            latitudes[row] = constructed["track"]
            item.update({"construction": constructed["diagnostics"],
                         "parameterization_rewrites_coordinates": False,
                         "handoff_target_xy": np.asarray(item["xy"]).tolist(),
                         "fitted_target_xy": np.asarray(item["xy"]).tolist(),
                         "contour_handoff_xy": np.asarray(item["xy"]).tolist(),
                         "parameter_u": float(endpoint_u)})
            row_diag = repair_by_row[row]
            row_diag.setdefault("single_handoffs", {})[side] = {
                key: value for key, value in item.items()
                if not key.startswith("_")
            }
        report["sides"][side]["rows"] = [
            {key: value for key, value in pending[(side, row)].items() if not key.startswith("_")}
            for row in range(len(latitudes))
        ]
    report["ok"] = not report["failures"]
    if not report["ok"]:
        report["reason"] = "single_handoff_hermite_construction_failed"
    return report


def _construct_whole_line_trend_latitudes(
    latitudes: list[dict[str, Any]], meridians: list[dict[str, Any]],
    source_latitudes: list[dict[str, Any]], row_diagnostics: list[dict[str, Any]],
    us: np.ndarray, vs: np.ndarray, stroke: float, axis: np.ndarray, normal: np.ndarray,
    latitude_mask: np.ndarray,
) -> dict[str, Any]:
    """Build both outer bands from one robust whole-line trend per latitude."""
    started = time.perf_counter()
    report: dict[str, Any] = {
        "revision": WHOLE_LATITUDE_TREND_REVISION,
        "ok": False,
        "reference_source": "same_identity_reliable_original_latitude_observations",
        "geometry_method": "whole_line_smoothing_spline_plus_single_hermite_per_side",
        "smoothness_weight": float(WHOLE_LATITUDE_TREND_LAMBDA),
        "rows": [], "failures": [],
        "timings_s": {"whole_line_reference_s": 0.0,
                      "contour_intersection_s": 0.0,
                      "hermite_construction_s": 0.0},
    }
    us = np.asarray(us, np.float64).reshape(-1)
    vs = np.asarray(vs, np.float64).reshape(-1)
    if len(us) < 5 or len(vs) != len(latitudes) or len(meridians) != len(us):
        return {**report, "reason": "whole_line_chart_dimensions_invalid"}
    diagnostics_by_row = {int(item["row"]): item for item in row_diagnostics}
    side_data: dict[str, dict[str, Any]] = {}
    for side, column, endpoint_index, join_column in (
        ("left", 0, 0, 2), ("right", len(meridians) - 1, -1, len(meridians) - 3),
    ):
        edge_track = meridians[column]
        edge = np.asarray(edge_track.get("polyline", []), np.float64).reshape(-1, 2)
        edge_u = np.asarray(edge_track.get("parameter_values", []), np.float64).reshape(-1)
        edge_points, edge_arc = _arc_table(edge)
        if len(edge) < 2 or len(edge_u) != len(edge) or np.any(np.diff(edge_u) <= 0):
            return {**report, "reason": "whole_line_side_contour_invalid", "failed_side": side}
        nominal_arc = []
        for v in vs:
            point = np.asarray([np.interp(float(v), edge_u, edge[:, dim]) for dim in range(2)], np.float64)
            nominal_arc.append(_closest_arc(edge.astype(np.float32), point.astype(np.float32))[0])
        nominal_arc = np.asarray(nominal_arc, np.float64)
        direction = float(np.median(np.diff(nominal_arc))) if len(nominal_arc) > 1 else 0.0
        if abs(direction) <= 1e-4 or np.any(np.diff(nominal_arc) * direction <= 1e-5):
            return {**report, "reason": "whole_line_nominal_boundary_order_ambiguous",
                    "failed_side": side, "nominal_arc_px": nominal_arc.tolist()}
        side_data[side] = {"edge": edge_points, "arc": edge_arc,
                           "nominal_arc": nominal_arc, "direction": 1.0 if direction > 0 else -1.0,
                           "endpoint_index": endpoint_index, "join_column": join_column}

    for row, v in enumerate(vs):
        if row in {0, len(vs) - 1}:
            report["rows"].append({"row": row, "v": float(v), "status": "fixed_corner",
                                   "left": {"ok": True, "tier": "fixed_corner"},
                                   "right": {"ok": True, "tier": "fixed_corner"}})
            continue
        row_diag = diagnostics_by_row.get(row, {})
        source_index = int(row_diag.get("source_track", row))
        row_record: dict[str, Any] = {"row": row, "v": float(v), "source_track": source_index,
                                      "status": "failed", "sides": {}}
        if not 0 <= source_index < len(source_latitudes):
            row_record["reason"] = "whole_line_source_identity_missing"
            report["rows"].append(row_record)
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            continue
        column_t = []
        for track in meridians:
            poly = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            params = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(poly) != len(params) or len(poly) < 2 or np.any(np.diff(params) <= 0):
                column_t = []
                break
            point = np.asarray([np.interp(float(v), params, poly[:, dim]) for dim in range(2)], np.float64)
            column_t.append(float(point @ normal))
        if len(column_t) != len(us):
            row_record["reason"] = "whole_line_meridian_row_samples_invalid"
            report["rows"].append(row_record)
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            continue

        phase = time.perf_counter()
        reference = _fit_whole_line_trend_reference(
            source_latitudes[source_index], latitude_mask, axis, normal, stroke,
            us, np.asarray(column_t, np.float64), float(us[2]), float(us[-3]),
        )
        report["timings_s"]["whole_line_reference_s"] += time.perf_counter() - phase
        if not reference.get("ok"):
            row_record.update({"reason": reference.get("reason"),
                               "reference_diagnostics": reference})
            report["rows"].append(row_record)
            report["failures"].append({"row": row, "reason": reference.get("reason")})
            continue
        row_record["reference"] = reference["diagnostics"]
        row_record["excluded_terminal_points_xy"] = reference["diagnostics"]["excluded_source_points_xy"]
        row_record["raw_source_points_xy"] = np.asarray(reference["source_points"], np.float64).tolist()
        row_record["retained_source_points_xy"] = np.asarray(reference["source_points"], np.float64)[
            np.asarray(reference["reliable_source_mask"], bool) &
            ~np.isin(np.arange(len(reference["source_points"])), reference["excluded_source_indices"])
        ].tolist()

        handoffs: dict[str, dict[str, Any]] = {}
        for side in ("left", "right"):
            data = side_data[side]
            edge = np.asarray(data["edge"], np.float64)
            edge_arc = np.asarray(data["arc"], np.float64)
            nominal = np.asarray(data["nominal_arc"], np.float64)
            prev_mid = 0.5 * (nominal[row - 1] + nominal[row])
            next_mid = 0.5 * (nominal[row] + nominal[row + 1])
            arc_lo, arc_hi = sorted((float(prev_mid), float(next_mid)))
            if arc_hi - arc_lo <= max(0.25, 0.1 * float(stroke)):
                handoffs[side] = {"ok": False, "reason": "whole_line_boundary_row_slot_too_small",
                                  "arc_bounds_px": [arc_lo, arc_hi]}
                continue
            edge_window = _sample_arc_interval(edge.astype(np.float32), arc_lo, arc_hi, 33).astype(np.float64)
            edge_window_t = edge_window @ normal
            retained_indices = np.asarray(reference["retained_source_indices"], np.int64)
            retained_u = np.asarray(reference["source_u"], np.float64)[retained_indices]
            if len(retained_indices) < 5:
                handoffs[side] = {"ok": False, "reason": "whole_line_retained_support_insufficient"}
                continue
            source_position = int(np.argmin(retained_u) if side == "left" else np.argmax(retained_u))
            source_index_point = int(retained_indices[source_position])
            source_t = float(reference["source_t"][source_index_point])
            source_xy = np.asarray(reference["source_points"][source_index_point], np.float64)
            target_t_mid = float(np.median(edge_window_t))
            delta = target_t_mid - source_t
            if abs(delta) <= 1e-3:
                nominal_point = np.asarray([
                    np.interp(float(v), np.asarray(meridians[data["join_column"]]["parameter_values"], np.float64),
                              np.asarray(meridians[data["join_column"]]["polyline"], np.float64)[:, dim])
                    for dim in range(2)
                ], np.float64)
                delta = float(nominal_point @ normal) - source_t
            if abs(delta) <= 1e-3:
                handoffs[side] = {"ok": False, "reason": "whole_line_extension_direction_ambiguous",
                                  "source_endpoint_xy": source_xy.tolist()}
                continue
            direction_t = 1.0 if delta > 0 else -1.0
            outward_edge_t = edge_window_t[direction_t * (edge_window_t - source_t) >= -1e-6]
            if not len(outward_edge_t):
                handoffs[side] = {"ok": False, "reason": "whole_line_contour_is_not_outward",
                                  "source_t": source_t, "edge_t_range": [float(np.min(edge_window_t)), float(np.max(edge_window_t))]}
                continue
            target_t = float(np.max(outward_edge_t) if direction_t > 0 else np.min(outward_edge_t))
            if abs(target_t - source_t) <= 1e-3:
                handoffs[side] = {"ok": False, "reason": "whole_line_extension_length_zero"}
                continue
            count = max(32, int(math.ceil(abs(target_t - source_t) / 0.2)) + 1)
            t_values = np.linspace(source_t, target_t, count, dtype=np.float64)
            t_values = np.unique(np.concatenate((t_values, np.asarray(reference["group_t"], np.float64)[
                (np.asarray(reference["group_t"], np.float64) - source_t) * direction_t >= -1e-6
            ])))
            t_values.sort()
            if direction_t < 0:
                t_values = t_values[::-1]
            s_values = np.asarray(reference["evaluate_s"](t_values), np.float64)
            trend_xy = axis[None, :] * s_values[:, None] + normal[None, :] * t_values[:, None]
            phase = time.perf_counter()
            intersections = _polyline_intersections(trend_xy.astype(np.float32), edge.astype(np.float32))
            valid_hits = [hit for hit in intersections
                          if arc_lo - 1e-3 <= float(hit["s_second"]) <= arc_hi + 1e-3]
            outside_slot_hits = [hit for hit in intersections
                                 if not (arc_lo - 1e-3 <= float(hit["s_second"]) <= arc_hi + 1e-3)]
            report["timings_s"]["contour_intersection_s"] += time.perf_counter() - phase
            if len(valid_hits) != 1:
                nearest = min((_closest_arc(edge_window.astype(np.float32), point.astype(np.float32))
                               for point in trend_xy), key=lambda item: item[1])
                handoffs[side] = {
                    "ok": False,
                    "reason": "whole_line_contour_intersection_missing" if not valid_hits else
                              "whole_line_contour_intersection_ambiguous",
                    "candidate_count": int(len(valid_hits)),
                    "candidate_hits": [{"xy": np.asarray(hit["xy"]).tolist(),
                                        "arc_px": float(hit["s_second"]),
                                        "extension_arc_px": float(hit["s_first"])} for hit in valid_hits],
                    "all_contour_hit_count": int(len(intersections)),
                    "outside_row_slot_hits": [{"xy": np.asarray(hit["xy"]).tolist(),
                                               "arc_px": float(hit["s_second"]),
                                               "extension_arc_px": float(hit["s_first"]),
                                               "inside_row_slot": False}
                                              for hit in outside_slot_hits],
                    "nearest_contour_distance_px": float(nearest[1]),
                    "nearest_trend_point_xy": np.asarray(nearest[2]).tolist(),
                    "arc_bounds_px": [arc_lo, arc_hi],
                    "source_endpoint_xy": source_xy.tolist(),
                    "target_t": target_t,
                }
                continue
            hit = valid_hits[0]
            target_xy = np.asarray(hit["xy"], np.float64)
            target_t_actual = float(target_xy @ normal)
            derivative_s = float(reference["derivative_s"](target_t_actual, 1))
            u_direction = 1.0 if float(column_t[-1] - column_t[0]) > 0 else -1.0
            tangent = axis * derivative_s + normal
            tangent *= u_direction
            tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
            extension_arc = float(hit["s_first"])
            handoffs[side] = {
                "ok": True, "side": side, "row": row, "source_track": source_index,
                "xy": target_xy, "arc_px": float(hit["s_second"]),
                "extension_arc_px": extension_arc,
                "tier": "direct_contour_contact" if extension_arc <= 0.25 and
                        _point_supported(latitude_mask, target_xy, max(1.0, 0.75 * float(stroke)))
                        else ("short_inferred" if extension_arc <= 6.0 * float(stroke)
                              else "long_extrapolation_unverified"),
                "source_endpoint_xy": source_xy.tolist(), "source_endpoint_u": float(retained_u[source_position]),
                "source_endpoint_t": source_t, "target_t": target_t_actual,
                "tangent_u": tangent, "slope_ds_dt": derivative_s,
                "candidate_count": 1, "extension_curve_xy": trend_xy.tolist(),
                "arc_bounds_px": [arc_lo, arc_hi],
                "unverified_length_px": max(0.0, extension_arc - 6.0 * float(stroke)),
                "support_t_range": [float(np.min(reference["group_t"])), float(np.max(reference["group_t"]))],
            }

        row_record["left"], row_record["right"] = handoffs["left"], handoffs["right"]
        plot_t_values = [float(np.min(reference["group_t"])), float(np.max(reference["group_t"]))]
        plot_t_values.extend(float(item["target_t"]) for item in handoffs.values() if item.get("ok"))
        plot_t_min, plot_t_max = min(plot_t_values), max(plot_t_values)
        plot_t = np.linspace(plot_t_min, plot_t_max, max(80, 3 * len(reference["group_t"])))
        plot_s = np.asarray(reference["evaluate_s"](plot_t), np.float64)
        row_record["reference_curve_xy"] = (
            axis[None, :] * plot_s[:, None] + normal[None, :] * plot_t[:, None]
        ).tolist()
        if not (handoffs["left"].get("ok") and handoffs["right"].get("ok")):
            row_record["reason"] = "whole_line_handoff_failed"
            report["failures"].append({"row": row, "reason": row_record["reason"],
                                       "left_reason": handoffs["left"].get("reason"),
                                       "right_reason": handoffs["right"].get("reason")})
            report["rows"].append(row_record)
            row_diag["whole_line_trend"] = row_record
            continue

        phase = time.perf_counter()
        base = latitudes[row]
        poly = np.asarray(base.get("polyline", []), np.float64).reshape(-1, 2)
        params = np.asarray(base.get("parameter_values", []), np.float64).reshape(-1)
        if len(poly) < 5 or len(params) != len(poly) or np.any(np.diff(params) <= 0):
            row_record["reason"] = "whole_line_core_curve_parameters_invalid"
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            report["rows"].append(row_record)
            row_diag["whole_line_trend"] = row_record
            continue
        interpolator = PchipInterpolator(params, poly, axis=0, extrapolate=False)
        updated = poly.copy()
        side_construction = {}
        for side, endpoint_index, join_column in (("left", 0, 2), ("right", -1, len(us) - 3)):
            handoff = handoffs[side]
            endpoint_u = float(us[0] if side == "left" else us[-1])
            join_u = float(us[join_column])
            span_u = abs(join_u - endpoint_u)
            if span_u <= 1e-8:
                side_construction[side] = {"ok": False, "reason": "whole_line_transition_u_span_invalid"}
                continue
            join_xy = np.asarray(interpolator(join_u), np.float64).reshape(2)
            join_du = np.asarray(interpolator.derivative()(join_u), np.float64).reshape(2)
            source_join_t = float(join_xy @ normal)
            target_t = float(handoff["target_t"])
            ref_t = np.linspace(source_join_t, target_t,
                                max(65, int(math.ceil(abs(target_t - source_join_t) / 0.25)) + 1))
            ref_derivative = np.asarray(reference["derivative_s"](ref_t, 1), np.float64)
            ref_speed = np.sqrt(1.0 + ref_derivative * ref_derivative)
            ref_length = float(np.sum(0.5 * (ref_speed[:-1] + ref_speed[1:]) *
                                     np.abs(np.diff(ref_t)))) if len(ref_t) > 1 else 0.0
            ref_length = max(ref_length, float(stroke), 1e-3)
            tangent_u = np.asarray(handoff["tangent_u"], np.float64)
            if side == "left":
                transition = (params >= endpoint_u - 1e-8) & (params <= join_u + 1e-8)
                q = (params[transition] - endpoint_u) / span_u
                p0, p1 = np.asarray(handoff["xy"], np.float64), join_xy
                m0, m1 = tangent_u * ref_length, join_du * span_u
            else:
                transition = (params >= join_u - 1e-8) & (params <= endpoint_u + 1e-8)
                q = (params[transition] - join_u) / span_u
                p0, p1 = join_xy, np.asarray(handoff["xy"], np.float64)
                m0, m1 = join_du * span_u, tangent_u * ref_length
            if int(np.count_nonzero(transition)) < 3:
                side_construction[side] = {"ok": False, "reason": "whole_line_transition_samples_insufficient"}
                continue
            replacement, derivative_q, _ = _hermite_segment(q, p0, p1, m0, m1)
            replacement = np.asarray(replacement, np.float64).reshape(-1, 2)
            updated[transition] = replacement
            if side == "left":
                updated[0] = np.asarray(handoff["xy"], np.float64)
                join_derivative = np.asarray(derivative_q[-1], np.float64)
                expected_join = join_du * span_u
                extension_polyline = replacement
            else:
                updated[-1] = np.asarray(handoff["xy"], np.float64)
                join_derivative = np.asarray(derivative_q[0], np.float64)
                expected_join = join_du * span_u
                extension_polyline = replacement
            derivative_error = float(np.linalg.norm(join_derivative - expected_join) /
                                     max(float(np.linalg.norm(expected_join)), 1e-8))
            derivative_norms = float(np.linalg.norm(join_derivative) * np.linalg.norm(expected_join))
            derivative_angle = float(np.degrees(np.arccos(np.clip(
                float(np.dot(join_derivative, expected_join)) / max(derivative_norms, 1e-12), -1.0, 1.0
            )))) if derivative_norms > 1e-12 else 180.0
            side_construction[side] = {
                "ok": derivative_error <= 1e-3,
                "reason": None if derivative_error <= 1e-3 else "whole_line_join_derivative_mismatch",
                "join_u": join_u, "join_xy": join_xy.tolist(),
                "join_derivative_relative_error": derivative_error,
                "join_derivative_angle_deg": derivative_angle,
                "endpoint_u": endpoint_u, "endpoint_xy": np.asarray(handoff["xy"]).tolist(),
                "endpoint_tangent_u": tangent_u.tolist(),
                "reference_arc_length_px": ref_length,
                "transition_u": [min(endpoint_u, join_u), max(endpoint_u, join_u)],
                "construction": "single_cubic_hermite",
                "extension_polyline_xy": extension_polyline.tolist(),
            }

        if not all(value.get("ok") for value in side_construction.values()):
            row_record["construction"] = side_construction
            row_record["reason"] = "whole_line_hermite_construction_failed"
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            report["rows"].append(row_record)
            row_diag["whole_line_trend"] = row_record
            continue

        direct_residuals = []
        source_points = np.asarray(reference["source_points"], np.float64)
        reliable_mask = np.asarray(reference["reliable_source_mask"], bool)
        excluded_set = set(reference["excluded_source_indices"])
        source_u_values = np.asarray(reference["source_u"], np.float64)
        for point_index in np.flatnonzero(reliable_mask):
            if int(point_index) in excluded_set:
                continue
            u_value = float(source_u_values[point_index])
            if u_value < float(us[2]) or u_value > float(us[-3]):
                _, distance, _ = _closest_arc(updated[params <= us[2]] if u_value < us[2]
                                               else updated[params >= us[-3]],
                                              source_points[point_index].astype(np.float32))
                direct_residuals.append(float(distance))
        middle_change = float(np.max(np.linalg.norm(updated[(params >= us[2]) & (params <= us[-3])] -
                                                    poly[(params >= us[2]) & (params <= us[-3])], axis=1)))
        updated_track = {
            **base, "polyline": updated.astype(np.float32).tolist(),
            "parameter_values": params.astype(np.float32).tolist(),
            "state": "surface_fitted_with_whole_line_edges",
            "latitude_edge_revision": WHOLE_LATITUDE_TREND_REVISION,
            "edge_extension_polylines": {
                "left": side_construction["left"]["extension_polyline_xy"],
                "right": side_construction["right"]["extension_polyline_xy"],
            },
            "inferred_edge_segments": [side_construction[side]["extension_polyline_xy"]
                                        for side in ("left", "right")],
            "whole_line_outlier_source_indices": reference["excluded_source_indices"],
        }
        latitudes[row] = updated_track
        row_record.update({
            "status": "applied", "construction": side_construction,
            "middle_max_change_px": middle_change,
            "nonexcluded_direct_edge_residual_p95_px": float(np.percentile(direct_residuals, 95)) if direct_residuals else None,
            "nonexcluded_direct_edge_residual_max_px": float(np.max(direct_residuals)) if direct_residuals else None,
            "handoff_records": handoffs,
        })
        row_record["left"] = {key: value for key, value in handoffs["left"].items()
                               if key not in {"extension_curve_xy", "tangent_u"}}
        row_record["right"] = {key: value for key, value in handoffs["right"].items()
                                if key not in {"extension_curve_xy", "tangent_u"}}
        report["timings_s"]["hermite_construction_s"] += time.perf_counter() - phase
        report["rows"].append(row_record)
        row_diag["whole_line_trend"] = row_record
        row_diag["whole_line_row_status"] = "applied"
        row_diag["left_extension_px"] = float(handoffs["left"]["extension_arc_px"])
        row_diag["right_extension_px"] = float(handoffs["right"]["extension_arc_px"])
        row_diag["left_extension_source"] = handoffs["left"]["tier"]
        row_diag["right_extension_source"] = handoffs["right"]["tier"]
        row_diag["inferred_segments"] = updated_track["inferred_edge_segments"]
        row_diag["tangent_continuity_max_deg"] = max(
            float(side_construction[side]["join_derivative_angle_deg"])
            for side in ("left", "right")
        )

    interior_records = [item for item in report["rows"] if item.get("row") not in {0, len(vs) - 1}]
    applied_count = sum(item.get("status") == "applied" for item in interior_records)
    report["applied_row_count"] = int(applied_count)
    report["interior_row_count"] = int(len(interior_records))
    report["ok"] = bool(interior_records) and applied_count == len(interior_records)
    report["partial"] = applied_count > 0 and not report["ok"]
    report["reason"] = None if report["ok"] else "whole_line_rows_incomplete"
    report["timings_s"]["total_s"] = time.perf_counter() - started
    return report


def _sample_polyline_at_arc(points: np.ndarray, arc: np.ndarray, value: float) -> np.ndarray:
    points = np.asarray(points, np.float64).reshape(-1, 2)
    arc = np.asarray(arc, np.float64).reshape(-1)
    if len(points) < 2 or len(arc) != len(points):
        raise ValueError("invalid_polyline_arc_table")
    value = float(np.clip(value, arc[0], arc[-1]))
    index = int(np.clip(np.searchsorted(arc, value, side="right") - 1, 0, len(arc) - 2))
    span = float(arc[index + 1] - arc[index])
    fraction = 0.0 if span <= 1e-12 else (value - float(arc[index])) / span
    return points[index] * (1.0 - fraction) + points[index + 1] * fraction


def _visible_mesh_polygon(meridians: list[dict[str, Any]],
                          latitudes: list[dict[str, Any]]) -> np.ndarray:
    left = np.asarray(meridians[0].get("polyline", []), np.float64).reshape(-1, 2)
    right = np.asarray(meridians[-1].get("polyline", []), np.float64).reshape(-1, 2)
    top = np.asarray(latitudes[0].get("polyline", []), np.float64).reshape(-1, 2)
    bottom = np.asarray(latitudes[-1].get("polyline", []), np.float64).reshape(-1, 2)
    if min(len(left), len(right), len(top), len(bottom)) < 2:
        return np.empty((0, 2), np.float32)
    polygon = np.vstack((left, bottom[::-1], right[::-1], top))
    return polygon.astype(np.float32)


def _point_inside_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    polygon = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    point = np.asarray(point, np.float64).reshape(2)
    return bool(len(polygon) >= 4 and cv2.pointPolygonTest(
        polygon, (float(point[0]), float(point[1])), False) > 0.0
    )


def _integrate_whole_line_outward(
    join_xy: np.ndarray, join_du: np.ndarray, join_u: float, endpoint_u: float,
    endpoint_t: float, reference: dict[str, Any], edge: np.ndarray, polygon: np.ndarray,
    axis: np.ndarray, normal: np.ndarray, stroke: float, image_shape: tuple[int, int],
    latitude_mask: np.ndarray,
) -> dict[str, Any]:
    """Continue the full-line curvature from a fixed mesh join to its first contour exit."""
    support_min, support_max = map(float, reference["support_t_range"])
    join_xy = np.asarray(join_xy, np.float64).reshape(2)
    join_du = np.asarray(join_du, np.float64).reshape(2)
    axis = np.asarray(axis, np.float64).reshape(2)
    normal = np.asarray(normal, np.float64).reshape(2)
    core_join_xy = join_xy.copy()
    join_t = float(core_join_xy @ normal)
    support_t_range = np.asarray(reference.get("support_t_range", []), np.float64).reshape(-1)
    if len(support_t_range) != 2 or not np.all(np.isfinite(support_t_range)):
        return {"ok": False, "reason": "whole_line_reference_support_range_invalid",
                "join_xy": core_join_xy.tolist(), "trajectory_xy": [core_join_xy.tolist()]}
    t_direction = float(np.sign(float(endpoint_t) - join_t))
    u_direction = float(np.sign(float(endpoint_u) - float(join_u)))
    if t_direction == 0.0 or u_direction == 0.0:
        return {"ok": False, "reason": "whole_line_outward_direction_ambiguous"}
    support_intervals = [tuple(map(float, item)) for item in reference.get("support_intervals_t", [])]
    if not support_intervals:
        return {"ok": False, "reason": "whole_line_reliable_support_intervals_missing",
                "trajectory_xy": [core_join_xy.tolist()]}

    outer_support_t = (min(low for low, _ in support_intervals) if t_direction < 0
                       else max(high for _, high in support_intervals))
    support_arc = float(reference.get("observed_support_arc_length_px",
                                      reference.get("support_arc_length_px", 0.0)))
    decay_length = max(4.0 * float(stroke), support_arc / 4.0)
    outer_curvature = float(reference["curvature"](outer_support_t))
    oriented_outer_curvature = t_direction * outer_curvature
    prefix_arc = 0.0
    prefix_theta = None
    prefix_integration_s = 0.0
    prefix_unverified_arc = 0.0
    prefix_is_outward = False
    if not float(support_t_range[0]) - 1e-8 <= join_t <= float(support_t_range[1]) + 1e-8:
        boundary_t = float(support_t_range[0] if join_t < support_t_range[0] else support_t_range[1])
        delta_to_join = join_t - boundary_t
        prefix_arc_sign = float(np.sign(delta_to_join) * t_direction)
        if prefix_arc_sign == 0.0:
            return {"ok": False, "reason": "whole_line_join_extension_direction_ambiguous",
                    "join_xy": core_join_xy.tolist(), "join_t": join_t,
                    "support_t_range": support_t_range.tolist(),
                    "trajectory_xy": [core_join_xy.tolist()]}
        boundary_curvature = float(reference["curvature"](boundary_t))
        boundary_oriented_curvature = t_direction * boundary_curvature
        support_s = float(reference["evaluate_s"](boundary_t))
        support_slope = float(reference["derivative_s"](boundary_t, 1))
        prefix_theta0 = math.atan2(t_direction * support_slope, t_direction)

        def prefix_derivative(arc_value: float, _state: np.ndarray) -> tuple[float, float, float]:
            theta = float(_state[2])
            curvature_value = boundary_oriented_curvature * math.exp(-abs(float(arc_value)) / decay_length)
            return math.cos(theta), math.sin(theta), curvature_value

        def prefix_join_event(_arc: float, state: np.ndarray) -> float:
            return float(np.sign(delta_to_join)) * (float(state[0]) - join_t)

        prefix_join_event.terminal = True
        prefix_join_event.direction = 1.0
        prefix_started = time.perf_counter()
        try:
            prefix_solution = solve_ivp(
                prefix_derivative, (0.0, prefix_arc_sign * max(8.0 * float(stroke),
                                                                4.0 * abs(delta_to_join))),
                (boundary_t, support_s, prefix_theta0), method="RK45", events=[prefix_join_event],
                rtol=1e-8, atol=1e-9, max_step=0.5,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            return {"ok": False, "reason": "whole_line_reference_to_join_extension_failed",
                    "detail": str(exc), "trajectory_xy": [core_join_xy.tolist()]}
        prefix_elapsed = time.perf_counter() - prefix_started
        if not len(prefix_solution.t_events) or not len(prefix_solution.t_events[0]):
            prefix_path = (normal[None, :] * prefix_solution.y[0, :, None] +
                           axis[None, :] * prefix_solution.y[1, :, None])
            return {"ok": False, "reason": "whole_line_reference_to_join_not_reached",
                    "join_t": join_t, "support_boundary_t": boundary_t,
                    "trajectory_xy": prefix_path.tolist(),
                    "curvature_integration_s": prefix_elapsed}
        prefix_state = np.asarray(prefix_solution.y[:, -1], np.float64)
        join_s, prefix_theta = float(prefix_state[1]), float(prefix_state[2])
        prefix_arc = abs(float(prefix_solution.t[-1]))
        prefix_integration_s = prefix_elapsed
        prefix_unverified_arc = prefix_arc
        prefix_is_outward = prefix_arc_sign > 0.0
    else:
        join_s = float(reference["evaluate_s"](join_t))
    reference_join_xy = normal * join_t + axis * join_s
    if not _point_inside_polygon(reference_join_xy, polygon):
        return {"ok": False, "reason": "whole_line_join_outside_visible_mesh",
                "join_xy": core_join_xy.tolist(), "reference_join_xy": reference_join_xy.tolist(),
                "trajectory_xy": [reference_join_xy.tolist()]}

    if prefix_theta is None:
        reference_slope = float(reference["derivative_s"](join_t, 1))
        theta_start = math.atan2(t_direction * reference_slope, t_direction)
    else:
        theta_start = prefix_theta
    tangent_start = normal * math.cos(theta_start) + axis * math.sin(theta_start)
    tangent_norm = float(np.linalg.norm(tangent_start))
    if tangent_norm <= 1e-8:
        return {"ok": False, "reason": "whole_line_join_tangent_degenerate",
                "trajectory_xy": [reference_join_xy.tolist()]}
    tangent_start /= tangent_norm
    start_dt = float(tangent_start @ normal)
    if start_dt * t_direction <= 0.05:
        return {"ok": False, "reason": "whole_line_join_tangent_not_outward",
                "join_xy": core_join_xy.tolist(), "reference_join_xy": reference_join_xy.tolist(),
                "t_direction": t_direction, "join_tangent_xy": tangent_start.tolist(),
                "trajectory_xy": [reference_join_xy.tolist()]}
    theta_start = math.atan2(float(tangent_start @ axis), float(tangent_start @ normal))
    initial_outside_arc = (prefix_arc if prefix_is_outward else
                           max(0.0, t_direction * (join_t - outer_support_t)) /
                           max(abs(start_dt), 0.05))

    def is_supported(t_value: float) -> bool:
        return any(low - 1e-8 <= t_value <= high + 1e-8 for low, high in support_intervals)

    def curvature_at(t_value: float, theta: float, extrapolated_arc: float) -> float:
        if support_min - 1e-8 <= t_value <= support_max + 1e-8:
            if t_direction * (t_value - outer_support_t) > 0.0:
                return oriented_outer_curvature * math.exp(-max(0.0, extrapolated_arc) / decay_length)
            return t_direction * float(reference["curvature"](
                float(np.clip(t_value, support_min, support_max))
            ))
        nearest = float(support_min if t_value < support_min else support_max)
        boundary_kappa = t_direction * float(reference["curvature"](nearest))
        if t_direction * (t_value - outer_support_t) > 0.0:
            return boundary_kappa * math.exp(-max(0.0, extrapolated_arc) / decay_length)
        normal_speed = max(abs(math.cos(theta)), 0.05)
        inward_arc = abs(float(t_value) - nearest) / normal_speed
        return boundary_kappa * math.exp(-inward_arc / decay_length)

    height, width = int(image_shape[0]), int(image_shape[1])
    margin = 24.0
    polygon_cv = np.asarray(polygon, np.float32).reshape(-1, 1, 2)

    def mesh_exit_event(_arc: float, state: np.ndarray) -> float:
        image_point = normal * float(state[0]) + axis * float(state[1])
        return float(cv2.pointPolygonTest(
            polygon_cv, (float(image_point[0]), float(image_point[1])), True
        ))

    mesh_exit_event.terminal = True
    mesh_exit_event.direction = -1.0
    events = [mesh_exit_event]
    for coordinate, limit, sign in ((0, -margin, 1.0), (0, width + margin, -1.0),
                                    (1, -margin, 1.0), (1, height + margin, -1.0)):
        def make_event(axis_index: int, bound: float, direction: float):
            def event(_arc, state):
                image_point = normal * float(state[0]) + axis * float(state[1])
                return direction * (float(image_point[axis_index]) - bound)
            event.terminal = True
            event.direction = -1.0
            return event
        events.append(make_event(coordinate, limit, sign))

    def derivative(_arc, state):
        t_value, s_value, theta, extrapolated_arc, _unverified_arc = map(float, state)
        outside = t_direction * (t_value - outer_support_t) > 0.0
        return (math.cos(theta), math.sin(theta),
                curvature_at(t_value, theta, extrapolated_arc),
                1.0 if outside else 0.0,
                0.0 if is_supported(t_value) else 1.0)

    image_diagonal = math.hypot(width, height)
    max_arc = max(256.0, 2.0 * image_diagonal)
    integration_started = time.perf_counter()
    try:
        solution = solve_ivp(
            derivative, (0.0, max_arc),
        (join_t, join_s, theta_start, initial_outside_arc, prefix_unverified_arc),
            method="RK45", dense_output=True, events=events,
            rtol=1e-8, atol=1e-9, max_step=1.0,
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return {"ok": False, "reason": "whole_line_curvature_integration_failed",
                "detail": str(exc), "trajectory_xy": [join_xy.tolist()]}
    integration_elapsed = prefix_integration_s + time.perf_counter() - integration_started
    end_arc = float(solution.t[-1]) if len(solution.t) else 0.0
    if end_arc <= 1e-6 or solution.sol is None:
        return {"ok": False, "reason": "whole_line_curvature_integration_empty",
                "trajectory_xy": [join_xy.tolist()]}
    arc_samples = np.unique(np.concatenate((np.arange(0.0, end_arc, 0.5), [end_arc])))
    states = np.asarray(solution.sol(arc_samples), np.float64).T
    mesh_exit_found = bool(len(solution.t_events) and len(solution.t_events[0]))
    if not mesh_exit_found:
        trajectory = normal[None, :] * states[:, 0:1] + axis[None, :] * states[:, 1:2]
        return {"ok": False, "reason": "whole_line_mesh_exit_not_reached",
                "join_xy": core_join_xy.tolist(), "reference_join_xy": reference_join_xy.tolist(),
                "trajectory_xy": trajectory.tolist(), "trajectory_arc_px": arc_samples.tolist(),
                "support_intervals_t": [list(item) for item in support_intervals],
                "curvature_integration_s": integration_elapsed}
    tangent_projection = t_direction * np.cos(states[:, 2])
    if float(np.min(tangent_projection)) <= 0.05:
        return {"ok": False, "reason": "whole_line_extrapolation_reverses_or_turns_vertical",
                "minimum_outward_speed": float(np.min(tangent_projection)),
                "trajectory_xy": (normal[None, :] * states[:, 0:1] +
                                  axis[None, :] * states[:, 1:2]).tolist(),
                "trajectory_arc_px": arc_samples.tolist()}
    trajectory = normal[None, :] * states[:, 0:1] + axis[None, :] * states[:, 1:2]
    edge_points, edge_arc = _arc_table(np.asarray(edge, np.float32))
    intersection_started = time.perf_counter()
    path_points, path_arc = _arc_table(trajectory.astype(np.float32))
    if not _point_inside_polygon(path_points[0], polygon):
        return {"ok": False, "reason": "whole_line_trajectory_start_outside_visible_mesh",
                "trajectory_xy": trajectory.tolist(), "trajectory_arc_px": arc_samples.tolist(),
                "reference_join_xy": reference_join_xy.tolist()}

    exit_xy = trajectory[-1]
    edge_arc_value, edge_distance, edge_projected = _closest_arc(
        edge_points.astype(np.float32), exit_xy.astype(np.float32)
    )
    if float(edge_distance) > max(1.0, 0.5 * float(stroke)):
        return {"ok": False, "reason": "whole_line_first_mesh_exit_is_not_corresponding_side",
                "first_exit_xy": exit_xy.tolist(), "expected_side_distance_px": float(edge_distance),
                "trajectory_xy": trajectory.tolist(), "trajectory_arc_px": arc_samples.tolist(),
                "support_intervals_t": [list(item) for item in support_intervals],
                "intersection_elapsed_s": time.perf_counter() - intersection_started}
    hit_arc = float(arc_samples[-1])
    hit = {"xy": np.asarray(edge_projected, np.float64), "s_first": hit_arc,
           "s_second": float(edge_arc_value)}
    theta_at_hit = float(np.interp(hit_arc, arc_samples, states[:, 2]))
    outward_tangent = normal * math.cos(theta_at_hit) + axis * math.sin(theta_at_hit)
    outward_tangent /= max(float(np.linalg.norm(outward_tangent)), 1e-12)
    endpoint_tangent_u = outward_tangent * u_direction
    unverified_length = max(0.0, float(states[-1, 4]))
    external_length = max(0.0, float(states[-1, 3]))
    target_xy = np.asarray(hit["xy"], np.float64)
    internal_support_gaps = [dict(item) for item in reference.get("internal_support_gaps", [])]
    max_internal_gap = max((float(item.get("arc_length_px", 0.0))
                            for item in internal_support_gaps), default=0.0)
    short_limit = 6.0 * float(stroke)
    tier = ("direct_contour_contact" if unverified_length <= 0.25 and
            _point_supported(latitude_mask, target_xy, max(1.0, 0.75 * float(stroke)))
            else "short_inferred")
    if external_length > short_limit:
        tier = "long_extrapolation_unverified"
    elif max_internal_gap > short_limit:
        tier = "long_missing_support_unverified"
    hit_point_index = int(np.clip(np.searchsorted(path_arc, hit_arc, side="right") - 1,
                                  0, len(path_arc) - 2))
    curvature_history = np.asarray([
        curvature_at(float(state[0]), float(state[2]), float(state[3])) for state in states
    ], np.float64)
    beyond_support = t_direction * (states[:, 0] - outer_support_t) >= 0.0
    decayed_curvature = np.abs(curvature_history[beyond_support])
    curvature_decay_monotone = (len(decayed_curvature) < 2 or
                                bool(np.all(np.diff(decayed_curvature) <= 1e-8)))
    return {
        "ok": True, "reason": None, "xy": target_xy,
        "arc_px": float(hit.get("s_second", 0.0)),
        "extension_arc_px": hit_arc, "join_to_boundary_arc_px": hit_arc,
        "unverified_length_px": unverified_length, "tier": tier,
        "external_extrapolation_length_px": external_length,
        "internal_unverified_length_px": max(0.0, unverified_length - external_length),
        "internal_support_gaps": internal_support_gaps,
        "max_internal_support_gap_px": max_internal_gap,
        "short_inference_limit_px": short_limit,
        "target_t": float(target_xy @ normal),
        "outward_tangent_xy": outward_tangent,
        "tangent_u": endpoint_tangent_u,
        "slope_ds_dt": float(math.tan(theta_at_hit)) if abs(math.cos(theta_at_hit)) > 0.05 else None,
        "boundary_curvature_per_px": float(curvature_history[hit_point_index]),
        "curvature_abs_max_per_px": float(np.max(np.abs(curvature_history))),
        "curvature_abs_at_support_exit_per_px": abs(oriented_outer_curvature),
        "curvature_abs_at_boundary_per_px": abs(float(curvature_history[hit_point_index])),
        "curvature_decay_monotone_after_support": curvature_decay_monotone,
        "candidate_count": 1,
        "curvature_integration_s": integration_elapsed,
        "intersection_elapsed_s": time.perf_counter() - intersection_started,
        "all_exit_hits": [{"xy": np.asarray(hit["xy"]).tolist(),
                            "trajectory_arc_px": hit_arc,
                            "contour_arc_px": float(hit.get("s_second", 0.0))}],
        "trajectory_xy": trajectory.tolist(), "trajectory_arc_px": arc_samples.tolist(),
        "support_t_range": [support_min, support_max],
        "support_intervals_t": [list(item) for item in support_intervals],
        "decay_length_px": decay_length,
        "minimum_outward_speed": float(np.min(tangent_projection)),
        "core_join_xy": core_join_xy.tolist(),
        "reference_join_xy": reference_join_xy.tolist(),
        "reference_to_frozen_join_delta_px": float(np.linalg.norm(reference_join_xy - core_join_xy)),
    }


def _resolve_final_edge_intersection(
    latitude_polyline: np.ndarray, meridian_polyline: np.ndarray,
) -> dict[str, Any]:
    """Resolve a mutable edge node from the final serialized curves only."""
    candidates = _polyline_intersections(
        np.asarray(latitude_polyline, np.float32), np.asarray(meridian_polyline, np.float32)
    )
    if len(candidates) != 1:
        return {
            "ok": False,
            "reason": "latitude_meridian_intersection_ambiguous" if len(candidates) > 1
                     else "latitude_meridian_intersection_missing",
            "candidate_count": int(len(candidates)),
        }
    xy = np.asarray(candidates[0]["xy"], np.float32)
    s_mer, d_mer, _ = _closest_arc(np.asarray(meridian_polyline, np.float32), xy)
    s_lat, d_lat, _ = _closest_arc(np.asarray(latitude_polyline, np.float32), xy)
    max_distance = max(float(d_mer), float(d_lat))
    if max_distance > 0.001:
        return {
            "ok": False, "reason": "latitude_meridian_intersection_precision_exceeded",
            "candidate_count": 1, "xy": xy.tolist(),
            "meridian_distance_px": float(d_mer), "latitude_distance_px": float(d_lat),
            "tolerance_px": 0.001,
        }
    return {
        "ok": True, "xy": xy, "s_mer": float(s_mer), "s_lat": float(s_lat),
        "meridian_distance_px": float(d_mer), "latitude_distance_px": float(d_lat),
        "candidate_count": 1, "tolerance_px": 0.001,
    }


def _assess_whole_line_edge_support(
    evidence_residuals: list[float], stroke: float, construction_ok: bool,
    handoff: dict[str, Any], reference: dict[str, Any], *,
    defer_long_exterior_decision: bool = False,
) -> dict[str, Any]:
    """Keep direct evidence and bounded same-row inference as distinct outcomes."""
    values = np.asarray(evidence_residuals, np.float64).reshape(-1)
    p95 = float(np.percentile(values, 95)) if len(values) else None
    maximum = float(np.max(values)) if len(values) else None
    direct_ok = bool(len(values)) and p95 <= float(stroke) and maximum <= 2.0 * float(stroke)
    tier = str(handoff.get("tier", "unverified"))
    short_limit = 6.0 * float(stroke)
    gaps = [dict(item) for item in handoff.get(
        "internal_support_gaps", reference.get("internal_support_gaps", []))]
    max_gap = max((float(item.get("arc_length_px", 0.0)) for item in gaps), default=0.0)
    external = float(handoff.get("external_extrapolation_length_px", float("inf")))
    supported_inference = bool(
        not len(values) and tier in {"short_inferred", "long_extrapolation_unverified"} and
        reference.get("ok") and float(reference.get("support_arc_length_px", 0.0)) > 0.0 and
        (defer_long_exterior_decision or external <= short_limit) and max_gap <= short_limit and
        int(handoff.get("candidate_count", 0)) == 1 and
        float(handoff.get("minimum_outward_speed", 0.0)) > 0.05 and
        len(handoff.get("trajectory_xy", [])) >= 2
    )
    accepted = bool(direct_ok or supported_inference)
    long_reason = (
        "whole_line_internal_support_gap_requires_review"
        if tier == "long_missing_support_unverified" or max_gap > short_limit else
        "whole_line_long_extrapolation_requires_manual_review"
        if tier == "long_extrapolation_unverified" and not defer_long_exterior_decision else None
    )
    reason = (long_reason or
              ("whole_line_edge_lacks_supported_direct_or_inferred_evidence"
               if not accepted else
               "whole_line_edge_evidence_residual_exceeds_tolerance"
               if len(values) and not direct_ok else None))
    return {
        "direct_evidence_ok": bool(direct_ok),
        "supported_short_inference": bool(supported_inference),
        "supported_inference_candidate": bool(supported_inference),
        "evidence_accepted": accepted,
        "technical_ok": bool(construction_ok and accepted and long_reason is None),
        "exterior_decision_deferred": bool(defer_long_exterior_decision and tier == "long_extrapolation_unverified"),
        "evidence_state": "supported_inference_candidate" if supported_inference and tier == "long_extrapolation_unverified" else
                          "supported_short_inference" if supported_inference else
                          "passed" if direct_ok else
                          "lack_evidence" if not len(values) else "residual_exceeds_tolerance",
        "reason": reason,
        "residual_p95_px": p95, "residual_max_px": maximum,
        "internal_support_gaps": gaps, "max_internal_support_gap_px": max_gap,
        "external_extrapolation_length_px": external,
        "short_inference_limit_px": short_limit,
    }


def _point_tangent_at_polyline_arc(polyline: np.ndarray, arc_value: float) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(polyline, np.float64).reshape(-1, 2)
    if len(points) < 2:
        raise ValueError("polyline_requires_two_points")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(lengths)))
    index = int(np.clip(np.searchsorted(arc, float(arc_value), side="right") - 1, 0, len(points) - 2))
    span = float(arc[index + 1] - arc[index])
    if span <= 1e-10:
        raise ValueError("polyline_has_degenerate_arc_segment")
    fraction = float(np.clip((float(arc_value) - float(arc[index])) / span, 0.0, 1.0))
    tangent = (points[index + 1] - points[index]) / span
    point = points[index] * (1.0 - fraction) + points[index + 1] * fraction
    return point, tangent


def _signed_polygon_distance_gradient(point: np.ndarray, polygon: np.ndarray) -> tuple[float, np.ndarray]:
    point = np.asarray(point, np.float64).reshape(2)
    vertices = np.asarray(polygon, np.float64).reshape(-1, 2)
    starts, deltas = vertices, np.roll(vertices, -1, axis=0) - vertices
    denom = np.maximum(np.sum(deltas * deltas, axis=1), 1e-18)
    fraction = np.clip(np.sum((point - starts) * deltas, axis=1) / denom, 0.0, 1.0)
    projections = starts + fraction[:, None] * deltas
    offsets = point[None, :] - projections
    distances = np.linalg.norm(offsets, axis=1)
    edge_index = int(np.argmin(distances))
    distance = float(distances[edge_index])
    inside = _point_inside_polygon(point, vertices)
    sign = 1.0 if inside else -1.0
    if distance <= 1e-12:
        tangent = deltas[edge_index] / max(float(np.linalg.norm(deltas[edge_index])), 1e-12)
        orientation = float(np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1) -
                                   vertices[:, 1] * np.roll(vertices[:, 0], -1)))
        inward = np.asarray([-tangent[1], tangent[0]]) * (1.0 if orientation > 0 else -1.0)
        return 0.0, inward
    gradient = sign * offsets[edge_index] / distance
    return sign * distance, gradient


def _hermite_parameter_state(
    variables: np.ndarray, q: np.ndarray, join_xy: np.ndarray, join_derivative_q: np.ndarray,
    edge: np.ndarray, edge_arc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(variables, np.float64).reshape(3)
    q = np.asarray(q, np.float64).reshape(-1)
    endpoint_xy, endpoint_edge_tangent = _point_tangent_at_polyline_arc(edge, float(x[0]))
    m1 = x[1:3]
    t = q
    t2, t3 = t * t, t * t * t
    h00, h10, h01, h11 = 2*t3 - 3*t2 + 1, t3 - 2*t2 + t, -2*t3 + 3*t2, t3 - t2
    d00, d10, d01, d11 = 6*t2 - 6*t, 3*t2 - 4*t + 1, -6*t2 + 6*t, 3*t2 - 2*t
    dd00, dd10, dd01, dd11 = 12*t - 6, 6*t - 4, -12*t + 6, 6*t - 2
    p0 = np.asarray(join_xy, np.float64).reshape(2)
    m0 = np.asarray(join_derivative_q, np.float64).reshape(2)
    points = h00[:, None] * p0 + h10[:, None] * m0 + h01[:, None] * endpoint_xy + h11[:, None] * m1
    first = d00[:, None] * p0 + d10[:, None] * m0 + d01[:, None] * endpoint_xy + d11[:, None] * m1
    second = dd00[:, None] * p0 + dd10[:, None] * m0 + dd01[:, None] * endpoint_xy + dd11[:, None] * m1
    eye = np.eye(2, dtype=np.float64)
    point_jac = np.empty((len(q), 2, 3), np.float64)
    first_jac = np.empty_like(point_jac)
    second_jac = np.empty_like(point_jac)
    point_jac[:, :, 0] = h01[:, None] * endpoint_edge_tangent
    point_jac[:, :, 1:] = h11[:, None, None] * eye[None, :, :]
    first_jac[:, :, 0] = d01[:, None] * endpoint_edge_tangent
    first_jac[:, :, 1:] = d11[:, None, None] * eye[None, :, :]
    second_jac[:, :, 0] = dd01[:, None] * endpoint_edge_tangent
    second_jac[:, :, 1:] = dd11[:, None, None] * eye[None, :, :]
    return points, first, second, point_jac, first_jac, second_jac


def _corner_handoff_arc_bounds(
    row: int, side: str, side_data: dict[str, Any], row_records: list[dict[str, Any]],
    stroke: float,
) -> dict[str, Any]:
    direction = float(side_data.get("direction", 0.0))
    nominal = np.asarray(side_data.get("nominal_arc", []), np.float64).reshape(-1)
    if direction == 0 or row < 1 or row >= len(nominal) - 1:
        return {"ok": False, "reason": "corner_handoff_row_or_boundary_domain_invalid"}
    by_row = {int(item.get("row", -1)): item for item in row_records}

    def neighbor_arc(index: int, step: int) -> tuple[float | None, int | None, str | None]:
        cursor = index + step
        while 0 <= cursor < len(nominal):
            item = by_row.get(cursor)
            if cursor in {0, len(nominal) - 1}:
                return float(nominal[cursor]), cursor, "fixed_corner"
            if item is not None and item.get("status") != "removed_incomplete":
                handoff = item.get("handoff_records", {}).get(side, {})
                if handoff.get("ok") and handoff.get("arc_px") is not None:
                    return float(handoff["arc_px"]), cursor, "reliable_handoff"
            cursor += step
        return None, None, None

    previous_arc, previous_row, previous_kind = neighbor_arc(int(row), -1)
    next_arc, next_row, next_kind = neighbor_arc(int(row), 1)
    if previous_arc is None or next_arc is None:
        return {"ok": False, "reason": "corner_handoff_neighbor_support_missing",
                "previous_row": previous_row, "next_row": next_row}
    oriented_previous, oriented_next = direction * previous_arc, direction * next_arc
    margin = max(0.25, 0.1 * float(stroke)) + 0.01
    if oriented_next - oriented_previous <= 2.0 * margin:
        return {"ok": False, "reason": "corner_handoff_legal_interval_collapsed",
                "previous_row": previous_row, "next_row": next_row,
                "previous_arc_px": previous_arc, "next_arc_px": next_arc,
                "order_margin_px": margin}
    first = previous_arc + direction * margin
    second = next_arc - direction * margin
    return {"ok": True, "arc_bounds_px": [float(min(first, second)), float(max(first, second))],
            "previous_row": previous_row, "next_row": next_row,
            "previous_kind": previous_kind, "next_kind": next_kind,
            "previous_arc_px": previous_arc, "next_arc_px": next_arc,
            "order_margin_px": margin, "numeric_safety_px": 0.01,
            "boundary_arc_direction": direction}


def _fit_corner_aware_handoff(
    *, side: str, edge: np.ndarray, polygon: np.ndarray, arc_bounds_px: tuple[float, float],
    join_xy: np.ndarray, join_du: np.ndarray, join_u: float, endpoint_u: float,
    axis: np.ndarray, normal: np.ndarray, normal_u_direction: float, stroke: float,
    latitude_mask: np.ndarray,
    trajectory_xy: np.ndarray, attempted_exit_xy: np.ndarray, frozen_endpoint_xy: np.ndarray,
    adjacent_latitudes: tuple[dict[str, Any], dict[str, Any]],
    reference: dict[str, Any], max_iterations: int = 100,
) -> dict[str, Any]:
    """Jointly optimize a contour endpoint and its Hermite end derivative."""
    started = time.perf_counter()
    edge = np.asarray(edge, np.float64).reshape(-1, 2)
    polygon = np.asarray(polygon, np.float64).reshape(-1, 2)
    trajectory = np.asarray(trajectory_xy, np.float64).reshape(-1, 2)
    join_xy = np.asarray(join_xy, np.float64).reshape(2)
    join_du = np.asarray(join_du, np.float64).reshape(2)
    axis = np.asarray(axis, np.float64).reshape(2)
    normal = np.asarray(normal, np.float64).reshape(2)
    delta_u = float(endpoint_u) - float(join_u)
    if (side not in {"left", "right"} or len(edge) < 2 or len(polygon) < 4 or
            len(trajectory) < 3 or abs(delta_u) <= 1e-9 or float(np.linalg.norm(join_du)) <= 1e-9):
        return {"ok": False, "reason": "corner_handoff_inputs_invalid",
                "elapsed_s": float(time.perf_counter() - started)}
    edge_lengths = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    edge_arc = np.concatenate(([0.0], np.cumsum(edge_lengths)))
    arc_low, arc_high = map(float, arc_bounds_px)
    if (not np.isfinite(arc_low + arc_high) or arc_low < -1e-8 or
            arc_high > float(edge_arc[-1]) + 1e-8 or arc_high - arc_low <= 1e-4):
        return {"ok": False, "reason": "corner_handoff_arc_bounds_invalid",
                "arc_bounds_px": [arc_low, arc_high], "boundary_length_px": float(edge_arc[-1]),
                "elapsed_s": float(time.perf_counter() - started)}

    source_u = np.asarray(reference.get("source_u", []), np.float64).reshape(-1)
    source_points = np.asarray(reference.get("source_points", []), np.float64).reshape(-1, 2)
    reliable = np.asarray(reference.get("reliable_source_mask", []), bool).reshape(-1)
    excluded = set(int(index) for index in reference.get("excluded_source_indices", []))
    if len(source_u) != len(source_points) or len(reliable) != len(source_points):
        return {"ok": False, "reason": "corner_handoff_source_evidence_alignment_invalid",
                "elapsed_s": float(time.perf_counter() - started)}
    q_source = (source_u - float(join_u)) / delta_u
    in_transition = reliable & np.isfinite(source_u) & (q_source >= -1e-8) & (q_source <= 1.0 + 1e-8)
    if excluded:
        in_transition &= np.asarray([index not in excluded for index in range(len(source_points))], bool)
    direct_indices = np.flatnonzero(in_transition)
    terminal_indices = direct_indices[q_source[direct_indices] >= 0.65]
    if len(direct_indices) < 2:
        return {"ok": False, "reason": "corner_handoff_reliable_transition_support_insufficient",
                "direct_support_count": int(len(direct_indices)),
                "terminal_support_count": int(len(terminal_indices)),
                "elapsed_s": float(time.perf_counter() - started)}
    terminal_support_state = (
        "direct_support_near_endpoint" if len(terminal_indices) >= 2 else
        "endpoint_inferred_from_supported_whole_line_trend"
    )

    adjacent_models = []
    for track in adjacent_latitudes:
        points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
        params = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
        if len(points) < 2 or len(points) != len(params) or np.any(np.diff(params) <= 0.0):
            return {"ok": False, "reason": "corner_handoff_adjacent_row_parameters_invalid",
                    "elapsed_s": float(time.perf_counter() - started)}
        adjacent_models.append(PchipInterpolator(params, points, axis=0, extrapolate=False))

    attempted_arc, attempted_distance, attempted_projection = _closest_arc(
        edge.astype(np.float32), np.asarray(attempted_exit_xy, np.float32).reshape(2)
    )
    frozen_arc, frozen_distance, frozen_projection = _closest_arc(
        edge.astype(np.float32), np.asarray(frozen_endpoint_xy, np.float32).reshape(2)
    )
    seed_arcs = [float(np.clip(frozen_arc, arc_low, arc_high)),
                 float(np.clip(attempted_arc, arc_low, arc_high)),
                 0.5 * (arc_low + arc_high)]
    unique_seed_arcs = []
    for value in seed_arcs:
        if not unique_seed_arcs or min(abs(value - old) for old in unique_seed_arcs) > 1e-8:
            unique_seed_arcs.append(value)
    q_probe = np.linspace(0.0, 1.0, 31, dtype=np.float64)
    _, approximate_arc = _arc_table(trajectory.astype(np.float32))
    trajectory_length = float(approximate_arc[-1])
    _, first_tangent = _point_tangent_at_polyline_arc(
        trajectory, float(np.clip(trajectory_length, 0.0, trajectory_length))
    )
    outward_sign = float(np.sign(float(normal_u_direction)) * np.sign(delta_u))
    outward_normal = normal * outward_sign
    if float(first_tangent @ outward_normal) <= 0.05:
        first_tangent = attempted_projection - join_xy
        first_tangent /= max(float(np.linalg.norm(first_tangent)), 1e-12)
    if float(first_tangent @ outward_normal) <= 1e-4:
        first_tangent = outward_normal.copy()
    tangent_target = first_tangent / max(float(np.linalg.norm(first_tangent)), 1e-12)
    transition_estimate = max(trajectory_length, float(np.linalg.norm(attempted_projection - join_xy)),
                              float(stroke), 1.0)
    q_count = int(np.clip(math.ceil(1.5 * transition_estimate / 0.5) + 1, 25, 513))
    q_geometry = np.linspace(0.0, 1.0, q_count, dtype=np.float64)
    q_inside = q_geometry[1:-1]
    q_objective = np.linspace(0.0, 1.0, min(65, max(25, q_count)), dtype=np.float64)
    trajectory_arc = np.asarray(approximate_arc, np.float64)
    trajectory_target = np.column_stack([
        np.interp(q_objective * trajectory_length, trajectory_arc, trajectory[:, dim])
        for dim in range(2)
    ])
    q_observed = q_source[direct_indices]
    observed_xy = source_points[direct_indices]
    if len(direct_indices) == 1:
        observation_weights = np.ones(1, np.float64)
    else:
        observed_order = np.argsort(q_observed, kind="stable")
        q_observed, observed_xy = q_observed[observed_order], observed_xy[observed_order]
        direct_indices = direct_indices[observed_order]
        local_steps = np.linalg.norm(np.diff(observed_xy, axis=0), axis=1)
        observation_weights = np.zeros(len(observed_xy), np.float64)
        observation_weights[:-1] += 0.5 * local_steps
        observation_weights[1:] += 0.5 * local_steps
        observation_weights = np.maximum(observation_weights, 1e-6)
        observation_weights /= float(np.sum(observation_weights))
    curvature_scale = max(float(stroke), float(np.linalg.norm(attempted_projection - join_xy)), 1.0)

    def state(x: np.ndarray, q: np.ndarray):
        return _hermite_parameter_state(x, q, join_xy, join_du * delta_u, edge, edge_arc)

    def objective_and_gradient(x: np.ndarray) -> tuple[float, np.ndarray]:
        total = 0.0
        gradient = np.zeros(3, np.float64)
        pos, _, _, jac_pos, _, _ = state(x, q_observed)
        residual = pos - observed_xy
        scale2 = max(float(stroke) ** 2, 1e-8)
        total += float(np.sum(observation_weights * np.sum(residual * residual, axis=1)) / scale2)
        gradient += 2.0 * np.einsum("n,nc,ncj->j", observation_weights, residual, jac_pos) / scale2

        ref_pos, _, _, ref_jac, _, _ = state(x, q_objective)
        ref_residual = ref_pos - trajectory_target
        ref_weights = np.full(len(q_objective), 1.0 / max(1, len(q_objective)), np.float64)
        trajectory_weight = 0.01
        total += trajectory_weight * float(np.sum(ref_weights * np.sum(ref_residual * ref_residual, axis=1)) / scale2)
        gradient += (2.0 * trajectory_weight *
                     np.einsum("n,nc,ncj->j", ref_weights, ref_residual, ref_jac) / scale2)

        m1 = np.asarray(x[1:3], np.float64)
        m1_norm = max(float(np.linalg.norm(m1)), 1e-10)
        unit_m1 = m1 / m1_norm
        tangent_weight = 0.01
        tangent_residual = unit_m1 - tangent_target
        total += tangent_weight * float(np.dot(tangent_residual, tangent_residual))
        tangent_jac = (np.eye(2) - np.outer(unit_m1, unit_m1)) / m1_norm
        gradient[1:3] += 2.0 * tangent_weight * tangent_jac.T @ tangent_residual

        _, first, second, _, first_jac, second_jac = state(x, q_geometry)
        speed = np.maximum(np.linalg.norm(first, axis=1), 1e-9)
        cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        cross_jac = (first_jac[:, 0, :] * second[:, 1, None] -
                     first_jac[:, 1, :] * second[:, 0, None] +
                     first[:, 0, None] * second_jac[:, 1, :] -
                     first[:, 1, None] * second_jac[:, 0, :])
        dot_first = np.einsum("ni,nij->nj", first, first_jac)
        integrand = cross * cross / speed**5
        integrand_jac = (2.0 * cross[:, None] * cross_jac / speed[:, None]**5 -
                         5.0 * cross[:, None]**2 * dot_first / speed[:, None]**7)
        quadrature = np.ones(len(q_geometry), np.float64)
        quadrature[[0, -1]] = 0.5
        quadrature *= float(q_geometry[1] - q_geometry[0])
        curvature_energy = float(np.sum(quadrature * integrand) * curvature_scale**2)
        curvature_lambda = 1e-4
        total += curvature_lambda * curvature_energy
        gradient += curvature_lambda * curvature_scale**2 * np.sum(
            quadrature[:, None] * integrand_jac, axis=0
        )
        return float(total), gradient

    def constraints_and_jacobian(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values: list[np.ndarray] = []
        jacobians: list[np.ndarray] = []
        points, first, _, point_jac, first_jac, _ = state(x, q_geometry)
        inside_values, inside_jac = [], []
        for index, point in enumerate(points[1:-1], start=1):
            signed_distance, grad_distance = _signed_polygon_distance_gradient(point, polygon)
            inside_values.append(signed_distance - 1e-4)
            inside_jac.append(grad_distance @ point_jac[index])
        values.append(np.asarray(inside_values, np.float64))
        jacobians.append(np.asarray(inside_jac, np.float64).reshape(-1, 3))

        normal_steps = outward_sign * (np.diff(points, axis=0) @ normal) + 0.05
        normal_jac = outward_sign * np.einsum(
            "i,nij->nj", normal, np.diff(point_jac, axis=0)
        )
        values.append(normal_steps)
        jacobians.append(normal_jac)

        u_values = float(join_u) + q_geometry * delta_u
        previous_values = np.asarray(adjacent_models[0](u_values), np.float64) @ axis
        next_values = np.asarray(adjacent_models[1](u_values), np.float64) @ axis
        lower = np.minimum(previous_values, next_values)
        upper = np.maximum(previous_values, next_values)
        current = points @ axis
        order_jac = np.einsum("i,nij->nj", axis, point_jac)
        values.extend((current - lower - 1e-3, upper - current - 1e-3))
        jacobians.extend((order_jac, -order_jac))

        speed = np.linalg.norm(first, axis=1)
        speed_jac = np.einsum("ni,nij->nj", first, first_jac) / np.maximum(speed[:, None], 1e-12)
        values.append(speed - 1e-3)
        jacobians.append(speed_jac)

        end_progress = float(np.dot(x[1:3], outward_normal)) - 1e-3
        end_progress_jac = np.asarray([[0.0, outward_normal[0], outward_normal[1]]], np.float64)
        values.append(np.asarray([end_progress], np.float64))
        jacobians.append(end_progress_jac)
        return np.concatenate(values), np.vstack(jacobians)

    def derivative_check(x: np.ndarray) -> dict[str, Any]:
        value, analytic = objective_and_gradient(x)
        numeric = np.zeros(3, np.float64)
        for column in range(3):
            step = 2e-6 * max(1.0, abs(float(x[column])))
            delta = np.zeros(3, np.float64)
            delta[column] = step
            numeric[column] = (objective_and_gradient(x + delta)[0] -
                               objective_and_gradient(x - delta)[0]) / (2.0 * step)
        c_value, c_analytic = constraints_and_jacobian(x)
        c_numeric = np.zeros_like(c_analytic)
        for column in range(3):
            step = 2e-6 * max(1.0, abs(float(x[column])))
            delta = np.zeros(3, np.float64)
            delta[column] = step
            c_numeric[:, column] = (constraints_and_jacobian(x + delta)[0] -
                                     constraints_and_jacobian(x - delta)[0]) / (2.0 * step)

        def errors(analytic_values: np.ndarray, numeric_values: np.ndarray) -> tuple[float, float, bool]:
            difference = np.abs(analytic_values - numeric_values)
            scale = np.maximum(np.abs(analytic_values), np.abs(numeric_values))
            near = scale <= 1e-4
            absolute = float(np.max(difference[near])) if np.any(near) else 0.0
            relative = float(np.max(difference[~near] / np.maximum(scale[~near], 1e-12))) if np.any(~near) else 0.0
            return relative, absolute, bool(relative <= 1e-4 and absolute <= 1e-6)

        obj_relative, obj_absolute, obj_ok = errors(analytic, numeric)
        c_relative, c_absolute, c_ok = errors(c_analytic, c_numeric)
        return {"objective_relative_error": obj_relative, "objective_near_zero_absolute_error": obj_absolute,
                "objective_pass": obj_ok, "constraint_relative_error": c_relative,
                "constraint_near_zero_absolute_error": c_absolute, "constraint_pass": c_ok,
                "objective_value": float(value), "constraint_count": int(len(c_value))}

    initial_results = []
    for seed_arc in unique_seed_arcs:
        seed_endpoint, _ = _point_tangent_at_polyline_arc(edge, seed_arc)
        try:
            trajectory_arc_at_seed, _, _ = _closest_arc(
                trajectory.astype(np.float32), seed_endpoint.astype(np.float32)
            )
            _, seed_tangent = _point_tangent_at_polyline_arc(trajectory, trajectory_arc_at_seed)
        except (ValueError, FloatingPointError):
            seed_tangent = first_tangent.copy()
        if float(seed_tangent @ outward_normal) <= 0.05:
            seed_tangent = first_tangent.copy()
        seed_tangent /= max(float(np.linalg.norm(seed_tangent)), 1e-12)
        derivative_length = max(float(np.linalg.norm(seed_endpoint - join_xy)), float(stroke))
        seed = np.asarray([seed_arc, *(seed_tangent * derivative_length)], np.float64)
        if not initial_results:
            check = derivative_check(seed)
            if not (check["objective_pass"] and check["constraint_pass"]):
                return {"ok": False, "reason": "corner_handoff_analytic_derivative_check_failed",
                        "derivative_check": check, "elapsed_s": float(time.perf_counter() - started)}
        initial_results.append(seed)
    if not initial_results:
        return {"ok": False, "reason": "corner_handoff_initialization_missing",
                "elapsed_s": float(time.perf_counter() - started)}

    derivative_bound = 4.0 * max(transition_estimate, float(stroke), 1.0)
    max_iter_each = max(1, int(max_iterations) // len(initial_results))
    attempts = []
    feasible_results = []
    for seed in initial_results:
        result = minimize(
            lambda x: objective_and_gradient(x)[0], seed,
            jac=lambda x: objective_and_gradient(x)[1], method="SLSQP",
            bounds=[(arc_low, arc_high), (-derivative_bound, derivative_bound),
                    (-derivative_bound, derivative_bound)],
            constraints=[{"type": "ineq", "fun": lambda x: constraints_and_jacobian(x)[0],
                          "jac": lambda x: constraints_and_jacobian(x)[1]}],
            options={"maxiter": max_iter_each, "ftol": 1e-9, "disp": False},
        )
        c_values, _ = constraints_and_jacobian(np.asarray(result.x, np.float64))
        feasible = bool(np.all(np.isfinite(c_values)) and float(np.min(c_values)) >= -1e-5)
        attempts.append({"success": bool(result.success), "status": int(result.status),
                         "message": str(result.message), "iterations": int(result.nit),
                         "objective": float(result.fun), "feasible": feasible,
                         "minimum_constraint_value": float(np.min(c_values))})
        if bool(result.success) and feasible:
            feasible_results.append(result)
    if not feasible_results:
        return {"ok": False, "reason": "corner_handoff_slsqp_no_feasible_converged_solution",
                "initial_arcs_px": [float(value[0]) for value in initial_results],
                "attempts": attempts, "iteration_count": int(sum(item["iterations"] for item in attempts)),
                "maximum_iteration_count": int(max_iterations),
                "derivative_check": check, "elapsed_s": float(time.perf_counter() - started)}
    best = min(feasible_results, key=lambda item: float(item.fun))
    variables = np.asarray(best.x, np.float64)
    q_check = q_geometry
    curve, first, second, _, _, _ = state(variables, q_check)
    endpoint_xy, _ = _point_tangent_at_polyline_arc(edge, float(variables[0]))
    derivative_magnitude = float(np.linalg.norm(variables[1:3]))
    endpoint_outward_tangent = variables[1:3] / max(derivative_magnitude, 1e-12)
    endpoint_tangent_u = endpoint_outward_tangent * float(np.sign(delta_u))
    segment_steps = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    segment_arc = np.concatenate(([0.0], np.cumsum(segment_steps)))
    _, boundary_total_arc = _arc_table(edge.astype(np.float32))
    boundary_arc, boundary_distance, boundary_xy = _closest_arc(
        edge.astype(np.float32), endpoint_xy.astype(np.float32)
    )
    direct_residuals = []
    observed_curve, _, _, _, _, _ = state(variables, q_observed)
    direct_residuals = np.linalg.norm(observed_curve - observed_xy, axis=1)
    signed_inside = np.asarray([
        _signed_polygon_distance_gradient(point, polygon)[0] for point in curve[1:-1]
    ], np.float64)
    order_u = float(join_u) + q_check * delta_u
    neighbor_axis_values = [np.asarray(model(order_u), np.float64) @ axis for model in adjacent_models]
    order_lower = np.minimum(neighbor_axis_values[0], neighbor_axis_values[1])
    order_upper = np.maximum(neighbor_axis_values[0], neighbor_axis_values[1])
    row_order_clearance = np.minimum(curve @ axis - order_lower, order_upper - curve @ axis)
    speed = np.linalg.norm(first, axis=1)
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    curvature = cross / np.maximum(speed, 1e-9) ** 3

    audited = [tuple(map(float, interval)) for interval in reference.get(
        "audited_observation_support_intervals_u", []) if len(interval) == 2]
    q_mid = 0.5 * (q_check[:-1] + q_check[1:])
    u_mid = float(join_u) + q_mid * delta_u
    unsupported = np.asarray([
        not any(low - 1e-8 <= u <= high + 1e-8 for low, high in audited)
        for u in u_mid
    ], bool)
    unverified_by_interval = segment_steps[unsupported]
    if audited:
        support_edge = (max(high for _, high in audited) if delta_u > 0 else
                        min(low for low, _ in audited))
        external_mask = (u_mid > support_edge) if delta_u > 0 else (u_mid < support_edge)
        external_length = float(np.sum(segment_steps[external_mask]))
    else:
        external_length = float(np.sum(segment_steps))
    internal_unverified = max(0.0, float(np.sum(unverified_by_interval)) - external_length)
    internal_gaps = [dict(item) for item in reference.get("internal_support_gaps", [])]
    max_internal_gap = max((float(item.get("arc_length_px", 0.0)) for item in internal_gaps), default=0.0)
    unverified_length = external_length + max(internal_unverified, max_internal_gap)
    short_limit = 6.0 * float(stroke)
    tier = ("direct_contour_contact" if unverified_length <= 0.25 and
            _point_supported(np.asarray(latitude_mask, np.uint8), endpoint_xy,
                             max(1.0, 0.75 * float(stroke)))
            else "short_inferred")
    # The mask is not part of the reference payload; direct support is represented
    # by the measured same-identity observations and the audited interval instead.
    if unverified_length > short_limit:
        tier = "long_extrapolation_unverified" if external_length > short_limit else "long_missing_support_unverified"
    outward_speed = outward_sign * (first @ normal) / np.maximum(speed, 1e-9)
    turns = np.degrees(np.arccos(np.clip(
        np.sum((first[:-1] / speed[:-1, None]) * (first[1:] / speed[1:, None]), axis=1), -1.0, 1.0
    )))
    return {
        "ok": True, "reason": None, "arc_px": float(boundary_arc), "xy": endpoint_xy.tolist(),
        "edge_projection_xy": np.asarray(boundary_xy, np.float64).tolist(),
        "edge_residual_px": float(boundary_distance), "edge_length_px": float(boundary_total_arc[-1]),
        "arc_bounds_px": [arc_low, arc_high], "attempted_exit_xy": np.asarray(attempted_exit_xy, np.float64).tolist(),
        "frozen_endpoint_xy": np.asarray(frozen_endpoint_xy, np.float64).tolist(),
        "frozen_endpoint_arc_px": float(frozen_arc), "frozen_endpoint_projection_distance_px": float(frozen_distance),
        "attempted_exit_arc_px": float(attempted_arc), "attempted_exit_projection_distance_px": float(_closest_arc(
            edge.astype(np.float32), np.asarray(attempted_exit_xy, np.float32).reshape(2)
        )[1]), "endpoint_adjustment_from_frozen_px": float(np.linalg.norm(endpoint_xy - frozen_endpoint_xy)),
        "endpoint_tangent_u": endpoint_tangent_u.tolist(),
        "endpoint_derivative_magnitude_px": derivative_magnitude,
        "join_to_boundary_arc_px": float(segment_arc[-1]), "extension_arc_px": float(segment_arc[-1]),
        "tier": tier, "external_extrapolation_length_px": float(external_length),
        "internal_unverified_length_px": float(internal_unverified),
        "unverified_length_px": float(unverified_length), "short_inference_limit_px": float(short_limit),
        "internal_support_gaps": internal_gaps, "max_internal_support_gap_px": float(max_internal_gap),
        "minimum_outward_speed": float(np.min(outward_speed)), "minimum_speed_q": float(np.min(speed)),
        "minimum_inside_signed_distance_px": float(np.min(signed_inside)) if len(signed_inside) else None,
        "minimum_row_order_clearance_px": float(np.min(row_order_clearance)),
        "maximum_tangent_turn_per_sample_deg": float(np.max(turns)) if len(turns) else 0.0,
        "curvature_abs_max_per_px": float(np.max(np.abs(curvature))),
        "candidate_count": 1, "trajectory_xy": curve.tolist(),
        "curve_parameter_q": q_check.tolist(),
        "direct_support_count": int(len(direct_indices)),
        "terminal_direct_support_count": int(len(terminal_indices)),
        "terminal_support_state": terminal_support_state,
        "same_identity_evidence_residual_p95_px": float(np.percentile(direct_residuals, 95)) if len(direct_residuals) else None,
        "same_identity_evidence_residual_max_px": float(np.max(direct_residuals)) if len(direct_residuals) else None,
        "objective": float(best.fun), "solver": "scipy-slsqp-joint-endpoint-hermite-v1",
        "solver_success": bool(best.success), "iteration_count": int(sum(item["iterations"] for item in attempts)),
        "maximum_iteration_count": int(max_iterations), "attempts": attempts,
        "derivative_check": check, "elapsed_s": float(time.perf_counter() - started),
        "join_u": float(join_u), "endpoint_u": float(endpoint_u),
        "parameterization_changes_coordinates": False,
    }


def _cross_section_color_runs(
    mask: np.ndarray, axis: np.ndarray, normal: np.ndarray, normal_value: float,
    s_low: float, s_high: float,
) -> list[dict[str, float]]:
    """Measure distinct color ribbons on one fixed-normal image cross-section."""
    values = np.arange(float(s_low), float(s_high) + 0.125, 0.25, dtype=np.float64)
    offsets = np.arange(-1.5, 1.51, 0.5, dtype=np.float64)
    samples = np.zeros((len(offsets), len(values)), np.float64)
    height, width = np.asarray(mask).shape[:2]
    for oi, offset in enumerate(offsets):
        points = (np.asarray(axis, np.float64)[None, :] * values[:, None] +
                  np.asarray(normal, np.float64)[None, :] * (float(normal_value) + offset))
        xs = np.rint(points[:, 0]).astype(np.int64)
        ys = np.rint(points[:, 1]).astype(np.int64)
        valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        samples[oi, valid] = (np.asarray(mask)[ys[valid], xs[valid]] > 0).astype(np.float64)
    occupancy = np.mean(samples, axis=0)
    active = occupancy >= 0.15
    runs: list[dict[str, float]] = []
    start = None
    for index, value in enumerate(np.r_[active, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= 2:
                weights = np.maximum(occupancy[start:index], 1e-6)
                center = float(np.average(values[start:index], weights=weights))
                runs.append({
                    "center_s": center,
                    "width_px": float(values[index - 1] - values[start] + 0.25),
                    "support": float(np.mean(occupancy[start:index])),
                    "sample_count": int(index - start),
                })
            start = None
    return runs


def _normal_coordinate_to_parameter(
    track: dict[str, Any], normal: np.ndarray, normal_value: float,
) -> float | None:
    points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
    params = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
    if len(points) < 2 or len(points) != len(params) or np.any(np.diff(params) <= 0):
        return None
    coordinate = points @ np.asarray(normal, np.float64).reshape(2)
    delta = np.diff(coordinate)
    if np.all(delta < -1e-7):
        return float(np.interp(float(normal_value), coordinate[::-1], params[::-1]))
    if np.all(delta > 1e-7):
        return float(np.interp(float(normal_value), coordinate, params))
    return None


def _replace_track_bins_with_recovered_ribbons(
    track: dict[str, Any], row_index: int, start_bin: int, end_bin: int,
    observations: list[dict[str, Any]], core_track: dict[str, Any], normal: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    points = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
    bins = np.asarray(track.get("scan_bins", []), np.int64).reshape(-1)
    confidence = np.asarray(track.get("point_confidence", np.ones(len(points))), np.float64).reshape(-1)
    sources = list(track.get("point_sources", ["direct_color_trace"] * len(points)))
    if len(bins) != len(points):
        return track, {"ok": False, "reason": "scan_bin_point_count_mismatch"}
    if len(confidence) != len(points):
        confidence = np.ones(len(points), np.float64)
    if len(sources) != len(points):
        sources = ["direct_color_trace"] * len(points)
    old_inside = [
        {"scan_bin": int(bins[index]), "xy": points[index].tolist(),
         "point_source": str(sources[index]), "confidence": float(confidence[index])}
        for index in np.flatnonzero((bins >= int(start_bin)) & (bins <= int(end_bin)))
    ]
    entries: list[tuple[int, np.ndarray, float, str]] = [
        (int(bin_value), point.copy(), float(confidence[index]), str(sources[index]))
        for index, (bin_value, point) in enumerate(zip(bins.tolist(), points))
        if not int(start_bin) <= int(bin_value) <= int(end_bin)
    ]
    for observation in observations:
        entries.append((int(observation["scan_bin"]), np.asarray(observation["xy"], np.float64),
                        1.0, "direct_color_ribbon_reassigned"))
    entries.sort(key=lambda value: value[0])
    new_bins = np.asarray([value[0] for value in entries], np.int64)
    new_points = np.asarray([value[1] for value in entries], np.float64)
    new_confidence = np.asarray([value[2] for value in entries], np.float64)
    new_sources = [value[3] for value in entries]
    if len(new_bins) < 5 or np.any(np.diff(new_bins) <= 0):
        return track, {"ok": False, "reason": "recovered_scan_bins_not_unique_or_ordered",
                       "scan_bins": new_bins.tolist()}
    new_params = []
    for point in new_points:
        value = _normal_coordinate_to_parameter(core_track, normal, float(point @ normal))
        if value is None:
            return track, {"ok": False, "reason": "recovered_source_parameter_unavailable",
                           "failed_normal_coordinate": float(point @ normal)}
        new_params.append(value)
    new_params = np.asarray(new_params, np.float64)
    if np.any(~np.isfinite(new_params)) or np.any(np.diff(new_params) <= 1e-8):
        return track, {"ok": False, "reason": "recovered_source_parameters_not_strictly_increasing",
                       "parameter_values": new_params.tolist()}
    inferred_gaps = []
    for gap in track.get("inferred_gaps", []):
        if len(gap) == 2 and int(start_bin) <= min(int(gap[0]), int(gap[1])) and max(
                int(gap[0]), int(gap[1])) <= int(end_bin) + 1:
            continue
        inferred_gaps.append(gap)
    result = copy.deepcopy(track)
    result.update({
        "polyline": new_points.tolist(), "scan_bins": new_bins.tolist(),
        "point_confidence": new_confidence.tolist(), "point_sources": new_sources,
        "parameter_values": new_params.tolist(), "inferred_gaps": inferred_gaps,
        "path_recovery_revision": PRIMARY_LATITUDE_RECOVERY_REVISION,
    })
    return result, {
        "ok": True, "row": int(row_index), "source_track": track.get("id"),
        "reassigned_scan_bin_range": [int(start_bin), int(end_bin)],
        "old_samples_replaced": old_inside,
        "new_samples": [dict(item) for item in observations],
        "parameter_values_source": "frozen_curve_normal_coordinate_monotone_inverse",
        "remaining_inferred_gaps": inferred_gaps,
    }


def _path_turn_variation(samples: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(samples, key=lambda item: int(item["scan_bin"]))
    segment_angles: list[tuple[int, float]] = []
    for first, second in zip(ordered, ordered[1:]):
        if int(second["scan_bin"]) - int(first["scan_bin"]) != 1:
            continue
        delta = np.asarray(second["xy"], np.float64) - np.asarray(first["xy"], np.float64)
        if float(np.linalg.norm(delta)) <= 1e-9:
            continue
        segment_angles.append((int(first["scan_bin"]), math.atan2(float(delta[1]), float(delta[0]))))
    turns = [abs((right[1] - left[1] + math.pi) % (2.0 * math.pi) - math.pi)
             for left, right in zip(segment_angles, segment_angles[1:])
             if right[0] - left[0] == 1]
    return {
        "consecutive_turn_count": len(turns),
        "total_turn_variation_deg": float(math.degrees(sum(turns))) if turns else None,
        "max_single_turn_deg": float(math.degrees(max(turns))) if turns else None,
    }


def _recover_adjacent_interwoven_ribbons(
    source_tracks: list[dict[str, Any]], row_diagnostics: list[dict[str, Any]],
    core_latitudes: list[dict[str, Any]], latitude_mask: np.ndarray,
    axis: np.ndarray, normal: np.ndarray, stroke: float,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Reassign measured color ribbons before fitting any affected whole-line reference."""
    result_tracks = copy.deepcopy(source_tracks)
    observations_by_source: dict[int, list[dict[str, Any]]] = {}
    reports: list[dict[str, Any]] = []
    source_to_row = {int(item.get("source_track", item.get("row", -1))): int(item.get("row", -1))
                     for item in row_diagnostics}
    axis_value = np.asarray(axis, np.float64).reshape(2)
    normal_value = np.asarray(normal, np.float64).reshape(2)
    for first_index in range(max(0, len(source_tracks) - 1)):
        first = result_tracks[first_index]
        second = result_tracks[first_index + 1]
        shared = sorted({int(value) for value in first.get("source_fragments", [])} &
                        {int(value) for value in second.get("source_fragments", [])})
        if len(shared) < 2:
            continue
        first_points = np.asarray(first.get("polyline", []), np.float64).reshape(-1, 2)
        second_points = np.asarray(second.get("polyline", []), np.float64).reshape(-1, 2)
        first_bins = np.asarray(first.get("scan_bins", []), np.int64).reshape(-1)
        second_bins = np.asarray(second.get("scan_bins", []), np.int64).reshape(-1)
        if (len(first_points) != len(first_bins) or len(second_points) != len(second_bins) or
                len(first_points) < 5 or len(second_points) < 5):
            continue
        first_bin_set = set(first_bins.tolist())
        second_bin_set = set(second_bins.tolist())
        gap_candidates = []
        for track_bins, other_bins in ((first_bins, second_bins), (second_bins, first_bins)):
            unique = np.unique(track_bins)
            for low, high in zip(unique[:-1], unique[1:]):
                missing = int(high - low - 1)
                if 1 <= missing <= 6 and np.any((other_bins >= low) & (other_bins <= high)):
                    other_end = int(np.max(other_bins))
                    endpoint_distance = min(abs(int(high) - other_end), abs(int(low) - other_end))
                    gap_candidates.append((endpoint_distance, missing, int(low + 1), int(high - 1)))
        if not gap_candidates:
            continue
        _, _, start_bin, relevant_gap_end = min(
            gap_candidates, key=lambda value: (value[0], -value[1], value[2])
        )
        # Require a real local overlap/termination event, not merely two adjacent rows.
        overlap_low = max(int(np.min(first_bins)), int(np.min(second_bins)))
        overlap_high = min(int(np.max(first_bins)), int(np.max(second_bins)))
        if start_bin > overlap_high + 1 or start_bin < overlap_low - 2:
            continue
        first_row = source_to_row.get(first_index)
        second_row = source_to_row.get(first_index + 1)
        if (first_row is None or second_row is None or first_row < 0 or second_row < 0 or
                first_row >= len(core_latitudes) or second_row >= len(core_latitudes)):
            continue
        # Establish row order only from the last jointly supported observations before the gap.
        common_anchor_bins = sorted((first_bin_set & second_bin_set) -
                                    set(range(start_bin, relevant_gap_end + 1)))
        anchor_bins = [value for value in common_anchor_bins if value < start_bin][-8:]
        first_by_bin = {int(value): first_points[index] for index, value in enumerate(first_bins)}
        second_by_bin = {int(value): second_points[index] for index, value in enumerate(second_bins)}
        if len(anchor_bins) < 4:
            reports.append({"source_tracks": [first_index, first_index + 1], "shared_fragments": shared,
                            "status": "unresolved", "reason": "insufficient_joint_preinteraction_anchors"})
            continue
        anchor_difference = np.asarray([
            float((second_by_bin[value] - first_by_bin[value]) @ axis_value) for value in anchor_bins
        ], np.float64)
        order_sign = float(np.sign(np.median(anchor_difference)))
        if order_sign == 0 or abs(float(np.median(anchor_difference))) <= 1.25 * float(stroke):
            reports.append({"source_tracks": [first_index, first_index + 1], "shared_fragments": shared,
                            "status": "ambiguous", "reason": "preinteraction_row_order_not_separable",
                            "anchor_axis_separation_px": anchor_difference.tolist()})
            continue
        def initial_prediction(track: dict[str, Any], track_bins: np.ndarray,
                               points: np.ndarray, scan_bin: int) -> float:
            selected = np.flatnonzero((track_bins < start_bin) & (track_bins >= start_bin - 10))
            if len(selected) < 3:
                selected = np.flatnonzero(track_bins < start_bin)[-8:]
            bx = track_bins[selected].astype(np.float64)
            sy = points[selected] @ axis_value
            coef = np.polyfit(bx, sy, 1)
            return float(np.polyval(coef, float(scan_bin)))
        history_a = [(int(value), float(first_by_bin[value] @ axis_value)) for value in anchor_bins]
        history_b = [(int(value), float(second_by_bin[value] @ axis_value)) for value in anchor_bins]
        all_points = np.vstack([first_points, second_points])
        all_bins = np.r_[first_bins, second_bins].astype(np.float64)
        normal_by_bin = {}
        for bin_value in np.unique(all_bins):
            normal_by_bin[float(bin_value)] = float(np.median((all_points[all_bins == bin_value] @ normal_value)))
        bin_values = np.asarray(sorted(normal_by_bin), np.float64)
        normal_values = np.asarray([normal_by_bin[value] for value in bin_values], np.float64)
        t_slope, t_intercept = np.polyfit(bin_values, normal_values, 1)
        expected_initial = [initial_prediction(first, first_bins, first_points, start_bin),
                            initial_prediction(second, second_bins, second_points, start_bin)]
        profile_records = []
        history_a_values = list(history_a)
        history_b_values = list(history_b)
        missing_run = 0
        stop_bin = min(max(int(np.max(first_bins)), int(np.max(second_bins))), start_bin + 32)
        for bin_value in range(start_bin, stop_bin + 1):
            def predict(history: list[tuple[int, float]]) -> float:
                recent = history[-6:]
                x = np.asarray([item[0] for item in recent], np.float64)
                y = np.asarray([item[1] for item in recent], np.float64)
                if len(x) >= 3:
                    return float(np.polyval(np.polyfit(x, y, 1), float(bin_value)))
                return float(y[-1] + (y[-1] - y[-2]) * (float(bin_value - x[-1]) /
                             max(float(x[-1] - x[-2]), 1.0)))
            pred_a, pred_b = predict(history_a_values), predict(history_b_values)
            pad = max(4.0 * float(stroke), 10.0)
            normal_at_bin = float(t_slope * float(bin_value) + t_intercept)
            runs = _cross_section_color_runs(
                latitude_mask, axis_value, normal_value, normal_at_bin,
                min(pred_a, pred_b) - pad, max(pred_a, pred_b) + pad,
            )
            candidates = []
            for left_index, left in enumerate(runs):
                if left["width_px"] > max(2.5 * float(stroke), 7.0):
                    continue
                for right in runs[left_index + 1:]:
                    if right["width_px"] > max(2.5 * float(stroke), 7.0):
                        continue
                    separation = float(right["center_s"] - left["center_s"])
                    if not 1.25 * float(stroke) <= separation <= 4.0 * float(stroke):
                        continue
                    low_s, high_s = ((left["center_s"], right["center_s"]) if order_sign > 0 else
                                     (right["center_s"], left["center_s"]))
                    residual_a, residual_b = abs(low_s - pred_a), abs(high_s - pred_b)
                    if max(residual_a, residual_b) > max(2.5 * float(stroke), 5.0):
                        continue
                    support = min(float(left["support"]), float(right["support"]))
                    cost = residual_a ** 2 + residual_b ** 2 - 0.25 * support
                    candidates.append((cost, low_s, high_s, left, right, separation))
            if not candidates:
                missing_run += 1
                profile_records.append({"scan_bin": int(bin_value), "status": "two_ribbons_not_separable",
                                        "candidate_run_count": len(runs)})
                if missing_run >= 2:
                    break
                continue
            missing_run = 0
            cost, center_a, center_b, run_a, run_b, separation = min(candidates, key=lambda item: item[0])
            xy_a = axis_value * float(center_a) + normal_value * normal_at_bin
            xy_b = axis_value * float(center_b) + normal_value * normal_at_bin
            if not _point_supported(latitude_mask, xy_a, max(1.5, 0.55 * float(stroke))) or not _point_supported(
                    latitude_mask, xy_b, max(1.5, 0.55 * float(stroke))):
                profile_records.append({"scan_bin": int(bin_value), "status": "center_not_color_supported"})
                missing_run += 1
                if missing_run >= 2:
                    break
                continue
            observation_a = {"scan_bin": int(bin_value), "xy": xy_a.tolist(),
                             "normal_coordinate": normal_at_bin, "axis_coordinate": float(center_a),
                             "run_width_px": float(run_a["width_px"]), "support": float(run_a["support"]),
                             "source": "direct_color_cross_section_center"}
            observation_b = {"scan_bin": int(bin_value), "xy": xy_b.tolist(),
                             "normal_coordinate": normal_at_bin, "axis_coordinate": float(center_b),
                             "run_width_px": float(run_b["width_px"]), "support": float(run_b["support"]),
                             "source": "direct_color_cross_section_center"}
            profile_records.append({"scan_bin": int(bin_value), "status": "two_ribbons_assigned",
                                    "axis_separation_px": separation, "prediction_cost": float(cost),
                                    "first": observation_a, "second": observation_b})
            history_a_values.append((int(bin_value), float(center_a)))
            history_b_values.append((int(bin_value), float(center_b)))
        accepted = [item for item in profile_records if item.get("status") == "two_ribbons_assigned"]
        if len(accepted) < 8:
            reports.append({"source_tracks": [first_index, first_index + 1], "shared_fragments": shared,
                            "status": "insufficient_evidence_no_reassignment",
                            "reason": "insufficient_separated_color_ribbon_support",
                            "geometry_mutated": False,
                            "source_tracks_retained_unchanged": True,
                            "reassigned_candidate_bins": [int(item["scan_bin"]) for item in accepted],
                            "profile_records": profile_records})
            continue
        recovered_start = int(accepted[0]["scan_bin"])
        recovered_end = int(accepted[-1]["scan_bin"])
        obs_first = [item["first"] for item in accepted]
        obs_second = [item["second"] for item in accepted]
        updated_first, update_first_diag = _replace_track_bins_with_recovered_ribbons(
            first, source_to_row[first_index], recovered_start, recovered_end,
            obs_first, core_latitudes[first_row], normal_value,
        )
        updated_second, update_second_diag = _replace_track_bins_with_recovered_ribbons(
            second, source_to_row[first_index + 1], recovered_start, recovered_end,
            obs_second, core_latitudes[second_row], normal_value,
        )
        if not update_first_diag.get("ok") or not update_second_diag.get("ok"):
            reports.append({"source_tracks": [first_index, first_index + 1], "shared_fragments": shared,
                            "status": "unresolved", "reason": "recovered_parameterization_or_track_update_failed",
                            "geometry_mutated": False,
                            "source_tracks_retained_unchanged": True,
                            "first_update": update_first_diag, "second_update": update_second_diag,
                            "profile_records": profile_records})
            continue
        for update in (update_first_diag, update_second_diag):
            old_samples = update.get("old_samples_replaced", [])
            old_bins = {int(item["scan_bin"]) for item in old_samples}
            new_samples = [item for item in update.get("new_samples", [])
                           if int(item["scan_bin"]) in old_bins]
            update["local_turn_variation"] = {
                "comparison_scope": "shared_scan_bins_only",
                "before": _path_turn_variation(old_samples),
                "after": _path_turn_variation(new_samples),
            }
        result_tracks[first_index] = updated_first
        result_tracks[first_index + 1] = updated_second
        first_source = int(first_index)
        second_source = int(first_index + 1)
        observations_by_source[first_source] = obs_first
        observations_by_source[second_source] = obs_second
        reports.append({
            "revision": PRIMARY_LATITUDE_RECOVERY_REVISION,
            "source_tracks": [first_index, first_index + 1],
            "surface_rows": [int(first_row), int(second_row)],
            "shared_source_fragments": shared,
            "status": "ribbons_reassigned",
            "row_order_source": "joint_direct_observations_before_interaction",
            "row_order_axis_separation_px": anchor_difference.tolist(),
            "scan_bin_range": [recovered_start, recovered_end],
            "geometry_mutated": True,
            "first_track_update": update_first_diag,
            "second_track_update": update_second_diag,
            "profile_records": profile_records,
            "stop_reason": next((item["status"] for item in profile_records
                                 if item.get("status") == "two_ribbons_not_separable"),
                                "source_scan_range_ended"),
        })
    return result_tracks, observations_by_source, reports


def _fit_local_primary_latitude_patch(
    baseline_track: dict[str, Any], observations: list[dict[str, Any]],
    grid_u: np.ndarray, stroke: float, normal: np.ndarray,
) -> dict[str, Any]:
    """Fit a local cubic patch with exact frozen position and U-derivative at both ends."""
    poly = np.asarray(baseline_track.get("polyline", []), np.float64).reshape(-1, 2)
    params = np.asarray(baseline_track.get("parameter_values", []), np.float64).reshape(-1)
    grid = np.asarray(grid_u, np.float64).reshape(-1)
    obs_u = np.asarray([item["parameter_u"] for item in observations], np.float64)
    obs_xy = np.asarray([item["xy"] for item in observations], np.float64).reshape(-1, 2)
    if len(poly) < 5 or len(poly) != len(params) or np.any(np.diff(params) <= 0):
        return {"ok": False, "reason": "local_patch_baseline_parameters_invalid"}
    if len(obs_u) < 8 or np.any(np.diff(obs_u) <= 0) or len(grid) < 4:
        return {"ok": False, "reason": "local_patch_recovery_observations_insufficient"}
    left_index = max(1, int(np.searchsorted(grid, float(np.min(obs_u)), side="right") - 1))
    right_index = min(len(grid) - 2, int(np.searchsorted(grid, float(np.max(obs_u)), side="left")))
    u0, u1 = float(grid[left_index]), float(grid[right_index])
    if not u0 < float(np.min(obs_u)) or not u1 > float(np.max(obs_u)) or u1 - u0 <= 1e-6:
        return {"ok": False, "reason": "local_patch_grid_buffer_unavailable",
                "u_observation_range": [float(np.min(obs_u)), float(np.max(obs_u))],
                "candidate_u_range": [u0, u1]}
    baseline = PchipInterpolator(params, poly, axis=0, extrapolate=False)
    p0, p1 = np.asarray(baseline(u0), np.float64), np.asarray(baseline(u1), np.float64)
    d0, d1 = np.asarray(baseline.derivative()(u0), np.float64), np.asarray(baseline.derivative()(u1), np.float64)
    q_obs = (obs_u - u0) / (u1 - u0)
    if np.any(q_obs <= 0.0) or np.any(q_obs >= 1.0):
        return {"ok": False, "reason": "local_patch_observation_outside_buffered_interval"}
    distances = np.linalg.norm(np.diff(obs_xy, axis=0), axis=1)
    point_weight = np.zeros(len(obs_xy), np.float64)
    if len(point_weight) == 1:
        point_weight[0] = 1.0
    else:
        point_weight[0] = 0.5 * distances[0]
        point_weight[-1] = 0.5 * distances[-1]
        if len(point_weight) > 2:
            point_weight[1:-1] = 0.5 * (distances[:-1] + distances[1:])
    if float(np.sum(point_weight)) <= 1e-8:
        point_weight[:] = 1.0
    point_weight /= float(np.sum(point_weight))
    origin = 0.5 * (p0 + p1)
    y_obs = (obs_xy - origin[None, :]) / max(float(stroke), 1e-6)
    knots_grid = np.polynomial.legendre.leggauss(128)
    q_quad = 0.5 * (knots_grid[0] + 1.0)
    w_quad = 0.5 * knots_grid[1]
    candidates = []
    for control_count in (8, 12, 16):
        internal = np.linspace(0.0, 1.0, control_count - 2, dtype=np.float64)[1:-1]
        knots = np.r_[np.zeros(4), internal, np.ones(4)]
        basis = BSpline(knots, np.eye(control_count, dtype=np.float64), 3, axis=0)
        design = np.asarray(basis(q_obs), np.float64)
        constraints = np.vstack([
            np.asarray(basis(0.0), np.float64), np.asarray(basis.derivative()(0.0), np.float64),
            np.asarray(basis(1.0), np.float64), np.asarray(basis.derivative()(1.0), np.float64),
        ])
        curvature_design = np.asarray(basis.derivative(2)(q_quad), np.float64)
        smooth = np.sqrt(1e-4 * w_quad)[:, None] * curvature_design
        data_design = np.sqrt(point_weight)[:, None] * design
        matrix = np.vstack([data_design, smooth])
        right = np.vstack([np.sqrt(point_weight)[:, None] * y_obs,
                           np.zeros((len(q_quad), 2), np.float64)])
        # Equality-constrained least squares via an SVD nullspace; no endpoint penalty approximation.
        _, singular, vh = np.linalg.svd(constraints, full_matrices=True)
        rank = int(np.count_nonzero(singular > max(float(singular[0]) * 1e-11, 1e-12)))
        null = vh[rank:].T
        if null.shape[1] == 0:
            coefficients = np.zeros((control_count, 2), np.float64)
        else:
            endpoint_rhs = np.column_stack([
                np.asarray([p0[dim], d0[dim] * (u1 - u0), p1[dim], d1[dim] * (u1 - u0)]) -
                np.asarray([origin[dim], 0.0, origin[dim], 0.0])
                for dim in range(2)
            ]) / max(float(stroke), 1e-6)
            gram = constraints @ constraints.T
            c0 = constraints.T @ np.linalg.solve(gram, endpoint_rhs)
            reduced = matrix @ null
            coefficients = c0 + null @ np.linalg.lstsq(reduced, right - matrix @ c0, rcond=1e-11)[0]
        spline = BSpline(knots, coefficients * float(stroke) + origin[None, :], 3, axis=0)
        fitted_obs = np.asarray(spline(q_obs), np.float64)
        residuals = np.linalg.norm(fitted_obs - obs_xy, axis=1)
        sample_count = max(65, int(math.ceil((u1 - u0) * 4096)) + 1)
        q_check = np.linspace(0.0, 1.0, min(sample_count, 2049), dtype=np.float64)
        curve = np.asarray(spline(q_check), np.float64)
        base_q = np.asarray(baseline(u0 + q_check * (u1 - u0)), np.float64)
        normal_value = np.asarray(normal, np.float64).reshape(2)
        base_direction = np.diff(base_q @ normal_value)
        test_direction = np.diff(curve @ normal_value)
        sign = float(np.sign(np.median(base_direction))) if len(base_direction) else 1.0
        monotone = bool(np.all(sign * test_direction >= -0.03))
        p95 = float(np.percentile(residuals, 95))
        maximum = float(np.max(residuals))
        candidates.append({"control_count": control_count, "spline": spline,
                           "residual_p95_px": p95, "residual_max_px": maximum,
                           "monotone_normal_projection": monotone,
                           "position_change_max_px": float(np.max(np.linalg.norm(curve - base_q, axis=1))),
                           "u_range": [u0, u1], "sample_count": int(len(q_check))})
        if monotone and p95 <= float(stroke) and maximum <= 2.0 * float(stroke):
            chosen = candidates[-1]
            chosen["ok"] = True
            chosen["reason"] = None
            chosen["candidate_summary"] = [{key: value for key, value in item.items() if key != "spline"}
                                            for item in candidates]
            chosen["evaluate"] = lambda query, spline=spline, low=u0, high=u1: spline(
                (np.asarray(query, np.float64) - low) / (high - low))
            chosen["derivative_u_start"] = (np.asarray(spline.derivative()(0.0), np.float64) /
                                             (u1 - u0)).tolist()
            chosen["derivative_u_end"] = (np.asarray(spline.derivative()(1.0), np.float64) /
                                           (u1 - u0)).tolist()
            chosen["position_u_start"] = np.asarray(spline(0.0), np.float64).tolist()
            chosen["position_u_end"] = np.asarray(spline(1.0), np.float64).tolist()
            chosen["expected_position_u_start"] = p0.tolist()
            chosen["expected_position_u_end"] = p1.tolist()
            chosen["expected_derivative_u_start"] = d0.tolist()
            chosen["expected_derivative_u_end"] = d1.tolist()
            return chosen
    chosen = min(candidates, key=lambda item: (max(item["residual_p95_px"] / max(float(stroke), 1e-6),
                                                     item["residual_max_px"] / max(2.0 * float(stroke), 1e-6)),
                                                item["control_count"]))
    return {**{key: value for key, value in chosen.items() if key != "spline"},
            "ok": False, "reason": "local_patch_observation_or_shape_tolerance_failed",
            "candidate_summary": [{key: value for key, value in item.items() if key != "spline"}
                                  for item in candidates]}


def _construct_whole_line_trend_latitudes_v3(
    latitudes: list[dict[str, Any]], meridians: list[dict[str, Any]],
    source_latitudes: list[dict[str, Any]], row_diagnostics: list[dict[str, Any]],
    us: np.ndarray, vs: np.ndarray, stroke: float, axis: np.ndarray, normal: np.ndarray,
    latitude_mask: np.ndarray, protected_chart: dict[str, Any],
    incomplete_latitude_policy: str | None = None,
    edge_construction_revision: str | None = None,
) -> dict[str, Any]:
    """Construct stage-3 edge bands from one measured whole-line trend and controlled continuation."""
    started = time.perf_counter()
    timings = {"whole_line_reference_s": 0.0, "curvature_extrapolation_s": 0.0,
               "contour_intersection_s": 0.0, "hermite_construction_s": 0.0,
               "geometry_checks_s": 0.0, "corner_handoff_optimization_s": 0.0}
    report: dict[str, Any] = {
        "revision": WHOLE_LATITUDE_TREND_REVISION, "ok": False,
        "path_recovery_revision": PRIMARY_LATITUDE_RECOVERY_REVISION,
        "edge_construction_revision": edge_construction_revision,
        "reference_source": "same_identity_reliable_original_latitude_observations",
        "geometry_method": "sparse_bspline_controlled_curvature_and_single_hermite_per_side",
        "smoothness_weight": float(WHOLE_LATITUDE_TREND_LAMBDA),
        "control_points": int(WHOLE_LATITUDE_TREND_CONTROL_POINTS),
        "rows": [], "failures": [], "timings_s": timings,
    }
    us = np.asarray(us, np.float64).reshape(-1)
    vs = np.asarray(vs, np.float64).reshape(-1)
    if len(us) < 5 or len(vs) != len(latitudes) or len(meridians) != len(us):
        return {**report, "reason": "whole_line_chart_dimensions_invalid"}
    polygon = _visible_mesh_polygon(meridians, latitudes)
    if len(polygon) < 4:
        return {**report, "reason": "whole_line_visible_mesh_polygon_invalid"}
    image_shape = tuple(np.asarray(latitude_mask).shape[:2])
    diagnostics_by_row = {int(item["row"]): item for item in row_diagnostics}
    side_specs = {
        "left": {"edge_column": 0, "join_column": 2},
        "right": {"edge_column": len(meridians) - 1, "join_column": len(meridians) - 3},
    }
    side_data: dict[str, dict[str, Any]] = {}
    for side, spec in side_specs.items():
        edge_track = meridians[spec["edge_column"]]
        edge = np.asarray(edge_track.get("polyline", []), np.float64).reshape(-1, 2)
        edge_u = np.asarray(edge_track.get("parameter_values", []), np.float64).reshape(-1)
        if len(edge) < 2 or len(edge) != len(edge_u) or np.any(np.diff(edge_u) <= 0.0):
            side_data[side] = {"direction": 0.0, "nominal_arc": np.asarray([], np.float64),
                               "edge": np.asarray([], np.float64).reshape(0, 2),
                               "arc": np.asarray([], np.float64)}
            continue
        edge_points, edge_arc = _arc_table(edge.astype(np.float32))
        nominal_arc = []
        for v in vs:
            point = np.asarray([
                np.interp(float(v), edge_u, edge[:, dim]) for dim in range(2)
            ], np.float64)
            nominal_arc.append(_closest_arc(edge_points, point.astype(np.float32))[0])
        nominal_arc = np.asarray(nominal_arc, np.float64)
        direction = float(np.median(np.diff(nominal_arc))) if len(nominal_arc) > 1 else 0.0
        if (abs(direction) <= 1e-4 or
                np.any(np.diff(nominal_arc) * direction <= 1e-5)):
            direction = 0.0
        side_data[side] = {"edge": edge_points, "arc": edge_arc,
                           "nominal_arc": nominal_arc,
                           "direction": 1.0 if direction > 0.0 else -1.0 if direction < 0.0 else 0.0}

    recovered_source_tracks, recovery_observations_by_source, path_recovery_pairs = (
        _recover_adjacent_interwoven_ribbons(
            source_latitudes, row_diagnostics, latitudes, latitude_mask,
            axis, normal, stroke,
        )
    )
    report["path_recovery_pairs"] = path_recovery_pairs
    recovery_pair_by_source: dict[int, dict[str, Any]] = {}
    for pair in path_recovery_pairs:
        if pair.get("status") != "ribbons_reassigned":
            continue
        for source_index in pair.get("source_tracks", []):
            recovery_pair_by_source[int(source_index)] = pair

    references_by_row: dict[int, dict[str, Any]] = {}
    for row, v in enumerate(vs):
        if row in {0, len(vs) - 1}:
            report["rows"].append({"row": row, "v": float(v), "status": "fixed_corner",
                                   "left": {"ok": True, "tier": "fixed_corner"},
                                   "right": {"ok": True, "tier": "fixed_corner"}})
            continue
        row_diag = diagnostics_by_row.get(row, {})
        source_index = int(row_diag.get("source_track", row))
        row_record: dict[str, Any] = {"row": row, "v": float(v), "source_track": source_index,
                                      "status": "candidate_failed", "sides": {}}
        if not 0 <= source_index < len(recovered_source_tracks):
            row_record["reason"] = "whole_line_source_identity_missing"
            report["rows"].append(row_record)
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            row_diag["whole_line_row_status"] = "candidate_failed"
            row_diag["whole_line_failure"] = row_record["reason"]
            row_diag["whole_line_trend"] = row_record
            continue

        protected_track = (protected_chart.get("latitudes", [])[row]
                           if row < len(protected_chart.get("latitudes", [])) else {})
        preserved_record = protected_track.get("_preserved_stage3_row_record")
        if isinstance(preserved_record, dict):
            preserved_track = {key: value for key, value in protected_track.items()
                               if key != "_preserved_stage3_row_record"}
            preserved_poly = np.asarray(preserved_track.get("polyline", []), np.float64).reshape(-1, 2)
            preserved_u = np.asarray(preserved_track.get("parameter_values", []), np.float64).reshape(-1)
            if (len(preserved_poly) < 5 or len(preserved_poly) != len(preserved_u) or
                    np.any(~np.isfinite(preserved_u)) or np.any(np.diff(preserved_u) <= 0.0) or
                    abs(float(preserved_u[0]) - float(us[0])) > 1e-7 or
                    abs(float(preserved_u[-1]) - float(us[-1])) > 1e-7):
                row_record.update({"status": "candidate_failed",
                                   "reason": "preserved_stage3_row_parameter_domain_mismatch"})
                report["rows"].append(row_record)
                report["failures"].append({"row": row, "reason": row_record["reason"]})
                row_diag["whole_line_row_status"] = row_record["status"]
                row_diag["whole_line_failure"] = row_record["reason"]
                row_diag["whole_line_trend"] = row_record
                continue
            latitudes[row] = preserved_track
            row_record = copy.deepcopy(preserved_record)
            row_record.update({
                "row": row, "v": float(v), "source_track": source_index,
                "surface_row": None, "status": "applied",
                "preserved_previous_candidate": {
                    "revision": str(preserved_record.get("preserved_previous_candidate_revision",
                                                         "frozen_stage3_candidate")),
                    "curve_coordinate_change_px": 0.0,
                    "parameter_values_preserved": True,
                },
                "preview_curve_xy": preserved_poly.tolist(),
                "preview_parameter_values": preserved_u.tolist(),
            })
            report["rows"].append(row_record)
            row_diag["whole_line_row_status"] = "applied"
            row_diag.pop("whole_line_failure", None)
            row_diag["whole_line_trend"] = row_record
            continue

        neighbor_source_tracks = [
            recovered_source_tracks[index] for index in (source_index - 1, source_index + 1)
            if 0 <= index < len(recovered_source_tracks)
        ]
        row_record["local_path_ownership"] = _neighbor_path_ownership(
            recovered_source_tracks[source_index], neighbor_source_tracks, axis, stroke
        )
        if source_index in recovery_pair_by_source:
            pair_record = recovery_pair_by_source[source_index]
            row_record["local_path_recovery"] = {
                "revision": PRIMARY_LATITUDE_RECOVERY_REVISION,
                "pair_source_tracks": pair_record.get("source_tracks"),
                "scan_bin_range": pair_record.get("scan_bin_range"),
                "assignment_state": "direct_color_ribbons_reassigned_by_preinteraction_order",
                "measurements": recovery_observations_by_source.get(source_index, []),
            }

        column_points = []
        for track in meridians:
            polyline = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            parameters = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(polyline) < 2 or len(polyline) != len(parameters) or np.any(np.diff(parameters) <= 0):
                column_points = []
                break
            column_points.append(np.asarray([
                np.interp(float(v), parameters, polyline[:, dim]) for dim in range(2)
            ], np.float64))
        if len(column_points) != len(us):
            row_record["reason"] = "whole_line_meridian_row_samples_invalid"
            report["rows"].append(row_record)
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            row_diag["whole_line_row_status"] = "candidate_failed"
            row_diag["whole_line_failure"] = row_record["reason"]
            row_diag["whole_line_trend"] = row_record
            continue
        column_points = np.asarray(column_points, np.float64)
        column_t = column_points @ np.asarray(normal, np.float64)
        phase = time.perf_counter()
        reference = _fit_whole_line_trend_reference(
            recovered_source_tracks[source_index], latitude_mask, axis, normal, stroke,
            us, column_t, float(us[2]), float(us[-3]),
            parameterized_core_track=latitudes[row],
        )
        timings["whole_line_reference_s"] += time.perf_counter() - phase
        if not reference.get("ok"):
            row_record.update({"reason": reference.get("reason"),
                               "reference_diagnostics": reference})
            report["rows"].append(row_record)
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            row_diag["whole_line_row_status"] = "candidate_failed"
            row_diag["whole_line_failure"] = row_record["reason"]
            row_diag["whole_line_trend"] = row_record
            continue

        references_by_row[row] = reference

        row_record["reference"] = reference["diagnostics"]
        row_record["audited_observation_support_intervals_u"] = reference.get(
            "audited_observation_support_intervals_u", [])
        row_record["fit_support_intervals_u"] = reference.get("fit_support_intervals_u", [])
        row_record["excluded_terminal_points_xy"] = reference["diagnostics"]["excluded_source_points_xy"]
        row_record["raw_source_points_xy"] = np.asarray(reference["source_points"], np.float64).tolist()
        keep_mask = np.asarray(reference["reliable_source_mask"], bool)
        excluded = set(int(i) for i in reference["excluded_source_indices"])
        row_record["retained_source_points_xy"] = [
            point.tolist() for i, point in enumerate(np.asarray(reference["source_points"], np.float64))
            if keep_mask[i] and i not in excluded
        ]
        row_record["reference_curve_xy"] = (
            np.asarray(normal, np.float64)[None, :] * np.asarray(reference["group_t"], np.float64)[:, None]
            + np.asarray(axis, np.float64)[None, :] * np.asarray(reference["evaluate_s"](
                np.asarray(reference["group_t"], np.float64)
            ), np.float64)[:, None]
        ).tolist()
        row_record["normal_u_direction"] = float(np.sign(column_t[-1] - column_t[0]))
        row_record["handoff_records"] = {}
        for side, spec in side_specs.items():
            endpoint_u = float(us[spec["edge_column"]])
            join_u = float(us[spec["join_column"]])
            join_xy = column_points[spec["join_column"]]
            join_track = latitudes[row]
            join_poly = np.asarray(join_track.get("polyline", []), np.float64).reshape(-1, 2)
            join_params = np.asarray(join_track.get("parameter_values", []), np.float64).reshape(-1)
            if len(join_poly) < 5 or len(join_poly) != len(join_params) or np.any(np.diff(join_params) <= 0):
                row_record["handoff_records"][side] = {"ok": False,
                    "reason": "whole_line_core_curve_parameters_invalid",
                    "trajectory_xy": []}
                continue
            core = PchipInterpolator(join_params, join_poly, axis=0, extrapolate=False)
            join_xy = np.asarray(core(join_u), np.float64).reshape(2)
            join_du = np.asarray(core.derivative()(join_u), np.float64).reshape(2)
            edge_track = meridians[spec["edge_column"]]
            edge = np.asarray(edge_track.get("polyline", []), np.float64).reshape(-1, 2)
            edge_params = np.asarray(edge_track.get("parameter_values", []), np.float64).reshape(-1)
            if len(edge) < 2 or len(edge) != len(edge_params) or np.any(np.diff(edge_params) <= 0):
                row_record["handoff_records"][side] = {"ok": False,
                    "reason": "whole_line_side_contour_invalid", "trajectory_xy": []}
                continue
            if float(column_t[spec["edge_column"]] - column_t[spec["join_column"]]) == 0.0:
                row_record["handoff_records"][side] = {"ok": False,
                    "reason": "whole_line_outward_direction_ambiguous", "trajectory_xy": []}
                continue
            phase = time.perf_counter()
            trajectory = _integrate_whole_line_outward(
                join_xy, join_du, join_u, endpoint_u,
                float(column_t[spec["edge_column"]]), reference, edge, polygon,
                axis, normal, stroke, image_shape, latitude_mask,
            )
            elapsed = time.perf_counter() - phase
            intersection_elapsed = float(trajectory.pop("intersection_elapsed_s", 0.0))
            integration_elapsed = float(trajectory.pop("curvature_integration_s", elapsed))
            timings["curvature_extrapolation_s"] += integration_elapsed
            timings["contour_intersection_s"] += intersection_elapsed
            if trajectory.get("ok"):
                trajectory.update({
                    "side": side, "row": row, "source_track": source_index,
                    "join_u": join_u, "join_xy": join_xy.tolist(),
                    "join_tangent_u": join_du.tolist(), "endpoint_u": endpoint_u,
                "source_endpoint_xy": np.asarray(reference["source_points"], np.float64)[
                    int(np.asarray(reference["retained_source_indices"], np.int64)[
                        np.argmin(np.asarray(reference["source_u"], np.float64)[
                            np.asarray(reference["retained_source_indices"], np.int64)]) if side == "left" else
                        np.argmax(np.asarray(reference["source_u"], np.float64)[
                            np.asarray(reference["retained_source_indices"], np.int64)])])
                ].tolist(),
                })
            row_record["handoff_records"][side] = trajectory

        row_record["left"] = row_record["handoff_records"].get("left", {})
        row_record["right"] = row_record["handoff_records"].get("right", {})
        long_sides = [
            side for side, handoff in row_record["handoff_records"].items()
            if float(handoff.get("external_extrapolation_length_px", 0.0)) > 6.0 * float(stroke)
        ]
        if incomplete_latitude_policy == "drop-long-extrapolation-v1" and long_sides:
            row_record.update({
                "status": "removed_incomplete", "reason": "long_external_extrapolation",
                "removed_sides": long_sides, "external_length_limit_px": 6.0 * float(stroke),
            })
            row_diag["whole_line_row_status"] = "removed_incomplete"
            row_diag["whole_line_failure"] = row_record["reason"]
        row_record["preview_curve_xy"] = np.asarray(latitudes[row].get("polyline", []), np.float64).tolist()
        row_diag["whole_line_trend"] = row_record
        report["rows"].append(row_record)

    corner_handoff_attempts = []
    if edge_construction_revision == CORNER_AWARE_HANDOFF_REVISION:
        for row_record in report["rows"]:
            row = int(row_record.get("row", -1))
            if row in {0, len(vs) - 1} or row_record.get("status") == "removed_incomplete":
                continue
            source_index = int(row_record.get("source_track", row))
            reference = references_by_row.get(row)
            if reference is None or not 0 <= source_index < len(recovered_source_tracks):
                continue
            row_diag = diagnostics_by_row.get(row, {})
            for side, spec in side_specs.items():
                handoff = row_record.get("handoff_records", {}).get(side, {})
                if handoff.get("ok") or handoff.get("reason") != "whole_line_first_mesh_exit_is_not_corresponding_side":
                    continue
                phase = time.perf_counter()
                bounds = _corner_handoff_arc_bounds(
                    row, side, side_data[side], report["rows"], float(stroke)
                )
                if not bounds.get("ok"):
                    attempt = {"ok": False, "row": row, "source_track": source_index,
                               "side": side, "reason": bounds.get("reason"),
                               "arc_interval": bounds}
                    corner_handoff_attempts.append(attempt)
                    row_record.setdefault("corner_handoff", {})[side] = attempt
                    timings["corner_handoff_optimization_s"] += time.perf_counter() - phase
                    continue
                base = latitudes[row]
                base_poly = np.asarray(base.get("polyline", []), np.float64).reshape(-1, 2)
                base_u = np.asarray(base.get("parameter_values", []), np.float64).reshape(-1)
                if len(base_poly) < 5 or len(base_poly) != len(base_u) or np.any(np.diff(base_u) <= 0.0):
                    attempt = {"ok": False, "row": row, "source_track": source_index,
                               "side": side, "reason": "corner_handoff_core_curve_parameters_invalid",
                               "arc_interval": bounds}
                    corner_handoff_attempts.append(attempt)
                    row_record.setdefault("corner_handoff", {})[side] = attempt
                    timings["corner_handoff_optimization_s"] += time.perf_counter() - phase
                    continue
                join_column = int(spec["join_column"])
                edge_column = int(spec["edge_column"])
                join_u = float(us[join_column])
                endpoint_u = float(us[edge_column])
                core = PchipInterpolator(base_u, base_poly, axis=0, extrapolate=False)
                join_xy = np.asarray(core(join_u), np.float64).reshape(2)
                join_du = np.asarray(core.derivative()(join_u), np.float64).reshape(2)
                frozen_xy = np.asarray(core(endpoint_u), np.float64).reshape(2)
                frozen_tracks = protected_chart.get("latitudes", [])
                if row < len(frozen_tracks):
                    frozen_track = frozen_tracks[row]
                    frozen_poly = np.asarray(frozen_track.get("polyline", []), np.float64).reshape(-1, 2)
                    frozen_u = np.asarray(frozen_track.get("parameter_values", []), np.float64).reshape(-1)
                    if len(frozen_poly) >= 2 and len(frozen_poly) == len(frozen_u) and np.all(np.diff(frozen_u) > 0.0):
                        frozen_xy = np.asarray([
                            np.interp(endpoint_u, frozen_u, frozen_poly[:, dim]) for dim in range(2)
                        ], np.float64)
                adjacent = (latitudes[max(0, row - 1)], latitudes[min(len(latitudes) - 1, row + 1)])
                attempt_result = _fit_corner_aware_handoff(
                    side=side, edge=np.asarray(side_data[side]["edge"], np.float64),
                    polygon=polygon, arc_bounds_px=tuple(bounds["arc_bounds_px"]),
                    join_xy=join_xy, join_du=join_du, join_u=join_u, endpoint_u=endpoint_u,
                    axis=axis, normal=normal,
                    normal_u_direction=float(row_record.get("normal_u_direction", 0.0)),
                    stroke=float(stroke), latitude_mask=latitude_mask,
                    trajectory_xy=np.asarray(handoff.get("trajectory_xy", []), np.float64).reshape(-1, 2),
                    attempted_exit_xy=np.asarray(handoff.get("first_exit_xy"), np.float64).reshape(2),
                    frozen_endpoint_xy=frozen_xy, adjacent_latitudes=adjacent, reference=reference,
                    max_iterations=100,
                )
                timings["corner_handoff_optimization_s"] += time.perf_counter() - phase
                attempt = {"row": row, "source_track": source_index, "side": side,
                           "legal_arc_interval": bounds, **attempt_result}
                corner_handoff_attempts.append(attempt)
                row_record.setdefault("corner_handoff", {})[side] = attempt
                if not attempt_result.get("ok"):
                    continue
                delta_u = endpoint_u - join_u
                tangent_u = np.asarray(attempt_result["endpoint_tangent_u"], np.float64)
                tangent_outward = tangent_u * float(np.sign(delta_u))
                handoff.update({
                    "ok": True, "reason": None, "xy": attempt_result["xy"],
                    "arc_px": float(attempt_result["arc_px"]),
                    "extension_arc_px": float(attempt_result["extension_arc_px"]),
                    "join_to_boundary_arc_px": float(attempt_result["join_to_boundary_arc_px"]),
                    "unverified_length_px": float(attempt_result["unverified_length_px"]),
                    "external_extrapolation_length_px": float(attempt_result["external_extrapolation_length_px"]),
                    "internal_unverified_length_px": float(attempt_result["internal_unverified_length_px"]),
                    "short_inference_limit_px": float(attempt_result["short_inference_limit_px"]),
                    "internal_support_gaps": attempt_result["internal_support_gaps"],
                    "max_internal_support_gap_px": float(attempt_result["max_internal_support_gap_px"]),
                    "tier": str(attempt_result["tier"]), "candidate_count": 1,
                    "minimum_outward_speed": float(attempt_result["minimum_outward_speed"]),
                    "tangent_u": tangent_u.tolist(), "endpoint_tangent_u": tangent_u.tolist(),
                    "outward_tangent_xy": tangent_outward.tolist(),
                    "endpoint_derivative_magnitude_px": float(attempt_result["endpoint_derivative_magnitude_px"]),
                    "corner_aware_handoff": attempt,
                    "attempted_trajectory_xy": handoff.get("trajectory_xy", []),
                    "join_u": join_u, "endpoint_u": endpoint_u,
                    "join_xy": join_xy.tolist(), "join_tangent_u": join_du.tolist(),
                })
                row_record["handoff_records"][side] = handoff
                row_record[side] = handoff
                row_diag.setdefault("corner_aware_handoffs", {})[side] = attempt
                row_diag["whole_line_trend"] = row_record
    report["corner_handoff_attempts"] = corner_handoff_attempts

    global_order_failures = []
    if incomplete_latitude_policy not in POST_FIT_EXTERIOR_POLICIES:
        order_started = time.perf_counter()
        for side, spec in side_specs.items():
            edge = np.asarray(meridians[spec["edge_column"]].get("polyline", []), np.float64).reshape(-1, 2)
            edge_points, edge_arc = _arc_table(edge.astype(np.float32))
            valid_rows = [item for item in report["rows"]
                          if item.get("row") not in {0, len(vs) - 1} and
                          item.get("status") != "removed_incomplete" and
                          item.get("handoff_records", {}).get(side, {}).get("ok")]
            conflicts = []
            tolerance = max(0.25, 0.1 * float(stroke))
            previous = None
            for item in valid_rows:
                handoff = item["handoff_records"][side]
                arc_value = float(handoff.get("arc_px", 0.0))
                if arc_value <= tolerance or arc_value >= float(edge_arc[-1]) - tolerance:
                    conflicts.append((item, None, "crossing_outside_fixed_corner_interval"))
                if previous is not None:
                    previous_item, previous_arc = previous
                    if arc_value <= previous_arc + tolerance:
                        conflicts.append((previous_item, item, "adjacent_rows_cross_or_swap"))
                previous = (item, arc_value)
            for first, second, reason in conflicts:
                involved = [first] if second is None else [first, second]
                record = {"side": side, "reason": reason,
                          "rows": [int(value.get("row", -1)) for value in involved],
                          "arcs_px": [float(value.get("handoff_records", {}).get(side, {}).get("arc_px", 0.0))
                                      for value in involved]}
                global_order_failures.append(record)
                for value in involved:
                    handoff = value["handoff_records"][side]
                    handoff["ok"] = False
                    handoff["reason"] = "whole_line_global_boundary_order_conflict"
                    handoff["global_order_conflict"] = record
                    value[side] = handoff
        timings["geometry_checks_s"] += time.perf_counter() - order_started
    report["global_order_failures"] = global_order_failures

    image_height, image_width = image_shape
    for row_record in report["rows"]:
        row = int(row_record.get("row", -1))
        if row_record.get("preserved_previous_candidate"):
            continue
        if (row in {0, len(vs) - 1} or "reference" not in row_record or
                row_record.get("status") == "removed_incomplete"):
            continue
        source_index = int(row_record.get("source_track", row))
        row_diag = diagnostics_by_row.get(row, {})
        reference = references_by_row.get(row)
        if reference is None:
            row_record.update({"status": "candidate_failed", "reason": "whole_line_row_reference_missing"})
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            row_diag["whole_line_row_status"] = "candidate_failed"
            row_diag["whole_line_failure"] = row_record["reason"]
            row_diag["whole_line_trend"] = row_record
            continue
        excluded = set(int(index) for index in reference.get("excluded_source_indices", []))
        base = latitudes[row]
        poly = np.asarray(base.get("polyline", []), np.float64).reshape(-1, 2)
        params = np.asarray(base.get("parameter_values", []), np.float64).reshape(-1)
        if len(poly) < 5 or len(params) != len(poly) or np.any(np.diff(params) <= 0):
            row_record.update({"status": "candidate_failed", "reason": "whole_line_core_curve_parameters_invalid"})
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            continue
        core = PchipInterpolator(params, poly, axis=0, extrapolate=False)
        preview = poly.copy()
        constructions = {}
        phase = time.perf_counter()
        for side, spec in side_specs.items():
            handoff = row_record.get("handoff_records", {}).get(side, {})
            if not handoff.get("ok"):
                constructions[side] = {"ok": False,
                    "reason": handoff.get("reason", "whole_line_handoff_missing"),
                    "attempted_trajectory_xy": handoff.get("trajectory_xy", [])}
                continue
            endpoint_u = float(us[spec["edge_column"]])
            join_u = float(us[spec["join_column"]])
            span_u = abs(join_u - endpoint_u)
            if span_u <= 1e-8:
                constructions[side] = {"ok": False, "reason": "whole_line_transition_u_span_invalid"}
                continue
            join_xy = np.asarray(core(join_u), np.float64).reshape(2)
            join_du = np.asarray(core.derivative()(join_u), np.float64).reshape(2)
            endpoint_xy = np.asarray(handoff["xy"], np.float64)
            endpoint_tangent_u = np.asarray(handoff["tangent_u"], np.float64)
            ref_length = float(handoff.get(
                "endpoint_derivative_magnitude_px",
                max(float(handoff["join_to_boundary_arc_px"]), float(stroke), 1e-3),
            ))
            if side == "left":
                transition = (params >= endpoint_u - 1e-8) & (params <= join_u + 1e-8)
                q = (params[transition] - endpoint_u) / span_u
                p0, p1 = endpoint_xy, join_xy
                m0, m1 = endpoint_tangent_u * ref_length, join_du * span_u
            else:
                transition = (params >= join_u - 1e-8) & (params <= endpoint_u + 1e-8)
                q = (params[transition] - join_u) / span_u
                p0, p1 = join_xy, endpoint_xy
                m0, m1 = join_du * span_u, endpoint_tangent_u * ref_length
            if int(np.count_nonzero(transition)) < 3:
                constructions[side] = {"ok": False, "reason": "whole_line_transition_samples_insufficient"}
                continue
            replacement, derivative_q, second_q = _hermite_segment(q, p0, p1, m0, m1)
            replacement = np.asarray(replacement, np.float64).reshape(-1, 2)
            # Validate the continuous Hermite segment, not just the sparse V2
            # samples used to serialize its polyline.
            check_length = max(ref_length, float(handoff.get("extension_arc_px", 0.0)))
            check_count = int(np.clip(math.ceil(check_length / 0.5) + 1, 3, 4097))
            q_check = np.linspace(0.0, 1.0, check_count, dtype=np.float64)
            check_curve, derivative_q, second_q = _hermite_segment(q_check, p0, p1, m0, m1)
            check_curve = np.asarray(check_curve, np.float64).reshape(-1, 2)
            derivative_q = np.asarray(derivative_q, np.float64).reshape(-1, 2)
            second_q = np.asarray(second_q, np.float64).reshape(-1, 2)
            # Use the analytical endpoint derivative. The first serialized
            # sample may be a fraction of a V-step away from the join.
            join_derivative = m1.reshape(2) if side == "left" else m0.reshape(2)
            expected_join = join_du * span_u
            derivative_error = float(np.linalg.norm(join_derivative - expected_join) /
                                     max(float(np.linalg.norm(expected_join)), 1e-8))
            join_norms = float(np.linalg.norm(join_derivative) * np.linalg.norm(expected_join))
            join_angle = float(np.degrees(np.arccos(np.clip(
                float(np.dot(join_derivative, expected_join)) / max(join_norms, 1e-12), -1.0, 1.0
            )))) if join_norms > 1e-12 else 180.0
            speed_q = np.linalg.norm(derivative_q, axis=1)
            cross = derivative_q[:, 0] * second_q[:, 1] - derivative_q[:, 1] * second_q[:, 0]
            curvature_values = cross / np.maximum(speed_q, 1e-8) ** 3
            unit_tangents = derivative_q / np.maximum(speed_q[:, None], 1e-8)
            tangent_turns = np.degrees(np.arccos(np.clip(
                np.sum(unit_tangents[:-1] * unit_tangents[1:], axis=1), -1.0, 1.0
            ))) if len(unit_tangents) > 1 else np.asarray([], np.float64)
            maximum_turn_step_deg = float(np.max(tangent_turns)) if len(tangent_turns) else 0.0
            normal_direction = float(row_record["normal_u_direction"])
            normal_progress = np.diff(check_curve @ np.asarray(normal, np.float64)) * normal_direction
            traversal = check_curve[::-1] if side == "left" else check_curve
            inside = [_point_inside_polygon(point, polygon) for point in traversal[:-1]]
            leaves_before_hit = not all(inside)
            row_order_clearance = None
            if "corner_aware_handoff" in handoff:
                if side == "left":
                    order_u = endpoint_u + q_check * (join_u - endpoint_u)
                else:
                    order_u = join_u + q_check * (endpoint_u - join_u)
                neighbor_tracks = (latitudes[max(0, row - 1)], latitudes[min(len(latitudes) - 1, row + 1)])
                neighbor_axis = [
                    np.asarray(PchipInterpolator(
                        np.asarray(track.get("parameter_values", []), np.float64),
                        np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2),
                        axis=0, extrapolate=False,
                    )(order_u), np.float64) @ np.asarray(axis, np.float64)
                    for track in neighbor_tracks
                ]
                lower_axis, upper_axis = np.minimum(neighbor_axis[0], neighbor_axis[1]), np.maximum(
                    neighbor_axis[0], neighbor_axis[1]
                )
                candidate_axis = check_curve @ np.asarray(axis, np.float64)
                row_order_clearance = float(np.min(np.minimum(
                    candidate_axis - lower_axis, upper_axis - candidate_axis
                )))
            trajectory_points = np.asarray(handoff.get("trajectory_xy", []), np.float64).reshape(-1, 2)
            trajectory_deviation = None
            if len(trajectory_points) >= 2:
                trajectory_deviation = max(
                    _closest_arc(trajectory_points.astype(np.float32), point.astype(np.float32))[1]
                    for point in replacement
                )
            construction_ok = (derivative_error <= 1e-3 and float(np.min(speed_q)) > 1e-6 and
                               np.all(normal_progress >= -0.05) and not leaves_before_hit and
                               np.all(np.isfinite(curvature_values)) and maximum_turn_step_deg <= 45.0 and
                               (row_order_clearance is None or row_order_clearance >= -1e-3))
            reason = None if construction_ok else (
                "whole_line_join_derivative_mismatch" if derivative_error > 1e-3 else
                "whole_line_hermite_speed_degenerate" if float(np.min(speed_q)) <= 1e-6 else
                "whole_line_hermite_normal_reversal" if np.any(normal_progress < -0.05) else
                "whole_line_hermite_leaves_visible_mesh_before_handoff" if leaves_before_hit else
                "whole_line_hermite_abrupt_turn" if maximum_turn_step_deg > 45.0 else
                "corner_handoff_adjacent_row_order_conflict"
                if row_order_clearance is not None and row_order_clearance < -1e-3 else
                "whole_line_hermite_curvature_invalid"
            )

            reliable_mask = np.asarray(reference["reliable_source_mask"], bool)
            source_u_values = np.asarray(reference["source_u"], np.float64)
            source_points = np.asarray(reference["source_points"], np.float64)
            observed_indices = [
                int(index) for index in np.flatnonzero(reliable_mask)
                if int(index) not in excluded and
                ((float(source_u_values[index]) < float(us[2])) if side == "left" else
                 (float(source_u_values[index]) > float(us[-3])))
            ]
            evidence_residuals = [
                float(_closest_arc(check_curve.astype(np.float32), source_points[index].astype(np.float32))[1])
                for index in observed_indices
            ]
            tier = str(handoff.get("tier", "unverified"))
            long_unverified = tier in {"long_extrapolation_unverified", "long_missing_support_unverified"}
            support_assessment = _assess_whole_line_edge_support(
                evidence_residuals, float(stroke), construction_ok, handoff, reference,
                defer_long_exterior_decision=(
                    incomplete_latitude_policy in POST_FIT_EXTERIOR_POLICIES
                ),
            )
            evidence_p95 = support_assessment["residual_p95_px"]
            evidence_max = support_assessment["residual_max_px"]
            direct_evidence_ok = support_assessment["direct_evidence_ok"]
            supported_short_inference = support_assessment["supported_short_inference"]
            evidence_accepted = support_assessment["evidence_accepted"]
            evidence_state = support_assessment["evidence_state"]
            technical_ok = support_assessment["technical_ok"]
            technical_reason = reason or support_assessment["reason"]
            internal_gaps = support_assessment["internal_support_gaps"]
            max_internal_gap = support_assessment["max_internal_support_gap_px"]
            short_limit = support_assessment["short_inference_limit_px"]
            if construction_ok:
                preview[transition] = replacement.astype(np.float32)
                if side == "left":
                    preview[0] = endpoint_xy.astype(np.float32)
                else:
                    preview[-1] = endpoint_xy.astype(np.float32)
            constructions[side] = {
                "ok": bool(construction_ok), "construction_ok": bool(construction_ok),
                "evidence_ok": bool(direct_evidence_ok),
                "evidence_accepted": bool(evidence_accepted),
                "supported_short_inference": bool(
                    supported_short_inference and tier == "short_inferred"),
                "supported_long_exterior_candidate": bool(
                    support_assessment.get("supported_inference_candidate") and
                    tier == "long_extrapolation_unverified"),
                "technical_ok": bool(technical_ok),
                "evidence_state": evidence_state, "reason": reason,
                "technical_reason": technical_reason,
                "requires_manual_review": bool(
                    long_unverified and incomplete_latitude_policy not in POST_FIT_EXTERIOR_POLICIES),
                "post_fit_completeness_pending": bool(
                    tier == "long_extrapolation_unverified" and
                    incomplete_latitude_policy in POST_FIT_EXTERIOR_POLICIES),
                "internal_support_gaps": internal_gaps,
                "max_internal_support_gap_px": max_internal_gap,
                "short_inference_limit_px": short_limit,
                "observed_edge_point_count": len(observed_indices),
                "same_identity_evidence_residual_p95_px": evidence_p95,
                "same_identity_evidence_residual_max_px": evidence_max,
                "evidence_tolerance_px": {"p95": float(stroke), "max": 2.0 * float(stroke)},
                "join_u": join_u, "join_xy": join_xy.tolist(),
                "join_derivative_relative_error": derivative_error,
                "join_derivative_angle_deg": join_angle,
                "endpoint_u": endpoint_u, "endpoint_xy": endpoint_xy.tolist(),
                "endpoint_tangent_u": endpoint_tangent_u.tolist(),
                "reference_arc_length_px": ref_length,
                "transition_u": [min(endpoint_u, join_u), max(endpoint_u, join_u)],
                "construction": "single_cubic_hermite_from_integrated_whole_line_trajectory",
                "extension_polyline_xy": replacement.tolist(),
                "validation_sample_step_px_max": 0.5,
                "validation_curve_sample_count": int(check_count),
                "attempted_trajectory_xy": trajectory_points.tolist(),
                "trajectory_max_deviation_px": trajectory_deviation,
                "minimum_speed_q": float(np.min(speed_q)),
                "curvature_abs_max_per_px": float(np.max(np.abs(curvature_values))),
                "curvature_total_variation": float(np.sum(np.abs(np.diff(curvature_values)))),
                "maximum_tangent_turn_per_sample_deg": maximum_turn_step_deg,
                "normal_reversal_min_progress_px": float(np.min(normal_progress)) if len(normal_progress) else 0.0,
                "leaves_visible_mesh_before_handoff": leaves_before_hit,
                "minimum_adjacent_row_order_clearance_px": row_order_clearance,
            }
        local_recovery_patch = None
        local_patch_ok = True
        local_observations = recovery_observations_by_source.get(source_index, [])
        if local_observations:
            recovered_track = recovered_source_tracks[source_index]
            recovered_bins = np.asarray(recovered_track.get("scan_bins", []), np.int64)
            recovered_params = np.asarray(recovered_track.get("parameter_values", []), np.float64)
            parameter_by_bin = {int(bin_value): float(parameter_value)
                                for bin_value, parameter_value in zip(recovered_bins, recovered_params)}
            parameterized_observations = [
                {**item, "parameter_u": parameter_by_bin[int(item["scan_bin"])]}
                for item in local_observations if int(item["scan_bin"]) in parameter_by_bin
            ]
            frozen_track = protected_chart.get("latitudes", [])[row]
            local_recovery_patch = _fit_local_primary_latitude_patch(
                frozen_track, parameterized_observations, us, stroke, normal,
            )
            local_patch_ok = bool(local_recovery_patch.get("ok"))
            if local_patch_ok:
                patch_low, patch_high = [float(value) for value in local_recovery_patch["u_range"]]
                patch_mask = (params >= patch_low - 1e-10) & (params <= patch_high + 1e-10)
                preview[patch_mask] = np.asarray(
                    local_recovery_patch["evaluate"](params[patch_mask]), np.float64
                ).reshape(-1, 2).astype(np.float32)
            row_record["local_path_recovery"] = {
                **row_record.get("local_path_recovery", {}),
                "patch": {key: value for key, value in local_recovery_patch.items()
                          if key not in {"spline", "evaluate"}},
                "patch_applied_to_preview": bool(local_patch_ok),
            }
        timings["hermite_construction_s"] += time.perf_counter() - phase
        row_record["construction"] = constructions
        row_record["preview_curve_xy"] = preview.tolist()
        row_record["preview_parameter_values"] = params.astype(np.float64).tolist()
        geometric_both = all(constructions.get(side, {}).get("construction_ok") for side in ("left", "right"))
        applied = (all(constructions.get(side, {}).get("technical_ok") for side in ("left", "right")) and
                   local_patch_ok)
        any_side = any(constructions.get(side, {}).get("construction_ok") for side in ("left", "right"))
        if not applied:
            row_record["status"] = "constructed_needs_review" if geometric_both else (
                "partial_preview" if any_side else "candidate_failed"
            )
            row_record["reason"] = "whole_line_final_acceptance_not_met"
            row_diag["whole_line_row_status"] = row_record["status"]
            row_diag["whole_line_failure"] = row_record["reason"]
            row_diag["whole_line_trend"] = row_record
            report["failures"].append({
                "row": row, "reason": row_record["reason"],
                "left_reason": constructions.get("left", {}).get("technical_reason"),
                "right_reason": constructions.get("right", {}).get("technical_reason"),
            })
            continue

        geometry_started = time.perf_counter()
        updated = preview.astype(np.float32)
        middle = (params >= float(us[2])) & (params <= float(us[-3]))
        middle_change = float(np.max(np.linalg.norm(updated[middle] - poly[middle], axis=1))) if np.any(middle) else 0.0
        frozen_track = protected_chart["latitudes"][row]
        frozen_poly = np.asarray(frozen_track.get("polyline", []), np.float64).reshape(-1, 2)
        frozen_params = np.asarray(frozen_track.get("parameter_values", []), np.float64).reshape(-1)
        if len(frozen_poly) < 2 or len(frozen_poly) != len(frozen_params) or np.any(np.diff(frozen_params) <= 0):
            row_record.update({"status": "candidate_failed", "reason": "whole_line_protected_middle_parameters_invalid"})
            row_diag["whole_line_row_status"] = row_record["status"]
            row_diag["whole_line_failure"] = row_record["reason"]
            row_diag["whole_line_trend"] = row_record
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            continue
        frozen_middle = (params >= float(us[2])) & (params <= float(us[-3]))
        protected_middle = frozen_middle.copy()
        local_patch_range = (row_record.get("local_path_recovery", {}).get("patch", {}).get("u_range")
                             if row_record.get("local_path_recovery") else None)
        if local_patch_range and len(local_patch_range) == 2 and local_patch_ok:
            allowed_local = ((params >= float(local_patch_range[0]) - 1e-10) &
                             (params <= float(local_patch_range[1]) + 1e-10))
            protected_middle &= ~allowed_local
        frozen_reference = np.column_stack([
            np.interp(params[protected_middle], frozen_params, frozen_poly[:, dim])
            for dim in range(2)
        ])
        protected_middle_change = (
            float(np.max(np.linalg.norm(updated[protected_middle] - frozen_reference, axis=1)))
            if np.any(protected_middle) and len(frozen_reference) == int(np.count_nonzero(protected_middle)) else
            0.0 if not np.any(protected_middle) else float("inf")
        )
        protected_parameters_match = bool(
            len(params) == len(frozen_params) and
            np.max(np.abs(params[middle] - frozen_params[frozen_middle])) <= 1e-7
            if np.count_nonzero(middle) == np.count_nonzero(frozen_middle) else False
        )
        if protected_middle_change > 0.001 or not protected_parameters_match:
            row_record.update({
                "status": "candidate_failed", "reason": "whole_line_protected_middle_changed",
                "protected_middle_max_change_px": protected_middle_change,
                "protected_parameters_match": protected_parameters_match,
            })
            row_diag["whole_line_row_status"] = row_record["status"]
            row_diag["whole_line_failure"] = row_record["reason"]
            row_diag["whole_line_trend"] = row_record
            report["failures"].append({"row": row, "reason": row_record["reason"]})
            continue
        direct_residuals = []
        source_points = np.asarray(reference["source_points"], np.float64)
        source_u_values = np.asarray(reference["source_u"], np.float64)
        for index in np.flatnonzero(np.asarray(reference["reliable_source_mask"], bool)):
            if int(index) in excluded:
                continue
            u_value = float(source_u_values[index])
            if u_value < float(us[2]) or u_value > float(us[-3]):
                segment = updated[params <= us[2]] if u_value < float(us[2]) else updated[params >= us[-3]]
                _, distance, _ = _closest_arc(segment, source_points[index].astype(np.float32))
                direct_residuals.append(float(distance))
        point_confidence = np.asarray(base.get("point_confidence", np.ones(len(params))), np.float32).copy()
        if len(point_confidence) != len(params):
            point_confidence = np.ones(len(params), np.float32)
        point_sources = list(base.get("point_sources", ["frozen_v2"] * len(params)))
        if len(point_sources) != len(params):
            point_sources = ["frozen_v2"] * len(params)
        for side, spec in side_specs.items():
            edge_zone = ((params <= float(us[2])) if side == "left" else
                         (params >= float(us[-3])))
            point_confidence[edge_zone] = np.minimum(point_confidence[edge_zone], 0.65)
            for point_index in np.flatnonzero(edge_zone):
                point_sources[int(point_index)] = "whole_line_inferred_edge"
        if local_patch_range and local_patch_ok:
            local_patch_samples = ((params >= float(local_patch_range[0]) - 1e-10) &
                                   (params <= float(local_patch_range[1]) + 1e-10))
            point_confidence[local_patch_samples] = np.minimum(point_confidence[local_patch_samples], 0.7)
            for point_index in np.flatnonzero(local_patch_samples):
                point_sources[int(point_index)] = "primary_latitude_local_reconstruction"
        inferred_internal_segments = []
        group_t = np.asarray(reference.get("group_t", []), np.float64)
        group_u = np.asarray(reference.get("group_u", []), np.float64)
        for gap in reference.get("internal_support_gaps", []):
            gap_t = np.asarray(gap.get("t_range", []), np.float64).reshape(-1)
            if len(gap_t) != 2 or len(group_t) != len(group_u) or len(group_t) < 2:
                continue
            gap_u = np.interp(gap_t, group_t, group_u)
            inferred_t = np.linspace(float(gap_t[0]), float(gap_t[1]),
                                     max(3, int(math.ceil(float(gap.get("arc_length_px", 0.0)) / 0.5)) + 1))
            inferred_s = np.asarray(reference["evaluate_s"](inferred_t), np.float64)
            inferred_xy = (normal[None, :] * inferred_t[:, None] +
                            axis[None, :] * inferred_s[:, None])
            inferred_internal_segments.append({
                "t_range": gap_t.tolist(), "u_range": [float(np.min(gap_u)), float(np.max(gap_u))],
                "arc_length_px": float(gap.get("arc_length_px", 0.0)),
                "source": "whole_line_reference_between_reliable_support_intervals",
                "evidence_state": "inferred", "polyline": inferred_xy.tolist(),
            })
        track = {
            **base, "polyline": updated.tolist(), "parameter_values": params.astype(np.float32).tolist(),
            "point_confidence": point_confidence.tolist(), "point_sources": point_sources,
            "state": "surface_fitted_with_whole_line_edges",
            "latitude_edge_revision": WHOLE_LATITUDE_TREND_REVISION,
            "edge_extension_polylines": {
                side: constructions[side]["extension_polyline_xy"] for side in ("left", "right")
            },
            "inferred_edge_segments": [constructions[side]["extension_polyline_xy"]
                                       for side in ("left", "right")],
            "inferred_internal_segments": inferred_internal_segments,
            "whole_line_outlier_source_indices": reference["excluded_source_indices"],
            "path_recovery_revision": PRIMARY_LATITUDE_RECOVERY_REVISION if local_observations else None,
            "primary_latitude_recovery_u_range": local_patch_range,
        }
        latitudes[row] = track
        row_record.update({
            "status": "applied", "middle_max_change_px": middle_change,
            "protected_middle_max_change_px": protected_middle_change,
            "protected_parameters_match": protected_parameters_match,
            "nonexcluded_direct_edge_residual_p95_px": float(np.percentile(direct_residuals, 95)) if direct_residuals else None,
            "nonexcluded_direct_edge_residual_max_px": float(np.max(direct_residuals)) if direct_residuals else None,
            "internal_support_gaps": inferred_internal_segments,
        })
        if local_observations:
            row_record["status"] = "applied_local_primary_recovery"
            row_record["local_path_recovery"]["final_curve_source"] = "local_cubic_bspline_with_frozen_endpoint_position_and_derivative"
        row_diag["whole_line_row_status"] = "applied"
        row_diag["whole_line_trend"] = row_record
        row_diag["left_extension_px"] = float(row_record["handoff_records"]["left"]["extension_arc_px"])
        row_diag["right_extension_px"] = float(row_record["handoff_records"]["right"]["extension_arc_px"])
        row_diag["left_extension_source"] = row_record["handoff_records"]["left"]["tier"]
        row_diag["right_extension_source"] = row_record["handoff_records"]["right"]["tier"]
        row_diag["inferred_segments"] = track["inferred_edge_segments"]
        row_diag["tangent_continuity_max_deg"] = max(
            float(constructions[side]["join_derivative_angle_deg"])
            for side in ("left", "right")
        )
        timings["geometry_checks_s"] += time.perf_counter() - geometry_started

    if incomplete_latitude_policy in POST_FIT_EXTERIOR_POLICIES:
        pruning_started = time.perf_counter()
        threshold = 6.0 * float(stroke)
        for row_record in report["rows"]:
            row = int(row_record.get("row", -1))
            if row in {0, len(vs) - 1} or not all(
                    row_record.get("construction", {}).get(side, {}).get("construction_ok")
                    for side in ("left", "right")):
                continue
            if not 0 <= row < len(latitudes):
                row_record.update({"status": "completeness_unverified",
                                   "reason": "post_fit_candidate_row_outside_chart"})
                continue
            candidate_curve = row_record.get("preview_curve_xy", [])
            candidate_parameters = row_record.get("preview_parameter_values", [])
            candidate_track = {"polyline": candidate_curve,
                               "parameter_values": candidate_parameters}
            audited_intervals = [list(map(float, interval)) for interval in row_record.get(
                "audited_observation_support_intervals_u", [])]
            raster_coverage = []
            candidate_polyline = np.asarray(candidate_curve, np.float64).reshape(-1, 2)
            candidate_u = np.asarray(candidate_parameters, np.float64).reshape(-1)
            if (len(candidate_polyline) >= 2 and len(candidate_polyline) == len(candidate_u) and
                    np.all(np.diff(candidate_u) > 0.0) and audited_intervals):
                domain_low, domain_high = float(candidate_u[0]), float(candidate_u[-1])
                observed_low = min(float(item[0]) for item in audited_intervals)
                observed_high = max(float(item[1]) for item in audited_intervals)
                distance_to_color = distance_transform_edt(np.asarray(latitude_mask) == 0)
                point_tolerance = max(1.5, 0.55 * float(stroke))
                for side, interval in (
                    ("left", [domain_low, observed_low]),
                    ("right", [observed_high, domain_high]),
                ):
                    low, high = map(float, interval)
                    if high - low <= 1e-8:
                        continue
                    coverage = _sampled_curve_terminal_color_coverage(
                        distance_to_color, candidate_polyline, candidate_u, [low, high],
                        side, point_tolerance, spacing_px=0.5, minimum_connected_px=2.0,
                    )
                    connected_interval = coverage.get("terminal_connected_coverage_u")
                    if connected_interval is not None:
                        audited_intervals.append(connected_interval)
                        raster_coverage.append({
                            "side": side, "u_range": connected_interval, **coverage,
                            "provenance": "inferred_candidate_path_confirmed_by_continuous_latitude_color",
                            "counts_as_direct_observation": False,
                        })
            audited_intervals = _merge_parameter_intervals(audited_intervals)
            row_record["audited_observation_support_intervals_u"] = audited_intervals
            row_record["raster_supported_terminal_coverage"] = raster_coverage
            completeness = _measure_post_fit_latitude_completeness(
                candidate_track,
                audited_intervals,
                row_record.get("fit_support_intervals_u", []),
                left_join_u=float(us[2]), right_join_u=float(us[-3]), stroke=float(stroke),
            )
            row_record["post_fit_completeness"] = completeness
            internal_max = float(completeness.get("maximum_internal_missing_length_px", float("inf")))
            external_by_side = completeness.get("external_missing_length_px_by_side", {})
            long_sides = [side for side in ("left", "right")
                          if float(external_by_side.get(side, 0.0)) > threshold]
            candidate_complete = bool(
                completeness.get("ok") and internal_max <= threshold and
                all(row_record.get("construction", {}).get(side, {}).get("technical_ok")
                    for side in ("left", "right")) and
                not row_record.get("global_order_conflict") and
                not (incomplete_latitude_policy in {"drop-post-fit-exterior-v2", "drop-post-fit-exterior-v3"} and
                     row_record.get("local_path_ownership", {}).get("ambiguous"))
            )
            if not candidate_complete:
                completeness_reason = (
                    "post_fit_source_identity_ambiguous"
                    if (incomplete_latitude_policy in {"drop-post-fit-exterior-v2", "drop-post-fit-exterior-v3"} and
                        row_record.get("local_path_ownership", {}).get("ambiguous")) else
                    completeness.get("reason") or (
                    "post_fit_internal_missing_interval_exceeds_limit"
                    if internal_max > threshold else "post_fit_candidate_not_fully_validated"))
                if row_record.get("status") not in {"constructed_order_conflict", "constructed_needs_review"}:
                    row_record.update({"status": "completeness_unverified",
                                       "reason": completeness_reason})
                else:
                    row_record["post_fit_completeness_reason"] = completeness_reason
                row_diag = diagnostics_by_row.get(row, {})
                row_diag["whole_line_row_status"] = row_record["status"]
                row_diag["whole_line_failure"] = row_record["reason"]
                row_diag["whole_line_trend"] = row_record
                report["failures"].append({"row": row, "reason": row_record["reason"]})
                continue
            row_record["complete_candidate_constructed"] = True
            row_record["confirmed_external_deletion_sides"] = long_sides
            row_record["external_length_limit_px"] = float(threshold)
            if long_sides:
                row_record.update({
                    "status": "confirmed_deleted",
                    "reason": "post_fit_external_missing_exceeds_six_strokes",
                })
                row_diag = diagnostics_by_row.get(row, {})
                row_diag["whole_line_row_status"] = "confirmed_deleted"
                row_diag["whole_line_failure"] = None
                row_diag["whole_line_trend"] = row_record
        report["timings_s"]["post_fit_completeness_and_pruning_s"] = time.perf_counter() - pruning_started

    if incomplete_latitude_policy in {"drop-post-fit-exterior-v2", "drop-post-fit-exterior-v3"}:
        order_started = time.perf_counter()
        for side, spec in side_specs.items():
            edge = np.asarray(meridians[spec["edge_column"]].get("polyline", []), np.float64).reshape(-1, 2)
            _, edge_arc = _arc_table(edge.astype(np.float32))
            retained_candidates = [item for item in report["rows"]
                                   if item.get("row") not in {0, len(vs) - 1} and
                                   item.get("status") == "applied" and
                                   all(item.get("construction", {}).get(which, {}).get("construction_ok")
                                       for which in ("left", "right")) and
                                   all(item.get("handoff_records", {}).get(which, {}).get("ok")
                                       for which in ("left", "right"))]
            tolerance = max(0.25, 0.1 * float(stroke))
            conflicts = []
            previous = None
            for item in retained_candidates:
                handoff = item["handoff_records"][side]
                arc_value = float(handoff.get("arc_px", 0.0))
                if arc_value <= tolerance or arc_value >= float(edge_arc[-1]) - tolerance:
                    conflicts.append((item, None, "crossing_outside_fixed_corner_interval"))
                if previous is not None:
                    previous_item, previous_arc = previous
                    if arc_value <= previous_arc + tolerance:
                        conflicts.append((previous_item, item, "adjacent_retained_rows_cross_or_swap"))
                previous = (item, arc_value)
            for first, second, reason in conflicts:
                involved = [first] if second is None else [first, second]
                conflict = {"side": side, "reason": reason,
                            "rows": [int(value.get("row", -1)) for value in involved],
                            "source_tracks": [int(value.get("source_track", -1)) for value in involved],
                            "arcs_px": [float(value.get("handoff_records", {}).get(side, {}).get("arc_px", 0.0))
                                        for value in involved],
                            "check_stage": "after_evidence_based_post_fit_pruning"}
                global_order_failures.append(conflict)
                for value in involved:
                    row = int(value["row"])
                    value["candidate_order_status"] = "conflict"
                    value["order_conflicts"] = value.get("order_conflicts", []) + [conflict]
                    value["status"] = "constructed_order_conflict"
                    value["reason"] = "whole_line_global_boundary_order_conflict"
                    row_diag = diagnostics_by_row.get(row, {})
                    row_diag["whole_line_row_status"] = value["status"]
                    row_diag["whole_line_failure"] = value["reason"]
                    row_diag["whole_line_trend"] = value
                    if 0 <= row < len(latitudes) and row < len(protected_chart.get("latitudes", [])):
                        latitudes[row] = protected_chart["latitudes"][row]
                    report["failures"].append({"row": row, "reason": value["reason"],
                                               "order_conflict": conflict})
        report["global_order_failures"] = global_order_failures
        timings["geometry_checks_s"] += time.perf_counter() - order_started

    report["incomplete_latitude_policy"] = incomplete_latitude_policy
    report["pruning_decision_stage"] = (
        "after_complete_candidate_before_retained_row_order_and_surface_compaction"
        if incomplete_latitude_policy == "drop-post-fit-exterior-v3" else
        "after_complete_candidate_before_surface_compaction"
        if incomplete_latitude_policy == "drop-post-fit-exterior-v2" else
        "before_candidate_construction" if incomplete_latitude_policy == "drop-long-extrapolation-v1" else None
    )
    report["removed_incomplete_rows"] = [
        {"row": int(item["row"]), "source_track": item.get("source_track"),
         "reason": item["reason"],
         "sides": item.get("confirmed_external_deletion_sides", item.get("removed_sides", [])),
         "post_fit_completeness": item.get("post_fit_completeness")}
        for item in report["rows"] if item.get("status") in {"removed_incomplete", "confirmed_deleted"}
    ]
    interior = [item for item in report["rows"] if
                item.get("row") not in {0, len(vs) - 1} and
                item.get("status") not in {"removed_incomplete", "confirmed_deleted"}]
    applied_count = sum(item.get("status") == "applied" for item in interior)
    report["applied_row_count"] = int(applied_count)
    report["confirmed_deleted_row_count"] = int(sum(
        item.get("status") == "confirmed_deleted" for item in report["rows"]))
    report["partial_preview_row_count"] = int(sum(item.get("status") == "partial_preview" for item in interior))
    report["interior_row_count"] = int(len(interior))
    finalized_statuses = {"applied", "confirmed_deleted", "removed_incomplete"}
    all_interior_finalized = all(
        item.get("status") in finalized_statuses for item in report["rows"]
        if item.get("row") not in {0, len(vs) - 1}
    )
    report["ok"] = bool(interior) and applied_count == len(interior) and all_interior_finalized
    report["partial"] = applied_count > 0 and not report["ok"]
    report["reason"] = None if report["ok"] else "whole_line_rows_incomplete"
    timings["total_s"] = time.perf_counter() - started
    return report


def _compact_latitude_rows(latitudes, vs, row_diagnostics, removed_rows):
    """Remove grid rows while preserving retained identities, coordinates and V."""
    removed = {int(row) for row in removed_rows}
    if removed.intersection({0, len(latitudes) - 1}):
        raise ValueError("fixed_boundary_latitude_cannot_be_removed")
    if any(row < 0 or row >= len(latitudes) for row in removed):
        raise ValueError("removed_latitude_row_outside_chart")
    kept = [row for row in range(len(latitudes)) if row not in removed]
    mapping = {old: new for new, old in enumerate(kept)}
    diagnostics = []
    for item in row_diagnostics:
        original = int(item["row"])
        if original not in mapping:
            continue
        diagnostics.append({**item, "row": mapping[original], "original_row": original})
    return {
        "latitudes": [latitudes[row] for row in kept],
        "parameter_v": np.asarray(vs)[kept].copy(),
        "row_diagnostics": diagnostics, "kept_rows": kept, "row_mapping": mapping,
    }


def _parameterize_whole_line_trend_boundaries(
    meridians: list[dict[str, Any]], latitudes: list[dict[str, Any]],
    row_diagnostics: list[dict[str, Any]], us: np.ndarray, vs: np.ndarray,
    stroke: float, normal: np.ndarray,
) -> dict[str, Any]:
    """Bind final whole-line endpoints without changing their coordinates."""
    report: dict[str, Any] = {
        "revision": "boundary-parameter-v2",
        "latitude_edge_revision": WHOLE_LATITUDE_TREND_REVISION,
        "ok": True, "sides": {},
    }
    diag_by_row = {int(item["row"]): item for item in row_diagnostics}
    for side, column, endpoint_index in (("left", 0, 0), ("right", len(meridians) - 1, -1)):
        edge = np.asarray(meridians[column].get("polyline", []), np.float32).reshape(-1, 2)
        if len(edge) < 2:
            return {**report, "ok": False, "reason": "whole_line_boundary_unavailable", "failed_side": side}
        total = float(_arc_table(edge)[1][-1])
        records, arcs = [], []
        for row, track in enumerate(latitudes):
            poly = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            params = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(poly) < 2:
                return {**report, "ok": False, "reason": "whole_line_latitude_curve_missing",
                        "failed_side": side, "failed_row": row}
            if len(params) != len(poly):
                recovered = _latitude_parameter_values_from_meridians(
                    poly.astype(np.float32), meridians, np.asarray(us, np.float32),
                    float(vs[row]), normal, {},
                )
                if recovered is None or len(recovered) != len(poly):
                    return {**report, "ok": False, "reason": "whole_line_fallback_parameter_recovery_failed",
                            "failed_side": side, "failed_row": row}
                params = np.asarray(recovered, np.float64)
                track["parameter_values"] = params.astype(np.float32).tolist()
            if np.any(~np.isfinite(params)) or np.any(np.diff(params) <= 0):
                return {**report, "ok": False, "reason": "whole_line_curve_parameters_invalid",
                        "failed_side": side, "failed_row": row}
            endpoint = poly[0 if endpoint_index == 0 else -1]
            row_record = diag_by_row.get(row, {}).get("whole_line_trend", {})
            handoff = row_record.get("handoff_records", {}).get(side) if row_record.get("status") == "applied" else None
            if row in {0, len(latitudes) - 1}:
                target = edge[0 if row == 0 else -1].astype(np.float64)
                arc = 0.0 if row == 0 else total
                tier = "fixed_corner"
                residual = float(np.linalg.norm(endpoint - target))
                if residual > 1e-3:
                    return {**report, "ok": False, "reason": "whole_line_fixed_corner_mismatch",
                            "failed_side": side, "failed_row": row, "residual_px": residual}
            elif handoff is not None and handoff.get("ok"):
                target = np.asarray(handoff["xy"], np.float64).reshape(2)
                arc = float(handoff["arc_px"])
                tier = str(handoff["tier"])
                residual = float(np.linalg.norm(endpoint - target))
                if residual > 1e-3:
                    return {**report, "ok": False, "reason": "whole_line_handoff_target_mismatch",
                            "failed_side": side, "failed_row": row, "residual_px": residual}
            else:
                arc, distance, projected = _closest_arc(edge, endpoint.astype(np.float32))
                target = np.asarray(projected, np.float64)
                tier = "retained_v2"
                residual = float(distance)
                if distance > max(2.0 * float(stroke), 2.0):
                    return {**report, "ok": False, "reason": "whole_line_retained_v2_endpoint_off_boundary",
                            "failed_side": side, "failed_row": row, "distance_px": float(distance)}
            arcs.append(float(arc))
            records.append({
                "row": row, "v": float(vs[row]), "tier": tier,
                "arc_px": float(arc), "endpoint_xy": endpoint.tolist(),
                "handoff_target_xy": target.tolist(),
                "endpoint_residual_px": residual,
                "parameterization_coordinate_change_px": 0.0,
                "source_status": row_record.get("status", "fixed_corner" if row in {0, len(latitudes)-1} else "retained_v2"),
            })
        if len(arcs) > 1:
            deltas = np.diff(np.asarray(arcs, np.float64))
            sign = 1.0 if float(np.median(deltas)) >= 0 else -1.0
            min_step = max(0.25, 0.1 * float(stroke))
            if np.any(deltas * sign <= min_step):
                bad = int(np.flatnonzero(deltas * sign <= min_step)[0] + 1)
                return {**report, "ok": False, "reason": "whole_line_boundary_row_order_conflict",
                        "failed_side": side, "failed_row": bad, "arc_px": arcs}
        report["sides"][side] = {"rows": records, "arc_length_px": total}
    return report


def _parameterize_single_handoff_boundaries(
    meridians: list[dict[str, Any]], latitudes: list[dict[str, Any]],
    row_diagnostics: list[dict[str, Any]], us: np.ndarray, vs: np.ndarray,
    revision: str,
) -> dict[str, Any]:
    """Record the already-built handoffs as boundary parameters without moving curves."""
    row_diag = {int(item["row"]): item for item in row_diagnostics}
    report: dict[str, Any] = {"revision": revision,
                              "latitude_edge_revision": "single-handoff-v2",
                              "ok": True, "sides": {}}
    for side, meridian_index, endpoint_index in (("left", 0, 0), ("right", -1, -1)):
        edge_track = meridians[meridian_index]
        edge = np.asarray(edge_track.get("polyline", []), np.float32).reshape(-1, 2)
        edge_points, edge_arc = _arc_table(edge)
        arcs = []
        records = []
        for row, track in enumerate(latitudes):
            if row in {0, len(latitudes) - 1}:
                arc = 0.0 if row == 0 else float(edge_arc[-1])
                target = edge_points[0 if row == 0 else -1].astype(np.float64)
                tier = "fixed_corner"
            else:
                handoff = row_diag.get(row, {}).get("single_handoffs", {}).get(side)
                if not handoff or not handoff.get("ok"):
                    return {**report, "ok": False,
                            "reason": "single_handoff_record_missing",
                            "failed_side": side, "failed_row": row}
                arc = float(handoff["arc_px"])
                target = np.asarray(handoff["xy"], np.float64)
                tier = str(handoff["tier"])
            poly = np.asarray(track.get("polyline", []), np.float64).reshape(-1, 2)
            params = np.asarray(track.get("parameter_values", []), np.float64).reshape(-1)
            if len(poly) != len(params) or len(poly) < 2 or np.any(~np.isfinite(params)) or np.any(np.diff(params) <= 0.0):
                return {**report, "ok": False, "reason": "single_handoff_curve_parameters_invalid",
                        "failed_side": side, "failed_row": row}
            if abs(float(params[0]) - float(us[0])) > 1e-6 or abs(float(params[-1]) - float(us[-1])) > 1e-6:
                return {**report, "ok": False, "reason": "single_handoff_visible_u_domain_mismatch",
                        "failed_side": side, "failed_row": row,
                        "curve_u_domain": [float(params[0]), float(params[-1])],
                        "visible_u_domain": [float(us[0]), float(us[-1])]}
            endpoint = poly[0 if endpoint_index == 0 else -1]
            residual = float(np.linalg.norm(endpoint - target))
            if residual > 1e-3:
                return {**report, "ok": False, "reason": "single_handoff_parameterization_would_move_endpoint",
                        "failed_side": side, "failed_row": row,
                        "endpoint_target_residual_px": residual}
            arcs.append(arc)
            records.append({"row": row, "v": float(vs[row]), "tier": tier,
                            "arc_px": float(arc), "handoff_target_xy": target.tolist(),
                            "parameterization_coordinate_change_px": 0.0,
                            "endpoint_target_residual_px": residual})
        min_step = max(0.25, 0.1 * float(np.median(np.diff(arcs))))
        if np.any(np.diff(arcs) <= min_step):
            bad = int(np.flatnonzero(np.diff(arcs) <= min_step)[0] + 1)
            return {**report, "ok": False, "reason": "single_handoff_boundary_arc_order_conflict",
                    "failed_side": side, "failed_row": bad,
                    "handoff_arc_px": arcs, "minimum_step_px": min_step}
        inverse = PchipInterpolator(np.asarray(arcs, np.float64), np.asarray(vs, np.float64), extrapolate=False)
        mapped_v = np.asarray(inverse(np.asarray(edge_arc, np.float64)), np.float64)
        mapped_v[0], mapped_v[-1] = float(vs[0]), float(vs[-1])
        if np.any(~np.isfinite(mapped_v)) or np.any(np.diff(mapped_v) <= 0.0):
            return {**report, "ok": False, "reason": "single_handoff_boundary_parameter_not_monotone",
                    "failed_side": side}
        edge_track["parameter_values"] = mapped_v.astype(np.float32).tolist()
        edge_track["boundary_parameterization"] = revision
        report["sides"][side] = {"rows": records,
                                 "handoff_arc_px": [float(value) for value in arcs],
                                 "parameterization_moved_geometry": False}
    return report


def _fit_latitude_edge_handoff(
    polyline: np.ndarray, parameters: np.ndarray, *, side: str, endpoint_u: float,
    join_u: float, edge: np.ndarray, target_arc: float,
    arc_bounds: tuple[float, float], axis: np.ndarray, normal: np.ndarray,
    stroke: float, source_track: dict[str, Any] | None, evidence_tier: str,
    arc_adjustment_limit: float, order_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    max_iterations: int = 100,
) -> dict[str, Any]:
    points = np.asarray(polyline, np.float64).reshape(-1, 2)
    values = np.asarray(parameters, np.float64).reshape(-1)
    lo, hi = sorted((float(endpoint_u), float(join_u)))
    if len(points) != len(values) or len(points) < 3 or np.any(np.diff(values) <= 0.0):
        return {"ok": False, "reason": "latitude_handoff_parameter_samples_invalid"}
    for knot in (lo, hi):
        inserted = _insert_curve_parameter_knot(points.astype(np.float32), values.astype(np.float32), knot)
        if inserted is None:
            return {"ok": False, "reason": "latitude_handoff_transition_knot_unavailable"}
        points, values = inserted
    whole_points, whole_u = np.asarray(points, np.float64), np.asarray(values, np.float64)
    join_index = int(np.argmin(np.abs(whole_u - float(join_u))))
    endpoint_index = int(np.argmin(np.abs(whole_u - float(endpoint_u))))
    if abs(float(whole_u[join_index]) - join_u) > 1e-6 or abs(float(whole_u[endpoint_index]) - endpoint_u) > 1e-6:
        return {"ok": False, "reason": "latitude_handoff_knots_not_sampled"}
    if side == "left":
        join_neighbor = join_index + 1
    elif side == "right":
        join_neighbor = join_index - 1
    else:
        return {"ok": False, "reason": "latitude_handoff_side_invalid"}
    if not 0 <= join_neighbor < len(whole_points):
        return {"ok": False, "reason": "latitude_handoff_join_derivative_unavailable"}
    p_join = whole_points[join_index]
    if side == "left":
        join_derivative = (whole_points[join_neighbor] - p_join) / max(whole_u[join_neighbor] - whole_u[join_index], 1e-9)
        p_seed = whole_points[endpoint_index]
    else:
        join_derivative = (p_join - whole_points[join_neighbor]) / max(whole_u[join_index] - whole_u[join_neighbor], 1e-9)
        p_seed = whole_points[endpoint_index]
    span_u = abs(float(join_u) - float(endpoint_u))
    if span_u <= 1e-8:
        return {"ok": False, "reason": "latitude_handoff_parameter_span_invalid"}
    fixed_join_tangent = join_derivative * span_u
    nr = np.asarray(normal, np.float64).reshape(2)
    nr /= max(float(np.linalg.norm(nr)), 1e-12)
    ax = np.asarray(axis, np.float64).reshape(2)
    ax -= nr * float(ax @ nr)
    ax /= max(float(np.linalg.norm(ax)), 1e-12)

    # The endpoint direction comes from the source latitude, not from the already
    # blended surface endpoint. Keep the path order and estimate over arc length.
    if source_track is None:
        return {"ok": False, "reason": "latitude_handoff_source_track_missing"}
    source_points = np.asarray(source_track.get("polyline", []), np.float64).reshape(-1, 2)
    source_conf = np.asarray(source_track.get("point_confidence", []), np.float64).reshape(-1)
    if len(source_conf) != len(source_points):
        source_conf = np.ones(len(source_points), np.float64)
    keep = source_conf >= 0.9
    source_points = source_points[keep]
    if len(source_points) < 3:
        return {"ok": False, "reason": "latitude_handoff_source_tangent_unsupported",
                "source_point_count": int(len(source_points))}
    _, source_arc = _arc_table(source_points.astype(np.float32))
    window = max(6.0, 4.0 * float(stroke))
    if side == "left":
        local = source_points[source_arc <= min(window, float(source_arc[-1]))]
    else:
        local = source_points[(float(source_arc[-1]) - source_arc) <= min(window, float(source_arc[-1]))]
    tangent_window_fallback = len(local) < 2
    if tangent_window_fallback:
        local = source_points[:min(3, len(source_points))] if side == "left" else source_points[-min(3, len(source_points)):]
    if len(local) < 2:
        return {"ok": False, "reason": "latitude_handoff_source_tangent_unsupported",
                "local_source_point_count": int(len(local))}
    _, _, vh = np.linalg.svd(local - local.mean(axis=0), full_matrices=False)
    tangent_direction = vh[0]
    if float(tangent_direction @ nr) < 0.0:
        tangent_direction = -tangent_direction
    tangent_projection = float(tangent_direction @ nr)
    if tangent_projection <= 0.05:
        return {"ok": False, "reason": "latitude_handoff_source_direction_ambiguous",
                "source_tangent": tangent_direction.tolist(), "transverse_projection": tangent_projection}

    chord = float(np.linalg.norm(_sample_arc_interval(edge, target_arc, target_arc, 1)[0] - p_join))
    scale_len = max(chord, float(stroke), 1.0)
    lower_arc, upper_arc = sorted(map(float, arc_bounds))
    base_arc = float(np.clip(target_arc, lower_arc, upper_arc))
    arc_half_range = max(0.0, float(arc_adjustment_limit))
    bound_lo = max(lower_arc, base_arc - arc_half_range)
    bound_hi = min(upper_arc, base_arc + arc_half_range)
    optimize_arc = bound_hi - bound_lo > 1e-6
    min_progress = max(1e-4, 0.005 * scale_len)
    min_speed = max(1e-4, 0.002 * scale_len)
    t_grid = np.linspace(0.0, 1.0, 25, dtype=np.float64)
    width = max(float(stroke), 1.0)
    arc_scale = max(float(stroke), scale_len if evidence_tier == "unverified" else float(stroke), 1.0)

    tangent_side = np.asarray([-tangent_direction[1], tangent_direction[0]], np.float64)

    def decode(x: np.ndarray) -> tuple[float, float, float]:
        if optimize_arc:
            fitted_s = bound_lo + 0.5 * (float(x[0]) + 1.0) * (bound_hi - bound_lo)
            magnitude, tangent_offset = float(x[1]), float(x[2])
        else:
            fitted_s = base_arc
            magnitude, tangent_offset = float(x[0]), float(x[1])
        return float(fitted_s), magnitude, tangent_offset

    def construct(x: np.ndarray, sample_t: np.ndarray):
        fitted_s, magnitude, tangent_offset = decode(x)
        endpoint = _sample_arc_interval(edge, fitted_s, fitted_s, 1)[0].astype(np.float64)
        direction = tangent_direction + tangent_side * tangent_offset
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        free_tangent = direction * (magnitude * scale_len)
        if side == "left":
            return _hermite_segment(sample_t, endpoint, p_join, free_tangent, fixed_join_tangent)
        return _hermite_segment(sample_t, p_join, endpoint, fixed_join_tangent, free_tangent)

    direct_t, direct_xy, direct_u = [], [], []
    base_curve_arc = _arc_table(whole_points.astype(np.float32))[1]
    for source_point, confidence in zip(source_points, source_conf[keep]):
        if confidence < 0.9:
            continue
        source_arc, source_distance, _ = _closest_arc(whole_points.astype(np.float32), source_point.astype(np.float32))
        source_u = float(np.interp(source_arc, base_curve_arc, whole_u))
        if lo - 1e-7 <= source_u <= hi + 1e-7:
            direct_t.append(float(np.clip((source_u - lo) / (hi - lo), 0.0, 1.0)))
            direct_xy.append(source_point)
            direct_u.append(source_u)
    direct_t = np.asarray(direct_t, np.float64)
    direct_u = np.asarray(direct_u, np.float64)
    direct_xy = np.asarray(direct_xy, np.float64).reshape(-1, 2)

    def curvature_energy(x: np.ndarray) -> float:
        _, first, second = construct(x, t_grid)
        speed = np.maximum(np.linalg.norm(first, axis=1), min_speed)
        cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        curvature = (cross * cross) / np.maximum(speed, min_speed) ** 5
        return float(np.trapezoid(curvature, t_grid) * scale_len)

    arc_fraction = 2.0 * (base_arc - bound_lo) / max(bound_hi - bound_lo, 1e-9) - 1.0
    seed_x0 = np.asarray([np.clip(arc_fraction, -1.0, 1.0), 1.0, 0.0]
                         if optimize_arc else [1.0, 0.0], np.float64)
    seed_curvature = max(curvature_energy(seed_x0), 1e-8)

    def objective(x: np.ndarray) -> float:
        curvature_loss = curvature_energy(x) / seed_curvature
        fitted_s, magnitude, tangent_offset = decode(x)
        movement_loss = ((fitted_s - base_arc) / arc_scale) ** 2
        tangent_prior_loss = ((magnitude - 1.0) / 1.0) ** 2 + tangent_offset ** 2
        evidence_loss = (movement_loss + tangent_prior_loss) / 2.0
        return 0.5 * evidence_loss + 0.5 * curvature_loss

    def geometric_constraints(x: np.ndarray) -> np.ndarray:
        candidate, first, _ = construct(x, t_grid)
        constraints_out = [
            (np.linalg.norm(first, axis=1) - min_speed) / scale_len,
            (first @ nr - min_progress) / scale_len,
        ]
        if len(direct_t):
            direct_curve = construct(x, direct_t)[0]
            direct_residual = np.linalg.norm(direct_curve - direct_xy, axis=1)
            constraints_out.append((float(stroke) - direct_residual) / scale_len)
        if order_bounds is not None:
            lower_s, upper_s = (np.asarray(value, np.float64).reshape(-1) for value in order_bounds)
            if len(lower_s) != len(t_grid) or len(upper_s) != len(t_grid):
                return np.asarray([-np.inf], np.float64)
            candidate_s = candidate @ ax
            constraints_out.append((candidate_s - lower_s) / scale_len)
            constraints_out.append((upper_s - candidate_s) / scale_len)
        return np.concatenate(constraints_out)

    constraints = [{"type": "ineq", "fun": geometric_constraints}]
    tangent_slack = min(1.0, width / max(scale_len, width))
    if optimize_arc:
        bounds = [(-1.0, 1.0), (0.05, 3.0), (-tangent_slack, tangent_slack)]
    else:
        bounds = [(0.05, 3.0), (-tangent_slack, tangent_slack)]
    x0 = seed_x0.copy()
    seed_slack = geometric_constraints(seed_x0)
    feasibility_search = {"performed": False, "candidate_count": 0, "feasible_candidate_count": 0}
    if float(np.min(seed_slack)) < -1e-8:
        feasibility_search["performed"] = True
        arc_grid = np.linspace(-1.0, 1.0, 33) if optimize_arc else [None]
        magnitude_grid = np.linspace(0.05, 3.0, 11)
        offset_grid = np.linspace(-tangent_slack, tangent_slack, 7)
        best_x = None
        best_value = float("inf")
        best_slack = float(np.min(seed_slack))
        best_slack_x = seed_x0.copy()
        for arc_value in arc_grid:
            for magnitude_value in magnitude_grid:
                for offset_value in offset_grid:
                    trial = (np.asarray([arc_value, magnitude_value, offset_value], np.float64)
                             if optimize_arc else np.asarray([magnitude_value, offset_value], np.float64))
                    feasibility_search["candidate_count"] += 1
                    trial_slack = float(np.min(geometric_constraints(trial)))
                    if trial_slack > best_slack:
                        best_slack, best_slack_x = trial_slack, trial.copy()
                    if trial_slack < -1e-8:
                        continue
                    feasibility_search["feasible_candidate_count"] += 1
                    trial_value = float(objective(trial))
                    if trial_value < best_value:
                        best_x, best_value = trial, trial_value
        feasibility_search["best_minimum_slack"] = best_slack
        phase_one_iterations = 0
        if best_x is None:
            phase_start = np.concatenate((best_slack_x, np.asarray([best_slack], np.float64)))
            phase_bounds = [*bounds, (-10.0, 10.0)]
            phase_result = minimize(
                lambda value: -float(value[-1]), phase_start, method="SLSQP", bounds=phase_bounds,
                constraints=[{"type": "ineq", "fun": lambda value: geometric_constraints(value[:-1]) - value[-1]}],
                options={"maxiter": max(1, min(50, int(max_iterations) // 2)), "ftol": 1e-10, "disp": False},
            )
            phase_one_iterations = int(getattr(phase_result, "nit", 0))
            phase_x = np.asarray(phase_result.x[:-1], np.float64)
            phase_slack = float(np.min(geometric_constraints(phase_x))) if np.all(np.isfinite(phase_x)) else -float("inf")
            feasibility_search["phase_one"] = {
                "success": bool(phase_result.success), "message": str(phase_result.message),
                "iterations": phase_one_iterations, "minimum_slack": phase_slack,
            }
            if phase_slack < -1e-8:
                return {"ok": False, "reason": "latitude_handoff_no_feasible_seed_found",
                        "failure_class": "feasibility_seed_not_found_not_proven_incompatible",
                        "initial_minimum_geometry_slack": float(np.min(seed_slack)),
                        "best_searched_minimum_geometry_slack": max(best_slack, phase_slack),
                        "minimum_direct_corridor_slack": 1.0,
                        "initial_arc_px": float(base_arc), "arc_bounds_px": [float(bound_lo), float(bound_hi)],
                        "source_tangent": tangent_direction.tolist(),
                        "source_tangent_projection": tangent_projection,
                        "fixed_join_tangent_t": fixed_join_tangent.tolist(),
                        "fixed_join_transverse_progress_px": float(fixed_join_tangent @ nr),
                        "fixed_join_tangent_angle_to_source_deg": float(np.degrees(np.arccos(np.clip(
                            (fixed_join_tangent @ tangent_direction) /
                            max(float(np.linalg.norm(fixed_join_tangent)), 1e-12), -1.0, 1.0)))),
                        "span_u": float(span_u), "scale_len_px": float(scale_len),
                        "direct_support_count": int(len(direct_t)), "feasibility_search": feasibility_search}
            x0 = phase_x
            feasibility_search["selected_objective"] = float(objective(x0))
        else:
            x0 = best_x
            feasibility_search["selected_objective"] = best_value
    else:
        phase_one_iterations = 0
    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints,
                       options={"maxiter": max(1, int(max_iterations) - phase_one_iterations), "ftol": 1e-8, "disp": False})
    geom_slack = geometric_constraints(result.x) if np.all(np.isfinite(result.x)) else np.asarray([-np.inf])
    initial_slack = geometric_constraints(seed_x0)
    optimizer_initial_slack = geometric_constraints(x0)
    initial_derivative = construct(x0, t_grid)[1]
    final_derivative = construct(result.x, t_grid)[1] if np.all(np.isfinite(result.x)) else np.full_like(initial_derivative, np.nan)
    initial_progress = initial_derivative @ nr
    final_progress = final_derivative @ nr
    fixed_join_progress = float(fixed_join_tangent @ nr)
    direct_residuals = (np.linalg.norm(construct(result.x, direct_t)[0] - direct_xy, axis=1)
                        if len(direct_t) and np.all(np.isfinite(result.x)) else np.asarray([], np.float64))
    corridor_slack = (float(stroke) - direct_residuals if len(direct_residuals)
                      else np.asarray([1.0], np.float64))
    violation = max(0.0, -float(np.min(geom_slack)), -float(np.min(corridor_slack)))
    if not result.success or not np.all(np.isfinite(result.x)) or violation > 1e-5:
        initial_direct = construct(x0, direct_t)[0] if len(direct_xy) else np.empty((0, 2), np.float64)
        final_direct = construct(result.x, direct_t)[0] if len(direct_xy) and np.all(np.isfinite(result.x)) else np.empty((0, 2), np.float64)
        direct_records = []
        for index, source_xy in enumerate(direct_xy):
            start_residual = float(np.linalg.norm(initial_direct[index] - source_xy))
            final_residual = float(np.linalg.norm(final_direct[index] - source_xy))
            direct_records.append({"u": float(direct_u[index]), "t": float(direct_t[index]),
                                   "source_xy": source_xy.tolist(),
                                   "initial_curve_xy": initial_direct[index].tolist(),
                                   "final_curve_xy": final_direct[index].tolist(),
                                   "initial_residual_px": start_residual, "final_residual_px": final_residual})
        return {"ok": False, "reason": "latitude_handoff_slsqp_failed",
                "solver_message": str(result.message), "iterations": int(getattr(result, "nit", 0)),
                "constraint_violation": float(violation), "minimum_geometry_slack": float(np.min(geom_slack)),
                "initial_minimum_geometry_slack": float(np.min(initial_slack)),
                "optimizer_initial_minimum_geometry_slack": float(np.min(optimizer_initial_slack)),
                "initial_minimum_transverse_progress_px": float(np.min(initial_progress)),
                "initial_minimum_speed_px": float(np.min(np.linalg.norm(initial_derivative, axis=1))),
                "final_minimum_transverse_progress_px": float(np.nanmin(final_progress)),
                "final_minimum_speed_px": float(np.nanmin(np.linalg.norm(final_derivative, axis=1))),
                "minimum_progress_t": float(t_grid[int(np.argmin(final_progress))]),
                "fixed_join_transverse_progress_px": fixed_join_progress,
                "fixed_join_tangent_angle_to_source_deg": float(np.degrees(np.arccos(np.clip(
                    (fixed_join_tangent @ tangent_direction) /
                    max(float(np.linalg.norm(fixed_join_tangent)), 1e-12), -1.0, 1.0)))),
                "feasibility_search": feasibility_search,
                "minimum_direct_corridor_slack": float(np.min(corridor_slack)),
                "maximum_direct_residual_px": float(np.max(direct_residuals)) if len(direct_residuals) else None,
                "direct_corridor_width_px": float(stroke),
                "objective_initial": float(objective(x0)), "objective_final": float(result.fun),
                "total_solver_iterations": int(getattr(result, "nit", 0)) + phase_one_iterations,
                "initial_arc_px": float(base_arc), "arc_bounds_px": [float(bound_lo), float(bound_hi)],
                "direct_support_count": int(len(direct_t)), "source_tangent": tangent_direction.tolist(),
                "source_tangent_projection": tangent_projection,
                "fixed_join_tangent_t": fixed_join_tangent.tolist(), "span_u": float(span_u),
                "scale_len_px": float(scale_len), "direct_support_records": direct_records}

    fitted_arc, magnitude, tangent_offset = decode(result.x)
    endpoint = _sample_arc_interval(edge, fitted_arc, fitted_arc, 1)[0].astype(np.float64)
    fitted_direction = tangent_direction + tangent_side * tangent_offset
    fitted_direction /= max(float(np.linalg.norm(fitted_direction)), 1e-12)
    free_tangent = fitted_direction * (magnitude * scale_len)
    if side == "left":
        p0, p1, m0, m1 = endpoint, p_join, free_tangent, fixed_join_tangent
    else:
        p0, p1, m0, m1 = p_join, endpoint, fixed_join_tangent, free_tangent
    interval = (whole_u >= lo - 1e-7) & (whole_u <= hi + 1e-7)
    t_values = (whole_u[interval] - lo) / (hi - lo)
    segment_points, _, _ = _hermite_segment(t_values, p0, p1, m0, m1)
    final_points = whole_points.copy()
    final_points[interval] = segment_points
    final_points[endpoint_index] = endpoint
    return {"ok": True, "polyline": final_points.astype(np.float32), "parameters": whole_u.astype(np.float32),
            "mapped_arc_px": float(fitted_arc), "endpoint_xy": endpoint.astype(np.float32),
            "endpoint_adjustment_px": float(np.linalg.norm(endpoint - p_seed)),
            "handoff_arc_adjustment_px": float(fitted_arc - base_arc),
            "solver": "scipy-slsqp-cubic-hermite-source-tangent-v2", "iterations": int(result.nit),
            "objective": float(result.fun), "source_tangent": tangent_direction.tolist(),
            "source_tangent_projection": tangent_projection, "source_tangent_window_fallback": bool(tangent_window_fallback),
            "tangent_offset": float(tangent_offset), "curvature_energy_scale": float(seed_curvature),
            "fixed_join_position_error_px": float(np.linalg.norm(final_points[join_index] - p_join)),
            "minimum_transverse_progress_px": float(np.min(construct(result.x, t_grid)[1] @ nr)),
            "minimum_speed_px": float(np.min(np.linalg.norm(construct(result.x, t_grid)[1], axis=1))),
            "direct_support_count": int(len(direct_t)), "arc_bounds_px": [float(bound_lo), float(bound_hi)],
            "maximum_direct_residual_px": float(np.max(direct_residuals)) if len(direct_residuals) else None,
            "direct_corridor_width_px": float(stroke),
            "transition_u": [float(lo), float(hi)], "objective_status": "converged"}


def _parameterize_surface_boundaries(
    meridians: list[dict[str, Any]], latitudes: list[dict[str, Any]],
    row_diagnostics: list[dict[str, Any]], us: np.ndarray, vs: np.ndarray,
    latitude_mask: np.ndarray, stroke: float, normal: np.ndarray | None = None,
    revision: str = "boundary-parameter-v2",
    latitude_edge_revision: str | None = None,
    source_latitudes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Bind each side-contour arc position to the matching latitude row."""
    if revision not in {"boundary-parameter-v1", "boundary-parameter-v2", "boundary-parameter-v3"}:
        return {"revision": revision, "ok": False, "reason": "unsupported_boundary_parameter_revision"}
    if latitude_edge_revision not in {None, "edge-handoff-v1", "single-handoff-v2", WHOLE_LATITUDE_TREND_REVISION}:
        return {"revision": revision, "ok": False, "latitude_edge_revision": latitude_edge_revision,
                "reason": "unsupported_latitude_edge_revision"}
    if latitude_edge_revision == "single-handoff-v2":
        return _parameterize_single_handoff_boundaries(
            meridians, latitudes, row_diagnostics, np.asarray(us, np.float64),
            np.asarray(vs, np.float64), revision,
        )
    if latitude_edge_revision == WHOLE_LATITUDE_TREND_REVISION:
        return _parameterize_whole_line_trend_boundaries(
            meridians, latitudes, row_diagnostics, np.asarray(us, np.float64),
            np.asarray(vs, np.float64), float(stroke), np.asarray(normal, np.float64),
        )
    row_diag = {int(item["row"]): item for item in row_diagnostics}
    report: dict[str, Any] = {"revision": revision, "ok": True, "sides": {}}
    order_axis = np.asarray([-float(normal[1]), float(normal[0])], np.float64) if normal is not None else None
    order_reference: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if latitude_edge_revision == "edge-handoff-v1":
        if order_axis is None:
            return {**report, "ok": False, "reason": "latitude_handoff_order_axis_missing"}
        for reference_row, reference_track in enumerate(latitudes):
            reference_poly = np.asarray(reference_track.get("polyline", []), np.float32).reshape(-1, 2)
            reference_u = np.asarray(reference_track.get("parameter_values", []), np.float32).reshape(-1)
            if len(reference_u) != len(reference_poly):
                reference_u = _latitude_parameter_values_from_meridians(
                    reference_poly, meridians, us, float(vs[reference_row]), normal, {}
                )
            if (reference_u is None or len(reference_u) != len(reference_poly)
                    or len(reference_u) < 2 or np.any(np.diff(reference_u) <= 0.0)):
                return {**report, "ok": False, "reason": "latitude_handoff_order_reference_invalid",
                        "failed_row": reference_row}
            order_reference[reference_row] = (np.asarray(reference_u, np.float64),
                                              np.asarray(reference_poly @ order_axis, np.float64))
    for side, column, endpoint_index in (("left", 0, 0), ("right", len(meridians) - 1, -1)):
        edge_track = meridians[column]
        edge = np.asarray(edge_track.get("polyline", []), np.float32).reshape(-1, 2)
        _, edge_arc = _arc_table(edge)
        total_arc = float(edge_arc[-1]) if len(edge_arc) else 0.0
        if len(edge) < 2 or total_arc <= 1e-4:
            return {**report, "ok": False, "reason": "side_boundary_unavailable", "failed_side": side}

        reliable_rows: list[int] = []
        reliable_arcs: list[float] = []
        row_records: list[dict[str, Any]] = []
        projected_rows: list[tuple[float, float, np.ndarray]] = []
        for track in latitudes:
            poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
            if len(poly) < 2:
                return {**report, "ok": False, "reason": "latitude_endpoint_unavailable", "failed_side": side}
            endpoint = poly[0 if endpoint_index == 0 else -1]
            arc, distance, projected = _closest_arc(edge, endpoint)
            projected_rows.append((float(np.clip(arc, 0.0, total_arc)), float(distance), np.asarray(projected, np.float32)))
        for row, track in enumerate(latitudes):
            poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
            endpoint = poly[0 if endpoint_index == 0 else -1]
            arc, contour_distance, projected = projected_rows[row]
            row_evidence = row_diag.get(row, {})
            raw_record = row_evidence.get("raw_source_endpoints_xy", {}).get(side) if revision in {"boundary-parameter-v2", "boundary-parameter-v3"} else None
            has_raw_endpoint = raw_record is not None
            raw_endpoint = np.asarray(raw_record, np.float32).reshape(2) if raw_record is not None else endpoint.copy()
            raw_arc, raw_contour_distance, raw_projected = _closest_arc(edge, raw_endpoint)
            adjacent_pitch = [
                abs(projected_rows[row][0] - projected_rows[index][0])
                for index in (row - 1, row + 1) if 0 <= index < len(projected_rows)
            ]
            local_pitch = float(np.median(adjacent_pitch)) if adjacent_pitch else 0.0
            extension = float(row_evidence.get(f"{side}_extension_px", float("inf")))
            tangent_delta = float(row_evidence.get(f"{side}_tangent_delta_deg", float("inf")))
            extension_source = str(row_evidence.get(f"{side}_extension_source", "missing"))
            source_points = int(row_evidence.get("source_point_count", 0))
            retained_segments = int(row_evidence.get("retained_segment_count", 0))
            retained_fraction = retained_segments / max(source_points - 1, 1)
            short_tangent_limit = max(6.0 * stroke, 0.35 * local_pitch)
            tangent_supported = (
                extension_source == "source_tangent"
                and source_points >= 12
                and retained_fraction >= 0.75
                and tangent_delta <= 30.0
                and extension <= short_tangent_limit
            )
            if row == 0 or row == len(latitudes) - 1:
                tier, reason = "boundary_corner", "fixed_surface_corner"
                if contour_distance > max(2.0 * stroke, 2.0):
                    return {**report, "ok": False, "reason": "boundary_corner_projection_exceeded", "failed_side": side, "failed_row": row, "distance_px": float(contour_distance)}
                arc = 0.0 if row == 0 else total_arc
                projected = edge[0 if row == 0 else -1].copy()
                reliable_rows.append(row)
                reliable_arcs.append(arc)
            else:
                contour_supported = contour_distance <= max(1.5 * stroke, 2.0)
                if revision == "boundary-parameter-v1" and extension_source != "neighbor_row_surface_prior" and extension <= 2.0 * stroke and _point_supported(latitude_mask, endpoint, max(1.0, 0.75 * stroke)) and contour_supported:
                    tier, reason = "observed_endpoint", "latitude_color_at_contour"
                    reliable_rows.append(row)
                    reliable_arcs.append(arc)
                elif revision in {"boundary-parameter-v2", "boundary-parameter-v3"} and has_raw_endpoint and extension_source != "neighbor_row_surface_prior" and extension <= 2.0 * stroke and _point_supported(latitude_mask, raw_endpoint, max(1.0, 0.75 * stroke)) and raw_contour_distance <= max(1.5 * stroke, 2.0):
                    tier, reason = "observed_endpoint", "latitude_color_at_contour"
                    arc, projected = float(raw_arc), np.asarray(raw_projected, np.float32)
                    reliable_rows.append(row)
                    reliable_arcs.append(arc)
                elif tangent_supported and contour_supported:
                    tier, reason = "short_supported_extension", "continuous_latitude_color_and_bounded_local_tangent"
                    reliable_rows.append(row)
                    reliable_arcs.append(arc)
                else:
                    tier = "unverified"
                    reason = "fallback_endpoint" if extension_source == "neighbor_row_surface_prior" else "endpoint_color_or_tangent_support_missing"
            raw_endpoint_record = raw_record if raw_record is not None else endpoint.astype(float).tolist()
            row_records.append({
                "row": row, "v": float(vs[row]), "tier": tier, "reason": reason,
                "source_endpoint_xy": raw_endpoint_record,
                "raw_fragment_endpoint_xy": raw_endpoint_record,
                "raw_endpoint_available": bool(has_raw_endpoint),
                "raw_endpoint_contour_distance_px": float(raw_contour_distance),
                "raw_endpoint_color_supported": bool(_point_supported(latitude_mask, raw_endpoint, max(1.0, 0.75 * stroke))),
                "surface_seed_endpoint_xy": endpoint.astype(float).tolist(),
                "surface_seed_contour_distance_px": float(contour_distance),
                "contour_handoff_xy": np.asarray(projected, np.float32).astype(float).tolist(),
                "contour_handoff_is_virtual": bool(tier == "short_supported_extension"),
                "endpoint_parameter_role": "observed_fragment_endpoint_not_boundary_anchor",
                "projected_xy": np.asarray(projected, np.float32).astype(float).tolist(),
                "projection_distance_px": float(contour_distance), "edge_arc_px": arc,
                "source_extension_px": extension if np.isfinite(extension) else None,
                "local_boundary_pitch_px": local_pitch,
                "short_tangent_limit_px": short_tangent_limit,
                "tangent_delta_deg": tangent_delta if np.isfinite(tangent_delta) else None,
                "continuous_source_point_count": source_points,
                "retained_source_fraction": retained_fraction,
                "evidence_basis": (
                    "fixed_surface_corner" if tier == "boundary_corner" else
                    "direct_color_endpoint" if reason == "latitude_color_at_contour" else
                    "continuous_color_track_plus_local_tangent" if tangent_supported and tier != "unverified" else
                    "insufficient_endpoint_or_tangent_evidence"
                ),
                "downweight_reason": reason if tier == "unverified" else None,
            })

        anchor_v = np.asarray([vs[row] for row in reliable_rows], np.float64)
        anchor_arc = np.asarray(reliable_arcs, np.float64)
        min_step = max(0.25, 0.1 * stroke)
        if len(anchor_v) < 2 or np.any(np.diff(anchor_v) <= 0) or np.any(np.diff(anchor_arc) <= min_step):
            conflict = next((reliable_rows[i + 1] for i, step in enumerate(np.diff(anchor_arc)) if step <= min_step), None)
            return {**report, "ok": False, "reason": "side_boundary_crossing_order_conflict", "failed_side": side, "failed_row": conflict, "anchor_rows": reliable_rows, "anchor_arc_px": anchor_arc.tolist()}

        arc_at_v = PchipInterpolator(anchor_v, anchor_arc, extrapolate=False)
        inverse_v_at_arc = PchipInterpolator(anchor_arc, anchor_v, extrapolate=False)
        if latitude_edge_revision == "edge-handoff-v1":
            fitted_arcs: list[float] = []
            for record in row_records:
                row = int(record["row"])
                tier = str(record["tier"])
                base_arc = float(arc_at_v(float(vs[row])))
                if row == 0 or row == len(latitudes) - 1:
                    corner_arc = 0.0 if row == 0 else total_arc
                    corner_xy = edge[0 if row == 0 else -1].copy()
                    corner_poly = np.asarray(latitudes[row]["polyline"], np.float32).reshape(-1, 2).copy()
                    corner_poly[0 if side == "left" else -1] = corner_xy
                    latitudes[row]["polyline"] = corner_poly.tolist()
                    fitted_arcs.append(corner_arc)
                    record.update({
                        "handoff_target_source": "fixed_surface_corner",
                        "handoff_target_xy": corner_xy.astype(float).tolist(),
                        "endpoint_adjustment_px": 0.0,
                        "handoff_arc_adjustment_px": 0.0,
                        "handoff_fit": {"ok": True, "state": "corner_unchanged"},
                    })
                    continue
                upper_pos = int(np.searchsorted(reliable_rows, row, side="right"))
                lower_pos = upper_pos - 1
                if lower_pos < 0 or upper_pos >= len(reliable_rows):
                    return {**report, "ok": False, "reason": "latitude_handoff_unbracketed_row",
                            "failed_side": side, "failed_row": row}
                lower_arc = reliable_arcs[lower_pos]
                upper_arc = reliable_arcs[upper_pos]
                # `latitude_tracks[row].source_track` is rewritten to the surface
                # row later in this function. The repair record retains the
                # original extracted-track identity and is the authoritative map.
                source_index = int(row_diag.get(row, {}).get(
                    "source_track", latitudes[row].get("source_track", row)
                ))
                source_track = source_latitudes[source_index] if source_latitudes is not None and 0 <= source_index < len(source_latitudes) else None
                if tier == "unverified" and (
                    not record.get("raw_endpoint_available")
                    or not record.get("raw_endpoint_color_supported")
                    or int(row_diag.get(row, {}).get("source_point_count", 0)) < 2
                    or source_track is None
                ):
                    return {**report, "ok": False, "reason": "latitude_handoff_inference_unsupported",
                            "failed_side": side, "failed_row": row,
                            "raw_endpoint_available": bool(record.get("raw_endpoint_available")),
                            "raw_endpoint_color_supported": bool(record.get("raw_endpoint_color_supported")),
                            "inferred_between_rows": record.get("inferred_between_rows")}
                poly = np.asarray(latitudes[row].get("polyline", []), np.float32).reshape(-1, 2)
                u_values = np.asarray(latitudes[row].get("parameter_values", []), np.float32).reshape(-1)
                parameter_diagnostics: dict[str, Any] = {}
                parameter_source = "existing_nonuniform_samples"
                if len(u_values) != len(poly) and normal is not None:
                    recovered = _latitude_parameter_values_from_meridians(poly, meridians, us, float(vs[row]), normal,
                                                                           parameter_diagnostics)
                    if recovered is not None:
                        u_values = recovered
                        parameter_source = "interpolated_from_meridian_columns"
                if len(u_values) != len(poly) or not np.all(np.isfinite(u_values)) or np.any(np.diff(u_values) <= 0.0):
                    return {**report, "ok": False, "reason": "latitude_parameter_samples_invalid",
                            "failed_side": side, "failed_row": row,
                            "sample_count": int(len(poly)), "parameter_count": int(len(u_values)),
                            "parameterization_diagnostics": parameter_diagnostics}
                if len(us) < 5:
                    return {**report, "ok": False, "reason": "latitude_handoff_transition_columns_insufficient",
                            "failed_side": side, "failed_row": row, "column_count": int(len(us))}
                endpoint_u = float(us[0] if side == "left" else us[-1])
                confidence = np.asarray(latitudes[row].get("point_confidence", []), np.float64).reshape(-1)
                if len(confidence) != len(poly):
                    return {**report, "ok": False, "reason": "latitude_handoff_source_confidence_missing",
                            "failed_side": side, "failed_row": row,
                            "point_count": int(len(poly)), "confidence_count": int(len(confidence))}
                direct_indices = np.flatnonzero(confidence >= 0.9)
                if not len(direct_indices):
                    return {**report, "ok": False, "reason": "latitude_handoff_direct_join_missing",
                            "failed_side": side, "failed_row": row}
                maximum_join_u = float(us[2] if side == "left" else us[-3])
                if side == "left":
                    eligible_join_indices = direct_indices[u_values[direct_indices] <= maximum_join_u + 1e-8]
                else:
                    eligible_join_indices = direct_indices[u_values[direct_indices] >= maximum_join_u - 1e-8]
                if len(eligible_join_indices):
                    quantile_positions = np.unique(np.rint(np.linspace(
                        0, len(eligible_join_indices) - 1, min(3, len(eligible_join_indices))
                    )).astype(int))
                    if side == "left":
                        join_candidates = eligible_join_indices[quantile_positions[::-1]].tolist()
                    else:
                        join_candidates = eligible_join_indices[quantile_positions].tolist()
                    inferred_join = False
                else:
                    join_candidates = [int(np.argmin(np.abs(u_values - maximum_join_u)))]
                    inferred_join = True
                arc_limit = 0.5 * max(float(record.get("local_boundary_pitch_px", 0.0)), float(stroke)) if tier == "unverified" else float(stroke)
                axis_for_fit = np.asarray([-float(normal[1]), float(normal[0])], np.float64)
                join_trials: list[dict[str, Any]] = []
                fitted: dict[str, Any] | None = None
                last_failure: dict[str, Any] = {}
                trial_iteration_budget = max(1, 100 // max(len(join_candidates), 1))
                join_index = join_candidates[0]
                join_u = float(maximum_join_u if inferred_join else u_values[join_index])
                join_source = ("two_column_limit_before_direct_support" if inferred_join
                               else "direct_supported_sample_within_two_column_limit")
                if (side == "left" and join_u <= endpoint_u + 1e-8) or (side == "right" and join_u >= endpoint_u - 1e-8):
                    fitted = {"ok": True, "state": "unchanged_direct_boundary",
                              "polyline": poly.copy(), "parameters": u_values.copy(),
                              "endpoint_xy": np.asarray(poly[0 if side == "left" else -1], np.float32),
                              "mapped_arc_px": base_arc, "endpoint_adjustment_px": 0.0,
                              "handoff_arc_adjustment_px": 0.0}
                else:
                    for candidate_join_index in join_candidates:
                        candidate_join_u = float(maximum_join_u if inferred_join else u_values[candidate_join_index])
                        transition_lo, transition_hi = sorted((endpoint_u, candidate_join_u))
                        order_u = np.linspace(transition_lo, transition_hi, 25, dtype=np.float64)
                        current_u, current_s = order_reference[row]
                        current_order_s = np.interp(order_u, current_u, current_s)
                        previous_u, previous_s = order_reference[row - 1]
                        next_u, next_s = order_reference[row + 1]
                        previous_order_s = np.interp(order_u, previous_u, previous_s)
                        next_order_s = np.interp(order_u, next_u, next_s)
                        order_lower_s = previous_order_s + 1e-3
                        order_upper_s = next_order_s - 1e-3
                        if np.any(order_lower_s >= order_upper_s):
                            join_trials.append({"join_u": candidate_join_u,
                                                "reason": "latitude_handoff_order_reference_crossed",
                                                "minimum_order_band_px": float(np.min(order_upper_s - order_lower_s))})
                            continue
                        trial = _fit_latitude_edge_handoff(
                            poly, u_values, side=side, endpoint_u=endpoint_u, join_u=candidate_join_u,
                            edge=edge, target_arc=base_arc, arc_bounds=(lower_arc + min_step, upper_arc - min_step),
                            axis=axis_for_fit, normal=np.asarray(normal, np.float64), stroke=float(stroke),
                            source_track=source_track, evidence_tier=tier, arc_adjustment_limit=arc_limit,
                            order_bounds=(order_lower_s, order_upper_s),
                            max_iterations=trial_iteration_budget,
                        )
                        join_trials.append({"join_u": candidate_join_u,
                                            "reason": None if trial.get("ok") else trial.get("reason"),
                                            "iteration_budget": trial_iteration_budget,
                                            "iterations": trial.get("iterations"),
                                            "objective": trial.get("objective"),
                                            "maximum_direct_residual_px": trial.get("maximum_direct_residual_px")})
                        if trial.get("ok"):
                            fitted, join_index, join_u = trial, candidate_join_index, candidate_join_u
                            break
                        last_failure = trial
                if fitted is None or not fitted.get("ok"):
                    failure = fitted if fitted is not None else last_failure
                    return {**report, "ok": False,
                            "reason": str(failure.get("reason", "latitude_handoff_fit_failed")),
                            "failed_side": side, "failed_row": row, "handoff_fit": failure,
                            "join_trials": join_trials}
                latitudes[row]["polyline"] = fitted["polyline"].tolist()
                latitudes[row]["parameter_values"] = fitted["parameters"].tolist()
                latitudes[row]["point_confidence"] = _confidence_at_parameters(
                    u_values, confidence, np.asarray(fitted["parameters"], np.float64)
                ).tolist()
                latitudes[row]["latitude_edge_revision"] = latitude_edge_revision
                fitted_arc = float(fitted["mapped_arc_px"])
                record.update({
                    "mapped_arc_px": fitted_arc,
                    "mapping_residual_px": float(abs(fitted_arc - float(record["edge_arc_px"]))) if tier != "unverified" else None,
                    "handoff_target_source": "supported_inference_between_reliable_rows" if tier == "unverified" else "reliable_latitude_handoff",
                    "handoff_target_xy": fitted["endpoint_xy"].astype(float).tolist(),
                    "fitted_target_xy": fitted["endpoint_xy"].astype(float).tolist(),
                    "contour_handoff_xy": fitted["endpoint_xy"].astype(float).tolist(),
                    "direct_join_u": join_u, "direct_join_xy": poly[join_index].astype(float).tolist(),
                    "direct_join_source": join_source,
                    "maximum_transition_u": maximum_join_u,
                    "endpoint_adjustment_px": float(fitted["endpoint_adjustment_px"]),
                    "handoff_arc_adjustment_px": float(fitted["handoff_arc_adjustment_px"]),
                    "parameter_source": parameter_source,
                    "handoff_fit": {key: value for key, value in fitted.items()
                                    if key not in {"ok", "polyline", "parameters", "endpoint_xy", "mapped_arc_px"}},
                    "join_trials": join_trials,
                })
                fitted_arcs.append(fitted_arc)
            fitted_arc_array = np.asarray(fitted_arcs, np.float64)
            if np.any(np.diff(fitted_arc_array) <= min_step):
                conflict = int(np.flatnonzero(np.diff(fitted_arc_array) <= min_step)[0] + 1)
                return {**report, "ok": False, "reason": "latitude_handoff_row_order_conflict",
                        "failed_side": side, "failed_row": conflict,
                        "fitted_arc_px": fitted_arc_array.tolist(), "minimum_step_px": min_step}
            inverse_v_at_arc = PchipInterpolator(fitted_arc_array, np.asarray(vs, np.float64), extrapolate=False)
            mapped_v = np.asarray(inverse_v_at_arc(edge_arc), np.float64)
            mapped_v[0], mapped_v[-1] = float(vs[0]), float(vs[-1])
            if not np.all(np.isfinite(mapped_v)) or np.any(np.diff(mapped_v) <= 0.0):
                return {**report, "ok": False, "reason": "side_boundary_parameter_not_monotone", "failed_side": side}
            edge_track["parameter_values"] = mapped_v.astype(np.float32).tolist()
            edge_track["boundary_parameterization"] = revision
            for record, fitted_arc in zip(row_records, fitted_arc_array):
                record["mapped_arc_px"] = float(fitted_arc)
            report["sides"][side] = {
                "anchor_rows": reliable_rows, "anchor_arc_px": anchor_arc,
                "fitted_row_arc_px": fitted_arc_array.tolist(), "rows": row_records,
                "fitted_transition_count": int(sum(item.get("handoff_fit", {}).get("state") != "corner_unchanged" for item in row_records)),
            }
            continue
        for record in row_records:
            row = int(record["row"])
            if record["tier"] == "unverified":
                upper = int(np.searchsorted(reliable_rows, row, side="right"))
                lower = upper - 1
                if lower < 0 or upper >= len(reliable_rows):
                    return {**report, "ok": False, "reason": "side_boundary_unbracketed_row", "failed_side": side, "failed_row": row}
                record["inferred_between_rows"] = [reliable_rows[lower], reliable_rows[upper]]
                record["inference_method"] = "monotone_pchip_between_supported_rows"
            record["mapped_arc_px"] = float(arc_at_v(float(vs[row])))
            record["mapping_residual_px"] = float(abs(record["mapped_arc_px"] - record["edge_arc_px"])) if record["tier"] != "unverified" else None

        mapped_v = np.asarray(inverse_v_at_arc(edge_arc), np.float64)
        mapped_v[0], mapped_v[-1] = 0.0, 1.0
        if not np.all(np.isfinite(mapped_v)) or np.any(np.diff(mapped_v) <= 0):
            return {**report, "ok": False, "reason": "side_boundary_parameter_not_monotone", "failed_side": side}
        edge_track["parameter_values"] = mapped_v.astype(np.float32).tolist()
        edge_track["boundary_parameterization"] = revision

        for record in row_records:
            row = int(record["row"])
            poly = np.asarray(latitudes[row]["polyline"], np.float32).reshape(-1, 2).copy()
            if revision == "boundary-parameter-v1":
                u_values = np.linspace(0.0, 1.0, len(poly), dtype=np.float32)
            else:
                u_values = np.asarray(latitudes[row].get("parameter_values", []), np.float32).reshape(-1)
                parameter_source = "existing_nonuniform_samples"
                parameterization_diagnostics: dict[str, Any] = {}
                if len(u_values) != len(poly) and normal is not None:
                    recovered = _latitude_parameter_values_from_meridians(
                        poly, meridians, us, float(vs[row]), normal, parameterization_diagnostics,
                    )
                    if recovered is not None:
                        u_values = recovered
                        parameter_source = "interpolated_from_meridian_columns"
                if len(u_values) != len(poly) or not np.all(np.isfinite(u_values)) or np.any(np.diff(u_values) <= 0.0):
                    return {
                        **report, "ok": False, "reason": "latitude_parameter_samples_invalid",
                        "failed_side": side, "failed_row": row,
                        "sample_count": int(len(poly)), "parameter_count": int(len(u_values)),
                        "parameterization_diagnostics": parameterization_diagnostics,
                    }
                blend_boundary_u = float(us[1]) if endpoint_index == 0 else float(us[-2])
                inserted = _insert_curve_parameter_knot(poly, u_values, blend_boundary_u)
                if inserted is None:
                    return {
                        **report, "ok": False, "reason": "latitude_boundary_blend_span_invalid",
                        "failed_side": side, "failed_row": row,
                        "blend_boundary_u": blend_boundary_u,
                    }
                poly, u_values = inserted
                record["parameter_source"] = parameter_source
            old_endpoint = poly[0 if endpoint_index == 0 else -1].copy()
            arc = float(record["mapped_arc_px"])
            target = _sample_arc_interval(edge, arc, arc, 1)[0]
            delta = target - old_endpoint
            latitudes[row]["parameter_values"] = u_values.tolist()
            if endpoint_index == 0:
                end = int(np.searchsorted(u_values, float(np.float32(us[1])), side="right"))
                if end < 2:
                    return {**report, "ok": False, "reason": "latitude_boundary_blend_span_invalid", "failed_side": side, "failed_row": row}
                q = np.clip(u_values[:end] / max(float(us[1]), 1e-6), 0.0, 1.0)
                smooth = 1.0 - (3.0 * q * q - 2.0 * q * q * q)
                poly[:end] += smooth[:, None] * delta
                poly[0] = target
            else:
                start = int(np.searchsorted(u_values, float(np.float32(us[-2])), side="left"))
                if len(poly) - start < 2:
                    return {**report, "ok": False, "reason": "latitude_boundary_blend_span_invalid", "failed_side": side, "failed_row": row}
                q = np.clip((u_values[start:] - float(us[-2])) / max(float(1.0 - us[-2]), 1e-6), 0.0, 1.0)
                smooth = 3.0 * q * q - 2.0 * q * q * q
                poly[start:] += smooth[:, None] * delta
                poly[-1] = target
            latitudes[row]["polyline"] = poly.tolist()
            record["endpoint_adjustment_px"] = float(np.linalg.norm(delta))
            record["fitted_target_xy"] = target.astype(float).tolist()
        report["sides"][side] = {
            "anchor_rows": reliable_rows, "anchor_arc_px": anchor_arc.tolist(),
            "rows": row_records,
        }
    return report


def _polyline_intersections(first: np.ndarray, second: np.ndarray) -> list[dict[str, Any]]:
    """Return ordered, deduplicated intersections and their arc positions."""
    a, arc_a = _arc_table(first)
    b, arc_b = _arc_table(second)
    if len(a) < 2 or len(b) < 2:
        return []
    a0, av = a[:-1], np.diff(a, axis=0)
    b0, bv = b[:-1], np.diff(b, axis=0)
    bmin, bmax = np.minimum(b0, b0 + bv), np.maximum(b0, b0 + bv)
    found: list[dict[str, Any]] = []
    for i, (p, r) in enumerate(zip(a0, av)):
        amin, amax = np.minimum(p, p + r), np.maximum(p, p + r)
        candidates = np.flatnonzero(np.all(bmax >= amin - 1e-3, axis=1) & np.all(bmin <= amax + 1e-3, axis=1))
        for j in candidates:
            s = bv[j]
            den = float(r[0] * s[1] - r[1] * s[0])
            if abs(den) < 1e-6:
                continue
            delta = b0[j] - p
            ta = float((delta[0] * s[1] - delta[1] * s[0]) / den)
            tb = float((delta[0] * r[1] - delta[1] * r[0]) / den)
            if -1e-4 <= ta <= 1.0001 and -1e-4 <= tb <= 1.0001:
                sine = abs(den) / max(float(np.linalg.norm(r) * np.linalg.norm(s)), 1e-6)
                point = p + np.clip(ta, 0.0, 1.0) * r
                found.append({
                    "xy": point.astype(np.float32),
                    "s_first": float(arc_a[i] + np.clip(ta, 0.0, 1.0) * (arc_a[i + 1] - arc_a[i])),
                    "s_second": float(arc_b[j] + np.clip(tb, 0.0, 1.0) * (arc_b[j + 1] - arc_b[j])),
                    "sine": float(sine),
                })
    found.sort(key=lambda item: item["s_first"])
    unique: list[dict[str, Any]] = []
    for hit in found:
        if not unique or float(np.linalg.norm(hit["xy"] - unique[-1]["xy"])) > 1.0:
            unique.append(hit)
    return unique


def _source_gap_intervals(track: dict[str, Any], points: np.ndarray, axis: np.ndarray, normal: np.ndarray) -> list[tuple[float, float]]:
    bins = [int(x) for x in track.get("scan_bins", [])]
    if len(bins) != len(points):
        return []
    bin_to_index = {value: index for index, value in enumerate(bins)}
    _, t = _project(points, axis, normal)
    intervals = []
    for pair in track.get("inferred_gaps", []):
        if len(pair) != 2 or int(pair[0]) not in bin_to_index or int(pair[1]) not in bin_to_index:
            continue
        lo, hi = sorted((float(t[bin_to_index[int(pair[0])]]), float(t[bin_to_index[int(pair[1])]])))
        intervals.append((lo, hi))
    return intervals


def _latitude_point_evidence(rgb: np.ndarray) -> np.ndarray:
    """Return a tolerant mask of visible purple latitude pixels."""
    hsv = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    return ((hue >= 128) & (hue <= 176) & (saturation >= 28) & (value >= 50)).astype(np.uint8)


def _point_supported(mask: np.ndarray, point: np.ndarray, tolerance_px: float) -> bool:
    x, y = map(float, point)
    ix, iy = int(round(x)), int(round(y))
    radius = max(1, int(math.ceil(tolerance_px)))
    y0, y1 = max(0, iy - radius), min(mask.shape[0], iy + radius + 1)
    x0, x1 = max(0, ix - radius), min(mask.shape[1], ix + radius + 1)
    if y0 >= y1 or x0 >= x1:
        return False
    ys, xs = np.where(mask[y0:y1, x0:x1] > 0)
    if not len(xs):
        return False
    return bool(np.min(np.hypot(xs + x0 - x, ys + y0 - y)) <= tolerance_px)


def _sampled_segment_color_support(
    distance_to_color: np.ndarray, first: np.ndarray, second: np.ndarray,
    tolerance_px: float, spacing_px: float = 0.5,
) -> dict[str, Any]:
    """Measure color support along a proposed link without widening the point tolerance."""
    start = np.asarray(first, np.float64).reshape(2)
    end = np.asarray(second, np.float64).reshape(2)
    length = float(np.linalg.norm(end - start))
    count = max(2, int(math.ceil(length / max(float(spacing_px), 1e-6))) + 1)
    samples = start[None, :] + np.linspace(0.0, 1.0, count)[:, None] * (end - start)[None, :]
    xy = np.rint(samples).astype(np.int64)
    inside = ((xy[:, 0] >= 0) & (xy[:, 0] < distance_to_color.shape[1]) &
              (xy[:, 1] >= 0) & (xy[:, 1] < distance_to_color.shape[0]))
    distances = np.full(count, np.inf, np.float64)
    distances[inside] = distance_to_color[xy[inside, 1], xy[inside, 0]]
    supported = distances <= float(tolerance_px)
    unsupported_runs = []
    run_start = None
    for index, value in enumerate(np.r_[supported, True]):
        if not value and run_start is None:
            run_start = index
        elif value and run_start is not None:
            unsupported_runs.append((run_start, index - 1))
            run_start = None
    longest_unsupported_px = max(
        ((last - first + 1) * length / max(count - 1, 1)
         for first, last in unsupported_runs), default=0.0
    )
    supported_fraction = float(np.mean(supported))
    p95_distance = float(np.percentile(distances, 95))
    weakly_supported = bool(
        supported_fraction >= 0.70 and
        longest_unsupported_px <= max(2.5, 5.0 * float(spacing_px)) and
        p95_distance <= float(tolerance_px) + 1.0
    )
    return {
        "length_px": length,
        "sample_count": count,
        "max_spacing_px": float(length / max(count - 1, 1)),
        "supported_fraction": supported_fraction,
        "p95_color_distance_px": p95_distance,
        "max_unsupported_run_px": float(longest_unsupported_px),
        "supported": bool(
            supported_fraction >= 0.90 and
            longest_unsupported_px <= max(0.5, float(spacing_px))
        ),
        "weakly_supported": weakly_supported,
    }


def _sampled_polyline_color_support(
    distance_to_color: np.ndarray, points: np.ndarray, tolerance_px: float,
    spacing_px: float = 0.5,
) -> dict[str, Any]:
    """Measure image-color continuity along a serialized candidate path."""
    polyline = np.asarray(points, np.float64).reshape(-1, 2)
    if len(polyline) < 2 or np.any(~np.isfinite(polyline)):
        return {"supported": False, "weakly_supported": False,
                "reason": "candidate_path_invalid", "sample_count": 0}
    arc_points, arc = _arc_table(polyline.astype(np.float32))
    total = float(arc[-1]) if len(arc) else 0.0
    if total <= 1e-8:
        return {"supported": False, "weakly_supported": False,
                "reason": "candidate_path_zero_length", "sample_count": 0}
    sample_arc = np.unique(np.r_[np.arange(0.0, total, max(float(spacing_px), 1e-6)), total])
    samples = np.column_stack([
        np.interp(sample_arc, arc, arc_points[:, dim]) for dim in range(2)
    ])
    xy = np.rint(samples).astype(np.int64)
    inside = ((xy[:, 0] >= 0) & (xy[:, 0] < distance_to_color.shape[1]) &
              (xy[:, 1] >= 0) & (xy[:, 1] < distance_to_color.shape[0]))
    distances = np.full(len(samples), np.inf, np.float64)
    distances[inside] = distance_to_color[xy[inside, 1], xy[inside, 0]]
    supported = distances <= float(tolerance_px)
    unsupported_runs = []
    run_start = None
    for index, value in enumerate(np.r_[supported, True]):
        if not value and run_start is None:
            run_start = index
        elif value and run_start is not None:
            unsupported_runs.append((run_start, index - 1))
            run_start = None
    longest_gap = max(((last - first + 1) * float(spacing_px)
                       for first, last in unsupported_runs), default=0.0)
    fraction = float(np.mean(supported))
    p95_distance = float(np.percentile(distances, 95))
    return {
        "length_px": total,
        "sample_count": int(len(samples)),
        "max_spacing_px": float(np.max(np.diff(sample_arc))) if len(sample_arc) > 1 else 0.0,
        "supported_fraction": fraction,
        "p95_color_distance_px": p95_distance,
        "max_unsupported_run_px": float(longest_gap),
        "supported": bool(fraction >= 0.90 and longest_gap <= max(0.5, float(spacing_px))),
        "weakly_supported": bool(
            fraction >= 0.70 and longest_gap <= max(2.5, 5.0 * float(spacing_px)) and
            p95_distance <= float(tolerance_px) + 1.0
        ),
        "evidence_tolerance_px": float(tolerance_px),
    }


def _sampled_scan_path_color_support(
    distance_to_color: np.ndarray, points: np.ndarray, scan_bins: list[int],
    segment_index: int, tolerance_px: float, spacing_px: float = 0.5,
) -> dict[str, Any]:
    """Measure support on the local ordered path without interpolating across long gaps."""
    path = np.asarray(points, np.float64).reshape(-1, 2)
    bins = np.asarray(scan_bins, np.float64).reshape(-1)
    index = int(segment_index)
    if (len(path) < 3 or len(path) != len(bins) or index < 0 or index >= len(path) - 1 or
            np.any(~np.isfinite(path)) or np.any(~np.isfinite(bins))):
        return {"supported": False, "weakly_supported": False,
                "reason": "scan_path_invalid", "path_model": "invalid"}
    direction = float(np.sign(bins[index + 1] - bins[index]))
    if direction == 0.0 or abs(float(bins[index + 1] - bins[index])) > 2.0:
        fallback = _sampled_segment_color_support(
            distance_to_color, path[index], path[index + 1], tolerance_px, spacing_px,
        )
        return {**fallback, "path_model": "linear_fallback_unconnectable_scan_gap",
                "reason": "scan_step_is_not_a_supported_short_connection"}

    run_start, run_end = index, index + 1
    while run_start > 0:
        previous_delta = float(bins[run_start] - bins[run_start - 1])
        if np.sign(previous_delta) != direction or abs(previous_delta) > 2.0:
            break
        run_start -= 1
    while run_end < len(path) - 1:
        next_delta = float(bins[run_end + 1] - bins[run_end])
        if np.sign(next_delta) != direction or abs(next_delta) > 2.0:
            break
        run_end += 1
    run_bins = bins[run_start:run_end + 1]
    run_path = path[run_start:run_end + 1]
    if len(run_bins) < 3:
        fallback = _sampled_segment_color_support(
            distance_to_color, path[index], path[index + 1], tolerance_px, spacing_px,
        )
        return {**fallback, "path_model": "linear_fallback_insufficient_local_context",
                "reason": "fewer_than_three_points_in_contiguous_scan_run"}
    if direction < 0.0:
        ordered_bins, ordered_path = run_bins[::-1], run_path[::-1]
        oriented_index = run_end - index - 1
    else:
        ordered_bins, ordered_path = run_bins, run_path
        oriented_index = index - run_start

    curve = PchipInterpolator(ordered_bins, ordered_path, axis=0)
    start, stop = float(ordered_bins[oriented_index]), float(ordered_bins[oriented_index + 1])
    probe = np.linspace(start, stop, 65, dtype=np.float64)
    probe_xy = np.asarray(curve(probe), np.float64).reshape(-1, 2)
    length_estimate = float(np.sum(np.linalg.norm(np.diff(probe_xy, axis=0), axis=1)))
    count = max(2, int(math.ceil(length_estimate / max(float(spacing_px), 1e-6) * 1.05)) + 1)
    sample_bins = np.linspace(start, stop, count, dtype=np.float64)
    samples = np.asarray(curve(sample_bins), np.float64).reshape(-1, 2)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))]
    pixels = np.rint(samples).astype(np.int64)
    inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < distance_to_color.shape[1]) &
              (pixels[:, 1] >= 0) & (pixels[:, 1] < distance_to_color.shape[0]))
    distances = np.full(len(samples), np.inf, np.float64)
    distances[inside] = distance_to_color[pixels[inside, 1], pixels[inside, 0]]
    supported = distances <= float(tolerance_px)
    unsupported_runs = []
    run_start = None
    for sample_index, value in enumerate(np.r_[supported, True]):
        if not value and run_start is None:
            run_start = sample_index
        elif value and run_start is not None:
            unsupported_runs.append((run_start, sample_index - 1))
            run_start = None
    longest_gap = max((float(arc[min(last + 1, len(arc) - 1)] - arc[first])
                       for first, last in unsupported_runs), default=0.0)
    fraction = float(np.mean(supported))
    p95_distance = float(np.percentile(distances, 95))
    return {
        "length_px": float(arc[-1]),
        "sample_count": int(len(samples)),
        "max_spacing_px": float(np.max(np.diff(arc))) if len(arc) > 1 else 0.0,
        "supported_fraction": fraction,
        "p95_color_distance_px": p95_distance,
        "max_unsupported_run_px": longest_gap,
        "supported": bool(fraction >= 0.90 and longest_gap <= max(0.5, float(spacing_px))),
        "weakly_supported": bool(
            fraction >= 0.70 and longest_gap <= max(2.5, 5.0 * float(spacing_px)) and
            p95_distance <= float(tolerance_px) + 1.0
        ),
        "evidence_tolerance_px": float(tolerance_px),
        "path_model": "local_pchip_within_contiguous_scan_run",
        "scan_run_bins": [int(run_bins[0]), int(run_bins[-1])],
    }


def _sampled_curve_terminal_color_coverage(
    distance_to_color: np.ndarray, polyline: np.ndarray, parameters: np.ndarray,
    interval_u: list[float], side: str, tolerance_px: float,
    spacing_px: float = 0.5, minimum_connected_px: float = 2.0,
) -> dict[str, Any]:
    """Find a raster-supported terminal run attached to the measured source end."""
    points = np.asarray(polyline, np.float64).reshape(-1, 2)
    values = np.asarray(parameters, np.float64).reshape(-1)
    low, high = sorted(map(float, interval_u))
    if (len(points) < 2 or len(points) != len(values) or np.any(np.diff(values) <= 0.0) or
            high - low <= 1e-9 or low < values[0] - 1e-8 or high > values[-1] + 1e-8):
        return {"ok": False, "reason": "terminal_color_coverage_parameter_range_invalid"}
    curve = PchipInterpolator(values, points, axis=0)
    coarse_u = np.linspace(low, high, 65, dtype=np.float64)
    coarse_xy = np.asarray(curve(coarse_u), np.float64).reshape(-1, 2)
    coarse_length = float(np.sum(np.linalg.norm(np.diff(coarse_xy, axis=0), axis=1)))
    count = max(2, int(math.ceil(coarse_length / max(float(spacing_px), 1e-6) * 1.1)) + 1)
    ordered_u = np.linspace(low, high, count, dtype=np.float64)
    if side == "right":
        ordered_u = ordered_u[::-1]
    xy = np.asarray(curve(ordered_u), np.float64).reshape(-1, 2)
    step_lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(step_lengths)]
    pixel_xy = np.rint(xy).astype(np.int64)
    inside = ((pixel_xy[:, 0] >= 0) & (pixel_xy[:, 0] < distance_to_color.shape[1]) &
              (pixel_xy[:, 1] >= 0) & (pixel_xy[:, 1] < distance_to_color.shape[0]))
    distances = np.full(count, np.inf, np.float64)
    distances[inside] = distance_to_color[pixel_xy[inside, 1], pixel_xy[inside, 0]]
    supported = distances <= float(tolerance_px)
    connected_start = None
    connected_length = 0.0
    if bool(supported[-1]):
        unsupported = np.flatnonzero(~supported)
        connected_start = int(unsupported[-1] + 1) if len(unsupported) else 0
        connected_length = float(arc[-1] - arc[connected_start])
        if connected_length < float(minimum_connected_px):
            connected_start = None
            connected_length = 0.0
    covered_u = None
    if connected_start is not None:
        covered_u = sorted((float(ordered_u[connected_start]), float(ordered_u[-1])))
    unsupported_runs = []
    run_start = None
    for index, value in enumerate(np.r_[supported, True]):
        if not value and run_start is None:
            run_start = index
        elif value and run_start is not None:
            unsupported_runs.append((run_start, index - 1))
            run_start = None
    max_gap = max((float(arc[min(last + 1, len(arc) - 1)] - arc[first])
                   for first, last in unsupported_runs), default=0.0)
    return {
        "ok": True,
        "interval_u": [low, high],
        "terminal_connected_coverage_u": covered_u,
        "terminal_connected_coverage_length_px": connected_length,
        "sample_count": int(count),
        "max_sample_spacing_px": float(np.max(step_lengths)) if len(step_lengths) else 0.0,
        "supported_fraction": float(np.mean(supported)),
        "p95_color_distance_px": float(np.percentile(distances, 95)),
        "max_unsupported_run_px": max_gap,
        "evidence_tolerance_px": float(tolerance_px),
        "minimum_connected_run_px": float(minimum_connected_px),
    }


def _neighbor_path_ownership(source_track: dict[str, Any], neighbor_tracks: list[dict[str, Any]],
                             axis: np.ndarray, stroke: float) -> dict[str, Any]:
    source_points = np.asarray(source_track.get("polyline", []), np.float64).reshape(-1, 2)
    source_fragments = {int(value) for value in source_track.get("source_fragments", [])
                        if isinstance(value, (int, np.integer))}
    close_pairs = []
    order_conflicts = []
    unresolved_fused_runs = []
    if len(source_points) < 2 or not source_fragments:
        return {"ambiguous": False, "reason": "no_shared_fragment_evidence", "close_pairs": []}
    axis_value = np.asarray(axis, np.float64).reshape(2)
    distance_limit = max(2.0 * float(stroke), 5.0)
    order_margin = max(0.75 * float(stroke), 0.75)
    for neighbor in neighbor_tracks:
        neighbor_fragments = {int(value) for value in neighbor.get("source_fragments", [])
                              if isinstance(value, (int, np.integer))}
        shared = sorted(source_fragments & neighbor_fragments)
        if not shared:
            continue
        other_points = np.asarray(neighbor.get("polyline", []), np.float64).reshape(-1, 2)
        if len(other_points) < 2:
            continue
        source_bins = [int(value) for value in source_track.get("scan_bins", [])]
        other_bins = [int(value) for value in neighbor.get("scan_bins", [])]
        if len(source_bins) == len(source_points) and len(other_bins) == len(other_points):
            source_by_bin = {value: index for index, value in enumerate(source_bins)}
            other_by_bin = {value: index for index, value in enumerate(other_bins)}
            common_bins = sorted(set(source_by_bin) & set(other_by_bin))
            if len(common_bins) >= 4:
                delta_axis = np.asarray([
                    float(np.dot(other_points[other_by_bin[value]] -
                                 source_points[source_by_bin[value]], axis_value))
                    for value in common_bins
                ], np.float64)
                stable_signs = np.where(
                    delta_axis >= order_margin, 1,
                    np.where(delta_axis <= -order_margin, -1, 0),
                )
                positive_runs = []
                negative_runs = []
                run_sign = 0
                run_length = 0
                for raw_sign in stable_signs:
                    sign = int(raw_sign)
                    if sign == run_sign and sign != 0:
                        run_length += 1
                    else:
                        if run_sign > 0:
                            positive_runs.append(run_length)
                        elif run_sign < 0:
                            negative_runs.append(run_length)
                        run_sign = sign
                        run_length = 1 if sign else 0
                if run_sign > 0:
                    positive_runs.append(run_length)
                elif run_sign < 0:
                    negative_runs.append(run_length)
                # A shared color component is only a source label. Identity is
                # ambiguous when same-section path order swaps persistently.
                if max(positive_runs, default=0) >= 2 and max(negative_runs, default=0) >= 2:
                    order_conflicts.append({
                        "neighbor_id": neighbor.get("id"),
                        "shared_source_fragments": shared,
                        "common_scan_bin_range": [int(common_bins[0]), int(common_bins[-1])],
                        "axis_separation_px": delta_axis.tolist(),
                        "positive_order_run_lengths": positive_runs,
                        "negative_order_run_lengths": negative_runs,
                    })
                close = np.abs(delta_axis) < order_margin
                longest_close_run = 0
                current_run = 0
                for value in close:
                    current_run = current_run + 1 if value else 0
                    longest_close_run = max(longest_close_run, current_run)
                if longest_close_run >= 3:
                    unresolved_fused_runs.append({
                        "neighbor_id": neighbor.get("id"),
                        "shared_source_fragments": shared,
                        "minimum_axis_separation_px": float(np.min(np.abs(delta_axis))),
                        "consecutive_scan_bins": int(longest_close_run),
                    })
        source_axis = source_points @ axis_value
        other_axis = other_points @ axis_value
        for source_index, point in enumerate(source_points):
            eligible = np.flatnonzero(np.abs(other_axis - source_axis[source_index]) <= distance_limit)
            if not len(eligible):
                continue
            local_distances = np.linalg.norm(other_points[eligible] - point[None, :], axis=1)
            best_local = int(np.argmin(local_distances))
            distance = float(local_distances[best_local])
            if distance <= distance_limit:
                close_pairs.append({
                    "source_index": int(source_index),
                    "neighbor_index": int(eligible[best_local]),
                    "neighbor_id": neighbor.get("id"),
                    "shared_source_fragments": shared,
                    "distance_px": distance,
                    "near_source_endpoint": bool(source_index < 3 or source_index >= len(source_points) - 3),
                })
    ambiguous = bool(order_conflicts or unresolved_fused_runs)
    return {
        "ambiguous": ambiguous,
        "reason": "shared_fragment_paths_exchange_order"
                  if order_conflicts else
                  "shared_fragment_paths_remain_unresolved_within_local_line_width"
                  if unresolved_fused_runs else None,
        "distance_limit_px": float(distance_limit),
        "order_margin_px": float(order_margin),
        "order_conflicts": order_conflicts,
        "unresolved_fused_runs": unresolved_fused_runs,
        "close_pairs": close_pairs,
    }


def _latitude_point_evidence(rgb: np.ndarray) -> np.ndarray:
    """Return a tolerant mask of visible purple latitude pixels."""
    hsv = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    return ((hue >= 128) & (hue <= 176) & (saturation >= 28) & (value >= 50)).astype(np.uint8)


def _point_supported(mask: np.ndarray, point: np.ndarray, tolerance_px: float) -> bool:
    x, y = map(float, point)
    ix, iy = int(round(x)), int(round(y))
    radius = max(1, int(math.ceil(tolerance_px)))
    y0, y1 = max(0, iy - radius), min(mask.shape[0], iy + radius + 1)
    x0, x1 = max(0, ix - radius), min(mask.shape[1], ix + radius + 1)
    if y0 >= y1 or x0 >= x1:
        return False
    ys, xs = np.where(mask[y0:y1, x0:x1] > 0)
    if not len(xs):
        return False
    return bool(np.min(np.hypot(xs + x0 - x, ys + y0 - y)) <= tolerance_px)


def _edge_hit(
    curve_t: np.ndarray, curve_s: np.ndarray, slope: float, edge: np.ndarray,
    axis: np.ndarray, normal: np.ndarray, side: str, stroke: float,
) -> tuple[np.ndarray, float, float] | None:
    """Intersect the fitted row, or its endpoint tangent, with a fixed side meridian."""
    if len(curve_t) < 2:
        return None
    interp = PchipInterpolator(curve_t, curve_s, extrapolate=True)
    t_support = float(curve_t[0] if side == "left" else curve_t[-1])
    s_support = float(curve_s[0] if side == "left" else curve_s[-1])
    low, high = float(curve_t[0]), float(curve_t[-1])
    support_t = np.linspace(low, high, max(32, int((high - low) / 2.0) + 1), dtype=np.float32)
    support_s = np.asarray(interp(support_t), np.float32)
    support_curve = axis[None, :] * support_s[:, None] + normal[None, :] * support_t[:, None]
    hits = _polyline_intersections(support_curve, edge)
    expected = support_curve[0] if side == "left" else support_curve[-1]
    if hits:
        point = min(hits, key=lambda item: float(np.linalg.norm(item["xy"] - expected)))["xy"]
        point = np.asarray(point, np.float32)
        return point, float(point @ normal), float(point @ axis)

    span = max(float(high - low) * 1.5, float(stroke) * 8.0, 32.0)
    direction = -1.0 if side == "left" else 1.0
    far_t = t_support + direction * span
    far_s = s_support + slope * (far_t - t_support)
    tangent = np.asarray([
        axis * s_support + normal * t_support,
        axis * far_s + normal * far_t,
    ], np.float32)
    hits = _polyline_intersections(tangent, edge)
    if not hits:
        _, distance, nearest = _closest_arc(edge, expected)
        if distance <= max(float(stroke) * 5.0, 10.0):
            point = np.asarray(nearest, np.float32)
            return point, float(point @ normal), float(point @ axis)
        return None
    point = min(hits, key=lambda item: float(np.linalg.norm(item["xy"] - expected)))["xy"]
    point = np.asarray(point, np.float32)
    return point, float(point @ normal), float(point @ axis)


def _fit_surface_latitude(
    track: dict[str, Any], axis: np.ndarray, normal: np.ndarray,
    left_edge: np.ndarray, right_edge: np.ndarray, stroke: float,
    anchors: list[np.ndarray], row_index: int,
    fallback_left: np.ndarray, fallback_right: np.ndarray,
    fallback_left_slope: float, fallback_right_slope: float, latitude_mask: np.ndarray,
    max_extension_px: float, *, force_fallback_left: bool = False, force_fallback_right: bool = False,
    defer_edge_construction: bool = False,
    sample_parameters: np.ndarray | None = None,
    column_parameters: np.ndarray | None = None,
    column_normal_coordinates: np.ndarray | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Fit a cross-section through image-supported source segments and infer only gaps."""
    raw = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
    if len(raw) < 3:
        return None, {"row": row_index, "ok": False, "reason": "latitude_source_too_short"}
    raw_s, raw_t = _project(raw, axis, normal)
    confidence = np.asarray(track.get("point_confidence", [1.0] * len(raw)), np.float32).reshape(-1)
    if len(confidence) != len(raw):
        confidence = np.ones(len(raw), np.float32)
    point_supported = np.asarray([
        _point_supported(latitude_mask, point, max(1.5, float(stroke) * 0.55))
        for point in raw
    ], bool)
    point_eligible = (confidence >= 0.9) & point_supported
    scan_bins = [int(value) for value in track.get("scan_bins", [])]
    has_bins = len(scan_bins) == len(raw)
    inferred_pairs = {
        tuple(sorted((int(pair[0]), int(pair[1]))))
        for pair in track.get("inferred_gaps", []) if len(pair) == 2
    }
    adjacent_lengths = [
        float(np.linalg.norm(raw[index + 1] - raw[index]))
        for index in range(len(raw) - 1)
        if point_eligible[index] and point_eligible[index + 1]
        and (not has_bins or abs(scan_bins[index + 1] - scan_bins[index]) == 1)
    ]
    expected_step = float(np.median(adjacent_lengths)) if adjacent_lengths else max(float(stroke), 1.0)
    max_step = max(float(stroke) * 2.0, expected_step * 2.5)
    segment_records: list[dict[str, Any]] = []
    segment_reliable = np.zeros(max(0, len(raw) - 1), bool)
    for index in range(len(raw) - 1):
        bin_delta = abs(scan_bins[index + 1] - scan_bins[index]) if has_bins else 1
        source_gap = has_bins and tuple(sorted((scan_bins[index], scan_bins[index + 1]))) in inferred_pairs
        length = float(np.linalg.norm(raw[index + 1] - raw[index]))
        if source_gap:
            state, reason = "inferred", "marked_inferred_gap"
        elif bin_delta != 1:
            state, reason = "inferred", "scan_bin_gap"
        elif not point_eligible[index] or not point_eligible[index + 1]:
            state, reason = "conflict", "low_confidence_or_no_pixel_support"
        elif length > max_step:
            state, reason = "conflict", "source_segment_jump"
        else:
            state, reason = "retained", "confidence_and_pixel_supported"
            segment_reliable[index] = True
        segment_records.append({
            "index": index, "state": state, "reason": reason,
            "start": raw[index].astype(float).tolist(), "end": raw[index + 1].astype(float).tolist(),
            "confidence_min": float(min(confidence[index], confidence[index + 1])),
            "pixel_supported": [bool(point_supported[index]), bool(point_supported[index + 1])],
            "scan_bin_delta": int(bin_delta), "length_px": length,
        })
    reliable = np.zeros(len(raw), bool)
    if len(segment_reliable):
        reliable[:-1] |= segment_reliable
        reliable[1:] |= segment_reliable
    if int(reliable.sum()) < 3:
        return None, {
            "row": row_index, "ok": False, "reason": "latitude_no_reliable_source_segments",
            "source_segments": segment_records,
            "source_point_count": int(reliable.sum()),
            "rejected_source_point_count": int(len(raw) - reliable.sum()),
        }
    trimmed = np.zeros(len(raw), bool)
    samples = [(float(t), float(s), False) for t, s in zip(raw_t[reliable], raw_s[reliable])]
    samples.extend((float(point @ normal), float(point @ axis), True) for point in anchors)
    samples.sort(key=lambda item: item[0])
    grouped: list[list[tuple[float, float, bool]]] = []
    for item in samples:
        if grouped and item[0] - grouped[-1][-1][0] < 0.03:
            grouped[-1].append(item)
        else:
            grouped.append([item])
    knot_t, knot_s = [], []
    for group in grouped:
        hard = [item[1] for item in group if item[2]]
        knot_t.append(float(np.mean([item[0] for item in group])))
        knot_s.append(float(np.mean(hard)) if hard else float(np.median([item[1] for item in group])))
    knot_t = np.asarray(knot_t, np.float32)
    knot_s = np.asarray(knot_s, np.float32)
    if len(knot_t) < 3 or np.any(np.diff(knot_t) <= 1e-4):
        return None, {"row": row_index, "ok": False, "reason": "latitude_source_not_single_valued"}
    curve = PchipInterpolator(knot_t, knot_s, extrapolate=True)
    derivative = curve.derivative()
    slope_left, slope_right = float(derivative(knot_t[0])), float(derivative(knot_t[-1]))
    if defer_edge_construction:
        parameters = np.asarray(sample_parameters, np.float64).reshape(-1) if sample_parameters is not None else np.empty(0)
        column_u = np.asarray(column_parameters, np.float64).reshape(-1) if column_parameters is not None else np.empty(0)
        column_t = np.asarray(column_normal_coordinates, np.float64).reshape(-1) if column_normal_coordinates is not None else np.empty(0)
        if (len(parameters) < 3 or len(column_u) != len(column_t) or len(column_u) < 3
                or np.any(np.diff(parameters) <= 0.0) or np.any(np.diff(column_u) <= 0.0)):
            return None, {"row": row_index, "ok": False, "reason": "latitude_deferred_edge_domain_invalid",
                          "parameter_count": int(len(parameters)), "column_count": int(len(column_u))}
        query_t = np.interp(parameters, column_u, column_t)
        if not np.all(np.isfinite(query_t)) or float(np.ptp(query_t)) <= 1e-4:
            return None, {"row": row_index, "ok": False, "reason": "latitude_deferred_edge_projection_invalid"}
        left_slope, right_slope = float(derivative(knot_t[0])), float(derivative(knot_t[-1]))
        s_values = np.asarray(curve(query_t), np.float64)
        left_mask, right_mask = query_t < float(knot_t[0]), query_t > float(knot_t[-1])
        s_values[left_mask] = knot_s[0] + left_slope * (query_t[left_mask] - knot_t[0])
        s_values[right_mask] = knot_s[-1] + right_slope * (query_t[right_mask] - knot_t[-1])
        polyline = axis[None, :] * s_values[:, None] + normal[None, :] * query_t[:, None]
        point_confidence = np.where(left_mask | right_mask, 0.65, 1.0).astype(np.float32).tolist()
        fitted = {
            **track, "polyline": polyline.astype(np.float32).tolist(),
            "parameter_values": parameters.astype(np.float32).tolist(),
            "point_confidence": point_confidence,
            "state": "surface_fitted_core_edges_deferred",
            "edge_extension_polylines": {"left": [], "right": []},
            "inferred_edge_segments": [], "inferred_gap_segments": [],
        }
        source_distances = [_closest_arc(polyline.astype(np.float32), point)[1] for point in raw[reliable]]
        return fitted, {
            "row": row_index, "ok": True, "core_edges_deferred": True,
            "source_track": int(track.get("source_track", row_index)),
            "source_point_count": int(reliable.sum()),
            "rejected_source_point_count": int(len(raw) - reliable.sum()),
            "retained_segment_count": int(segment_reliable.sum()),
            "source_segments": segment_records, "anchor_count": int(len(anchors)),
            "left_extension_px": None, "right_extension_px": None,
            "left_extension_source": "whole_line_trend_pending",
            "right_extension_source": "whole_line_trend_pending",
            "source_distance_p95_px": float(np.percentile(source_distances, 95)) if source_distances else None,
            "inferred_segments": [], "inferred_gap_segments": [],
        }
    left_hit = _edge_hit(knot_t, knot_s, slope_left, left_edge, axis, normal, "left", stroke)
    right_hit = _edge_hit(knot_t, knot_s, slope_right, right_edge, axis, normal, "right", stroke)
    if left_hit is None or right_hit is None or left_hit[1] >= right_hit[1]:
        return None, {"row": row_index, "ok": False, "reason": "latitude_edge_extension_failed"}
    left_point, left_t, _ = left_hit
    right_point, right_t, _ = right_hit
    # Merge subpixel edge slivers into their support knot. Keeping two nearly
    # coincident vertices creates unstable finite-difference tangents and can
    # make the Dense Jacobian flip sign at the boundary.
    support_left = axis * knot_s[0] + normal * knot_t[0]
    support_right = axis * knot_s[-1] + normal * knot_t[-1]
    if float(np.linalg.norm(left_point - support_left)) <= 0.25:
        left_t = float(knot_t[0])
    if float(np.linalg.norm(right_point - support_right)) <= 0.25:
        right_t = float(knot_t[-1])
    source_left = support_left
    source_right = support_right
    left_extension = float(np.linalg.norm(left_point - source_left))
    right_extension = float(np.linalg.norm(right_point - source_right))
    left_fallback = force_fallback_left or left_extension > max_extension_px
    right_fallback = force_fallback_right or right_extension > max_extension_px
    if left_fallback:
        left_point = np.asarray(fallback_left, np.float32)
        left_t = float(left_point @ normal)
    if right_fallback:
        right_point = np.asarray(fallback_right, np.float32)
        right_t = float(right_point @ normal)
    left_extension = float(np.linalg.norm(left_point - source_left))
    right_extension = float(np.linalg.norm(right_point - source_right))
    if left_t > knot_t[0] + stroke or right_t < knot_t[-1] - stroke:
        return None, {"row": row_index, "ok": False, "reason": "latitude_edge_extension_reversed"}
    count = max(80, min(1400, int((right_t - left_t) / 1.5) + 1))
    t_values = np.unique(np.concatenate([np.linspace(left_t, right_t, count, dtype=np.float32), knot_t]))
    s_values = np.empty_like(t_values)
    left_mask, right_mask = t_values < knot_t[0], t_values > knot_t[-1]
    middle_mask = ~(left_mask | right_mask)
    s_values[middle_mask] = curve(t_values[middle_mask]).astype(np.float32)
    s_values[left_mask] = knot_s[0] + slope_left * (t_values[left_mask] - knot_t[0])
    s_values[right_mask] = knot_s[-1] + slope_right * (t_values[right_mask] - knot_t[-1])
    polyline = axis[None, :] * s_values[:, None] + normal[None, :] * t_values[:, None]
    polyline[0], polyline[-1] = left_point, right_point

    def hermite_extension(start: np.ndarray, end: np.ndarray, tangent_start: np.ndarray, tangent_end: np.ndarray, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, np.float32)[:, None]
        q2, q3 = q * q, q * q * q
        delta = float(np.linalg.norm(end - start))
        scale = max(delta, 1.0)
        m0 = np.asarray(tangent_start, np.float32) * scale
        m1 = np.asarray(tangent_end, np.float32) * scale
        return (2*q3 - 3*q2 + 1) * start + (q3 - 2*q2 + q) * m0 + (-2*q3 + 3*q2) * end + (q3 - q2) * m1

    left_index = int(np.searchsorted(t_values, knot_t[0]))
    if left_index > 0 and left_t < knot_t[0]:
        q = (t_values[:left_index + 1] - left_t) / max(float(knot_t[0] - left_t), 1e-6)
        support_point = axis * knot_s[0] + normal * knot_t[0]
        tangent = axis * slope_left + normal
        edge_tangent = axis * (fallback_left_slope if left_fallback else slope_left) + normal
        polyline[:left_index + 1] = hermite_extension(left_point, support_point, edge_tangent, tangent, q)
    right_index = int(np.searchsorted(t_values, knot_t[-1]))
    if right_index < len(t_values) - 1 and right_t > knot_t[-1]:
        q = (t_values[right_index:] - knot_t[-1]) / max(float(right_t - knot_t[-1]), 1e-6)
        support_point = axis * knot_s[-1] + normal * knot_t[-1]
        tangent = axis * slope_right + normal
        edge_tangent = axis * (fallback_right_slope if right_fallback else slope_right) + normal
        polyline[right_index:] = hermite_extension(support_point, right_point, tangent, edge_tangent, q)
    polyline[0], polyline[-1] = left_point, right_point
    gap_intervals = _source_gap_intervals(track, raw, axis, normal)
    for index, record in enumerate(segment_records):
        if record["state"] != "retained":
            gap_intervals.append(tuple(sorted((float(raw_t[index]), float(raw_t[index + 1])))))
    weak = left_mask | right_mask
    for gap_lo, gap_hi in gap_intervals:
        weak |= (t_values >= gap_lo) & (t_values <= gap_hi)
    point_confidence = np.where(weak, 0.65, 1.0).astype(np.float32).tolist()

    def local_slope(points: np.ndarray, side: str) -> float:
        ss, ts = _project(points, axis, normal)
        order = np.argsort(ts)
        ts, ss = ts[order], ss[order]
        n = min(5, len(ts))
        ts, ss = (ts[:n], ss[:n]) if side == "left" else (ts[-n:], ss[-n:])
        if float(np.ptp(ts)) < 1e-3:
            return 0.0
        return float(np.polyfit(ts, ss, 1)[0])

    def angle_delta(a: float, b: float) -> float:
        first, second = np.asarray([1.0, a], np.float32), np.asarray([1.0, b], np.float32)
        cosine = float(np.clip(np.dot(first, second) / max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1e-6), -1.0, 1.0))
        return float(np.degrees(np.arccos(cosine)))

    def vector_angle_delta(first: np.ndarray, second: np.ndarray) -> float | None:
        a, b = np.asarray(first, np.float32), np.asarray(second, np.float32)
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator < 1e-6:
            return None
        cosine = float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0))
        return float(np.degrees(np.arccos(cosine)))

    left_index, right_index = int(np.searchsorted(t_values, knot_t[0])), int(np.searchsorted(t_values, knot_t[-1]))
    left_edge_tangent = axis * (fallback_left_slope if left_fallback else slope_left) + normal
    right_edge_tangent = axis * (fallback_right_slope if right_fallback else slope_right) + normal
    # Hermite endpoint derivatives equal the fitted curve derivatives by
    # construction. Measure that C1 join analytically so dense sampling does
    # not mistake legitimate local curvature for a corner.
    edge_join_deltas = [0.0, 0.0]
    source_join_deltas = [0.0, 0.0]
    tangent_continuity_deltas = [float(value) for value in edge_join_deltas + source_join_deltas if value is not None]
    left_extension_polyline = polyline[:left_index + 1] if left_index > 0 else np.empty((0, 2), np.float32)
    right_extension_polyline = polyline[right_index:] if right_index < len(polyline) - 1 else np.empty((0, 2), np.float32)
    gap_extension_polylines = [
        polyline[(t_values >= low) & (t_values <= high)] for low, high in gap_intervals
    ]
    gap_extension_polylines = [item for item in gap_extension_polylines if len(item) >= 2]
    inferred_segments = [item.tolist() for item in (left_extension_polyline, right_extension_polyline, *gap_extension_polylines) if len(item) >= 2]
    source_distances = [_closest_arc(polyline, point)[1] for point in raw[reliable]]
    repair = {
        "row": row_index, "ok": True,
        "source_track": int(track.get("source_track", row_index)),
        "source_point_count": int(reliable.sum()), "trimmed_edge_source_count": 0,
        "rejected_source_point_count": int(len(raw) - reliable.sum()),
        "retained_segment_count": int(segment_reliable.sum()),
        "inferred_or_rejected_segment_count": int(len(segment_records) - segment_reliable.sum()),
        "source_segments": segment_records,
        "anchor_count": int(len(anchors)),
        "gap_count": int(len(gap_intervals)),
        "edge_inference_margin_px": 0.0,
        "source_distance_p95_px": float(np.percentile(source_distances, 95)) if source_distances else None,
        "left_extension_source": "neighbor_row_surface_prior" if left_fallback else "source_tangent",
        "right_extension_source": "neighbor_row_surface_prior" if right_fallback else "source_tangent",
        "left_inference_reason": "long_source_to_boundary_gap" if left_fallback else None,
        "right_inference_reason": "long_source_to_boundary_gap" if right_fallback else None,
        "left_order_adjusted": bool(force_fallback_left), "right_order_adjusted": bool(force_fallback_right),
        "left_extension_px": float(np.linalg.norm(left_point - polyline[left_index])),
        "right_extension_px": float(np.linalg.norm(right_point - polyline[right_index])),
        "left_tangent_delta_deg": angle_delta(fallback_left_slope if left_fallback else slope_left, local_slope(raw[reliable], "left")),
        "right_tangent_delta_deg": angle_delta(fallback_right_slope if right_fallback else slope_right, local_slope(raw[reliable], "right")),
        "left_edge_tangent_continuity_deg": edge_join_deltas[0],
        "right_edge_tangent_continuity_deg": edge_join_deltas[1],
        "source_join_tangent_continuity_max_deg": max(source_join_deltas, default=None),
        "tangent_continuity_max_deg": max(tangent_continuity_deltas, default=None),
        "inferred_segments": inferred_segments,
        "inferred_gap_segments": [item.tolist() for item in gap_extension_polylines],
    }
    result = {
        **track, "polyline": polyline.tolist(), "point_confidence": point_confidence,
        "state": "surface_fitted_with_inferred_edges",
        "inferred_edge_segments": repair["inferred_segments"],
        "inferred_gap_segments": repair["inferred_gap_segments"],
        "source_segment_diagnostics": segment_records,
        "edge_extension_polylines": {
            "left": left_extension_polyline.tolist(),
            "right": right_extension_polyline.tolist(),
        },
    }
    return result, repair


def _clamp_inferred_edge_to_order(
    track: dict[str, Any], row_diag: dict[str, Any], side: str,
    edge: np.ndarray, lower_arc: float, upper_arc: float,
) -> bool:
    """Move only an inferred boundary extension to the nearest valid edge slot."""
    if upper_arc <= lower_arc:
        row_diag["order_conflict"] = {"side": side, "reason": "no_boundary_slot", "lower_arc_px": lower_arc, "upper_arc_px": upper_arc}
        return False
    polyline = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
    extensions = track.get("edge_extension_polylines", {})
    extension = np.asarray(extensions.get(side, []), np.float32).reshape(-1, 2)
    if len(polyline) < 2 or len(extension) < 2:
        row_diag["order_conflict"] = {"side": side, "reason": "ordering_requires_moving_observed_source", "lower_arc_px": lower_arc, "upper_arc_px": upper_arc}
        return False
    endpoint_index = 0 if side == "left" else -1
    current = polyline[endpoint_index].copy()
    current_arc = _closest_arc(edge, current)[0]
    target_arc = float(np.clip(current_arc, lower_arc, upper_arc))
    if abs(target_arc - current_arc) <= 1e-4:
        return True
    moved_point = _sample_arc_interval(edge, target_arc, target_arc, 1)[0]
    delta = moved_point - current
    count = len(extension)
    q = np.linspace(0.0, 1.0, count, dtype=np.float32)
    blend = 3.0 * q * q - 2.0 * q * q * q
    weights = 1.0 - blend if side == "left" else blend
    if side == "left":
        polyline[:count] += weights[:, None] * delta
        polyline[0] = moved_point
    else:
        polyline[-count:] += weights[:, None] * delta
        polyline[-1] = moved_point
    updated_extension = polyline[:count] if side == "left" else polyline[-count:]
    extensions[side] = updated_extension.tolist()
    track["polyline"] = polyline.tolist()
    track["edge_extension_polylines"] = extensions
    track["inferred_edge_segments"] = [
        np.asarray(extensions[key], np.float32).tolist()
        for key in ("left", "right") if len(extensions.get(key, [])) >= 2
    ] + list(track.get("inferred_gap_segments", []))
    row_diag[f"{side}_order_adjusted"] = True
    row_diag[f"{side}_order_candidate_arc_px"] = float(current_arc)
    row_diag[f"{side}_order_final_arc_px"] = float(target_arc)
    row_diag[f"{side}_order_adjustment_px"] = float(np.linalg.norm(delta))
    row_diag["order_adjustment_reason"] = "clamped_inferred_extension_to_preserve_row_order"
    return True


def _bilinear_grid(grid: np.ndarray, u: float, v: float, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
    c = int(np.clip(np.searchsorted(us, u, side="right") - 1, 0, len(us) - 2))
    r = int(np.clip(np.searchsorted(vs, v, side="right") - 1, 0, len(vs) - 2))
    fu = float(np.clip((u - us[c]) / max(float(us[c + 1] - us[c]), 1e-8), 0.0, 1.0))
    fv = float(np.clip((v - vs[r]) / max(float(vs[r + 1] - vs[r]), 1e-8), 0.0, 1.0))
    return (
        (1 - fu) * (1 - fv) * grid[r, c]
        + fu * (1 - fv) * grid[r, c + 1]
        + fu * fv * grid[r + 1, c + 1]
        + (1 - fu) * fv * grid[r + 1, c]
    )


def build_surface_chart(
    rgb: np.ndarray,
    extracted: dict[str, Any],
    anchor_chart: dict[str, Any],
    *,
    boundary_revision: str = "boundary-parameter-v2",
    latitude_edge_revision: str | None = None,
    path_recovery_revision: str | None = None,
    edge_construction_revision: str | None = None,
    protected_chart: dict[str, Any] | None = None,
    incomplete_latitude_policy: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build a complete, evidence-bounded chart without requiring every source crossing."""
    stage3_started = time.perf_counter()
    whole_line_mode = latitude_edge_revision == WHOLE_LATITUDE_TREND_REVISION
    if whole_line_mode and path_recovery_revision is None:
        path_recovery_revision = PRIMARY_LATITUDE_RECOVERY_REVISION
    evidence = target = None
    stroke = 0.0
    us = np.empty(0, np.float32)
    vs = np.empty(0, np.float32)
    meridians: list[dict[str, Any]] = []
    latitudes: list[dict[str, Any]] = []
    latitude_tracks: list[dict[str, Any]] = []
    meridian_spacing_audit: list[dict[str, Any]] = []

    def early_failure(reason: str, stage: str, details: dict[str, Any] | None = None):
        elapsed = time.perf_counter() - stage3_started
        parameter_u = np.asarray(us, np.float64).reshape(-1).tolist()
        parameter_v = np.asarray(vs, np.float64).reshape(-1).tolist()
        chart = {
            "status": "failed", "reason": reason, "failure_stage": stage,
            "geometry_revision": boundary_revision,
            "latitude_edge_revision": latitude_edge_revision,
            "path_recovery_revision": path_recovery_revision,
            "edge_construction_revision": edge_construction_revision,
            "n_rows": int(len(parameter_v)), "n_cols": int(len(parameter_u)),
            "parameter_u": parameter_u, "parameter_v": parameter_v,
            "surface_u": parameter_u, "surface_v": parameter_v,
            "meridians": meridians, "latitudes": latitude_tracks,
            "source_tracks": {"meridian": meridians, "latitude": latitudes},
            "failure_details": details or {},
        }
        timings = {
            "pre_handoff_surface_preparation_s": float(elapsed),
            "boundary_parameterization_s": 0.0,
            "final_intersection_and_cell_checks_s": 0.0,
            "total_s": float(elapsed),
        }
        diag = {
            "ok": False, "reason": reason, "failure_stage": stage,
            "edge_construction_revision": edge_construction_revision,
            "failure_details": details or {}, "stage3_timings_s": timings,
        }
        if whole_line_mode:
            diag["candidate_status"] = "failed_before_candidate_completion"
        evidence_mask = evidence if evidence is not None else np.zeros(np.asarray(rgb).shape[:2], np.uint8)
        target_mask = target if target is not None else np.zeros(np.asarray(rgb).shape[:2], np.uint8)
        rendered = {
            "evidence": evidence_mask, "target_mask": target_mask,
            "covered_mask": np.zeros_like(target_mask), "stroke_width_px": float(stroke),
            "failure_stage": stage,
        }
        return chart, diag, rendered

    if edge_construction_revision not in {None, CORNER_AWARE_HANDOFF_REVISION} or (
            edge_construction_revision is not None and not whole_line_mode):
        return early_failure("unsupported_edge_construction_revision", "input_policy_validation", {
            "edge_construction_revision": edge_construction_revision,
            "latitude_edge_revision": latitude_edge_revision,
        })
    if whole_line_mode and protected_chart is None:
        return early_failure("whole_line_protected_chart_required", "protected_baseline_validation")
    if path_recovery_revision not in {None, PRIMARY_LATITUDE_RECOVERY_REVISION} or (
            path_recovery_revision is not None and not whole_line_mode):
        return early_failure("unsupported_path_recovery_revision", "input_policy_validation", {
            "path_recovery_revision": path_recovery_revision,
            "latitude_edge_revision": latitude_edge_revision,
        })
    if incomplete_latitude_policy not in {
            None, "drop-long-extrapolation-v1", *POST_FIT_EXTERIOR_POLICIES} or (
            incomplete_latitude_policy is not None and not whole_line_mode):
        return early_failure("unsupported_incomplete_latitude_policy", "input_policy_validation")
    evidence, target, stroke = _largest_evidence_region(rgb)
    latitude_mask = _latitude_point_evidence(rgb)
    if evidence is None or target is None or int(np.asarray(evidence).sum()) < 500 or int(np.asarray(target).sum()) < 500:
        evidence_count = 0 if evidence is None else int(np.asarray(evidence).sum())
        target_count = 0 if target is None else int(np.asarray(target).sum())
        return early_failure("no_connected_color_surface", "evidence_region", {
            "evidence_pixel_count": evidence_count, "target_pixel_count": target_count,
        })
    axis = _unit(np.asarray(extracted.get("axis", [0.0, 1.0])), (0.0, 1.0))
    normal = _unit(np.asarray(extracted.get("normal", [-axis[1], axis[0]])), (-axis[1], axis[0]))
    if abs(float(np.dot(axis, normal))) > 0.05:
        normal = np.asarray([-axis[1], axis[0]], np.float32)
    target, s_profile, left_t, right_t = _evidence_envelope(evidence, axis, normal, stroke)
    if int(target.sum()) < 500:
        return early_failure("no_connected_color_surface", "evidence_region", {"target_pixel_count": int(target.sum())})

    meridians = list(extracted.get("tracks", {}).get("meridian", []))
    latitudes = list(extracted.get("tracks", {}).get("latitude", []))
    if len(meridians) < 3 or len(latitudes) < 3:
        return early_failure("too_few_source_tracks", "input_track_validation",
                             {"meridian_count": len(meridians), "latitude_count": len(latitudes)})
    latitude_tracks = []

    latitude_spans = []
    latitude_s = []
    for track in latitudes:
        poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
        if len(poly) < 2:
            latitude_spans.append(0.0)
            latitude_s.append(float("nan"))
            continue
        ss, tt = _project(poly, axis, normal)
        latitude_spans.append(float(np.ptp(tt)))
        latitude_s.append(float(np.median(ss)))
    valid_spans = np.asarray([v for v in latitude_spans if v > 0], np.float32)
    if not len(valid_spans):
        return early_failure("latitude_boundary_unavailable", "latitude_boundary_detection")
    reference_span = float(np.percentile(valid_spans, 75))
    ratios = np.asarray(latitude_spans, np.float32) / max(reference_span, 1e-6)
    last_row = len(latitudes) - 1
    search_from = max(2, int(len(latitudes) * 0.62))
    tail_low = [index for index in range(search_from, len(latitudes)) if ratios[index] < 0.90]
    if len(tail_low) >= 2 and tail_low[-1] == len(latitudes) - 1 and tail_low == list(range(tail_low[0], len(latitudes))):
        last_row = tail_low[0] - 1
    for index in range(search_from, len(latitudes) - 1):
        if ratios[index] < 0.68 and ratios[index + 1] < 0.68:
            last_row = min(last_row, index - 1)
            break
    else:
        if ratios[-1] < 0.68:
            last_row = min(last_row, len(latitudes) - 2)
    last_row = max(2, last_row)
    selected_latitudes = latitudes[: last_row + 1]
    s_top = latitude_s[0] if math.isfinite(latitude_s[0]) else float(s_profile[0])
    s_bottom = latitude_s[last_row] if math.isfinite(latitude_s[last_row]) else float(s_profile[-1])
    if s_bottom <= s_top + 8:
        return early_failure("invalid_surface_axis_range", "surface_domain_selection",
                             {"s_top": float(s_top), "s_bottom": float(s_bottom), "last_row": int(last_row)})

    top_boundary = _boundary_latitude(selected_latitudes[0], axis, normal, s_profile, left_t, right_t)
    bottom_boundary = _boundary_latitude(selected_latitudes[-1], axis, normal, s_profile, left_t, right_t)
    if top_boundary is None or bottom_boundary is None:
        return early_failure("surface_boundary_track_too_short", "boundary_curve_preparation",
                             {"top_available": top_boundary is not None, "bottom_available": bottom_boundary is not None})
    top_t_line, top_s_line, top_corners = top_boundary
    bottom_t_line, bottom_s_line, bottom_corners = bottom_boundary

    # Restrict the independently filled color silhouette to the selected top and sidewall-bottom tracks.
    ys, xs = np.where(target > 0)
    pix = np.column_stack([xs, ys]).astype(np.float32)
    ps, pt = _project(pix, axis, normal)
    top_limit = _interp_extrap(pt, top_t_line, top_s_line)
    bottom_limit = _interp_extrap(pt, bottom_t_line, bottom_s_line)
    selected_domain = (ps >= top_limit - stroke * 0.55) & (ps <= bottom_limit + stroke * 0.55)
    target_clipped = np.zeros_like(target)
    target_clipped[ys[selected_domain], xs[selected_domain]] = 1
    target = target_clipped
    if int(target.sum()) < 500:
        return early_failure("surface_target_too_small", "target_domain_clipping",
                             {"target_pixel_count": int(target.sum())})

    # Use observed grid tracks as interior coordinates; add a boundary track only when needed.
    mid_s = (s_top + s_bottom) * 0.5
    mid_left = float(np.interp(mid_s, s_profile, left_t))
    mid_right = float(np.interp(mid_s, s_profile, right_t))
    if mid_right <= mid_left + 8:
        return early_failure("surface_side_boundary_unavailable", "side_boundary_preparation",
                             {"mid_left": mid_left, "mid_right": mid_right})
    meridian_u = []
    for track in meridians:
        poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
        ss, tt = _project(poly, axis, normal)
        inside = (ss >= s_top) & (ss <= s_bottom)
        local_l = np.interp(ss[inside], s_profile, left_t)
        local_r = np.interp(ss[inside], s_profile, right_t)
        widths = np.maximum(local_r - local_l, 1.0)
        vals = (tt[inside] - local_l) / widths
        vals = vals[np.isfinite(vals)]
        meridian_u.append(float(np.median(vals)) if len(vals) else float("nan"))
    mer_order = np.argsort(np.asarray(meridian_u), kind="stable")
    source_meridian_indices = [int(i) for i in mer_order]
    meridians = [meridians[i] for i in source_meridian_indices]
    meridian_u = [meridian_u[i] for i in source_meridian_indices]
    finite_u = [i for i, value in enumerate(meridian_u) if math.isfinite(value)]
    if len(finite_u) < 3:
        return early_failure("meridian_order_unavailable", "meridian_ordering",
                             {"finite_meridian_count": len(finite_u), "meridian_u": meridian_u})
    if extracted.get("association_revision") == NEAR_LINE_ASSOCIATION_REVISION:
        meridian_spacing_audit, spacing_failures = _audit_shared_meridian_spacing(
            meridians, meridian_u, axis, normal, s_profile, left_t, right_t, s_top, s_bottom,
        )
        if spacing_failures:
            order_conflict = any(item.get("classification") == "identity_order_conflict" for item in spacing_failures)
            reason = "meridian_identity_order_conflict" if order_conflict else "ambiguous_meridian_spacing"
            return early_failure(reason, "meridian_ordering", {
                "association_revision": extracted.get("association_revision"),
                "meridian_u": meridian_u,
                "spacing_pairs": meridian_spacing_audit,
                "failing_pairs": spacing_failures,
            })
    elif any(b - a < 0.008 for a, b in zip([meridian_u[i] for i in finite_u[:-1]], [meridian_u[i] for i in finite_u[1:]])):
        return early_failure("ambiguous_meridian_spacing", "meridian_ordering",
                             {"meridian_u": meridian_u})

    edge_merge = min(0.01, stroke / max(mid_right - mid_left, 1.0) * 0.5)
    col_records: list[tuple[float, int | None]] = [(0.0, None)]
    source_to_col: dict[int, int] = {}
    for source_index, value in zip(source_meridian_indices, meridian_u):
        if not math.isfinite(value):
            continue
        u = float(np.clip(value, 0.0, 1.0))
        if u <= edge_merge:
            source_to_col[source_index] = 0
        elif u >= 1.0 - edge_merge:
            source_to_col[source_index] = -1
        else:
            col_records.append((u, source_index))
    col_records.append((1.0, None))
    col_records.sort(key=lambda item: item[0])
    deduped: list[tuple[float, int | None]] = []
    for record in col_records:
        if deduped and record[0] - deduped[-1][0] < 0.006:
            if record[1] is not None and deduped[-1][1] is None:
                deduped[-1] = record
            continue
        deduped.append(record)
    if len(deduped) < 3 or deduped[0][0] > 0.01 or deduped[-1][0] < 0.99:
        return early_failure("surface_boundary_columns_unavailable", "visible_column_domain",
                             {"deduped_columns": len(deduped), "column_records": deduped})
    us = np.asarray([item[0] for item in deduped], np.float32)
    for col, (_, source_index) in enumerate(deduped):
        if source_index is not None:
            source_to_col[source_index] = col
    if any(value == -1 for value in source_to_col.values()):
        right_col = len(us) - 1
        source_to_col = {key: right_col if value == -1 else value for key, value in source_to_col.items()}
    for source_index, value in zip(source_meridian_indices, meridian_u):
        if source_index not in source_to_col and math.isfinite(value):
            source_to_col[source_index] = int(np.argmin(np.abs(us - float(np.clip(value, 0.0, 1.0)))))

    row_s = np.asarray(latitude_s[: last_row + 1], np.float32)
    vs = np.clip((row_s - s_top) / max(s_bottom - s_top, 1e-6), 0, 1)
    vs[0], vs[-1] = 0.0, 1.0
    if np.any(np.diff(vs) <= 0.003):
        return early_failure("ambiguous_latitude_order", "latitude_ordering",
                             {"latitude_parameters": vs.tolist(), "source_rows": last_row + 1})

    rows, cols = len(vs), len(us)
    source_to_row = {row: row for row in range(rows)}
    retained_original_rows = list(range(rows))
    if whole_line_mode:
        frozen_u = np.asarray(protected_chart.get("parameter_u", []), np.float64).reshape(-1)
        frozen_v = np.asarray(protected_chart.get("parameter_v", []), np.float64).reshape(-1)
        frozen_meridians = protected_chart.get("meridians", [])
        frozen_latitudes = protected_chart.get("latitudes", [])
        domain_delta_u = float(np.max(np.abs(np.asarray(us, np.float64) - frozen_u))) if len(frozen_u) == len(us) else None
        domain_delta_v = float(np.max(np.abs(np.asarray(vs, np.float64) - frozen_v))) if len(frozen_v) == len(vs) else None
        if (protected_chart.get("status") != "validated" or len(frozen_meridians) != cols or
                len(frozen_latitudes) != rows or domain_delta_u is None or domain_delta_v is None or
                domain_delta_u > 1e-7 or domain_delta_v > 1e-7):
            failure = {"status": "failed", "reason": "whole_line_protected_chart_identity_or_domain_mismatch",
                       "requested_rows": rows, "requested_columns": cols,
                       "protected_rows": len(frozen_latitudes), "protected_columns": len(frozen_meridians),
                       "max_parameter_u_delta": domain_delta_u, "max_parameter_v_delta": domain_delta_v,
                       "protected_status": protected_chart.get("status")}
            return early_failure(failure["reason"], "protected_baseline_validation", failure)
        frozen_axis = _unit(np.asarray(protected_chart.get("axis", axis), np.float64), (0.0, 1.0))
        if float(np.linalg.norm(frozen_axis - axis)) > 1e-6:
            failure = {"status": "failed", "reason": "whole_line_protected_chart_axis_mismatch",
                       "axis_delta": float(np.linalg.norm(frozen_axis - axis))}
            return failure, {"ok": False, "reason": failure["reason"],
                             "protected_chart_validation": failure}, {
                "evidence": evidence, "target_mask": target, "covered_mask": np.zeros_like(target),
                "stroke_width_px": stroke,
            }
        us, vs = frozen_u.astype(np.float32), frozen_v.astype(np.float32)
        rows, cols = len(vs), len(us)
    def top_edge(u: float) -> np.ndarray:
        t0, t1 = float(top_t_line[0]), float(top_t_line[-1])
        t = t0 + u * (t1 - t0)
        s = float(np.interp(t, top_t_line, top_s_line))
        return axis * s + normal * t

    def bottom_edge(u: float) -> np.ndarray:
        t0, t1 = float(bottom_t_line[0]), float(bottom_t_line[-1])
        t = t0 + u * (t1 - t0)
        s = float(np.interp(t, bottom_t_line, bottom_s_line))
        return axis * s + normal * t

    corners = np.asarray([top_corners[0], top_corners[1], bottom_corners[1], bottom_corners[0]], np.float32)

    def left_edge(v: float) -> np.ndarray:
        s0 = float(top_corners[0] @ axis)
        s1 = float(bottom_corners[0] @ axis)
        s = s0 + v * (s1 - s0)
        return axis * s + normal * float(np.interp(s, s_profile, left_t))

    def right_edge(v: float) -> np.ndarray:
        s0 = float(top_corners[1] @ axis)
        s1 = float(bottom_corners[1] @ axis)
        s = s0 + v * (s1 - s0)
        return axis * s + normal * float(np.interp(s, s_profile, right_t))

    def base_map(u: float, v: float) -> np.ndarray:
        left, right = left_edge(v), right_edge(v)
        top, bottom = top_edge(u), bottom_edge(u)
        bilinear = (1-u)*(1-v)*corners[0] + u*(1-v)*corners[1] + u*v*corners[2] + (1-u)*v*corners[3]
        return (1-u)*left + u*right + (1-v)*top + v*bottom - bilinear

    anchor_hits = [h for h in anchor_chart.get("intersections", []) if h.get("state") == "observed"]
    anchor_nodes: list[tuple[int, int, np.ndarray]] = []
    anchor_points_by_node: dict[tuple[int, int], np.ndarray] = {}
    excluded_edge_anchors = 0
    for hit in anchor_hits:
        source_col, source_row = int(hit["meridian"]), int(hit["latitude"])
        if source_row > last_row or source_col not in source_to_col:
            continue
        row, col = source_row, source_to_col[source_col]
        if row <= 1 or row >= rows - 2 or col <= 1 or col >= cols - 2:
            excluded_edge_anchors += 1
            continue
        xy = np.asarray(hit["xy"], np.float32)
        anchor_nodes.append((row, col, xy - base_map(float(us[col]), float(vs[row]))))
        anchor_points_by_node[(row, col)] = xy
    protected_intersection_by_node: dict[tuple[int, int], dict[str, Any]] = {}
    if whole_line_mode:
        for hit in protected_chart.get("intersections", []):
            row, col = int(hit.get("latitude", -1)), int(hit.get("meridian", -1))
            if 0 <= row < rows and 0 <= col < cols:
                protected_intersection_by_node[(row, col)] = hit
        required_internal = {(row, col) for row in range(1, rows - 1)
                             for col in range(1, cols - 1)}
        if not required_internal.issubset(protected_intersection_by_node):
            missing = sorted(required_internal - set(protected_intersection_by_node))
            failure = {"status": "failed", "reason": "whole_line_protected_chart_intersections_missing",
                       "missing_nodes": [list(item) for item in missing[:32]],
                       "missing_count": len(missing)}
            return early_failure(failure["reason"], "protected_intersection_validation", failure)
        anchor_points_by_node = {
            key: np.asarray(hit["xy"], np.float32)
            for key, hit in protected_intersection_by_node.items()
            if 0 < key[0] < rows - 1 and 0 < key[1] < cols - 1
        }
    residual_grid = _harmonic_residuals(anchor_nodes, (rows, cols))
    residual_us = us.copy()
    residual_vs = vs.copy()

    def surface_map(u: float, v: float) -> np.ndarray:
        base = base_map(u, v)
        return base + _bilinear_grid(residual_grid, float(u), float(v), residual_us, residual_vs)

    sample_n = 17
    meridian_tracks = []
    meridian_params: list[np.ndarray] = []
    for col, u in enumerate(us):
        params = _sample_piecewise_parameters(vs, sample_n)
        poly = np.asarray([surface_map(float(u), float(v)) for v in params], np.float32)
        meridian_params.append(params)
        meridian_tracks.append({"id": f"surface-m{col:03d}", "polyline": poly.tolist(), "parameter_values": params.tolist(), "point_confidence": [1.0] * len(poly), "state": "observed_boundary" if col in {0, cols-1} else "surface_fitted", "order_coord": float(u), "source_track": deduped[col][1]})
    if whole_line_mode:
        current_sources = [track.get("source_track") for track in meridian_tracks]
        frozen_sources = [track.get("source_track") for track in protected_chart.get("meridians", [])]
        current_ids = [str(track.get("id", "")) for track in meridian_tracks]
        frozen_ids = [str(track.get("id", "")) for track in protected_chart.get("meridians", [])]
        extracted_row_sources = [track.get("source_track", row)
                                 for row, track in enumerate(selected_latitudes)]
        frozen_row_sources = [track.get("source_track")
                              for track in protected_chart.get("latitudes", [])]
        if current_sources != frozen_sources or current_ids != frozen_ids or extracted_row_sources != frozen_row_sources:
            failure = {"status": "failed", "reason": "whole_line_protected_chart_identity_mismatch",
                       "current_meridian_source_tracks": current_sources,
                       "frozen_meridian_source_tracks": frozen_sources,
                       "current_meridian_ids": current_ids, "frozen_meridian_ids": frozen_ids,
                       "extracted_latitude_source_tracks": extracted_row_sources,
                       "frozen_latitude_source_tracks": frozen_row_sources}
            return early_failure(failure["reason"], "protected_identity_validation", failure)
        meridian_tracks = copy.deepcopy(protected_chart["meridians"])
        meridian_params = [np.asarray(track.get("parameter_values", []), np.float32)
                           for track in meridian_tracks]
        for index, track in enumerate(meridian_tracks):
            polyline = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
            parameters = meridian_params[index]
            if (len(polyline) < 2 or len(polyline) != len(parameters) or
                    np.any(~np.isfinite(parameters)) or np.any(np.diff(parameters) <= 0.0)):
                failure = {"status": "failed", "reason": "whole_line_protected_meridian_curve_invalid",
                           "column": index}
                return early_failure(failure["reason"], "protected_meridian_validation", failure)
    fixed_meridian_polylines = [np.asarray(track["polyline"], np.float32).copy() for track in meridian_tracks]

    latitude_tracks = []
    latitude_repair_rows: list[dict[str, Any]] = []
    for row, v in enumerate(vs):
        if latitude_edge_revision in {"single-handoff-v2", WHOLE_LATITUDE_TREND_REVISION}:
            params = _sample_piecewise_parameters(us, sample_n)
        else:
            params = np.unique(np.concatenate([np.linspace(us[c], us[c + 1], sample_n, endpoint=False)
                                               for c in range(cols - 1)] +
                                              [np.asarray([1.0], np.float32)]))
        poly = np.asarray([surface_map(float(u), float(v)) for u in params], np.float32)
        latitude_tracks.append({"id": f"surface-w{row:03d}", "polyline": poly.tolist(), "parameter_values": params.tolist(), "point_confidence": [1.0] * len(poly), "state": "observed_boundary" if row in {0, rows-1} else "observed", "order_coord": float(v), "source_track": row if row < len(selected_latitudes) else None})
        if whole_line_mode:
            frozen_track = copy.deepcopy(protected_chart["latitudes"][row])
            frozen_polyline = np.asarray(frozen_track.get("polyline", []), np.float32).reshape(-1, 2)
            frozen_parameters = np.asarray(frozen_track.get("parameter_values", []), np.float32).reshape(-1)
            if (len(frozen_polyline) < 5 or len(frozen_polyline) != len(frozen_parameters) or
                    np.any(~np.isfinite(frozen_parameters)) or np.any(np.diff(frozen_parameters) <= 0.0)):
                failure = {"status": "failed", "reason": "whole_line_protected_latitude_curve_invalid",
                           "row": row}
                return early_failure(failure["reason"], "protected_latitude_validation", failure)
            latitude_tracks[-1] = frozen_track
            if row not in {0, rows - 1}:
                source_track = int(selected_latitudes[row].get("source_track", row))
                latitude_repair_rows.append({
                    "row": row, "source_track": source_track,
                    "whole_line_row_status": "frozen_v2_core",
                    "core_source": "protected_chart",
                    "core_parameter_count": int(len(frozen_parameters)),
                })
            continue
        if row in {0, rows - 1}:
            continue
        row_anchors = [xy for (anchor_row, _), xy in anchor_points_by_node.items() if anchor_row == row]
        single_handoff_mode = latitude_edge_revision in {"single-handoff-v2", WHOLE_LATITUDE_TREND_REVISION}
        visible_u_left = float(us[0]) if single_handoff_mode else 0.0
        visible_u_right = float(us[-1]) if single_handoff_mode else 1.0
        left_fallback = surface_map(visible_u_left, float(v))
        right_fallback = surface_map(visible_u_right, float(v))
        if single_handoff_mode:
            du_left = max(min(float(us[1] - us[0]) * 0.25, 0.01), 1e-4)
            du_right = max(min(float(us[-1] - us[-2]) * 0.25, 0.01), 1e-4)
        else:
            du_left = max(min(float(us[1]) * 0.25, 0.01), 1e-4)
            du_right = max(min(float(1.0 - us[-2]) * 0.25, 0.01), 1e-4)
        left_delta = surface_map(visible_u_left + du_left, float(v)) - left_fallback
        right_delta = right_fallback - surface_map(visible_u_right - du_right, float(v))
        left_cross = float(left_delta @ normal)
        right_cross = float(right_delta @ normal)
        left_fallback_slope = float(left_delta @ axis) / left_cross if abs(left_cross) > 1e-3 else 0.0
        right_fallback_slope = float(right_delta @ axis) / right_cross if abs(right_cross) > 1e-3 else 0.0
        local_pitches = [abs(float(row_s[row] - row_s[row - 1]))]
        if row + 1 < rows:
            local_pitches.append(abs(float(row_s[row + 1] - row_s[row])))
        max_edge_extension = max(float(stroke) * 6.0, float(np.median(local_pitches)) * 2.0)
        fit_args = (
            selected_latitudes[row], axis, normal,
            np.asarray(meridian_tracks[0]["polyline"], np.float32),
            np.asarray(meridian_tracks[-1]["polyline"], np.float32),
            stroke, row_anchors, row, left_fallback, right_fallback,
            left_fallback_slope, right_fallback_slope, latitude_mask, max_edge_extension,
        )
        if whole_line_mode:
            column_t = []
            for meridian_track in meridian_tracks:
                meridian_poly = np.asarray(meridian_track.get("polyline", []), np.float64).reshape(-1, 2)
                meridian_v = np.asarray(meridian_track.get("parameter_values", []), np.float64).reshape(-1)
                column_point = np.asarray([
                    np.interp(float(v), meridian_v, meridian_poly[:, dim]) for dim in range(2)
                ], np.float64)
                column_t.append(float(column_point @ normal))
            fitted, row_diag = _fit_surface_latitude(
                *fit_args, defer_edge_construction=True,
                sample_parameters=params, column_parameters=us,
                column_normal_coordinates=np.asarray(column_t, np.float64),
            )
        else:
            fitted, row_diag = _fit_surface_latitude(*fit_args)
        raw_source_poly = np.asarray(selected_latitudes[row].get("polyline", []), np.float32).reshape(-1, 2)
        if len(raw_source_poly):
            row_diag["raw_source_endpoints_xy"] = _latitude_source_endpoints(raw_source_poly, normal)
        edge_gap = max(0.25, float(stroke) * 0.25)
        if whole_line_mode:
            latitude_repair_rows.append(row_diag)
            if fitted is None:
                row_diag["core_fit_failure"] = row_diag.get("reason")
                row_diag["whole_line_row_status"] = "candidate_failed"
                row_diag["whole_line_failure"] = "whole_line_core_fit_failed"
            else:
                fitted.update({"id": f"surface-w{row:03d}", "order_coord": float(v), "source_track": row})
                latitude_tracks[-1] = fitted
                row_diag["whole_line_row_status"] = "reference_ready_edges_pending"
            continue
        if fitted is not None:
            left_edge_poly = np.asarray(meridian_tracks[0]["polyline"], np.float32)
            right_edge_poly = np.asarray(meridian_tracks[-1]["polyline"], np.float32)
            previous_left = np.asarray(latitude_tracks[row - 1]["polyline"], np.float32)[0]
            previous_right = np.asarray(latitude_tracks[row - 1]["polyline"], np.float32)[-1]
            next_left = np.asarray(surface_map(float(us[0]) if single_handoff_mode else 0.0, float(vs[row + 1])), np.float32)
            next_right = np.asarray(surface_map(float(us[-1]) if single_handoff_mode else 1.0, float(vs[row + 1])), np.float32)
            left_previous_arc, left_candidate_arc, left_next_arc = (
                _closest_arc(left_edge_poly, point)[0] for point in (previous_left, np.asarray(fitted["polyline"], np.float32)[0], next_left)
            )
            right_previous_arc, right_candidate_arc, right_next_arc = (
                _closest_arc(right_edge_poly, point)[0] for point in (previous_right, np.asarray(fitted["polyline"], np.float32)[-1], next_right)
            )
            force_left = left_candidate_arc <= left_previous_arc + edge_gap or left_candidate_arc >= left_next_arc - edge_gap
            force_right = right_candidate_arc <= right_previous_arc + edge_gap or right_candidate_arc >= right_next_arc - edge_gap
            if latitude_edge_revision != "single-handoff-v2" and force_left:
                ok = _clamp_inferred_edge_to_order(fitted, row_diag, "left", left_edge_poly, left_previous_arc + edge_gap, left_next_arc - edge_gap)
                if not ok:
                    fitted = None
            if latitude_edge_revision != "single-handoff-v2" and force_right and fitted is not None:
                ok = _clamp_inferred_edge_to_order(fitted, row_diag, "right", right_edge_poly, right_previous_arc + edge_gap, right_next_arc - edge_gap)
                if not ok:
                    fitted = None
            row_diag["left_order_candidate_arc_px"] = float(left_candidate_arc) if force_left else None
            row_diag["right_order_candidate_arc_px"] = float(right_candidate_arc) if force_right else None
            if fitted is not None:
                final_poly = np.asarray(fitted["polyline"], np.float32)
                row_diag["left_order_final_arc_px"] = _closest_arc(left_edge_poly, final_poly[0])[0]
                row_diag["right_order_final_arc_px"] = _closest_arc(right_edge_poly, final_poly[-1])[0]
                row_diag["left_extension_px"] = float(np.linalg.norm(final_poly[0] - np.asarray(fitted["edge_extension_polylines"]["left"], np.float32)[-1])) if fitted["edge_extension_polylines"]["left"] else row_diag["left_extension_px"]
                row_diag["right_extension_px"] = float(np.linalg.norm(final_poly[-1] - np.asarray(fitted["edge_extension_polylines"]["right"], np.float32)[0])) if fitted["edge_extension_polylines"]["right"] else row_diag["right_extension_px"]
                row_diag["inferred_segments"] = fitted.get("inferred_edge_segments", [])
            else:
                row_diag.update({"ok": False, "reason": "latitude_edge_order_conflict"})
        latitude_repair_rows.append(row_diag)
        if fitted is None:
            failed = {
                "status": "failed", "reason": "surface_latitude_repair_failed",
                "n_rows": rows, "n_cols": cols,
                "latitude_repair": {"ok": False, "failed_row": row, "rows": latitude_repair_rows},
            }
            empty = np.zeros_like(target)
            return failed, {"ok": False, "reason": "surface_latitude_repair_failed", "latitude_repair": failed["latitude_repair"]}, {
                "evidence": evidence, "target_mask": target, "covered_mask": empty,
                "stroke_width_px": stroke, "latitude_repair_rows": latitude_repair_rows,
            }
        fitted.update({"id": f"surface-w{row:03d}", "order_coord": float(v), "source_track": row})
        latitude_tracks[-1] = fitted

    single_handoff = None
    whole_line_trend = None
    if latitude_edge_revision == "single-handoff-v2":
        single_handoff = _construct_single_handoff_latitudes(
            latitude_tracks, meridian_tracks,
            list(extracted.get("tracks", {}).get("latitude", [])),
            latitude_repair_rows, us, vs, latitude_mask, stroke, normal,
        )
        if not single_handoff.get("ok"):
            total_s = time.perf_counter() - stage3_started
            handoff_times = single_handoff.get("timings_s", {})
            accounted_s = sum(float(value) for key, value in handoff_times.items() if key != "total_s")
            stage3_timings = {
                **handoff_times,
                "boundary_parameterization_s": 0.0,
                "pre_handoff_surface_preparation_s": max(0.0, total_s - accounted_s),
                "final_intersection_and_cell_checks_s": 0.0,
                "total_s": total_s,
            }
            failed = {
                "status": "failed", "reason": "surface_single_handoff_failed",
                "n_rows": rows, "n_cols": cols,
                "meridians": meridian_tracks, "latitudes": latitude_tracks,
                "single_handoff": single_handoff,
            }
            return failed, {
                "ok": False, "reason": failed["reason"],
                "single_handoff": single_handoff,
                "stage3_timings_s": stage3_timings,
                "latitude_repair": {"ok": True, "rows": latitude_repair_rows},
            }, {
                "evidence": evidence, "target_mask": target,
                "covered_mask": np.zeros_like(target), "stroke_width_px": stroke,
                "latitude_repair_rows": latitude_repair_rows,
            }
    elif whole_line_mode:
        whole_line_trend = _construct_whole_line_trend_latitudes_v3(
            latitude_tracks, meridian_tracks,
            list(extracted.get("tracks", {}).get("latitude", [])),
            latitude_repair_rows, us, vs, stroke, axis, normal, latitude_mask,
            protected_chart,
            incomplete_latitude_policy=incomplete_latitude_policy,
            edge_construction_revision=edge_construction_revision,
        )
        whole_line_trend["path_recovery_revision"] = path_recovery_revision
        whole_line_trend["handoff_consistency_revision"] = HANDOFF_CONSISTENCY_REVISION
        whole_line_trend["edge_construction_revision"] = edge_construction_revision
        removed_rows = [item["row"] for item in whole_line_trend.get("removed_incomplete_rows", [])]
        if removed_rows:
            compact = _compact_latitude_rows(latitude_tracks, vs, latitude_repair_rows, removed_rows)
            retained_original_rows = compact["kept_rows"]
            source_to_row = compact["row_mapping"]
            latitude_tracks = compact["latitudes"]
            vs = compact["parameter_v"]
            latitude_repair_rows = compact["row_diagnostics"]
            selected_latitudes = [selected_latitudes[row] for row in retained_original_rows]
            row_s = row_s[retained_original_rows]
            anchor_points_by_node = {
                (source_to_row[row], col): point for (row, col), point in anchor_points_by_node.items()
                if row in source_to_row
            }
            protected_intersection_by_node = {
                (source_to_row[row], col): hit for (row, col), hit in protected_intersection_by_node.items()
                if row in source_to_row
            }
            anchor_nodes = [(source_to_row[row], col, delta) for row, col, delta in anchor_nodes
                            if row in source_to_row]
            rows = len(vs)
        for record in whole_line_trend.get("rows", []):
            record["surface_row"] = source_to_row.get(int(record["row"]))
        whole_line_trend["source_to_surface_row"] = {str(key): value for key, value in source_to_row.items()}

    parameterization_started = time.perf_counter()
    boundary_parameterization = _parameterize_surface_boundaries(
        meridian_tracks, latitude_tracks, latitude_repair_rows, us, vs, latitude_mask, stroke, normal,
        revision=boundary_revision, latitude_edge_revision=latitude_edge_revision,
        source_latitudes=list(extracted.get("tracks", {}).get("latitude", [])),
    )
    parameterization_elapsed = time.perf_counter() - parameterization_started
    boundary_parameterization["elapsed_s"] = parameterization_elapsed
    if not boundary_parameterization.get("ok"):
        total_s = time.perf_counter() - stage3_started
        handoff_times = (whole_line_trend or single_handoff or {}).get("timings_s", {})
        accounted_s = (sum(float(value) for key, value in handoff_times.items() if key != "total_s") +
                       parameterization_elapsed)
        stage3_timings = {
            **handoff_times,
            "boundary_parameterization_s": parameterization_elapsed,
            "pre_handoff_surface_preparation_s": max(0.0, total_s - accounted_s),
            "final_intersection_and_cell_checks_s": 0.0,
            "total_s": total_s,
        }
        failed = {
            "status": "candidate_review" if whole_line_mode else "failed",
            "reason": "surface_boundary_parameterization_failed",
            "geometry_revision": boundary_revision,
            "latitude_edge_revision": latitude_edge_revision,
            "edge_construction_revision": edge_construction_revision,
            "n_rows": rows, "n_cols": cols,
            "parameter_u": us.tolist(), "parameter_v": vs.tolist(),
            "meridians": meridian_tracks, "latitudes": latitude_tracks,
            "whole_line_trend": whole_line_trend,
            "boundary_parameterization": boundary_parameterization,
        }
        return failed, {
            "ok": False, "reason": failed["reason"],
            "boundary_parameterization": boundary_parameterization,
            "latitude_repair": {"ok": False, "rows": latitude_repair_rows},
            "single_handoff": single_handoff,
            "whole_line_trend": whole_line_trend,
            "stage3_timings_s": stage3_timings,
        }, {
            "evidence": evidence, "target_mask": target,
            "covered_mask": np.zeros_like(target), "stroke_width_px": stroke,
            "latitude_repair_rows": latitude_repair_rows,
            "whole_line_trend": whole_line_trend,
        }

    final_checks_started = time.perf_counter()

    def stage3_timing_snapshot() -> dict[str, float]:
        total = time.perf_counter() - stage3_started
        final_checks = time.perf_counter() - final_checks_started
        handoff_times = (whole_line_trend or single_handoff or {}).get("timings_s", {})
        leaf_total = sum(float(value) for key, value in handoff_times.items() if key != "total_s")
        accounted = leaf_total + parameterization_elapsed + final_checks
        return {
            **handoff_times,
            "boundary_parameterization_s": float(parameterization_elapsed),
            "final_intersection_and_cell_checks_s": max(0.0, float(final_checks)),
            "pre_handoff_surface_preparation_s": max(0.0, total - accounted),
            "total_s": float(total),
        }

    intersections = []
    quads = []
    cell_mask = np.ones((rows - 1, cols - 1), bool)
    areas = []
    anchor_keys = {(r, c) for r, c, _ in anchor_nodes}
    intersection_grid: dict[tuple[int, int], dict[str, Any]] = {}
    boundary_rows = {
        side: {int(item["row"]): item for item in boundary_parameterization.get("sides", {}).get(side, {}).get("rows", [])}
        for side in ("left", "right")
    }
    local_recovery_by_surface_row: dict[int, list[float]] = {}
    if whole_line_mode and whole_line_trend is not None:
        for row_record in whole_line_trend.get("rows", []):
            recovery = row_record.get("local_path_recovery", {})
            patch_record = recovery.get("patch", {})
            surface_row = row_record.get("surface_row", row_record.get("row"))
            if (recovery.get("patch_applied_to_preview") and patch_record.get("ok") and
                    isinstance(surface_row, int) and patch_record.get("u_range")):
                local_recovery_by_surface_row[int(surface_row)] = [
                    float(value) for value in patch_record["u_range"]
                ]
    for row, v in enumerate(vs):
        lat_poly = np.asarray(latitude_tracks[row]["polyline"], np.float32)
        for col, u in enumerate(us):
            mer_poly = np.asarray(meridian_tracks[col]["polyline"], np.float32)
            boundary_resolution = None
            edge_intersection_candidates = None
            # A supported contour handoff can move a latitude endpoint. Use
            # that final curve point instead of a stale pre-handoff crossing.
            if row == 0:
                xy = mer_poly[0]
                boundary_resolution = "top_boundary_endpoint"
            elif row == rows - 1:
                xy = mer_poly[-1]
                boundary_resolution = "bottom_boundary_endpoint"
            elif col == 0:
                xy = lat_poly[0]
                boundary_resolution = "left_boundary_handoff"
            elif col == cols - 1:
                xy = lat_poly[-1]
                boundary_resolution = "right_boundary_handoff"
            elif whole_line_mode and (row, col) in protected_intersection_by_node:
                local_range = local_recovery_by_surface_row.get(row)
                local_intersection_changed = bool(
                    local_range and local_range[0] - 1e-9 <= float(u) <= local_range[1] + 1e-9
                )
                if col in {1, cols - 2} or local_intersection_changed:
                    edge_intersection_candidates = _resolve_final_edge_intersection(lat_poly, mer_poly)
                    if edge_intersection_candidates.get("ok"):
                        xy = np.asarray(edge_intersection_candidates["xy"], np.float32)
                        boundary_resolution = ("recomputed_local_recovery_intersection"
                                               if local_intersection_changed else
                                               "recomputed_mutable_edge_intersection")
                    else:
                        xy = None
                        boundary_resolution = ("recomputed_local_recovery_intersection"
                                               if local_intersection_changed else
                                               "recomputed_mutable_edge_intersection")
                else:
                    xy = np.asarray(protected_intersection_by_node[(row, col)]["xy"], np.float32)
                    boundary_resolution = "frozen_v2_middle_intersection"
            elif (row, col) in anchor_points_by_node:
                xy = anchor_points_by_node[(row, col)]
            else:
                candidates = _polyline_intersections(lat_poly, mer_poly)
                if candidates:
                    xy = min(candidates, key=lambda item: float(np.linalg.norm(item["xy"] - surface_map(float(u), float(v)))))["xy"]
                else:
                    xy = None
                if xy is None:
                    crossing_reason = (edge_intersection_candidates.get("reason")
                                       if boundary_resolution in {"recomputed_mutable_edge_intersection",
                                                                 "recomputed_local_recovery_intersection"} else
                                       "latitude_meridian_intersection_missing")
                    failed = {"row": row, "col": col, "reason": crossing_reason,
                              "candidate_count": (edge_intersection_candidates.get("candidate_count")
                                                  if edge_intersection_candidates is not None else None),
                              "previous_frozen_xy": (protected_intersection_by_node.get((row, col), {}).get("xy")
                                                      if boundary_resolution in {"recomputed_mutable_edge_intersection",
                                                                                "recomputed_local_recovery_intersection"} else None)}
                    failed_chart = {
                        "status": "failed", "reason": "surface_latitude_intersection_failed",
                        "intersection_failure": failed, "geometry_revision": boundary_revision,
                        "latitude_edge_revision": latitude_edge_revision,
                        "edge_construction_revision": edge_construction_revision,
                        "n_rows": rows, "n_cols": cols,
                        "parameter_u": us.tolist(), "parameter_v": vs.tolist(),
                        "meridians": meridian_tracks, "latitudes": latitude_tracks,
                        "whole_line_trend": whole_line_trend,
                        "boundary_parameterization": boundary_parameterization,
                    }
                    failed_diag = {
                        "ok": False, "reason": "surface_latitude_intersection_failed",
                        "intersection_failure": failed,
                        "latitude_repair": {"ok": False, "rows": latitude_repair_rows},
                        "whole_line_trend": whole_line_trend,
                        "boundary_parameterization": boundary_parameterization,
                        "stage3_timings_s": stage3_timing_snapshot(),
                    }
                    return failed_chart, failed_diag, {
                        "evidence": evidence, "target_mask": target,
                        "covered_mask": np.zeros_like(target), "stroke_width_px": stroke,
                        "latitude_repair_rows": latitude_repair_rows,
                        "whole_line_trend": whole_line_trend,
                    }
            s_mer, d_mer, _ = _closest_arc(mer_poly, xy)
            s_weft, d_weft, _ = _closest_arc(lat_poly, xy)
            protected_middle_node = boundary_resolution == "frozen_v2_middle_intersection"
            recomputed_intersection = boundary_resolution in {
                "recomputed_mutable_edge_intersection", "recomputed_local_recovery_intersection"
            }
            intersection_tolerance = (0.001 if recomputed_intersection
                                      else max(1.0, stroke * 0.75))
            if not protected_middle_node and max(d_mer, d_weft) > intersection_tolerance:
                failed = {"row": row, "col": col, "reason": "latitude_meridian_intersection_inconsistent", "meridian_distance_px": d_mer, "latitude_distance_px": d_weft}
                failed_chart = {
                    "status": "failed", "reason": "surface_latitude_intersection_failed",
                    "intersection_failure": failed, "geometry_revision": boundary_revision,
                    "latitude_edge_revision": latitude_edge_revision,
                    "edge_construction_revision": edge_construction_revision,
                    "n_rows": rows, "n_cols": cols,
                    "parameter_u": us.tolist(), "parameter_v": vs.tolist(),
                    "meridians": meridian_tracks, "latitudes": latitude_tracks,
                    "whole_line_trend": whole_line_trend,
                    "boundary_parameterization": boundary_parameterization,
                }
                failed_diag = {
                    "ok": False, "reason": "surface_latitude_intersection_failed",
                    "intersection_failure": failed,
                    "latitude_repair": {"ok": False, "rows": latitude_repair_rows},
                    "whole_line_trend": whole_line_trend,
                    "boundary_parameterization": boundary_parameterization,
                    "stage3_timings_s": stage3_timing_snapshot(),
                }
                return failed_chart, failed_diag, {
                    "evidence": evidence, "target_mask": target,
                    "covered_mask": np.zeros_like(target), "stroke_width_px": stroke,
                    "latitude_repair_rows": latitude_repair_rows,
                    "whole_line_trend": whole_line_trend,
                }
            boundary_record = boundary_rows.get("left" if col == 0 else "right", {}).get(row) if boundary_resolution in {"left_boundary_handoff", "right_boundary_handoff"} else None
            state = ("inferred" if recomputed_intersection else
                     str(protected_intersection_by_node[(row, col)].get("state", "inferred"))
                     if whole_line_mode and (row, col) in protected_intersection_by_node else
                     ("observed" if (row, col) in anchor_keys else "inferred"))
            if boundary_record is not None:
                state = "observed" if boundary_record.get("tier") == "observed_endpoint" else "inferred"
            hit = {
                "meridian": col, "latitude": row,
                "meridian_id": meridian_tracks[col]["id"], "latitude_id": latitude_tracks[row]["id"],
                "xy": np.asarray(xy, np.float32).tolist(), "s_mer": float(s_mer), "s_weft": float(s_weft),
                "state": state,
            }
            if boundary_resolution is not None:
                hit["boundary_resolution"] = boundary_resolution
            if protected_middle_node:
                hit["protected_v2_curve_residuals_px"] = {
                    "meridian": float(d_mer), "latitude": float(d_weft),
                    "source": "unchanged_validated_v2_intersection_and_tracks",
                }
            elif recomputed_intersection:
                previous = protected_intersection_by_node[(row, col)]
                previous_xy = np.asarray(previous["xy"], np.float64)
                hit["superseded_v2_intersection"] = {
                    "xy": previous_xy.tolist(),
                    "move_px": float(np.linalg.norm(np.asarray(xy, np.float64) - previous_xy)),
                }
                hit["intersection_source"] = "unique_intersection_of_final_latitude_and_fixed_meridian"
                hit["intersection_tolerance_px"] = 0.001
                hit["recomputed_for_local_path_recovery"] = (
                    boundary_resolution == "recomputed_local_recovery_intersection"
                )
            if boundary_record is not None:
                hit["boundary_evidence_tier"] = boundary_record.get("tier", "unverified")
                prior_anchor = anchor_points_by_node.get((row, col))
                hit["superseded_anchor_xy"] = np.asarray(prior_anchor, np.float32).tolist() if prior_anchor is not None else None
            intersections.append(hit)
            intersection_grid[(row, col)] = hit
    for row in range(rows - 1):
        for col in range(cols - 1):
            points = np.asarray([
                intersection_grid[(row, col)]["xy"], intersection_grid[(row, col + 1)]["xy"],
                intersection_grid[(row + 1, col + 1)]["xy"], intersection_grid[(row + 1, col)]["xy"],
            ], np.float32)
            area = float(0.5 * np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1)))
            areas.append(area)
            if abs(area) < 3 or np.sign(area) == 0:
                cell_mask[row, col] = False
            quads.append({"row": row, "col": col, "ok": bool(cell_mask[row, col]), "reason": None if cell_mask[row, col] else "degenerate_surface_cell", "area": area, "inferred_nodes": [True] * 4})
    area_values = np.asarray(areas, np.float32)
    signs = np.sign(area_values)
    nonzero_signs = signs[np.abs(area_values) >= 3]
    overall_sign = 1 if len(nonzero_signs) and np.count_nonzero(nonzero_signs > 0) >= np.count_nonzero(nonzero_signs < 0) else -1
    if len(nonzero_signs) and np.any(nonzero_signs != overall_sign):
        for idx, area in enumerate(areas):
            if abs(area) >= 3 and np.sign(area) != overall_sign:
                r, c = divmod(idx, cols - 1)
                cell_mask[r, c] = False
                quads[idx].update({"ok": False, "reason": "surface_order_or_fold"})
    components = []
    if np.all(cell_mask):
        cells = [[r, c] for r in range(rows - 1) for c in range(cols - 1)]
        components = [{"id": 0, "cell_count": len(cells), "cells": cells}]
    chart = {
        "status": "validated" if np.all(cell_mask) else "failed",
        "geometry_revision": boundary_revision,
        "latitude_edge_revision": latitude_edge_revision,
        "edge_construction_revision": edge_construction_revision,
        "path_recovery_revision": path_recovery_revision,
        "handoff_consistency_revision": HANDOFF_CONSISTENCY_REVISION if whole_line_mode else None,
        "reason": None if np.all(cell_mask) else "surface_cell_order_or_fold",
        "row_range": [0, rows - 1], "col_range": [0, cols - 1], "n_rows": rows, "n_cols": cols,
        "parameter_u": us.tolist(), "parameter_v": vs.tolist(),
        "surface_u": us.astype(float).tolist(), "surface_v": vs.astype(float).tolist(),
        "axis": axis.tolist(), "normal": normal.tolist(), "axis_range": [float(s_top), float(s_bottom)],
        "source_to_surface_column": {str(key): int(value) for key, value in source_to_col.items()},
        "source_to_surface_row": {str(key): int(value) for key, value in source_to_row.items()},
        "incomplete_latitude_policy": incomplete_latitude_policy,
        "removed_incomplete_latitudes": (whole_line_trend or {}).get("removed_incomplete_rows", []),
        "n_cells": int(cell_mask.sum()), "valid_cell_count": int(cell_mask.sum()), "source_valid_cell_count": int(cell_mask.sum()),
        "selected_cell_count": int(cell_mask.sum()), "selected_component_id": 0, "cell_mask": cell_mask,
        "components": components, "meridians": meridian_tracks, "latitudes": latitude_tracks,
        "boundary_parameterization": boundary_parameterization,
        "single_handoff": single_handoff,
        "whole_line_trend": whole_line_trend,
        "intersections": intersections, "pair_status": [], "cell_status": quads,
        "inferred_intersection_count": int(sum(hit["state"] == "inferred" for hit in intersections)),
        "orientation_sign": int(overall_sign) if len(nonzero_signs) else 0,
        "quality": {"surface": "experimental", "anchor_count": len(anchor_nodes)},
    }

    for col in range(cols):
        meridian_order = [intersection_grid[(row, col)]["s_mer"] for row in range(rows)]
        if np.any(np.diff(meridian_order) <= max(0.1, stroke * 0.1)):
            failed = {"col": col, "reason": "latitude_order_conflict_on_fixed_meridian", "s_mer_by_row": [round(float(value), 2) for value in meridian_order]}
            failed_chart = {
                **chart, "status": "failed", "reason": "surface_latitude_order_conflict",
                "order_failure": failed,
            }
            failed_diag = {
                "ok": False, "reason": "surface_latitude_order_conflict", "order_failure": failed,
                "latitude_repair": {"ok": False, "rows": latitude_repair_rows},
                "whole_line_trend": whole_line_trend,
                "boundary_parameterization": boundary_parameterization,
                "stage3_timings_s": stage3_timing_snapshot(),
            }
            return failed_chart, failed_diag, {
                "evidence": evidence, "target_mask": target,
                "covered_mask": np.zeros_like(target), "stroke_width_px": stroke,
                "latitude_repair_rows": latitude_repair_rows,
                "whole_line_trend": whole_line_trend,
            }
    for row in range(rows):
        weft_order = [intersection_grid[(row, col)]["s_weft"] for col in range(cols)]
        if np.any(np.diff(weft_order) <= 0.1):
            failed = {"row": row, "original_row": retained_original_rows[row],
                      "reason": "meridian_order_conflict_on_latitude"}
            failed_chart = {
                **chart, "status": "failed", "reason": "surface_latitude_order_conflict",
                "order_failure": failed,
            }
            failed_diag = {
                "ok": False, "reason": "surface_latitude_order_conflict", "order_failure": failed,
                "latitude_repair": {"ok": False, "rows": latitude_repair_rows},
                "whole_line_trend": whole_line_trend,
                "boundary_parameterization": boundary_parameterization,
                "stage3_timings_s": stage3_timing_snapshot(),
            }
            return failed_chart, failed_diag, {
                "evidence": evidence, "target_mask": target,
                "covered_mask": np.zeros_like(target), "stroke_width_px": stroke,
                "latitude_repair_rows": latitude_repair_rows,
                "whole_line_trend": whole_line_trend,
            }

    # Rasterize every Dense cell perimeter from the fixed meridians and repaired latitudes.
    covered = np.zeros_like(target)
    for row in range(rows - 1):
        for col in range(cols - 1):
            h00, h10 = intersection_grid[(row, col)], intersection_grid[(row, col + 1)]
            h11, h01 = intersection_grid[(row + 1, col + 1)], intersection_grid[(row + 1, col)]
            top_poly = np.asarray(latitude_tracks[row]["polyline"], np.float32)
            right_poly = np.asarray(meridian_tracks[col + 1]["polyline"], np.float32)
            bottom_poly = np.asarray(latitude_tracks[row + 1]["polyline"], np.float32)
            left_poly = np.asarray(meridian_tracks[col]["polyline"], np.float32)
            top_count = _arc_interval_sample_count(h00["s_weft"], h10["s_weft"])
            right_count = _arc_interval_sample_count(h10["s_mer"], h11["s_mer"])
            bottom_count = _arc_interval_sample_count(h11["s_weft"], h01["s_weft"])
            left_count = _arc_interval_sample_count(h01["s_mer"], h00["s_mer"])
            top = _sample_arc_interval(top_poly, h00["s_weft"], h10["s_weft"], top_count)
            right = _sample_arc_interval(right_poly, h10["s_mer"], h11["s_mer"], right_count)
            bottom = _sample_arc_interval(bottom_poly, h11["s_weft"], h01["s_weft"], bottom_count)
            left = _sample_arc_interval(left_poly, h01["s_mer"], h00["s_mer"], left_count)
            border = np.concatenate((top, right[1:], bottom[1:], left[1:-1])).round().astype(np.int32)
            cv2.fillPoly(covered, [border], 1)
    uncovered = (target > 0) & (covered == 0)
    target_interior = cv2.distanceTransform(target.astype(np.uint8), cv2.DIST_L2, 3) > stroke
    interior_uncovered = uncovered & target_interior
    target_outline = cv2.morphologyEx(target, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    covered_outline = cv2.morphologyEx(covered, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    to_covered = cv2.distanceTransform((~covered_outline).astype(np.uint8), cv2.DIST_L2, 3)
    to_target = cv2.distanceTransform((~target_outline).astype(np.uint8), cv2.DIST_L2, 3)
    boundary_distances = np.concatenate([to_covered[target_outline], to_target[covered_outline]])
    boundary_p95 = float(np.percentile(boundary_distances, 95)) if boundary_distances.size else float("inf")
    boundary_max = float(np.max(boundary_distances)) if boundary_distances.size else float("inf")
    boundary_error_max_locations = []
    target_boundary_values = to_covered[target_outline]
    if target_boundary_values.size:
        target_boundary_coords = np.argwhere(target_outline)
        index = int(np.argmax(target_boundary_values))
        yx = target_boundary_coords[index]
        boundary_error_max_locations.append({
            "source": "target_boundary_missing_from_covered_mesh",
            "xy": [int(yx[1]), int(yx[0])],
            "distance_px": float(target_boundary_values[index]),
        })
    covered_boundary_values = to_target[covered_outline]
    if covered_boundary_values.size:
        covered_boundary_coords = np.argwhere(covered_outline)
        index = int(np.argmax(covered_boundary_values))
        yx = covered_boundary_coords[index]
        boundary_error_max_locations.append({
            "source": "covered_mesh_extends_beyond_target_boundary",
            "xy": [int(yx[1]), int(yx[0])],
            "distance_px": float(covered_boundary_values[index]),
        })
    target_area = int(target.sum())
    uncovered_ratio = float(uncovered.sum() / max(target_area, 1))
    meridian_max_displacement = max((
        float(np.max(np.linalg.norm(np.asarray(track["polyline"], np.float32) - baseline, axis=1)))
        if np.asarray(track["polyline"], np.float32).shape == baseline.shape else float("inf")
        for track, baseline in zip(meridian_tracks, fixed_meridian_polylines)
    ), default=0.0)
    locally_rebuilt_nodes = {
        (row, col)
        for row, u_range in local_recovery_by_surface_row.items()
        for col, u_value in enumerate(us)
        if float(u_range[0]) - 1e-9 <= float(u_value) <= float(u_range[1]) + 1e-9
    }
    anchor_max_displacement = max((
        float(np.linalg.norm(np.asarray(intersection_grid[key]["xy"], np.float32) - point))
        for key, point in anchor_points_by_node.items()
        if ((not whole_line_mode or (1 < int(key[1]) < cols - 2)) and key not in locally_rebuilt_nodes)
    ), default=0.0)
    local_recovery_anchor_displacements = [
        float(np.linalg.norm(np.asarray(intersection_grid[key]["xy"], np.float32) - point))
        for key, point in anchor_points_by_node.items() if key in locally_rebuilt_nodes
    ]
    tangent_continuity_max = max((
        float(item["tangent_continuity_max_deg"]) for item in latitude_repair_rows
        if item.get("tangent_continuity_max_deg") is not None
    ), default=0.0)
    reasons = []
    if not np.all(cell_mask):
        reasons.append("surface_cell_order_or_fold")
    if meridian_max_displacement > 1e-4:
        reasons.append("surface_fixed_meridian_moved")
    if anchor_max_displacement > 1e-4:
        reasons.append("surface_reliable_anchor_moved")
    if tangent_continuity_max > 12.0:
        reasons.append("surface_latitude_tangent_discontinuity")
    if int(interior_uncovered.sum()) > 0:
        reasons.append("target_surface_has_uncovered_pixels")
    if boundary_p95 > stroke:
        reasons.append("surface_boundary_p95_exceeds_local_stroke")
    if boundary_max > stroke * 2:
        reasons.append("surface_boundary_max_exceeds_two_strokes")
    geometry_safe = not reasons
    long_unverified_rows = []
    if whole_line_mode and whole_line_trend is not None:
        if incomplete_latitude_policy in POST_FIT_EXTERIOR_POLICIES:
            for item in whole_line_trend.get("rows", []):
                if item.get("status") == "confirmed_deleted":
                    continue
                completeness = item.get("post_fit_completeness", {})
                external = completeness.get("external_missing_length_px_by_side", {})
                for side in ("left", "right"):
                    length = float(external.get(side, 0.0))
                    handoff = item.get("handoff_records", {}).get(side, {})
                    if (length > 6.0 * float(stroke) or
                            handoff.get("tier") in {"long_extrapolation_unverified",
                                                     "long_missing_support_unverified"} and
                            item.get("status") != "applied"):
                        long_unverified_rows.append({
                            "row": int(item.get("row", -1)), "side": side,
                            "unverified_length_px": length,
                            "reason": item.get("reason") or handoff.get("reason"),
                            "row_status": item.get("status"),
                        })
        else:
            long_unverified_rows = [
                {"row": int(item.get("row", -1)), "side": side,
                 "unverified_length_px": float(handoff.get("unverified_length_px", 0.0))}
                for item in whole_line_trend.get("rows", [])
                if item.get("status") != "removed_incomplete"
                for side, handoff in item.get("handoff_records", {}).items()
                if handoff.get("tier") == "long_extrapolation_unverified"
            ]
        if not whole_line_trend.get("ok"):
            reasons.append("whole_line_rows_not_fully_applied")
        if long_unverified_rows:
            reasons.append("whole_line_long_extrapolation_requires_review")
        if geometry_safe and (not whole_line_trend.get("ok") or long_unverified_rows):
            chart["status"] = "candidate_review"
            chart["reason"] = "whole_line_candidate_requires_review"
    diag = {
        "ok": not reasons, "reason": None if not reasons else reasons[0], "rejection_reasons": reasons,
        "geometry_safe": geometry_safe,
        "selected_latitude_last_index": last_row, "selected_latitude_count": len(selected_latitudes),
        "source_meridian_count": len(meridians), "surface_column_count": cols, "surface_row_count": rows,
        "source_meridian_positions": [round(float(value), 5) if math.isfinite(value) else None for value in meridian_u],
        "meridian_spacing_audit": meridian_spacing_audit,
        "source_meridian_ids": [str(track.get("id", index)) for index, track in enumerate(meridians)],
        "source_to_surface_column": {str(key): int(value) for key, value in source_to_col.items()},
        "source_to_surface_row": {str(key): int(value) for key, value in source_to_row.items()},
        "incomplete_latitude_policy": incomplete_latitude_policy,
        "handoff_consistency_revision": HANDOFF_CONSISTENCY_REVISION if whole_line_mode else None,
        "removed_incomplete_latitudes": (whole_line_trend or {}).get("removed_incomplete_rows", []),
        "surface_column_positions": [round(float(value), 5) for value in us],
        "reliable_anchor_count": len(anchor_nodes), "inferred_node_count": int(len(intersections) - len(anchor_nodes)),
        "locally_rebuilt_anchor_count": int(len(local_recovery_anchor_displacements)),
        "locally_rebuilt_anchor_max_displacement_px": float(max(local_recovery_anchor_displacements, default=0.0)),
        "excluded_edge_anchor_count": excluded_edge_anchors,
        "target_pixels": target_area, "uncovered_pixels": int(uncovered.sum()), "uncovered_ratio": uncovered_ratio,
        "interior_uncovered_pixels": int(interior_uncovered.sum()), "boundary_tolerance_px": stroke,
        "stroke_width_px": stroke, "boundary_error_p95_px": boundary_p95, "boundary_error_max_px": boundary_max,
        "boundary_error_max_locations": boundary_error_max_locations,
        "component_count": len(components), "all_cells_ordered": bool(np.all(cell_mask)),
        "latitude_repair": {
            "ok": geometry_safe, "method": "whole_line_sparse_bspline_controlled_curvature_hermite" if whole_line_mode else "image_supported_pchip_with_tangent_edges",
            "rows": latitude_repair_rows,
            "meridian_max_displacement_px": meridian_max_displacement,
            "anchor_max_displacement_px": anchor_max_displacement,
            "latitude_order_ok": bool(np.all(cell_mask)),
            "tangent_continuity_tolerance_deg": 12.0,
            "tangent_continuity_max_deg": tangent_continuity_max,
            "tangent_continuity_ok": tangent_continuity_max <= 12.0,
            "edge_tangent_delta_max_deg": max((
                float(value) for item in latitude_repair_rows
                for value in (item.get("left_tangent_delta_deg"), item.get("right_tangent_delta_deg"))
                if value is not None
            ), default=None),
            "inferred_edge_segment_count": int(sum(len(item.get("inferred_segments", [])) for item in latitude_repair_rows)),
        },
        "boundary_parameterization": boundary_parameterization,
    }
    if whole_line_mode:
        diag["whole_line_trend"] = whole_line_trend
        diag["whole_line_trend_acceptance"] = {
            "reference_established": bool(whole_line_trend and any(
                item.get("reference") for item in whole_line_trend.get("rows", [])
            )),
            "all_rows_applied": bool(whole_line_trend and whole_line_trend.get("ok")),
            "geometry_safe": geometry_safe,
            "long_extrapolation_requires_manual_review": bool(long_unverified_rows),
            "long_extrapolation_rows": long_unverified_rows,
            "post_fit_deletion_policy": incomplete_latitude_policy,
            "confirmed_deleted_rows": (whole_line_trend or {}).get("removed_incomplete_rows", []),
            "unresolved_completeness_rows": long_unverified_rows,
            "manual_visual_acceptance": False,
        }
        chart["status"] = "candidate_review"
        chart["reason"] = diag["reason"] or "manual_visual_acceptance_pending"
    final_checks_elapsed = time.perf_counter() - final_checks_started
    total_s = time.perf_counter() - stage3_started
    handoff_times = (whole_line_trend or single_handoff or {}).get("timings_s", {})
    accounted_s = (sum(float(value) for key, value in handoff_times.items() if key != "total_s") +
                   parameterization_elapsed + final_checks_elapsed)
    diag["stage3_timings_s"] = {
        **handoff_times,
        "boundary_parameterization_s": parameterization_elapsed,
        "final_intersection_and_cell_checks_s": final_checks_elapsed,
        "pre_handoff_surface_preparation_s": max(0.0, total_s - accounted_s),
        "total_s": total_s,
    }
    anchor_points_used = []
    anchor_fitted = []
    for hit in anchor_hits:
        source_col = int(hit.get("meridian", -1))
        source_row = int(hit.get("latitude", -1))
        if source_col not in source_to_col or source_row not in source_to_row:
            continue
        anchor_points_used.append(hit["xy"])
        anchor_fitted.append(surface_map(float(us[source_to_col[source_col]]), float(vs[source_to_row[source_row]])))
    rendered = {
        "evidence": evidence.astype(np.uint8), "target_mask": target.astype(np.uint8), "covered_mask": covered.astype(np.uint8),
        "uncovered_mask": uncovered.astype(np.uint8), "interior_uncovered_mask": interior_uncovered.astype(np.uint8), "boundary": np.asarray([surface_map(float(u), 0.0) for u in np.linspace(0, 1, 100)] + [surface_map(1.0, float(v)) for v in np.linspace(0, 1, 100)[1:]] + [surface_map(float(u), 1.0) for u in np.linspace(1, 0, 100)[1:]] + [surface_map(0.0, float(v)) for v in np.linspace(1, 0, 100)[1:-1]], np.float32),
        "anchor_points": np.asarray(anchor_points_used, np.float32).reshape(-1, 2),
        "anchor_fitted": np.asarray(anchor_fitted, np.float32).reshape(-1, 2),
        "latitude_repair_rows": latitude_repair_rows,
        "stroke_width_px": stroke,
    }
    return chart, diag, rendered
