from __future__ import annotations

from copy import deepcopy
from typing import Any

import cv2
import numpy as np

from .grid import _pair_intersections


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros(2, np.float32)


def _line_intersection(p: np.ndarray, a: np.ndarray, q: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    den = _cross(a, b)
    if abs(den) < 0.2:
        return None
    t = _cross(q - p, b) / den
    return (p + t * a).astype(np.float32)


def _track_tangent(poly: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, float]:
    if len(poly) < 2:
        return np.zeros(2, np.float32), float("inf")
    seg = poly[1:] - poly[:-1]
    den = np.sum(seg * seg, axis=1)
    t = np.clip(np.sum((point - poly[:-1]) * seg, axis=1) / np.maximum(den, 1e-8), 0.0, 1.0)
    projected = poly[:-1] + t[:, None] * seg
    dist = np.sum((projected - point) ** 2, axis=1)
    idx = int(np.argmin(dist))
    return _unit(seg[idx]), float(np.sqrt(dist[idx]))


def _axis_prediction(
    index: int,
    fixed: int,
    varying_tracks: list[dict[str, Any]],
    observed: dict[tuple[int, int], np.ndarray],
    *,
    varying_meridian: bool,
) -> tuple[np.ndarray | None, float]:
    target = varying_tracks[index]
    target_coord = float(target.get("order_coord", index))
    count = len(varying_tracks)
    lower = next((k for k in range(index - 1, max(-1, index - 3), -1) if ((k, fixed) if varying_meridian else (fixed, k)) in observed), None)
    upper = next((k for k in range(index + 1, min(count, index + 3)) if ((k, fixed) if varying_meridian else (fixed, k)) in observed), None)
    key = lambda k: (k, fixed) if varying_meridian else (fixed, k)
    if lower is not None and upper is not None:
        p0, p1 = observed[key(lower)], observed[key(upper)]
        c0 = float(varying_tracks[lower].get("order_coord", lower))
        c1 = float(varying_tracks[upper].get("order_coord", upper))
        if abs(c1 - c0) < 1e-6:
            return None, 0.0
        t = (target_coord - c0) / (c1 - c0)
        return (p0 + t * (p1 - p0)).astype(np.float32), float(np.linalg.norm(p1 - p0) / max(1, upper - lower))
    if lower is None and upper is not None and upper - index <= 1 and upper + 1 < count:
        if upper != index + 1 or key(upper + 1) not in observed:
            return None, 0.0
        p1, p2 = observed[key(upper)], observed[key(upper + 1)]
        c1 = float(varying_tracks[upper].get("order_coord", upper))
        c2 = float(varying_tracks[upper + 1].get("order_coord", upper + 1))
        if abs(c2 - c1) < 1e-6:
            return None, 0.0
        return (p1 + (target_coord - c1) / (c2 - c1) * (p2 - p1)).astype(np.float32), float(np.linalg.norm(p2 - p1))
    if upper is None and lower is not None and index - lower <= 1 and lower >= 1:
        if lower != index - 1 or key(lower - 1) not in observed:
            return None, 0.0
        p1, p0 = observed[key(lower)], observed[key(lower - 1)]
        c1 = float(varying_tracks[lower].get("order_coord", lower))
        c0 = float(varying_tracks[lower - 1].get("order_coord", lower - 1))
        if abs(c1 - c0) < 1e-6:
            return None, 0.0
        return (p1 + (target_coord - c1) / (c1 - c0) * (p1 - p0)).astype(np.float32), float(np.linalg.norm(p1 - p0))
    if index == 0 and upper is not None and upper + 1 < count:
        next_key = key(upper + 1)
        if next_key not in observed or upper != 1:
            return None, 0.0
        p1, p2 = observed[key(upper)], observed[next_key]
        c1 = float(varying_tracks[upper].get("order_coord", upper))
        c2 = float(varying_tracks[upper + 1].get("order_coord", upper + 1))
        if abs(c2 - c1) < 1e-6:
            return None, 0.0
        return (p1 + (target_coord - c1) / (c2 - c1) * (p2 - p1)).astype(np.float32), float(np.linalg.norm(p2 - p1))
    if index == count - 1 and lower is not None and lower >= 1:
        prev_key = key(lower - 1)
        if prev_key not in observed or lower != count - 2:
            return None, 0.0
        p1, p0 = observed[key(lower)], observed[prev_key]
        c1 = float(varying_tracks[lower].get("order_coord", lower))
        c0 = float(varying_tracks[lower - 1].get("order_coord", lower - 1))
        if abs(c1 - c0) < 1e-6:
            return None, 0.0
        return (p1 + (target_coord - c1) / (c1 - c0) * (p1 - p0)).astype(np.float32), float(np.linalg.norm(p1 - p0))
    return None, 0.0


def _insert_sorted(poly: np.ndarray, point: np.ndarray, direction: np.ndarray) -> np.ndarray:
    if np.min(np.linalg.norm(poly - point[None, :], axis=1)) <= 1.5:
        return poly.copy()
    values = np.concatenate([poly @ direction, np.asarray([float(point @ direction)], np.float32)])
    points = np.vstack([poly, point])
    return points[np.argsort(values, kind="stable")].astype(np.float32)


def _local_spacing(tracks: list[dict[str, Any]], index: int) -> float:
    coords = np.asarray([float(track.get("order_coord", i)) for i, track in enumerate(tracks)], np.float32)
    differences = np.abs(np.diff(coords))
    local = differences[max(0, index - 2):min(len(differences), index + 2)]
    valid = local[local > 1e-3]
    return float(np.median(valid)) if len(valid) else 12.0


def _tangent_intersection(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, float]:
    if not len(a) or not len(b):
        return None, float("inf")
    distances = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    ia, ib = np.unravel_index(int(np.argmin(distances)), distances.shape)
    pa, pb = a[ia], b[ib]
    ta, _ = _track_tangent(a, pb)
    tb, _ = _track_tangent(b, pa)
    hit = _line_intersection(pa, ta, pb, tb)
    return hit, float(np.sqrt(distances[ia, ib]))


def _closest_on_polyline(poly: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, float, float, int, float]:
    if len(poly) < 2:
        return (poly[0].copy() if len(poly) else np.zeros(2, np.float32), float("inf"), 0.0, 0, 0.0)
    seg = poly[1:] - poly[:-1]
    den = np.sum(seg * seg, axis=1)
    t = np.clip(np.sum((point - poly[:-1]) * seg, axis=1) / np.maximum(den, 1e-8), 0.0, 1.0)
    projected = poly[:-1] + t[:, None] * seg
    dist2 = np.sum((projected - point) ** 2, axis=1)
    index = int(np.argmin(dist2))
    arc = float(np.linalg.norm(np.diff(poly[:index + 1], axis=0), axis=1).sum() + t[index] * np.sqrt(den[index]))
    return projected[index].astype(np.float32), float(np.sqrt(dist2[index])), arc, index, float(t[index])


def _local_stroke_width(mask: np.ndarray, point: np.ndarray, pitch: float) -> float:
    radius = max(4, min(18, int(round(0.22 * pitch))))
    x, y = np.rint(point).astype(int)
    h, w = mask.shape
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    region = (mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    ys, xs = np.where(region)
    if not len(xs):
        return 1.0
    near = np.hypot(xs + x0 - float(point[0]), ys + y0 - float(point[1])) <= radius * 0.65
    if not np.any(near):
        return 1.0
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 3)
    return max(1.0, 2.0 * float(np.percentile(distance[ys[near], xs[near]], 90)))


def _color_corridor_supported(mask: np.ndarray, start: np.ndarray, end: np.ndarray, radius: float, pitch: float) -> tuple[bool, float]:
    length = float(np.linalg.norm(end - start))
    step = max(1.5, min(3.5, 0.06 * pitch))
    count = max(1, int(np.ceil(length / step)))
    distances = [_nearest_color_distance(mask, start + (end - start) * (i / count), radius) for i in range(count + 1)]
    return max(distances, default=0.0) <= radius, max(distances, default=0.0)


def _track_reaches_point(poly: np.ndarray, point: np.ndarray, mask: np.ndarray, pitch: float, color_radius: float, snap_radius: float) -> tuple[bool, float, float, str]:
    projected, distance, _, segment, t = _closest_on_polyline(poly, point)
    if distance <= snap_radius:
        ok, corridor_gap = _color_corridor_supported(mask, projected, point, color_radius, pitch)
        return ok, 0.0, corridor_gap, "on_track" if ok else "color_gap"

    endpoint = None
    outward = None
    if segment == 0 and t <= 1e-3:
        endpoint = poly[0]
        outward = _unit(poly[0] - poly[1])
    elif segment == len(poly) - 2 and t >= 1.0 - 1e-3:
        endpoint = poly[-1]
        outward = _unit(poly[-1] - poly[-2])
    if endpoint is None or outward is None or not np.any(outward):
        return False, distance, float("inf"), "not_at_endpoint"

    delta = point - endpoint
    along = float(np.dot(delta, outward))
    lateral = float(np.linalg.norm(delta - along * outward))
    if along < 0.0 or along > pitch or lateral > max(color_radius, 0.16 * pitch):
        return False, max(0.0, along), lateral, "extension_out_of_range"
    ok, corridor_gap = _color_corridor_supported(mask, endpoint, point, color_radius, pitch)
    return ok, along, max(lateral, corridor_gap), "color_gap" if not ok else "endpoint_trace"


def _order_is_monotone(
    point: np.ndarray,
    track: np.ndarray,
    fixed_index: int,
    target_index: int,
    varying_count: int,
    observed: dict[tuple[int, int], np.ndarray],
    *,
    fixed_meridian: bool,
) -> bool:
    samples = []
    for index in range(varying_count):
        key = (fixed_index, index) if fixed_meridian else (index, fixed_index)
        if key in observed:
            samples.append((index, _closest_on_polyline(track, observed[key])[2]))
    if len(samples) < 2:
        return False
    slopes = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(samples[:-1], samples[1:]) if abs(b[1] - a[1]) > 1.5]
    if not slopes:
        return False
    direction = float(np.sign(np.median(slopes)))
    if direction == 0.0:
        return False
    lower = next((value for index, value in reversed(samples) if index < target_index), None)
    upper = next((value for index, value in samples if index > target_index), None)
    candidate = _closest_on_polyline(track, point)[2]
    tolerance = 1.5
    return (lower is None or direction * (candidate - lower) >= -tolerance) and (upper is None or direction * (upper - candidate) >= -tolerance)


def _try_edge_crossing(
    mi: int,
    wi: int,
    mers: list[dict[str, Any]],
    wefts: list[dict[str, Any]],
    mer_poly: np.ndarray,
    weft_poly: np.ndarray,
    mer_polys: list[np.ndarray],
    weft_polys: list[np.ndarray],
    observed: dict[tuple[int, int], np.ndarray],
    axis: np.ndarray,
    normal: np.ndarray,
    cyan: np.ndarray,
    magenta: np.ndarray,
    pitch_u: float,
    pitch_v: float,
    pitch: float,
) -> dict[str, Any]:
    along_weft, _ = _axis_prediction(mi, wi, mers, observed, varying_meridian=True)
    along_meridian, _ = _axis_prediction(wi, mi, wefts, observed, varying_meridian=False)
    metrics: dict[str, Any] = {
        "meridian": mi,
        "latitude": wi,
        "side": ",".join(name for name, active in (("outer_meridian", mi in (0, len(mers) - 1)), ("end_latitude", wi in (0, len(wefts) - 1))) if active),
        "local_pitch_px": round(float(pitch), 2),
        "local_meridian_pitch_px": round(float(pitch_u), 2),
        "local_latitude_pitch_px": round(float(pitch_v), 2),
        "meridian_endpoint_px": None,
        "latitude_endpoint_px": None,
        "curve_gap_px": None,
        "color_meridian_px": None,
        "color_latitude_px": None,
        "stroke_width_px": None,
        "classification": "insufficient_evidence",
        "accepted_by": None,
    }
    prediction_gap = float("inf")
    if along_weft is not None and along_meridian is not None:
        prediction_gap = float(np.linalg.norm(along_weft - along_meridian))
        metrics["axis_prediction_gap_px"] = round(prediction_gap, 2)
        if prediction_gap <= 0.42 * pitch:
            predicted = 0.5 * (along_weft + along_meridian)
        else:
            predicted = None
            metrics["classification"] = "ambiguous_prediction"
    elif along_weft is not None or along_meridian is not None:
        predicted = along_weft if along_weft is not None else along_meridian
    else:
        predicted, seed_gap = _tangent_intersection(mer_poly, weft_poly)
        metrics["endpoint_seed_gap_px"] = round(float(seed_gap), 2)
        if predicted is None or seed_gap > pitch:
            predicted = None

    if predicted is None:
        metrics["evidence_class"] = "insufficient_evidence"
        metrics["reason"] = "ambiguous_or_missing_prediction"
        return {"metrics": metrics}

    q_mer, d_mer, _, _, _ = _closest_on_polyline(mer_poly, predicted)
    q_weft, d_weft, _, _, _ = _closest_on_polyline(weft_poly, predicted)
    curve_gap = float(np.linalg.norm(q_mer - q_weft))
    endpoint_mer = min(float(np.linalg.norm(predicted - mer_poly[0])), float(np.linalg.norm(predicted - mer_poly[-1])))
    endpoint_weft = min(float(np.linalg.norm(predicted - weft_poly[0])), float(np.linalg.norm(predicted - weft_poly[-1])))
    color_radius = max(2.25, 0.14 * pitch)
    color_mer = _nearest_color_distance(cyan, predicted, color_radius)
    color_weft = _nearest_color_distance(magenta, predicted, color_radius)
    stroke_width = max(_local_stroke_width(cyan, predicted, pitch), _local_stroke_width(magenta, predicted, pitch))
    snap_radius = min(max(1.25, 1.5 * stroke_width), max(1.25, 0.12 * pitch))
    metrics.update({
        "meridian_endpoint_px": round(endpoint_mer, 2),
        "latitude_endpoint_px": round(endpoint_weft, 2),
        "curve_gap_px": round(curve_gap, 2),
        "curve_to_prediction_px": [round(d_mer, 2), round(d_weft, 2)],
        "color_meridian_px": round(color_mer, 2) if np.isfinite(color_mer) else None,
        "color_latitude_px": round(color_weft, 2) if np.isfinite(color_weft) else None,
        "stroke_width_px": round(stroke_width, 2),
        "color_tolerance_px": round(color_radius, 2),
        "snap_limit_px": round(snap_radius, 2),
    })
    if curve_gap <= snap_radius:
        metrics["evidence_class"] = "near_contact"
        metrics["classification"] = "near_miss"
    elif min(endpoint_mer, endpoint_weft) <= pitch:
        metrics["evidence_class"] = "endpoint_short"
        metrics["classification"] = "endpoint_short"
    else:
        metrics["evidence_class"] = "insufficient_evidence"

    point = None
    method = None
    if curve_gap <= snap_radius and max(d_mer, d_weft) <= 0.42 * pitch:
        midpoint = 0.5 * (q_mer + q_weft)
        corridor_mer, gap_mer = _color_corridor_supported(cyan, q_mer, midpoint, color_radius, pitch)
        corridor_weft, gap_weft = _color_corridor_supported(magenta, q_weft, midpoint, color_radius, pitch)
        if max(color_mer, color_weft) <= color_radius and corridor_mer and corridor_weft:
            point, method = midpoint.astype(np.float32), "near_contact"
            metrics["classification"] = "near_miss"
            metrics["color_corridor_gap_px"] = [round(gap_mer, 2), round(gap_weft, 2)]

    if point is None:
        mer_ok, mer_extension, mer_gap, mer_kind = _track_reaches_point(mer_poly, predicted, cyan, pitch, color_radius, snap_radius)
        weft_ok, weft_extension, weft_gap, weft_kind = _track_reaches_point(weft_poly, predicted, magenta, pitch, color_radius, snap_radius)
        metrics["endpoint_extension_px"] = [round(mer_extension, 2), round(weft_extension, 2)]
        metrics["trace_gap_px"] = [round(mer_gap, 2) if np.isfinite(mer_gap) else None, round(weft_gap, 2) if np.isfinite(weft_gap) else None]
        metrics["trace_kind"] = [mer_kind, weft_kind]
        if mer_ok and weft_ok and max(color_mer, color_weft) <= color_radius:
            point, method = predicted.astype(np.float32), "color_traced_endpoint"
            metrics["classification"] = "endpoint_short"

    if point is None:
        if curve_gap <= snap_radius:
            metrics["reason"] = "near_contact_without_color_support"
        elif endpoint_mer > pitch and endpoint_weft > pitch:
            metrics["reason"] = "more_than_one_local_pitch_from_edges"
        else:
            metrics["reason"] = "endpoint_color_trace_unconfirmed"
        return {"metrics": metrics}

    mer_tangent, _ = _track_tangent(mer_poly, point)
    weft_tangent, _ = _track_tangent(weft_poly, point)
    if abs(_cross(mer_tangent, weft_tangent)) < 0.28:
        metrics.update({"classification": "ambiguous_intersection", "reason": "crossing_angle_too_shallow"})
        return {"metrics": metrics}
    if not _order_is_monotone(point, mer_poly, mi, wi, len(wefts), observed, fixed_meridian=True) or not _order_is_monotone(point, weft_poly, wi, mi, len(mers), observed, fixed_meridian=False):
        metrics.update({"classification": "ambiguous_order", "reason": "would_cross_neighboring_line_order"})
        return {"metrics": metrics}

    new_mer = _insert_sorted(mer_poly, point, axis)
    new_weft = _insert_sorted(weft_poly, point, normal)
    target_hits = _pair_intersections(new_mer, new_weft)
    if len(target_hits) != 1:
        metrics.update({"classification": "ambiguous_intersection", "reason": "target_pair_not_unique", "target_hit_count": len(target_hits)})
        return {"metrics": metrics}
    for index, other in enumerate(weft_polys):
        if index == wi:
            continue
        hits = _pair_intersections(new_mer, other)
        old_hit = observed.get((mi, index))
        if old_hit is None and hits:
            metrics.update({"classification": "ambiguous_order", "reason": "would_hit_unobserved_latitude", "other_latitude": index, "other_hit_count": len(hits)})
            return {"metrics": metrics}
        elif old_hit is not None and (len(hits) != 1 or float(np.linalg.norm(np.asarray(hits[0]["xy"], np.float32) - old_hit)) > 3.0):
            shift = float(np.linalg.norm(np.asarray(hits[0]["xy"], np.float32) - old_hit)) if hits else None
            metrics.update({"classification": "ambiguous_order", "reason": "would_shift_observed_latitude_hit", "other_latitude": index, "other_hit_count": len(hits), "other_hit_shift_px": round(shift, 2) if shift is not None else None})
            return {"metrics": metrics}
    for index, other in enumerate(mer_polys):
        if index == mi:
            continue
        hits = _pair_intersections(other, new_weft)
        old_hit = observed.get((index, wi))
        if old_hit is None and hits:
            metrics.update({"classification": "ambiguous_order", "reason": "would_hit_unobserved_meridian", "other_meridian": index, "other_hit_count": len(hits)})
            return {"metrics": metrics}
        elif old_hit is not None and (len(hits) != 1 or float(np.linalg.norm(np.asarray(hits[0]["xy"], np.float32) - old_hit)) > 3.0):
            shift = float(np.linalg.norm(np.asarray(hits[0]["xy"], np.float32) - old_hit)) if hits else None
            metrics.update({"classification": "ambiguous_order", "reason": "would_shift_observed_meridian_hit", "other_meridian": index, "other_hit_count": len(hits), "other_hit_shift_px": round(shift, 2) if shift is not None else None})
            return {"metrics": metrics}

    metrics.update({"accepted_by": method, "reason": None, "xy": [round(float(point[0]), 2), round(float(point[1]), 2)]})
    return {"point": point, "meridian": new_mer, "latitude": new_weft, "method": method, "metrics": metrics}


def _nearest_color_distance(mask: np.ndarray, point: np.ndarray, radius: float) -> float:
    h, w = mask.shape
    x, y = float(point[0]), float(point[1])
    x0, x1 = max(0, int(x - radius)), min(w, int(x + radius) + 1)
    y0, y1 = max(0, int(y - radius)), min(h, int(y + radius) + 1)
    yy, xx = np.where(mask[y0:y1, x0:x1] > 0)
    if not len(xx):
        return float("inf")
    return float(np.min(np.hypot(xx + x0 - x, yy + y0 - y)))


def reconstruct_missing_nodes(extracted: dict[str, Any], baseline: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recover a missing grid crossing only when lattice geometry and both color families agree."""
    result = dict(extracted)
    result["tracks"] = deepcopy(extracted.get("tracks", {}))
    result["inferred_intersections"] = []
    diag: dict[str, Any] = {"attempted": 0, "accepted": [], "rejected": [], "edge_cases": []}
    if baseline.get("status") != "validated":
        diag["reason"] = "baseline_grid_unavailable"
        return result, diag
    mers = result["tracks"].get("meridian", [])
    wefts = result["tracks"].get("latitude", [])
    masks = extracted.get("candidate_masks_internal", {})
    cyan, magenta = masks.get("meridian"), masks.get("latitude")
    if len(mers) < 3 or len(wefts) < 3 or cyan is None or magenta is None:
        diag["reason"] = "reconstruction_evidence_unavailable"
        return result, diag

    observed = {(int(h["meridian"]), int(h["latitude"])): np.asarray(h["xy"], np.float32) for h in baseline.get("intersections", [])}
    missing = [(int(rec["meridian"]), int(rec["latitude"])) for rec in baseline.get("pair_status", []) if rec.get("status") == "missing"]
    missing.sort(key=lambda key: (key[0] in (0, len(mers) - 1) or key[1] in (0, len(wefts) - 1), key[1], key[0]))
    axis = np.asarray(extracted.get("axis", [0.0, 1.0]), np.float32)
    normal = np.asarray(extracted.get("normal", [-axis[1], axis[0]]), np.float32)
    mer_polys = [np.asarray(track["polyline"], np.float32) for track in mers]
    weft_polys = [np.asarray(track["polyline"], np.float32) for track in wefts]
    inferred = []

    for mi, wi in missing:
        diag["attempted"] += 1
        is_edge = mi in (0, len(mers) - 1) or wi in (0, len(wefts) - 1)
        along_weft, pitch_u = _axis_prediction(mi, wi, mers, observed, varying_meridian=True)
        along_meridian, pitch_v = _axis_prediction(wi, mi, wefts, observed, varying_meridian=False)
        pitch_u = pitch_u or _local_spacing(mers, mi)
        pitch_v = pitch_v or _local_spacing(wefts, wi)
        pitch = max(8.0, float(np.sqrt(max(pitch_u, 1.0) * max(pitch_v, 1.0))))
        edge_metrics = None
        if is_edge:
            edge_result = _try_edge_crossing(
                mi, wi, mers, wefts, mer_polys[mi], weft_polys[wi], mer_polys, weft_polys,
                observed, axis, normal, cyan, magenta, pitch_u, pitch_v, pitch,
            )
            edge_metrics = edge_result["metrics"]
            if edge_result.get("point") is not None:
                hit = edge_result["point"]
                mers[mi].setdefault("observed_polyline", mers[mi]["polyline"])
                wefts[wi].setdefault("observed_polyline", wefts[wi]["polyline"])
                mer_polys[mi], weft_polys[wi] = edge_result["meridian"], edge_result["latitude"]
                observed[(mi, wi)] = hit
                inferred.append([mi, wi])
                edge_metrics["accepted"] = True
                diag["edge_cases"].append(edge_metrics)
                diag["accepted"].append({
                    "meridian": mi,
                    "latitude": wi,
                    "xy": edge_metrics["xy"],
                    "support_gap_px": edge_metrics.get("axis_prediction_gap_px", edge_metrics.get("endpoint_seed_gap_px", 0.0)),
                    "method": edge_result["method"],
                    "state": "inferred",
                })
                continue

        def reject(reason: str, **details: Any) -> None:
            record = {"meridian": mi, "latitude": wi, "reason": reason, **details}
            diag["rejected"].append(record)
            if edge_metrics is not None:
                edge_metrics.update({"accepted": False, "legacy_reason": reason})
                diag["edge_cases"].append(edge_metrics)

        prediction_gap = 0.0
        has_two_axis_prediction = along_weft is not None and along_meridian is not None
        if has_two_axis_prediction:
            prediction_gap = float(np.linalg.norm(along_weft - along_meridian))
            if prediction_gap > 0.42 * pitch:
                reject("axis_predictions_disagree", gap_px=round(prediction_gap, 2))
                continue
            predicted = 0.5 * (along_weft + along_meridian)
        else:
            predicted, endpoint_gap = _tangent_intersection(mer_polys[mi], weft_polys[wi])
            if predicted is None or endpoint_gap > 0.48 * pitch:
                reject("insufficient_two_axis_support", endpoint_gap_px=round(endpoint_gap, 2))
                continue
            supported = along_weft if along_weft is not None else along_meridian
            if supported is not None and float(np.linalg.norm(predicted - supported)) > 0.42 * pitch:
                reject("tangent_disagrees_with_grid", gap_px=round(float(np.linalg.norm(predicted - supported)), 2))
                continue
        mer_tangent, mer_dist = _track_tangent(mer_polys[mi], predicted)
        weft_tangent, weft_dist = _track_tangent(weft_polys[wi], predicted)
        if max(mer_dist, weft_dist) > 0.48 * pitch or (not has_two_axis_prediction and abs(_cross(mer_tangent, weft_tangent)) < 0.28):
            reject("track_support_too_far", meridian_px=round(mer_dist, 2), latitude_px=round(weft_dist, 2))
            continue
        color_tolerance = max(2.25, 0.14 * pitch)
        color_distances = (_nearest_color_distance(cyan, predicted, color_tolerance), _nearest_color_distance(magenta, predicted, color_tolerance))
        if max(color_distances) > color_tolerance:
            reject("local_color_support_missing", cyan_px=round(color_distances[0], 2), magenta_px=round(color_distances[1], 2))
            continue
        hit = predicted.astype(np.float32)
        new_mer = _insert_sorted(mer_polys[mi], hit, axis)
        new_weft = _insert_sorted(weft_polys[wi], hit, normal)
        if len(_pair_intersections(new_mer, new_weft)) != 1:
            reject("reconstructed_pair_not_unique")
            continue
        mers[mi].setdefault("observed_polyline", mers[mi]["polyline"])
        wefts[wi].setdefault("observed_polyline", wefts[wi]["polyline"])
        mer_polys[mi], weft_polys[wi] = new_mer, new_weft
        observed[(mi, wi)] = hit
        inferred.append([mi, wi])
        accepted_record = {"meridian": mi, "latitude": wi, "xy": [round(float(hit[0]), 2), round(float(hit[1]), 2)], "support_gap_px": round(prediction_gap, 2), "method": "legacy_geometry", "state": "inferred"}
        diag["accepted"].append(accepted_record)
        if edge_metrics is not None:
            edge_metrics.update({"accepted": True, "accepted_by": "legacy_geometry", "xy": accepted_record["xy"], "reason": None})
            diag["edge_cases"].append(edge_metrics)

    for i, poly in enumerate(mer_polys):
        mers[i]["polyline"] = poly.tolist()
    for i, poly in enumerate(weft_polys):
        wefts[i]["polyline"] = poly.tolist()
    result["inferred_intersections"] = inferred
    diag["count"] = len(inferred)
    return result, diag
