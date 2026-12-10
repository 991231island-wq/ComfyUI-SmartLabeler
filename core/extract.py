from __future__ import annotations

from copy import deepcopy
import hashlib
import time
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .diagnostic import faded_source
from .meridian_trace import trace_color_ridges


NEAR_LINE_ASSOCIATION_REVISION = "near-line-association-v4"


def _rgb_source_identity(rgb: np.ndarray) -> str:
    image = np.ascontiguousarray(np.asarray(rgb, np.uint8))
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode("ascii"))
    digest.update(image.tobytes(order="C"))
    return digest.hexdigest()


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.zeros(2, np.float32)


def _principal_direction(points: np.ndarray) -> np.ndarray:
    centered = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(centered) < 2:
        return np.zeros(2, np.float32)
    centered = centered - centered.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered
    _, vectors = np.linalg.eigh(covariance)
    return _unit(vectors[:, -1])


def _color_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    cyan = (h >= 72) & (h <= 108) & (s >= 55) & (v >= 65)
    magenta = (h >= 128) & (h <= 176) & (s >= 55) & (v >= 65)
    return {"meridian": cyan.astype(np.uint8), "latitude": magenta.astype(np.uint8)}


def _candidate_color_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Lower-confidence anti-aliased color evidence; only used near predicted nodes."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    cyan = (h >= 72) & (h <= 108) & (s >= 28) & (v >= 50)
    magenta = (h >= 128) & (h <= 176) & (s >= 28) & (v >= 50)
    return {"meridian": cyan.astype(np.uint8), "latitude": magenta.astype(np.uint8)}


def _main_axis(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    if len(pts) < 20:
        return np.array([0.0, 1.0], np.float32)
    axis = _principal_direction(pts)
    if axis[1] < 0 or (abs(float(axis[1])) < 0.2 and axis[0] < 0):
        axis = -axis
    return axis.astype(np.float32)


def _screen_normal(axis: np.ndarray) -> np.ndarray:
    normal = np.array([-axis[1], axis[0]], np.float32)
    if normal[0] < -1e-6 or (abs(float(normal[0])) <= 1e-6 and normal[1] < 0):
        normal = -normal
    return normal


def _ordered_match(
    active: list[dict[str, Any]], candidates: list[dict[str, Any]], limit: float | np.ndarray,
) -> list[tuple[int, int]]:
    n, m = len(active), len(candidates)
    limits = np.full(n, float(limit), np.float64) if np.isscalar(limit) else np.asarray(limit, np.float64).reshape(n)
    skip = max(2.0, float(np.median(limits)) * 0.55) if n else 2.0
    cost = np.full((n + 1, m + 1), np.inf, np.float32)
    move = np.zeros((n + 1, m + 1), np.uint8)
    cost[0, :] = np.arange(m + 1, dtype=np.float32) * skip
    cost[:, 0] = np.arange(n + 1, dtype=np.float32) * skip
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [(cost[i - 1, j] + skip, 1), (cost[i, j - 1] + skip, 2)]
            reference_cross = active[i - 1].get("predicted_cross", active[i - 1]["last_cross"])
            delta = abs(float(reference_cross - candidates[j - 1]["cross"]))
            if delta <= limits[i - 1]:
                options.append((cost[i - 1, j - 1] + delta, 3))
            cost[i, j], move[i, j] = min(options, key=lambda item: item[0])
    pairs = []
    i, j = n, m
    while i or j:
        step = int(move[i, j])
        if step == 3:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        elif step == 2:
            j -= 1
        elif i:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _poly_distance(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("inf")
    seg = b[1:] - b[:-1]
    den = np.sum(seg * seg, axis=1)
    delta = a[:, None, :] - b[None, :-1, :]
    t = np.clip(np.sum(delta * seg[None, :, :], axis=2) / np.maximum(den[None, :], 1e-8), 0.0, 1.0)
    projected = b[None, :-1, :] + t[:, :, None] * seg[None, :, :]
    return float(np.sqrt(np.min(np.sum((a[:, None, :] - projected) ** 2, axis=2))))


def _track_match_error(
    candidate: np.ndarray,
    target: np.ndarray,
    scan_axis: np.ndarray,
    *,
    fast: bool = False,
) -> tuple[float, float, float, float, float]:
    candidate = np.asarray(candidate, np.float32)
    target = np.asarray(target, np.float32)
    candidate_scan = candidate @ scan_axis
    if fast:
        if len(candidate) > 128:
            candidate = candidate[np.linspace(0, len(candidate) - 1, 128, dtype=np.int32)]
            candidate_scan = candidate @ scan_axis
        if len(target) > 128:
            target = target[np.linspace(0, len(target) - 1, 128, dtype=np.int32)]
        target_scan = target @ scan_axis
        order = np.argsort(target_scan, kind="stable")
        target_scan, target = target_scan[order], target[order]
        predicted = np.column_stack([
            np.interp(candidate_scan, target_scan, target[:, dimension])
            for dimension in range(2)
        ]).astype(np.float32)
    else:
        predicted = np.asarray([_scan_prediction(target, scan_axis, float(value)) for value in candidate_scan], np.float32)
    errors = np.linalg.norm(candidate - predicted, axis=1)
    candidate_dir = _principal_direction(candidate)
    target_dir = _principal_direction(target)
    alignment = abs(float(np.dot(candidate_dir, target_dir)))
    return (
        float(np.median(errors)),
        float(np.percentile(errors, 80)),
        float(np.percentile(errors, 95)),
        float(np.max(errors)),
        alignment,
    )


def _shared_scan_track_error(
    a: np.ndarray,
    b: np.ndarray,
    scan_axis: np.ndarray,
) -> tuple[float, float, float]:
    """Compare track centers only where both tracks have measured support."""
    a = np.asarray(a, np.float32).reshape(-1, 2)
    b = np.asarray(b, np.float32).reshape(-1, 2)
    if len(a) < 2 or len(b) < 2:
        return float("inf"), float("inf"), 0.0

    def ordered_unique(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scan = poly @ scan_axis
        order = np.argsort(scan, kind="stable")
        scan, points = scan[order], poly[order]
        unique, inverse = np.unique(scan, return_inverse=True)
        if len(unique) == len(scan):
            return unique, points
        sums = np.zeros((len(unique), 2), np.float64)
        counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
        np.add.at(sums, inverse, points)
        return unique, (sums / counts[:, None]).astype(np.float32)

    sa, pa = ordered_unique(a)
    sb, pb = ordered_unique(b)
    lo, hi = max(float(sa[0]), float(sb[0])), min(float(sa[-1]), float(sb[-1]))
    shorter_span = min(float(sa[-1] - sa[0]), float(sb[-1] - sb[0]))
    overlap_ratio = (hi - lo) / max(shorter_span, 1e-6)
    if hi <= lo or overlap_ratio < 0.75:
        return float("inf"), float("inf"), overlap_ratio

    sample_scan = np.linspace(lo, hi, min(128, max(16, int(np.ceil(hi - lo)) + 1)), dtype=np.float32)
    predicted_a = np.column_stack([np.interp(sample_scan, sa, pa[:, dim]) for dim in range(2)])
    predicted_b = np.column_stack([np.interp(sample_scan, sb, pb[:, dim]) for dim in range(2)])
    errors = np.linalg.norm(predicted_a - predicted_b, axis=1)
    return float(np.median(errors)), float(np.percentile(errors, 95)), float(overlap_ratio)


def _family_paint_score(
    rgb: np.ndarray,
    family: str,
    color_support: np.ndarray,
) -> np.ndarray:
    rgb_f = np.asarray(rgb, np.float32) / 255.0
    red, green, blue = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    color_score = ((green + blue) * 0.5 - red) if family == "meridian" else ((red + blue) * 0.5 - green)
    supported = (gray > 0.18) & (gray < 0.985) & (np.asarray(color_support) > 0)
    return np.where(supported, np.clip(color_score, 0.0, 1.0), 0.0).astype(np.float32)


def _ridge_owned_scan_tracks(
    scan_tracks: list[dict[str, Any]],
    ridge_points: np.ndarray,
    ridge_tangents: np.ndarray,
    ridge_owners: list[str],
    scan_axis: np.ndarray,
    cross_axis: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if not len(ridge_points):
        return [], {"unowned_sample_count": sum(len(track.get("polyline", [])) for track in scan_tracks)}

    tree = cKDTree(np.asarray(ridge_points, np.float32))
    samples: dict[str, dict[int, tuple[float, np.ndarray, set[str]]]] = {}
    unowned = 0
    for track in scan_tracks:
        poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
        bins = list(map(int, track.get("scan_bins", [])))
        if len(poly) < 2 or len(bins) != len(poly):
            unowned += len(poly)
            continue
        nearest_distance, nearest_index = tree.query(poly, k=1)
        tangents = np.asarray([
            _unit(poly[min(len(poly) - 1, index + 2)] - poly[max(0, index - 2)])
            for index in range(len(poly))
        ], np.float32)
        alignment = np.abs(np.sum(tangents * np.asarray(ridge_tangents, np.float32)[nearest_index], axis=1))
        owned = (nearest_distance <= 1.25) & (alignment >= 0.65)
        unowned += int(np.count_nonzero(~owned))
        for index in np.flatnonzero(owned):
            owner = ridge_owners[int(nearest_index[index])]
            bin_id = bins[int(index)]
            delta = float((ridge_points[int(nearest_index[index])] - poly[index]) @ cross_axis)
            point = poly[index] + delta * cross_axis
            bucket = samples.setdefault(owner, {})
            current = bucket.get(bin_id)
            source_ids = set(map(str, track.get("source_candidate_ids", [track.get("id", "")])))
            if current is None:
                bucket[bin_id] = (float(nearest_distance[index]), point.astype(np.float32), source_ids)
            else:
                current[2].update(source_ids)
                if float(nearest_distance[index]) < current[0]:
                    bucket[bin_id] = (float(nearest_distance[index]), point.astype(np.float32), current[2])

    owned_tracks = []
    for owner, by_bin in samples.items():
        ordered_bins = sorted(by_bin)
        if len(ordered_bins) < 2:
            continue
        points = np.asarray([by_bin[bin_id][1] for bin_id in ordered_bins], np.float32)
        gaps = [[left, right] for left, right in zip(ordered_bins[:-1], ordered_bins[1:]) if right - left > 1]
        source_ids = sorted(set().union(*(by_bin[bin_id][2] for bin_id in ordered_bins)))
        template = next((item for item in scan_tracks if set(source_ids) & set(map(str, item.get("source_candidate_ids", [item.get("id", "")])))), {})
        scan_origin = float(template.get("scan_bin_origin", 0.0))
        scan_step = float(template.get("scan_step", 1.0))
        owned_tracks.append({
            "id": owner,
            "family": template.get("family"),
            "polyline": points.tolist(),
            "length_px": round(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), 3),
            "order_coord": float(np.median(points @ cross_axis)),
            "scan_bins": ordered_bins,
            "scan_bin_origin": scan_origin,
            "scan_step": scan_step,
            "inferred_gaps": gaps,
            "source_candidate_ids": source_ids,
            "status": "observed_with_inferred_gaps" if gaps else "observed",
            "point_confidence": [1.0] * len(points),
        })
    return owned_tracks, {
        "unowned_sample_count": int(unowned),
        "ridge_owner_count": len(samples),
        "owned_track_count": len(owned_tracks),
    }


def _split_scan_tracks_at_transverse_jumps(
    scan_tracks: list[dict[str, Any]], scan_axis: np.ndarray, cross_axis: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a sampled path where adjacent scan samples switch across line identity."""
    result: list[dict[str, Any]] = []
    splits: list[dict[str, Any]] = []
    for track in scan_tracks:
        poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
        if len(poly) < 3:
            result.append(track)
            continue
        scan = poly @ scan_axis
        cross = poly @ cross_axis
        scan_step = max(1.0, float(track.get("scan_step", 1.0)))
        scan_delta = np.abs(np.diff(scan))
        cross_delta = np.abs(np.diff(cross))
        limit = np.maximum(8.0, 2.5 * np.maximum(scan_step, scan_delta))
        jump_edges = np.flatnonzero(cross_delta > limit)
        if not len(jump_edges):
            result.append(track)
            continue

        bins = list(map(int, track.get("scan_bins", [])))
        confidence = list(track.get("point_confidence", []))
        boundaries = [0, *(int(index) + 1 for index in jump_edges), len(poly)]
        parent_id = str(track.get("id", ""))
        for jump_index in jump_edges:
            splits.append({
                "parent_track_id": parent_id,
                "from_xy": poly[int(jump_index)].astype(float).tolist(),
                "to_xy": poly[int(jump_index) + 1].astype(float).tolist(),
                "scan_delta_px": round(float(scan_delta[int(jump_index)]), 3),
                "transverse_delta_px": round(float(cross_delta[int(jump_index)]), 3),
                "limit_px": round(float(limit[int(jump_index)]), 3),
                "reason": "adjacent_scan_samples_switch_line_identity",
            })
        for segment_index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            if end - start < 2:
                continue
            segment = dict(track)
            points = poly[start:end]
            segment["id"] = f"{parent_id}.part{segment_index + 1}"
            segment["parent_track_id"] = parent_id
            segment["polyline"] = points.tolist()
            if len(bins) == len(poly):
                segment["scan_bins"] = bins[start:end]
            if len(confidence) == len(poly):
                segment["point_confidence"] = confidence[start:end]
            if len(bins) == len(poly):
                segment_bins = set(bins[start:end])
                segment["inferred_gaps"] = [
                    pair for pair in track.get("inferred_gaps", [])
                    if len(pair) == 2 and int(pair[0]) in segment_bins and int(pair[1]) in segment_bins
                ]
            segment["length_px"] = round(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), 3)
            segment["order_coord"] = float(np.median(points @ cross_axis))
            result.append(segment)
    return result, splits


def _retained_scan_track(legacy: dict[str, Any], provenance: str) -> dict[str, Any]:
    retained = deepcopy(legacy)
    count = len(retained.get("polyline", []))
    confidence = list(retained.get("point_confidence", []))
    retained.update({
        "identity_status": "legacy_preserved", "evidence_status": "legacy_color_scan",
        "extraction_provenance": provenance,
        "point_source": ["legacy_color_scan"] * count,
        "point_geometry_source": ["legacy_scan_center"] * count,
        "point_confidence": confidence if len(confidence) == count else [0.62] * count,
    })
    return retained


def _adopt_partial_evidence_segments(
    output_tracks: list[dict[str, Any]],
    candidate_tracks: list[dict[str, Any]],
    legacy_tracks: list[dict[str, Any]],
    scan_axis: np.ndarray,
    support_masks: tuple[np.ndarray, np.ndarray] | None = None,
    *,
    cross_axis: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Use uniquely owned measured runs without discarding unmeasured legacy tails."""
    cross_axis = _screen_normal(scan_axis) if cross_axis is None else np.asarray(cross_axis, np.float64)
    legacy_by_id = {str(track["id"]): track for track in legacy_tracks}
    proposals: dict[str, list[dict[str, Any]]] = {}
    diagnostics: list[dict[str, Any]] = []

    def prediction(poly: np.ndarray, values: np.ndarray) -> np.ndarray:
        scan = poly @ scan_axis
        return np.column_stack([np.interp(values, scan, poly[:, dim]) for dim in range(2)])

    def reject(record: dict[str, Any], reason: str) -> None:
        diagnostics.append({**record, "state": "pending", "reason": reason})

    for candidate in candidate_tracks:
        poly = np.asarray(candidate.get("polyline", []), np.float64).reshape(-1, 2)
        sources = candidate.get("point_source", [])
        confidence = np.asarray(candidate.get("point_confidence", []), np.float64)
        record = {
            "candidate_id": candidate.get("id"), "original_track_rejection": candidate.get("track_rejection_reason"),
            "source_candidate_ids": candidate.get("source_candidate_ids", [candidate.get("id")]),
            "source_color_fragment_ids": candidate.get("source_color_fragment_ids", []),
            "ridge_owner_id": candidate.get("ridge_owner_id"),
        }
        if len(sources) != len(poly) or len(confidence) != len(poly):
            reject(record, "point_metadata_alignment_mismatch")
            continue
        if candidate.get("identity_status") == "duplicate":
            reject(record, "duplicate_center_path")
            continue
        scan = poly @ scan_axis
        if len(poly) < 2 or not np.all(np.isfinite(poly)) or not np.all(np.diff(scan) > 1e-6):
            reject(record, "non_monotone_or_invalid_scan")
            continue
        direct = np.asarray([source in {"strong_color", "weak_color"} for source in sources]) & (confidence >= 0.62)
        max_step = max(1.0, float(candidate.get("scan_step", 1.0))) * 1.5
        boundaries = [0, *(int(i) + 1 for i in np.flatnonzero((direct[1:] != direct[:-1]) | (np.diff(scan) > max_step))), len(poly)]
        for run_index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            run_record = {
                **record, "segment_index": run_index,
                "scan_range": [float(scan[start]), float(scan[end - 1])],
                "endpoints_xy": [poly[start].tolist(), poly[end - 1].tolist()],
            }
            if not direct[start]:
                reject(run_record, "unmeasured_or_inferred_segment")
                continue
            points = poly[start:end]
            if len(points) < 3 or float(scan[end - 1] - scan[start]) < 6.0:
                reject(run_record, "insufficient_continuous_segment_support")
                continue
            ranks = []
            for legacy_id, legacy in legacy_by_id.items():
                old = np.asarray(legacy.get("polyline", []), np.float64).reshape(-1, 2)
                old_scan = old @ scan_axis
                if len(old) < 2 or not np.all(np.diff(old_scan) > 1e-6):
                    continue
                if scan[start] < old_scan[0] - 1e-6 or scan[end - 1] > old_scan[-1] + 1e-6:
                    continue
                distances = np.linalg.norm(points - prediction(old, scan[start:end]), axis=1)
                ranks.append((float(np.median(distances)), float(np.percentile(distances, 95)), legacy_id))
            ranks.sort()
            if not ranks or ranks[0][0] > 3.0 or ranks[0][1] > 5.5:
                reject(run_record, "no_supported_same_identity_range")
                continue
            if len(ranks) > 1 and ranks[1][0] - ranks[0][0] < 1.5:
                reject(run_record, "ambiguous_line_identity")
                continue
            legacy_id = ranks[0][2]
            old = np.asarray(legacy_by_id[legacy_id]["polyline"], np.float64)
            old_scan = old @ scan_axis
            # Every measured point must stay in the same ordered slot, not merely its median.
            ordered = True
            for other_id, other in legacy_by_id.items():
                if other_id == legacy_id:
                    continue
                neighbor = np.asarray(other["polyline"], np.float64)
                neighbor_scan = neighbor @ scan_axis
                if len(neighbor) < 2 or not np.all(np.diff(neighbor_scan) > 1e-6):
                    continue
                within = (scan[start:end] >= neighbor_scan[0]) & (scan[start:end] <= neighbor_scan[-1])
                if not np.any(within):
                    continue
                values = scan[start:end][within]
                separation = (prediction(neighbor, values) - prediction(old, values)) @ cross_axis
                proposed_separation = (prediction(neighbor, values) - points[within]) @ cross_axis
                if np.any(separation * proposed_separation <= 0.0):
                    ordered = False
                    break
            if not ordered:
                reject({**run_record, "legacy_track_id": legacy_id}, "neighbor_order_conflict")
                continue
            proposals.setdefault(legacy_id, []).append({
                **run_record, "legacy_track_id": legacy_id, "points": points,
                "sources": sources[start:end], "confidence": confidence[start:end],
                "old_center_distance_p95": ranks[0][1],
            })

    result = []
    for track in output_tracks:
        if track.get("identity_status") != "legacy_preserved":
            result.append(track)
            continue
        legacy_id = str(track["id"])
        base = np.asarray(track["polyline"], np.float64)
        base_scan = base @ scan_axis
        merged = base.copy()
        sources = list(track["point_source"])
        geometry_sources = list(track["point_geometry_source"])
        confidence = np.asarray(track["point_confidence"], np.float64)
        accepted_runs = []
        runs = sorted(proposals.get(legacy_id, []), key=lambda item: item["scan_range"])
        competing = set()
        for left_index, left in enumerate(runs):
            for right_index in range(left_index + 1, len(runs)):
                right = runs[right_index]
                lo = max(left["scan_range"][0], right["scan_range"][0])
                hi = min(left["scan_range"][1], right["scan_range"][1])
                if hi <= lo:
                    continue
                values = np.linspace(lo, hi, max(3, int(np.ceil(hi - lo)) + 1))
                separation = np.linalg.norm(prediction(left["points"], values) - prediction(right["points"], values), axis=1)
                if float(np.max(separation)) > 1.0:
                    competing.update((left_index, right_index))
        for run_index, run in enumerate(runs):
            public = {key: value for key, value in run.items() if key not in {"points", "sources", "confidence"}}
            if run_index in competing:
                reject(public, "competing_measured_segments")
                continue
            lo, hi = run["scan_range"]
            selected = np.flatnonzero((base_scan >= lo) & (base_scan <= hi))
            if not len(selected):
                reject(public, "no_legacy_samples_in_supported_interval")
                continue
            proposed = merged.copy()
            proposed[selected] = prediction(run["points"], base_scan[selected])
            if support_masks is not None:
                strong, weak = support_masks
                centers, measured_sources, measured_confidence = [], [], []
                for index in selected:
                    tangent = _unit(base[min(len(base) - 1, int(index) + 3)] - base[max(0, int(index) - 3)])
                    normal = np.asarray([-tangent[1], tangent[0]], np.float64)
                    normal_alignment = float(normal @ cross_axis)
                    if abs(normal_alignment) < 0.45:
                        break
                    neighbor_distances = []
                    for other_id, other in legacy_by_id.items():
                        if other_id == legacy_id:
                            continue
                        neighbor = np.asarray(other["polyline"], np.float64)
                        neighbor_scan = neighbor @ scan_axis
                        if len(neighbor) >= 2 and np.all(np.diff(neighbor_scan) > 1e-6) and neighbor_scan[0] <= base_scan[index] <= neighbor_scan[-1]:
                            neighbor_distances.append(float(np.linalg.norm(prediction(neighbor, np.asarray([base_scan[index]]))[0] - base[index])))
                    radius = min(6.0, 0.45 * min(neighbor_distances)) if neighbor_distances else 6.0
                    offsets = np.arange(-radius, radius + 0.125, 0.25)
                    pixels = np.rint(base[index] + offsets[:, None] * normal).astype(int)
                    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < strong.shape[1]) & (pixels[:, 1] >= 0) & (pixels[:, 1] < strong.shape[0])
                    measurement = None
                    for mask, source, certainty in ((strong, "strong_color", 1.0), (weak, "weak_color", 0.62)):
                        color = np.zeros(len(offsets), bool)
                        color[inside] = mask[pixels[inside, 1], pixels[inside, 0]] > 0
                        hits = np.flatnonzero(color)
                        groups = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
                        closed = [group for group in groups if len(group) >= 2 and group[0] > 0 and group[-1] + 1 < len(offsets)]
                        if len(closed) != 1:
                            continue
                        group = closed[0]
                        offset = float((offsets[group[0]] + offsets[group[-1]]) * 0.5)
                        center = base[index] + (offset / normal_alignment) * cross_axis
                        if float(np.linalg.norm(center - proposed[index])) <= 1.25:
                            measurement = (center, source, certainty)
                        break
                    if measurement is None:
                        break
                    centers.append(measurement[0])
                    measured_sources.append(measurement[1])
                    measured_confidence.append(measurement[2])
                if len(centers) != len(selected):
                    reject(public, "color_center_not_uniquely_supported")
                    continue
                proposed[selected] = centers
            first, last = int(selected[0]), int(selected[-1])
            transitions = []
            if first > 0:
                before = _unit(base[first] - base[max(0, first - 2)])
                bridge = _unit(proposed[first] - proposed[first - 1])
                after = _unit(run["points"][min(2, len(run["points"]) - 1)] - run["points"][0])
                transitions.append(min(float(before @ bridge), float(bridge @ after), float(before @ after)))
            if last + 1 < len(base):
                before = _unit(run["points"][-1] - run["points"][max(0, len(run["points"]) - 3)])
                bridge = _unit(proposed[last + 1] - proposed[last])
                after = _unit(base[min(len(base) - 1, last + 2)] - base[last])
                transitions.append(min(float(before @ bridge), float(bridge @ after), float(before @ after)))
            if transitions and min(transitions) < 0.45:
                reject({**public, "minimum_connection_alignment": min(transitions)}, "incompatible_endpoint_tangents")
                continue
            merged = proposed
            source_scan = run["points"] @ scan_axis
            upper = np.minimum(np.searchsorted(source_scan, base_scan[selected]), len(source_scan) - 1)
            lower = np.maximum(upper - 1, 0)
            lower = np.where(np.isclose(source_scan[upper], base_scan[selected], atol=1e-8, rtol=0), upper, lower)
            for index, left, right in zip(selected, lower, upper):
                sources[int(index)] = "weak_color" if "weak_color" in {run["sources"][int(left)], run["sources"][int(right)]} else "strong_color"
                geometry_sources[int(index)] = "evidence_segment_center"
            confidence[selected] = np.minimum(run["confidence"][lower], run["confidence"][upper])
            if support_masks is not None:
                for index, source in zip(selected, measured_sources):
                    sources[int(index)] = source
                confidence[selected] = np.minimum(confidence[selected], measured_confidence)
            diagnostics.append({
                **public, "state": "adopted", "output_sample_count": len(selected),
                "output_scan_range": [float(base_scan[first]), float(base_scan[last])],
                "minimum_connection_alignment": min(transitions) if transitions else 1.0,
                "center_method": "same_identity_color_interval_midpoint" if support_masks is not None else "candidate_measured_center",
            })
            accepted_runs.append(run)
        updated = deepcopy(track)
        updated["segment_adoption"] = [item for item in diagnostics if item.get("legacy_track_id") == legacy_id]
        if accepted_runs:
            retained_gaps = []
            bins = list(map(int, track.get("scan_bins", [])))
            for pair in track.get("inferred_gaps", []):
                if len(pair) != 2 or len(bins) != len(base):
                    retained_gaps.append(pair)
                    continue
                left_index, right_index = bins.index(int(pair[0])), bins.index(int(pair[1]))
                covered = any(
                    run["scan_range"][0] <= base_scan[left_index]
                    and run["scan_range"][1] >= base_scan[right_index]
                    for run in accepted_runs
                )
                if not covered:
                    retained_gaps.append(pair)
            updated.update({
                "polyline": merged.tolist(), "point_source": sources,
                "point_geometry_source": geometry_sources, "point_confidence": confidence.tolist(),
                "extraction_provenance": "evidence_segments_with_retained_legacy",
                "evidence_status": "mixed_measured_and_retained",
                "length_px": round(float(np.linalg.norm(np.diff(merged, axis=0), axis=1).sum()), 3),
                "order_coord": float(np.median(merged @ cross_axis)),
                "adopted_segments": [run["points"].tolist() for run in accepted_runs],
                "segment_center_method": "same_identity_color_interval_midpoint" if support_masks is not None else "candidate_measured_center",
                "source_candidate_ids": sorted({str(value) for run in accepted_runs for value in run["source_candidate_ids"]}),
                "source_color_fragment_ids": sorted({int(value) for run in accepted_runs for value in run["source_color_fragment_ids"]}),
                "inferred_gaps": retained_gaps,
            })
            gap_edges = {tuple(map(int, pair)) for pair in retained_gaps}
            boundaries = [0, *(i + 1 for i in range(len(base) - 1) if len(bins) == len(base) and (bins[i], bins[i + 1]) in gap_edges), len(base)]
            updated["observed_segments"] = [merged[start:end].tolist() for start, end in zip(boundaries[:-1], boundaries[1:]) if end - start >= 2]
            # Existing scan bins and gaps still refer to the unchanged scan sample positions.
            updated.pop("observed_polyline", None)
        result.append(updated)
    return result, diagnostics


def _reconcile_legacy_coverage(
    candidates: list[dict[str, Any]],
    legacy_tracks: list[dict[str, Any]],
    scan_axis: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected: set[int] = set()
    claimed_candidates: set[int] = set()
    diagnostics = []
    candidate_polys = [np.asarray(item.get("polyline", []), np.float32).reshape(-1, 2) for item in candidates]

    for legacy in legacy_tracks:
        legacy_poly = np.asarray(legacy.get("polyline", []), np.float32).reshape(-1, 2)
        if len(legacy_poly) < 2:
            continue
        legacy_scan = legacy_poly @ scan_axis
        legacy_span = max(float(np.ptp(legacy_scan)), 1e-6)
        matches = []
        for index, candidate_poly in enumerate(candidate_polys):
            if index in selected or len(candidate_poly) < 2:
                continue
            median, p95, overlap = _shared_scan_track_error(candidate_poly, legacy_poly, scan_axis)
            coverage = min(1.0, float(np.ptp(candidate_poly @ scan_axis)) / legacy_span)
            if overlap >= 0.75 and median <= 3.0 and p95 <= 5.5 and coverage >= 0.68:
                matches.append((median, p95, coverage, index))
        matches.sort()
        if not matches:
            diagnostics.append({"legacy_track_id": legacy.get("id"), "state": "retained_legacy_no_complete_trace"})
            continue

        claimed_candidates.update(item[3] for item in matches)
        split = []
        for match in matches:
            index = match[3]
            candidate = candidates[index]
            if len(candidate.get("crossing_ids", [])) < 2:
                continue
            if match[2] < 0.75:
                continue
            split.append(match)
        split_pair = None
        for left_pos, left in enumerate(split):
            for right in split[left_pos + 1:]:
                left_poly, right_poly = candidate_polys[left[3]], candidate_polys[right[3]]
                median, p95, overlap = _shared_scan_track_error(left_poly, right_poly, scan_axis)
                if overlap >= 0.75 and median >= 2.25 and p95 >= 2.25:
                    split_pair = (left, right)
                    break
            if split_pair:
                break

        chosen = list(split_pair) if split_pair else [matches[0]]
        if split_pair:
            for item in chosen:
                selected.add(item[3])
            diagnostics.append({
                "legacy_track_id": legacy.get("id"),
                "state": "split_from_independent_ridges",
                "candidate_ids": [candidates[item[3]].get("id") for item in chosen],
                "coverage": [round(float(item[2]), 4) for item in chosen],
                "center_error_px": [round(float(item[0]), 4) for item in chosen],
            })
            continue

        best = chosen[0]
        candidate_scan = candidate_polys[best[3]] @ scan_axis
        legacy_step = float(legacy.get("scan_step", candidates[best[3]].get("scan_step", 4.0)))
        endpoint_tolerance = max(2.0, 1.5 * legacy_step)
        uncovered_start = max(0.0, float(np.min(candidate_scan) - np.min(legacy_scan)))
        uncovered_end = max(0.0, float(np.max(legacy_scan) - np.max(candidate_scan)))
        partial_trace = max(uncovered_start, uncovered_end) > endpoint_tolerance
        if not partial_trace:
            selected.add(best[3])
        diagnostics.append({
            "legacy_track_id": legacy.get("id"),
            "state": "retained_legacy_partial_trace" if partial_trace else "replaced_by_evidence_trace",
            "candidate_ids": [candidates[best[3]].get("id")],
            "coverage": [round(float(best[2]), 4)],
            "center_error_px": [round(float(best[0]), 4)],
            "uncovered_start_px": round(uncovered_start, 3),
            "uncovered_end_px": round(uncovered_end, 3),
            "endpoint_tolerance_px": round(endpoint_tolerance, 3),
        })

    output = [candidate for index, candidate in enumerate(candidates) if index in selected]
    for legacy in legacy_tracks:
        if not any(item.get("legacy_track_id") == legacy.get("id") for item in diagnostics):
            continue
        record = next(item for item in diagnostics if item.get("legacy_track_id") == legacy.get("id"))
        if record.get("state") not in {"retained_legacy_no_complete_trace", "retained_legacy_partial_trace"}:
            continue
        provenance = (
            "legacy_fallback_partial_evidence_trace"
            if record.get("state") == "retained_legacy_partial_trace"
            else "legacy_fallback_incomplete_evidence_trace"
        )
        output.append(_retained_scan_track(legacy, provenance))

    positions = sorted(float(track.get("order_coord", 0.0)) for track in legacy_tracks)
    gaps = [right - left for left, right in zip(positions[:-1], positions[1:]) if right > left]
    pitch = float(np.median(gaps)) if gaps else 24.0
    minimum_edge_gap = _minimum_edge_slot_gap(pitch)
    slot_candidates: dict[int, list[int]] = {}
    slot_diagnostics = []
    for index, candidate in enumerate(candidates):
        if index in selected or index in claimed_candidates:
            continue
        if len(candidate.get("crossing_ids", [])) < 2:
            slot_diagnostics.append({"candidate_id": candidate.get("id"), "state": "unverified_no_crossing_support"})
            continue
        coord = float(candidate.get("order_coord", 0.0))
        slot = int(np.searchsorted(positions, coord))
        if slot == 0:
            edge_gap = positions[0] - coord if positions else 0.0
            valid_slot = bool(positions and minimum_edge_gap <= edge_gap <= 1.35 * pitch)
        elif slot >= len(positions):
            edge_gap = coord - positions[-1] if positions else 0.0
            valid_slot = bool(positions and minimum_edge_gap <= edge_gap <= 1.35 * pitch)
        else:
            gap = positions[slot] - positions[slot - 1]
            offset = coord - positions[slot - 1]
            valid_slot = gap >= 1.55 * pitch and 0.18 * gap <= offset <= 0.82 * gap
        if valid_slot:
            slot_candidates.setdefault(slot, []).append(index)
            slot_diagnostics.append({"candidate_id": candidate.get("id"), "state": "candidate_in_unique_empty_slot", "slot": slot})
        else:
            record = {"candidate_id": candidate.get("id"), "state": "no_unique_empty_slot", "slot": slot}
            if slot == 0 or slot >= len(positions):
                record.update({"edge_gap_px": round(float(edge_gap), 3), "minimum_edge_gap_px": round(float(minimum_edge_gap), 3)})
                if edge_gap < minimum_edge_gap:
                    record["state"] = "edge_slot_gap_too_small"
            slot_diagnostics.append(record)

    for slot, indices in slot_candidates.items():
        ranked = sorted(
            indices,
            key=lambda index: (
                len(candidates[index].get("crossing_ids", [])),
                int(candidates[index].get("pixel_support", {}).get("strong", 0)),
                float(candidates[index].get("length_px", 0.0)),
            ),
            reverse=True,
        )
        if len(ranked) > 1:
            first, second = ranked[:2]
            first_rank = (
                len(candidates[first].get("crossing_ids", [])),
                int(candidates[first].get("pixel_support", {}).get("strong", 0)),
            )
            second_rank = (
                len(candidates[second].get("crossing_ids", [])),
                int(candidates[second].get("pixel_support", {}).get("strong", 0)),
            )
            if first_rank == second_rank:
                slot_diagnostics.append({"state": "ambiguous_multiple_candidates", "slot": slot, "candidate_ids": [candidates[index].get("id") for index in ranked]})
                continue
        chosen = ranked[0]
        output.append(candidates[chosen])
        slot_diagnostics.append({"candidate_id": candidates[chosen].get("id"), "state": "accepted_new_line", "slot": slot})

    diagnostics.append({"state": "new_line_slot_review", "candidates": slot_diagnostics})
    return output, diagnostics


def _minimum_edge_slot_gap(local_pitch: float) -> float:
    """Require a small but resolvable separation at the outermost grid slots."""
    return max(2.5, min(4.0, 0.18 * max(float(local_pitch), 0.0)))


def _scan_tracks(
    mask: np.ndarray,
    axis: np.ndarray,
    family: str,
    *,
    min_component_area: int = 4,
    min_track_length_px: float | None = None,
    min_span_bins: int = 5,
    relative_min_fraction: float = 0.32,
    max_empty_bins: int = 2,
    point_confidence: float = 1.0,
    cross_gap_px: float | None = None,
    association_revision: str | None = None,
    observation_source_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if association_revision not in {None, NEAR_LINE_ASSOCIATION_REVISION}:
        raise ValueError("invalid_association_revision")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep_component = np.zeros(len(stats), dtype=bool)
    keep_component[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_component_area
    fragments = [{"family": family, "fragment_id": int(i), "area_px": int(stats[i, cv2.CC_STAT_AREA]), "bbox": [int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]), int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])], "state": "small_unassigned"} for i in range(1, len(stats)) if not keep_component[i]]
    ys, xs = np.where(keep_component[labels])
    if len(xs) < 20:
        return [], [], fragments
    points = np.column_stack([xs, ys]).astype(np.float32)
    normal = _screen_normal(axis)
    scan_axis, cross_axis = (axis, normal) if family == "meridian" else (normal, axis)
    scan, cross = points @ scan_axis, points @ cross_axis
    step = max(3.0, min(5.0, max(mask.shape) / 220.0))
    cross_gap = max(4.5, step * 1.15) if cross_gap_px is None else max(0.25, float(cross_gap_px))
    association_events: list[dict[str, Any]] = []
    if association_revision == NEAR_LINE_ASSOCIATION_REVISION:
        maturity_length_px = (min_track_length_px if min_track_length_px is not None
                              else max(22.0, 0.025 * float(np.hypot(*mask.shape))))
        tracks, observations, links, association_events = _scan_near_line_tracks(
            points, scan, cross, scan_axis, cross_axis, labels, xs, ys, family, step,
            max_empty_bins, min_span_bins, maturity_length_px,
            observation_source_id=observation_source_id,
        )
    else:
        bins = np.floor((scan - float(scan.min())) / step).astype(np.int32)
        bin_order = np.argsort(bins, kind="stable")
        ordered_bins = bins[bin_order]
        starts = np.searchsorted(ordered_bins, np.arange(int(bins.max()) + 1), side="left")
        ends = np.searchsorted(ordered_bins, np.arange(int(bins.max()) + 1), side="right")
        observations: list[list[dict[str, Any]]] = [[] for _ in range(int(bins.max()) + 1)]
        for bin_id, (start, end) in enumerate(zip(starts, ends)):
            if end <= start:
                continue
            idx = bin_order[start:end]
            order = idx[np.argsort(cross[idx])]
            groups = np.split(order, np.flatnonzero(np.diff(cross[order]) > cross_gap) + 1)
            for group in groups:
                if not len(group):
                    continue
                xy = np.median(points[group], axis=0).astype(np.float32)
                src_ids = np.unique(labels[ys[group], xs[group]])
                observations[bin_id].append({
                    "xy": xy,
                    "cross": float(np.median(cross[group])),
                    "source_fragments": [int(x) for x in src_ids if x > 0],
                })
            observations[bin_id].sort(key=lambda item: item["cross"])

        tracks: list[dict[str, Any]] = []
        links: list[dict[str, Any]] = []
        for bin_id, candidates in enumerate(observations):
            active_ids = [i for i, tr in enumerate(tracks) if bin_id - tr["last_bin"] <= max_empty_bins + 1]
            active_ids.sort(key=lambda i: tracks[i]["last_cross"])
            active = [tracks[i] for i in active_ids]
            max_age = max((bin_id - tr["last_bin"] - 1 for tr in active), default=0)
            limit = max(8.0, (step * 1.5 + 2.0) * (1 + max_age))
            matches = _ordered_match(active, candidates, limit) if active and candidates else []
            matched_candidates = set()
            for ai, ci in matches:
                tr, obs = tracks[active_ids[ai]], candidates[ci]
                gap_bins = bin_id - tr["last_bin"] - 1
                gap_px = float(np.linalg.norm(obs["xy"] - tr["points"][-1]))
                if gap_bins > 0 and gap_px > step * 1.8:
                    tr["inferred"] = True
                    tr.setdefault("inferred_gaps", []).append([int(tr["last_bin"]), int(bin_id)])
                    links.append({"track_id": int(active_ids[ai]), "from_bin": int(tr["last_bin"]), "to_bin": int(bin_id), "gap_px": round(gap_px, 2), "status": "inferred"})
                tr["points"].append(obs["xy"])
                tr["bins"].append(bin_id)
                tr["source_fragments"].update(obs["source_fragments"])
                tr["last_bin"], tr["last_cross"] = bin_id, obs["cross"]
                matched_candidates.add(ci)
            for ci, obs in enumerate(candidates):
                if ci not in matched_candidates:
                    tracks.append({
                        "points": [obs["xy"]], "bins": [bin_id], "source_fragments": set(obs["source_fragments"]),
                        "last_bin": bin_id, "last_cross": obs["cross"], "inferred": False, "inferred_gaps": [],
                    })

    full_diag = float(np.hypot(*mask.shape))
    kept, rejected = [], []
    for tr in tracks:
        poly = np.asarray(tr["points"], np.float32)
        if len(poly) < 2:
            rejected.append({"polyline": poly.tolist(), "source_fragments": sorted(tr["source_fragments"]), "reason": "single_observation"})
            continue
        arc = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
        span = int(tr["bins"][-1] - tr["bins"][0])
        item = {
            "family": family, "polyline": poly.tolist(), "length_px": round(arc, 2),
            "order_coord": float(np.median(poly @ cross_axis)), "source_fragments": sorted(tr["source_fragments"]),
            "status": "observed_with_inferred_gaps" if tr["inferred"] else "observed",
            "scan_bins": [int(x) for x in tr["bins"]],
            "scan_bin_origin": float(scan.min()),
            "scan_step": float(step),
            "inferred_gaps": tr["inferred_gaps"],
            "confidence": round(min(1.0, span / max(1, len(observations))), 3),
            "point_confidence": [float(point_confidence)] * len(poly),
        }
        if association_revision == NEAR_LINE_ASSOCIATION_REVISION:
            item["association_revision"] = association_revision
            item["association_track_index"] = int(tr.get("association_track_index", -1))
            item["association_identity_key"] = str(tr.get("association_identity_key", ""))
            item["scan_observations"] = deepcopy(tr.get("scan_observations", []))
            item["fine_observation_count"] = int(tr.get("fine_observation_count", 0))
            item["fine_observations"] = deepcopy(tr.get("fine_observations", []))
            item["fine_support_intervals"] = deepcopy(tr.get("fine_support_intervals", []))
            item["fine_inferred_gaps"] = deepcopy(tr.get("fine_inferred_gaps", []))
        min_length = min_track_length_px if min_track_length_px is not None else max(22.0, 0.025 * full_diag)
        if association_revision == NEAR_LINE_ASSOCIATION_REVISION:
            item["_scan_span_bins"] = int(span)
            item["id"] = f"{family[0]}_scan_{len(kept) + len(rejected):04d}"
            kept.append(item)
        elif arc < min_length or span < min_span_bins:
            item["reason"] = "short_track"
            rejected.append(item)
        else:
            kept.append(item)
    if association_revision == NEAR_LINE_ASSOCIATION_REVISION and kept:
        # Join locally unique scan fragments before applying length filters.
        # Otherwise a real line split by short ambiguous runs is rejected piece
        # by piece and never reaches the existing fragment linker.
        context = {"tracks": {"meridian": [], "latitude": []}}
        eligible_context = [
            item for item in kept
            if float(item.get("length_px", 0.0)) >= min_length
            and int(item.get("_scan_span_bins", 0)) >= min_span_bins
        ]
        # Short fragments are all eligible as join candidates, but they must
        # not define the local line pitch used to rank those joins. Estimate
        # pitch from the upper quartile of supported tracks so a fragmented
        # true line cannot distort the spacing prior for its own recovery.
        if eligible_context:
            stable_length_floor = float(np.percentile(
                [float(item.get("length_px", 0.0)) for item in eligible_context], 75,
            ))
            context["tracks"][family] = [
                item for item in eligible_context
                if float(item.get("length_px", 0.0)) >= stable_length_floor
            ]
        joined, join_diag = _join_local_track_fragments(
            kept, context, family=family, scan_axis=scan_axis, cross_axis=cross_axis,
            max_bridge_gap_px=step * (max_empty_bins + 1),
        )
        links.extend({"family": family, **item} for item in join_diag.get("joins", []))
        filtered = []
        for item in joined:
            poly = np.asarray(item.get("polyline", []), np.float64).reshape(-1, 2)
            arc = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()) if len(poly) > 1 else 0.0
            span = int(np.ptp(poly @ scan_axis) / max(float(step), 1e-8)) if len(poly) > 1 else 0
            item["length_px"] = round(arc, 2)
            item.pop("_scan_span_bins", None)
            if item.get("inferred_links"):
                item["status"] = "observed_with_inferred_gaps"
                confidence = np.asarray(item.get("point_confidence", []), np.float64)
                if len(confidence):
                    item["confidence"] = float(np.mean(confidence))
            if arc < min_length or span < min_span_bins:
                item["reason"] = "short_track"
                rejected.append(item)
            else:
                filtered.append(item)
        kept = filtered
    if kept and relative_min_fraction > 0:
        reference = float(np.percentile([rec["length_px"] for rec in kept], 75))
        min_track_length = max(22.0, relative_min_fraction * reference)
        retained = []
        for rec in kept:
            if rec["length_px"] >= min_track_length:
                retained.append(rec)
            else:
                rec["reason"] = "below_relative_length"
                rejected.append(rec)
        kept = retained
    scan_dir = scan_axis
    attached = []
    for fragment in rejected:
        poly = np.asarray(fragment.get("polyline", []), np.float32).reshape(-1, 2)
        if len(poly) < 2 or len(kept) < 1:
            fragment["state"] = "unassigned"
            fragments.append(fragment)
            continue
        claimed_sources = set().union(*(set(rec["source_fragments"]) for rec in kept))
        if claimed_sources.intersection(fragment.get("source_fragments", [])):
            fragment["state"] = "unassigned_shared_source"
            fragments.append(fragment)
            continue
        frag_dir = _principal_direction(poly)
        if abs(float(np.dot(frag_dir, scan_dir))) < 0.55:
            fragment["state"] = "unassigned_direction_mismatch"
            fragments.append(fragment)
            continue
        ranked = sorted((_poly_distance(poly, np.asarray(rec["polyline"], np.float32)), i) for i, rec in enumerate(kept))
        limit = max(4.0, step)
        if ranked[0][0] > limit or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < max(2.0, step * 0.35)):
            fragment["state"] = "unassigned_ambiguous"
            fragments.append(fragment)
            continue
        target = kept[ranked[0][1]]
        points_by_bin = dict(zip(map(int, target.get("scan_bins", [])), np.asarray(target["polyline"], np.float32)))
        for bin_id, point in zip(map(int, fragment.get("scan_bins", [])), poly):
            points_by_bin.setdefault(bin_id, point)
        merged_bins = sorted(points_by_bin)
        merged = np.asarray([points_by_bin[bin_id] for bin_id in merged_bins], np.float32)
        target["polyline"] = merged.tolist()
        target["scan_bins"] = merged_bins
        target["point_confidence"] = [float(point_confidence)] * len(merged)
        target["inferred_gaps"] = [[int(a), int(b)] for a, b in zip(merged_bins[:-1], merged_bins[1:]) if b - a > 1]
        target["length_px"] = round(float(np.linalg.norm(np.diff(merged, axis=0), axis=1).sum()), 2)
        target["source_fragments"] = sorted(set(target["source_fragments"]) | set(fragment.get("source_fragments", [])))
        target["status"] = "observed_with_inferred_gaps"
        attached.append({"family": family, "target_sources": target["source_fragments"], "fragment_sources": fragment.get("source_fragments", []), "distance_px": round(ranked[0][0], 2), "state": "unique_rejoin"})
        fragment["state"] = "rejoined_unique"
        fragments.append(fragment)
    kept.sort(key=lambda rec: rec["order_coord"])
    kept_track_ids = {}
    kept_identity_ids = {}
    for i, rec in enumerate(kept):
        rec["id"] = f"{family[0]}{i:02d}"
        identity_key = str(rec.get("association_identity_key", ""))
        if identity_key:
            kept_identity_ids[identity_key] = rec["id"]
        if rec.get("association_track_index", -1) >= 0:
            kept_track_ids[int(rec["association_track_index"])] = rec["id"]
        for observation in rec.get("fine_observations", []):
            observation["track_id"] = rec["id"]
            observation["association_track_index"] = int(rec.get("association_track_index", -1))
            observation["association_identity_key"] = identity_key
    deduplicated_events: dict[tuple[Any, ...], dict[str, Any]] = {}
    for event in association_events:
        raw_indices = event.pop("track_indices", [])
        event.setdefault("track_ids", [kept_track_ids.get(int(index)) for index in raw_indices])
        identity_keys = [str(value) for value in event.get("track_identity_keys", [])]
        if identity_keys:
            event["track_ids"] = [kept_identity_ids.get(key) for key in identity_keys]
        if event.get("final_status") == "identity_unresolved":
            event["state"] = "association_ambiguous"
        physical_observation = str(event.get("candidate_observation_id", ""))
        event_identity = tuple(identity_keys or event.get("track_ids", []))
        signature = (
            (physical_observation, str(event.get("decision", "")), event_identity)
            if physical_observation else
            (str(event.get("family", family)), event.get("fine_bin"),
             str(event.get("decision", "")), event_identity)
        )
        previous = deduplicated_events.get(signature)
        if previous is None:
            event["directions"] = [str(event["direction"])] if event.get("direction") else []
            deduplicated_events[signature] = event
        else:
            direction = str(event.get("direction", ""))
            if direction and direction not in previous["directions"]:
                previous["directions"].append(direction)
            if event.get("later_separation_observed"):
                previous["later_separation_observed"] = True
                previous["resolution"] = event.get("resolution")
                existing = previous.setdefault("resolved_by_observation_ids", [])
                existing.extend(value for value in event.get("resolved_by_observation_ids", []) if value not in existing)
    return kept, links, fragments + attached + list(deduplicated_events.values())


def _scan_near_line_tracks(
    points: np.ndarray,
    scan: np.ndarray,
    cross: np.ndarray,
    scan_axis: np.ndarray,
    cross_axis: np.ndarray,
    labels: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    family: str,
    coarse_step: float,
    max_empty_bins: int,
    min_span_bins: int,
    min_track_length_px: float,
    observation_source_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Trace from a persistent clear slice and keep newborn runs provisional."""
    scan_origin = float(scan.min())
    fine_step = min(1.0, float(coarse_step))
    coarse_substeps = max(1, int(np.ceil(coarse_step / fine_step)))
    fine_bins = np.floor((scan - scan_origin) / fine_step).astype(np.int32)
    fine_count = int(fine_bins.max()) + 1
    ordered = np.argsort(fine_bins, kind="stable")
    sorted_bins = fine_bins[ordered]
    starts = np.searchsorted(sorted_bins, np.arange(fine_count), side="left")
    ends = np.searchsorted(sorted_bins, np.arange(fine_count), side="right")
    observations: list[list[dict[str, Any]]] = [[] for _ in range(fine_count)]
    # This is the largest projected separation between 8-connected pixel centers,
    # plus a small allowance for float projection; larger gaps are separate runs.
    connected_pixel_span = float(np.abs(cross_axis).sum())
    run_gap = connected_pixel_span + 0.25
    source_labels = labels[ys, xs]
    for fine_bin, (start, end) in enumerate(zip(starts, ends)):
        if end <= start:
            continue
        indices = ordered[start:end]
        run_order = indices[np.argsort(cross[indices], kind="stable")]
        groups = np.split(run_order, np.flatnonzero(np.diff(cross[run_order]) > run_gap) + 1)
        scan_center = scan_origin + (fine_bin + 0.5) * fine_step
        coarse_bin = int(np.floor((scan_center - scan_origin) / coarse_step))
        for group in groups:
            if not len(group):
                continue
            src_ids = np.unique(source_labels[group])
            scan_offsets = scan[group].astype(np.float64) - scan_center
            cross_values = cross[group].astype(np.float64)
            scan_energy = float(np.dot(scan_offsets, scan_offsets))
            slope = float(np.dot(scan_offsets, cross_values - np.median(cross_values)) / scan_energy) if scan_energy > 1e-8 else 0.0
            cross_center = float(np.median(cross_values - slope * scan_offsets))
            cross_residual = cross_values - (cross_center + slope * scan_offsets)
            residual_width = float(np.percentile(cross_residual, 90) - np.percentile(cross_residual, 10))
            xy = (scan_axis * scan_center + cross_axis * cross_center).astype(np.float32)
            cross_min, cross_max = float(np.min(cross_values)), float(np.max(cross_values))
            observations[fine_bin].append({
                "xy": xy,
                "cross": cross_center,
                "cross_width_px": residual_width,
                "run_width_px": cross_max - cross_min,
                "cross_min_px": cross_min,
                "cross_max_px": cross_max,
                "support_pixels": int(len(group)),
                "source_fragments": [int(value) for value in src_ids if value > 0],
                "fine_bin": int(fine_bin),
                "coarse_bin": coarse_bin,
                "scan_value_px": float(scan_center),
            })
        observations[fine_bin].sort(key=lambda item: item["cross"])
        for interval_index, observation in enumerate(observations[fine_bin]):
            observation["scan_interval_index"] = int(interval_index)
            observation["observation_id"] = (
                f"{observation_source_id or 'unknown-rgb'}:{family}:{int(fine_bin)}:{int(interval_index)}"
            )
            observation["association_state"] = "direct"

    events: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    max_fine_age = (max_empty_bins + 1) * coarse_substeps
    pixel_uncertainty = max(0.25, connected_pixel_span * 0.25)
    coarse_counts = np.asarray([len(layer) for layer in observations], np.int32)
    stable_counts = np.asarray([
        np.median(coarse_counts[max(0, index - min_span_bins * coarse_substeps // 2):
                                min(fine_count, index + min_span_bins * coarse_substeps // 2 + 1)])
        for index in range(fine_count)
    ], np.float64)
    best_score = float(np.max(stable_counts))
    anchor_candidates = np.flatnonzero(stable_counts >= best_score - 1e-9)
    image_center = 0.5 * max(0, fine_count - 1)
    anchor_bin = min(anchor_candidates.tolist(), key=lambda index: (
        -len(observations[index]),
        -sum(item["support_pixels"] for item in observations[index]),
        abs(index - image_center), index,
    ))
    maturity_span = max(1, int(min_span_bins))
    minimum_length = max(float(min_track_length_px), 1.0)

    def is_mature(track: dict[str, Any]) -> bool:
        bins = {int(record["coarse_bin"]) for record in track["sample_records"]}
        arc = float(np.linalg.norm(np.diff(np.asarray(track["points"], np.float64), axis=0), axis=1).sum())
        return len(bins) >= maturity_span and arc >= minimum_length

    def make_track(observation: dict[str, Any], rank_cross: float, seed_id: int | None, direction: int) -> dict[str, Any]:
        return {
            "points": [observation["xy"]], "bins": [int(observation["fine_bin"])],
            "widths": [float(observation["cross_width_px"])], "residuals": [],
            "sample_records": [observation], "source_fragments": set(observation["source_fragments"]),
            "last_bin": int(observation["fine_bin"]), "last_coarse_bin": int(observation["coarse_bin"]),
            "last_cross": float(observation["cross"]), "rank_cross": float(rank_cross),
            "seed_id": seed_id, "direction": direction,
        }

    def trace(direction: int) -> list[dict[str, Any]]:
        seeds = [make_track(observation, observation["cross"], seed_id, direction)
                 for seed_id, observation in enumerate(observations[anchor_bin])]
        tracks = list(seeds)
        recent_fusions: list[dict[str, Any]] = []
        recent_separated_ancestry: list[dict[str, Any]] = []
        fusion_events_by_id: dict[str, dict[str, Any]] = {}

        def track_identity_key(track_index: int) -> str:
            track = tracks[int(track_index)]
            seed_id = track.get("seed_id")
            direction_name = "forward" if direction > 0 else "backward"
            if seed_id is not None:
                return f"{family}:seed:{int(seed_id)}"
            return f"{family}:{direction_name}:trace:{int(track_index)}"

        indices = range(anchor_bin + direction, fine_count if direction > 0 else -1, direction)
        for fine_bin in indices:
            candidates = observations[fine_bin]
            if not candidates:
                continue
            scan_value = scan_origin + (fine_bin + 0.5) * fine_step
            coarse_bin = int(np.floor((scan_value - scan_origin) / coarse_step))

            def last_supported(track: dict[str, Any], direct_key: str, ambiguous_key: str) -> int:
                direct = int(track[direct_key])
                ambiguous = int(track.get(ambiguous_key, direct))
                return max(direct, ambiguous) if direction > 0 else min(direct, ambiguous)

            active_ids = [index for index, track in enumerate(tracks)
                          if abs(fine_bin - last_supported(track, "last_bin", "last_ambiguous_bin")) <= max_fine_age]
            for index in active_ids:
                tracks[index]["predicted_cross"] = _local_cross_prediction(
                    tracks[index], scan_value, scan_axis, cross_axis,
                )
            active_ids.sort(key=lambda index: (tracks[index]["rank_cross"], index))
            mature_ids = [index for index in active_ids if is_mature(tracks[index])]
            provisional_ids = [index for index in active_ids if index not in set(mature_ids)]

            def limits_for(ids: list[int], neighbor_ids: list[int]) -> np.ndarray:
                values = []
                def last_jointly_observed_gap(first_id: int, second_id: int) -> float | None:
                    first_records = {
                        int(record["fine_bin"]): float(record["cross"])
                        for record in tracks[first_id]["sample_records"]
                    }
                    second_records = {
                        int(record["fine_bin"]): float(record["cross"])
                        for record in tracks[second_id]["sample_records"]
                    }
                    common = sorted(set(first_records) & set(second_records))
                    if not common:
                        return None
                    last_common = common[-1] if direction > 0 else common[0]
                    return abs(first_records[last_common] - second_records[last_common])

                for track_id in ids:
                    last_supported_coarse = last_supported(
                        tracks[track_id], "last_coarse_bin", "last_ambiguous_coarse_bin",
                    )
                    age = max(0, abs(coarse_bin - last_supported_coarse) - 1)
                    limit = max(8.0, (coarse_step * 1.5 + 2.0) * (1 + age))
                    # Use the latest shared direct measurement for neighbour
                    # spacing. Extrapolated paths must not shrink a mature
                    # identity's search range after its partner is missing.
                    neighbor_gaps = [
                        gap for other_id in neighbor_ids if other_id != track_id
                        if (gap := last_jointly_observed_gap(track_id, other_id)) is not None
                    ]
                    if neighbor_gaps:
                        resolvable_floor = max(pixel_uncertainty, connected_pixel_span)
                        limit = min(limit, max(resolvable_floor, 0.45 * min(neighbor_gaps)))
                    values.append(limit)
                return np.asarray(values, np.float64)

            mature_order_ids = sorted(
                mature_ids, key=lambda index: (tracks[index]["rank_cross"], index),
            )
            identity_order_conflict_ids: set[int] = set()
            for first_id, second_id in zip(mature_order_ids[:-1], mature_order_ids[1:]):
                first_prediction = float(tracks[first_id]["predicted_cross"])
                second_prediction = float(tracks[second_id]["predicted_cross"])
                if first_prediction >= second_prediction:
                    identity_order_conflict_ids.update((first_id, second_id))
                    events.append({
                        "family": family, "fine_bin": int(fine_bin),
                        "scan_value_px": float(scan_value), "coarse_bin": coarse_bin,
                        "state": "association_ambiguous",
                        "decision": "mature_identity_prediction_order_inversion",
                        "track_indices": [int(first_id), int(second_id)],
                        "predicted_cross_px": [first_prediction, second_prediction],
                        "resolution": "direct_assignment_suspended_for_scan_layer",
                    })
            mature_match_ids = [index for index in mature_ids
                                if index not in identity_order_conflict_ids]
            mature = [tracks[index] for index in mature_match_ids]
            mature_all_limits = limits_for(mature_ids, mature_ids)
            mature_limits = limits_for(mature_match_ids, mature_ids)
            continuity_limit = connected_pixel_span + fine_step + 1e-6
            recent_fusions = [
                item for item in recent_fusions
                if abs(float(scan_value) - float(item["scan_value_px"])) <= continuity_limit
            ]
            recent_separated_ancestry = [
                item for item in recent_separated_ancestry
                if abs(float(scan_value) - float(item["scan_value_px"])) <= continuity_limit
            ]
            inherited_by_candidate: dict[int, dict[str, set[Any]]] = {}
            for candidate_index, candidate in enumerate(candidates):
                candidate_sources = set(map(int, candidate.get("source_fragments", [])))
                inherited_tracks: set[int] = set()
                inherited_events: set[str] = set()
                for previous in recent_fusions:
                    if not candidate_sources.intersection(previous["source_fragments"]):
                        continue
                    cross_gap = max(
                        float(previous["cross_min_px"]) - float(candidate["cross_max_px"]),
                        float(candidate["cross_min_px"]) - float(previous["cross_max_px"]),
                        0.0,
                    )
                    if cross_gap <= continuity_limit:
                        inherited_tracks.update(previous["track_indices"])
                        inherited_events.update(previous["event_ids"])
                if inherited_tracks:
                    inherited_by_candidate[candidate_index] = {
                        "track_indices": inherited_tracks,
                        "event_ids": inherited_events,
                    }
            # Establish physical merge ancestry from observed intervals, not
            # only from whichever mature predictions happen to be active on
            # the merge scan. Connected-component labels are image-local and
            # shared by both branches even when they touch only elsewhere.
            # Therefore a later wide interval from that component remains
            # ambiguous until two separated intervals reappear.
            for candidate_index, candidate in enumerate(candidates):
                candidate_sources = set(map(int, candidate.get("source_fragments", [])))
                for previous in recent_separated_ancestry:
                    if not candidate_sources.intersection(previous["source_fragments"]):
                        continue
                    # A separated pair is only merge ancestry when the current
                    # physical interval spans both branches. Its two ordinary
                    # narrow intervals must remain independently assignable.
                    if (float(candidate["cross_min_px"])
                            > float(previous["cross_min_px"]) + continuity_limit
                            or float(candidate["cross_max_px"])
                            < float(previous["cross_max_px"]) - continuity_limit):
                        continue
                    inherited = inherited_by_candidate.setdefault(candidate_index, {
                        "track_indices": set(), "event_ids": set(),
                    })
                    inherited["track_indices"].update(previous["track_indices"])
                    inherited["event_ids"].update(previous.get("event_ids", set()))

            # A merge remains ambiguous while it is represented by one physical
            # interval. Direct evidence resumes only when the same ancestry is
            # observed as multiple separated intervals with unique ordered
            # predictions for distinct tracks.
            split_resolutions: dict[int, int] = {}
            grouped_inherited: dict[tuple[int, ...], list[int]] = {}
            for candidate_index, inherited in inherited_by_candidate.items():
                key = tuple(sorted(int(value) for value in inherited["track_indices"]))
                if len(key) >= 2:
                    grouped_inherited.setdefault(key, []).append(candidate_index)
            for ancestry, candidate_ids in grouped_inherited.items():
                candidate_matches: list[tuple[int, int]] = []
                for candidate_index in candidate_ids:
                    candidate = candidates[candidate_index]
                    hits = [
                        track_index for track_index in ancestry
                        if track_index in active_ids
                        and abs(float(tracks[track_index]["predicted_cross"])
                                - float(candidate["cross"]))
                        <= max(1.5, 0.5 * float(candidate["run_width_px"]) + 0.5 * connected_pixel_span)
                    ]
                    if len(hits) == 1:
                        candidate_matches.append((candidate_index, hits[0]))
                if len(candidate_matches) < 2 or len({track_index for _, track_index in candidate_matches}) < 2:
                    continue
                selected_candidates = [candidates[index] for index, _ in candidate_matches]
                separated = all(
                    max(
                        float(first["cross_min_px"]) - float(second["cross_max_px"]),
                        float(second["cross_min_px"]) - float(first["cross_max_px"]),
                        0.0,
                    ) > connected_pixel_span + 0.25
                    for i, first in enumerate(selected_candidates)
                    for second in selected_candidates[i + 1:]
                )
                if separated:
                    split_resolutions.update(candidate_matches)
            fusion_ids = [
                index for index in active_ids
                if (is_mature(tracks[index]) or tracks[index].get("seed_id") is not None)
            ]
            contested_candidate_events: dict[int, list[dict[str, Any]]] = {}
            ambiguous_candidate_ids: set[int] = set()
            for candidate_index, candidate in enumerate(candidates):
                covered = []
                for track_id in fusion_ids:
                    track = tracks[track_id]
                    predicted = float(track["predicted_cross"])
                    width = float(np.median(track["widths"][-7:]))
                    if (float(candidate["cross_min_px"]) <= predicted + 0.5 * width and
                            float(candidate["cross_max_px"]) >= predicted - 0.5 * width):
                        covered.append((track_id, predicted, width))
                bridges_active_paths = (
                    len(covered) >= 2 and float(candidate["run_width_px"]) > 0.0
                    and float(candidate["cross_min_px"]) <= min(item[1] for item in covered)
                    and float(candidate["cross_max_px"]) >= max(item[1] for item in covered)
                )
                inherited = inherited_by_candidate.get(candidate_index)
                if candidate_index in split_resolutions and inherited:
                    track_index = int(split_resolutions[candidate_index])
                    parent_ids = sorted(str(value) for value in inherited["event_ids"])
                    for parent_id in parent_ids:
                        parent = fusion_events_by_id.get(parent_id)
                        if parent is not None:
                            parent["resolution"] = "later_separation_observed_merged_sample_remains_ambiguous"
                            parent["later_separation_observed"] = True
                            parent.setdefault("resolved_by_observation_ids", []).append(
                                str(candidate["observation_id"]),
                            )
                    events.append({
                        "family": family, "direction": "forward" if direction > 0 else "backward",
                        "fine_bin": int(fine_bin), "scan_value_px": float(scan_value),
                        "candidate_observation_id": str(candidate["observation_id"]),
                        "candidate_source_fragments": candidate["source_fragments"],
                        "track_indices": [track_index],
                        "track_identity_keys": [track_identity_key(track_index)],
                        "state": "association_resolved",
                        "decision": "independent_interval_reestablished_after_merge",
                        "resolution": "direct_separation_evidence",
                        "final_status": "resolved_direct",
                        "parent_fusion_event_ids": parent_ids,
                    })
                    continue

                if bridges_active_paths or inherited:
                    if bridges_active_paths:
                        ancestor_ids = {int(item[0]) for item in covered}
                        predicted_cross = [float(item[1]) for item in covered]
                        resolvable = (
                            max(predicted_cross) - min(predicted_cross) >= connected_pixel_span
                        )
                        decision = (
                            "measured_run_bridges_resolvable_paths" if resolvable
                            else "one_observation_competes_for_subpixel_paths"
                        )
                        state = "association_ambiguous" if resolvable else "association_contested"
                    else:
                        ancestor_ids = set(map(int, inherited["track_indices"]))
                        predicted_cross = [
                            float(tracks[index].get("predicted_cross", tracks[index]["last_cross"]))
                            for index in sorted(ancestor_ids)
                        ]
                        resolvable = True
                        decision = "connected_interval_inherits_unresolved_merge_ancestry"
                        state = "association_ambiguous"
                    ambiguous_candidate_ids.add(candidate_index)
                    observation_id = str(candidate["observation_id"])
                    parent_ids = set(inherited["event_ids"]) if inherited else set()
                    event = {
                        "family": family,
                        "direction": "forward" if direction > 0 else "backward",
                        "fine_bin": int(fine_bin),
                        "scan_value_px": float(scan_value), "coarse_bin": coarse_bin,
                        "candidate_observation_id": observation_id,
                        "candidate_cross_px": float(candidate["cross"]),
                        "candidate_run_width_px": float(candidate["run_width_px"]),
                        "candidate_source_fragments": candidate["source_fragments"],
                        "track_indices": sorted(ancestor_ids),
                        "track_identity_keys": [track_identity_key(index) for index in sorted(ancestor_ids)],
                        "predicted_cross_px": predicted_cross,
                        "state": state,
                        "decision": decision,
                        "resolution": "pending_physical_separation",
                        "final_status": "identity_unresolved",
                        "parent_fusion_event_ids": sorted(str(value) for value in parent_ids),
                    }
                    events.append(event)
                    fusion_events_by_id[observation_id] = event
                    contested_candidate_events.setdefault(candidate_index, []).append(event)
                    recent_fusions.append({
                        "scan_value_px": float(scan_value),
                        "cross_min_px": float(candidate["cross_min_px"]),
                        "cross_max_px": float(candidate["cross_max_px"]),
                        "source_fragments": set(map(int, candidate.get("source_fragments", []))),
                        "track_indices": set(ancestor_ids),
                        "event_ids": parent_ids | {observation_id},
                    })

            # A candidate may overlap several predicted paths without being a
            # merged color run. Keep it in the ordered one-to-one assignment;
            # the same measured observation can then support at most one track.
            usable_ids = [index for index in range(len(candidates)) if index not in ambiguous_candidate_ids]
            mature_matches = _ordered_match(
                mature, [candidates[index] for index in usable_ids], mature_limits,
            ) if mature and usable_ids else []
            consumed: set[int] = set()
            matched_track_by_candidate: dict[int, int] = {}

            def append_match(track_id: int, candidate_index: int) -> None:
                track = tracks[track_id]
                observation = candidates[candidate_index]
                prediction = float(track.get("predicted_cross", track["last_cross"]))
                track["residuals"].append(abs(prediction - float(observation["cross"])))
                track["points"].append(observation["xy"])
                track["bins"].append(int(fine_bin))
                track["widths"].append(float(observation["cross_width_px"]))
                track["sample_records"].append(observation)
                track["source_fragments"].update(observation["source_fragments"])
                track["last_bin"] = int(fine_bin)
                track["last_coarse_bin"] = int(observation["coarse_bin"])
                track["last_cross"] = float(observation["cross"])
                if is_mature(track):
                    track["matured_at_bin"] = int(fine_bin)

            for active_index, usable_index in mature_matches:
                candidate_index = usable_ids[usable_index]
                track_id = mature_match_ids[active_index]
                append_match(track_id, candidate_index)
                consumed.add(candidate_index)
                matched_track_by_candidate[candidate_index] = track_id

            pending_candidate_ids = []
            for candidate_index, candidate in enumerate(candidates):
                if candidate_index in consumed or candidate_index in ambiguous_candidate_ids:
                    continue
                blocked = False
                for active_index, track_id in enumerate(mature_ids):
                    if track_id in identity_order_conflict_ids:
                        continue
                    track = tracks[track_id]
                    reach = mature_all_limits[active_index]
                    if abs(float(track["predicted_cross"]) - float(candidate["cross"])) <= reach:
                        blocked = True
                        events.append({
                            "family": family, "scan_value_px": float(scan_value), "coarse_bin": coarse_bin,
                            "candidate_cross_px": float(candidate["cross"]),
                            "candidate_source_fragments": candidate["source_fragments"],
                            "track_indices": [int(track_id)], "decision": "mature_identity_reserved_unmatched_observation",
                        })
                        break
                if not blocked:
                    pending_candidate_ids.append(candidate_index)

            provisional = [tracks[index] for index in provisional_ids]
            provisional_limits = limits_for(provisional_ids, provisional_ids)
            provisional_matches = _ordered_match(
                provisional, [candidates[index] for index in pending_candidate_ids], provisional_limits,
            ) if provisional and pending_candidate_ids else []
            for active_index, pending_index in provisional_matches:
                candidate_index = pending_candidate_ids[pending_index]
                append_match(provisional_ids[active_index], candidate_index)
                consumed.add(candidate_index)
                matched_track_by_candidate[candidate_index] = provisional_ids[active_index]

            # Remember neighboring distinct intervals that share one physical
            # color component and were assigned to different identities. This
            # evidence is independent of track maturity and protects the
            # first scan layer where the component becomes a single run.
            direct_candidate_ids = sorted(matched_track_by_candidate)
            for left_position, first_candidate_id in enumerate(direct_candidate_ids):
                first = candidates[first_candidate_id]
                first_track = matched_track_by_candidate[first_candidate_id]
                first_sources = set(map(int, first.get("source_fragments", [])))
                for second_candidate_id in direct_candidate_ids[left_position + 1:]:
                    second = candidates[second_candidate_id]
                    second_track = matched_track_by_candidate[second_candidate_id]
                    shared_sources = first_sources.intersection(
                        map(int, second.get("source_fragments", [])),
                    )
                    if first_track == second_track or not shared_sources:
                        continue
                    separation = max(
                        float(first["cross_min_px"]) - float(second["cross_max_px"]),
                        float(second["cross_min_px"]) - float(first["cross_max_px"]),
                        0.0,
                    )
                    if separation <= connected_pixel_span + 0.25:
                        continue
                    recent_separated_ancestry.append({
                        "scan_value_px": float(scan_value),
                        "cross_min_px": min(float(first["cross_min_px"]), float(second["cross_min_px"])),
                        "cross_max_px": max(float(first["cross_max_px"]), float(second["cross_max_px"])),
                        "source_fragments": shared_sources,
                        "track_indices": {int(first_track), int(second_track)},
                        "event_ids": set(),
                    })

            # Keep identity history alive through measured-but-unresolved
            # overlap. The run remains missing/ambiguous evidence; it is never
            # copied into any path's direct sample sequence.
            for candidate_index, related_events in contested_candidate_events.items():
                event = related_events[0]
                track_indices = [int(index) for index in event.get("track_indices", [])]
                assigned_track = matched_track_by_candidate.get(candidate_index)
                for track_index in track_indices:
                    tracks[track_index]["last_ambiguous_bin"] = int(fine_bin)
                    tracks[track_index]["last_ambiguous_coarse_bin"] = int(coarse_bin)
                for related_event in related_events:
                    if candidate_index in ambiguous_candidate_ids:
                        related_event["resolution"] = "retained_as_ambiguous_support_for_paths"
                    elif assigned_track is not None:
                        related_event["resolution"] = "assigned_to_one_track_by_ordered_match"
                        related_event["assigned_track_index"] = int(assigned_track)
                    else:
                        related_event["resolution"] = "retained_as_ambiguous_support_for_paths"

            for candidate_index in pending_candidate_ids:
                if candidate_index in consumed:
                    continue
                if candidate_index in contested_candidate_events:
                    continue
                observation = candidates[candidate_index]
                tracks.append(make_track(observation, observation["cross"], None, direction))
        for track_index, track in enumerate(tracks):
            track["association_identity_key"] = track_identity_key(track_index)
        return tracks

    forward_tracks = trace(1)
    backward_tracks = trace(-1)
    fine_tracks: list[dict[str, Any]] = []
    seed_map: dict[int, dict[str, Any]] = {}
    for track in forward_tracks + backward_tracks:
        seed_id = track.get("seed_id")
        if seed_id is None:
            fine_tracks.append(track)
            continue
        target = seed_map.get(int(seed_id))
        if target is None:
            target = dict(track)
            target["sample_records"] = list(track["sample_records"])
            seed_map[int(seed_id)] = target
            fine_tracks.append(target)
        else:
            seen = {int(record["fine_bin"]) for record in target["sample_records"]}
            target["sample_records"].extend(record for record in track["sample_records"]
                                             if int(record["fine_bin"]) not in seen)
            target["sample_records"].sort(key=lambda record: int(record["fine_bin"]))
            target["points"] = [record["xy"] for record in target["sample_records"]]
            target["bins"] = [int(record["fine_bin"]) for record in target["sample_records"]]
            target["widths"] = [float(record["cross_width_px"]) for record in target["sample_records"]]
            target["last_bin"] = int(target["bins"][-1])
            target["last_coarse_bin"] = int(target["sample_records"][-1]["coarse_bin"])
            target["last_cross"] = float(target["sample_records"][-1]["cross"])
            target["source_fragments"].update(track["source_fragments"])
    for track_index, track in enumerate(fine_tracks):
        track["sample_records"].sort(key=lambda record: int(record["fine_bin"]))
        track["points"] = [record["xy"] for record in track["sample_records"]]
        track["bins"] = [int(record["fine_bin"]) for record in track["sample_records"]]
        track["association_track_index"] = int(track_index)

    coarse_count = int(np.ceil((float(scan.max()) - scan_origin) / coarse_step)) + 1
    coarse_observations: list[list[dict[str, Any]]] = [[] for _ in range(max(1, coarse_count))]
    collapsed_tracks: list[dict[str, Any]] = []
    for track_index, track in enumerate(fine_tracks):
        by_coarse: dict[int, list[dict[str, Any]]] = {}
        for record in track["sample_records"]:
            by_coarse.setdefault(int(record["coarse_bin"]), []).append(record)
        coarse_bins = sorted(by_coarse)
        if not coarse_bins:
            continue
        ordered_records = sorted(track["sample_records"], key=lambda record: int(record["fine_bin"]))
        support_groups: list[list[dict[str, Any]]] = []
        max_contiguous_scan_delta = connected_pixel_span + fine_step + 1e-6
        for record in ordered_records:
            if (not support_groups or
                    float(record["scan_value_px"]) - float(support_groups[-1][-1]["scan_value_px"])
                    > max_contiguous_scan_delta):
                support_groups.append([record])
            else:
                support_groups[-1].append(record)
        half_pixel_span = 0.5 * connected_pixel_span
        fine_support_intervals = []
        for group in support_groups:
            scan_values = [float(record["scan_value_px"]) for record in group]
            fine_support_intervals.append({
                "scan_start_px": float(min(scan_values) - half_pixel_span),
                "scan_end_px": float(max(scan_values) + half_pixel_span),
                "first_fine_bin": int(group[0]["fine_bin"]),
                "last_fine_bin": int(group[-1]["fine_bin"]),
                "sample_count": len(group),
                "source_fragments": sorted({
                    int(value) for record in group for value in record["source_fragments"]
                }),
            })
        fine_inferred_gaps = [
            {
                "from_scan_px": float(first["scan_end_px"]),
                "to_scan_px": float(second["scan_start_px"]),
                "missing_length_px": float(max(0.0, second["scan_start_px"] - first["scan_end_px"])),
            }
            for first, second in zip(fine_support_intervals[:-1], fine_support_intervals[1:])
        ]
        points_out = []
        scan_observations = []
        source_ids: set[int] = set()
        for coarse_bin in coarse_bins:
            records = by_coarse[coarse_bin]
            point = np.median(np.asarray([record["xy"] for record in records], np.float32), axis=0).astype(np.float32)
            ids = sorted({int(value) for record in records for value in record["source_fragments"]})
            source_ids.update(ids)
            cross_value = float(np.median([record["cross"] for record in records]))
            summary = {
                "bin": int(coarse_bin), "xy": point.tolist(), "cross": cross_value,
                "fine_sample_count": len(records),
                "fine_scan_min_px": float(min(record["scan_value_px"] for record in records) - half_pixel_span),
                "fine_scan_max_px": float(max(record["scan_value_px"] for record in records) + half_pixel_span),
                "cross_width_px": float(np.median([record["cross_width_px"] for record in records])),
                "support_pixels": int(sum(record["support_pixels"] for record in records)),
                "source_fragments": ids,
            }
            points_out.append(point)
            scan_observations.append(summary)
            if coarse_bin < len(coarse_observations):
                coarse_observations[coarse_bin].append(summary)
        inferred_gaps = [[int(a), int(b)] for a, b in zip(coarse_bins[:-1], coarse_bins[1:]) if b - a > 1]
        collapsed_tracks.append({
            "points": points_out, "bins": coarse_bins,
            "source_fragments": source_ids, "last_bin": coarse_bins[-1],
            "last_cross": scan_observations[-1]["cross"],
            "inferred": bool(inferred_gaps), "inferred_gaps": inferred_gaps,
            "scan_observations": scan_observations,
            "fine_observation_count": len(ordered_records),
            "fine_observations": [
                {
                    "observation_id": str(record.get("observation_id", "")),
                    "scan_interval_index": int(record.get("scan_interval_index", -1)),
                    "fine_bin": int(record["fine_bin"]),
                    "scan_value_px": float(record["scan_value_px"]),
                    "xy": np.asarray(record["xy"], np.float64).tolist(),
                    "cross_min_px": float(record.get("cross_min_px", record.get("cross", 0.0))),
                    "cross_max_px": float(record.get("cross_max_px", record.get("cross", 0.0))),
                    "run_width_px": float(record.get("run_width_px", 0.0)),
                    "source_fragments": sorted(int(value) for value in record.get("source_fragments", [])),
                    "support_pixels": int(record.get("support_pixels", 0)),
                    "cross_width_px": float(record.get("cross_width_px", 0.0)),
                    "state": str(record.get("association_state", "direct")),
                }
                for record in ordered_records
            ],
            "fine_support_intervals": fine_support_intervals,
            "fine_inferred_gaps": fine_inferred_gaps,
            "association_track_index": int(track_index),
            "association_identity_key": str(track.get("association_identity_key", f"{family}:track:{track_index}")),
        })
    for layer in coarse_observations:
        layer.sort(key=lambda item: item["cross"])
    return collapsed_tracks, coarse_observations, links, events


def _ordered_ridge_matches(active: list[dict[str, Any]], observations: list[dict[str, Any]], limit: float) -> list[tuple[int, int]]:
    n, m = len(active), len(observations)
    skip_cost = max(2.0, limit * 0.58)
    cost = np.full((n + 1, m + 1), np.inf, np.float32)
    move = np.zeros((n + 1, m + 1), np.uint8)
    cost[0, :] = np.arange(m + 1, dtype=np.float32) * skip_cost
    cost[:, 0] = np.arange(n + 1, dtype=np.float32) * skip_cost
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [(cost[i - 1, j] + skip_cost, 1), (cost[i, j - 1] + skip_cost, 2)]
            delta = abs(float(active[i - 1]["predicted_cross"] - observations[j - 1]["cross"]))
            if delta <= limit:
                options.append((cost[i - 1, j - 1] + delta, 3))
            cost[i, j], move[i, j] = min(options, key=lambda item: item[0])
    pairs = []
    i, j = n, m
    while i or j:
        step = int(move[i, j])
        if step == 3:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        elif step == 2:
            j -= 1
        elif i:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _local_cross_prediction(track: dict[str, Any], scan_value: float, axis: np.ndarray, normal: np.ndarray) -> float:
    points = np.asarray(track["points"][-7:], np.float32)
    scan = points @ axis
    cross = points @ normal
    if len(points) < 2 or float(np.ptp(scan)) < 1e-5:
        return float(cross[-1])
    delta_scan = np.diff(scan)
    valid = np.abs(delta_scan) > 1e-5
    if not np.any(valid):
        return float(cross[-1])
    slopes = np.diff(cross)[valid] / delta_scan[valid]
    slope = float(np.median(slopes[-4:]))
    return float(cross[-1] + slope * (scan_value - scan[-1]))


def _fast_polyline_crossings(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    aa = cv2.approxPolyDP(np.asarray(a, np.float32).reshape(-1, 1, 2), 0.8, False).reshape(-1, 2)
    bb = cv2.approxPolyDP(np.asarray(b, np.float32).reshape(-1, 1, 2), 0.8, False).reshape(-1, 2)
    if len(aa) < 2 or len(bb) < 2:
        return []
    b0, b1 = bb[:-1], bb[1:]
    bmin, bmax = np.minimum(b0, b1), np.maximum(b0, b1)
    found = []
    for a0, a1 in zip(aa[:-1], aa[1:]):
        amin, amax = np.minimum(a0, a1), np.maximum(a0, a1)
        ids = np.flatnonzero(np.all(bmax >= amin - 1.0, axis=1) & np.all(bmin <= amax + 1.0, axis=1))
        if not len(ids):
            continue
        r, s = a1 - a0, b1[ids] - b0[ids]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        nonparallel = np.abs(den) > 1e-5
        if not np.any(nonparallel):
            continue
        ids, s, den = ids[nonparallel], s[nonparallel], den[nonparallel]
        delta = b0[ids] - a0
        t = (delta[:, 0] * s[:, 1] - delta[:, 1] * s[:, 0]) / den
        u = (delta[:, 0] * r[1] - delta[:, 1] * r[0]) / den
        sine = np.abs(den) / np.maximum(np.linalg.norm(r) * np.linalg.norm(s, axis=1), 1e-6)
        valid = (t >= -1e-4) & (t <= 1.0001) & (u >= -1e-4) & (u <= 1.0001) & (sine >= 0.22)
        if np.any(valid):
            found.extend((a0 + t[valid, None] * r).astype(np.float32))
    found.sort(key=lambda p: (float(p[0]), float(p[1])))
    unique = []
    for point in found:
        if not unique or float(np.linalg.norm(point - unique[-1])) > 2.5:
            unique.append(point)
    return unique


def rebuild_meridians_from_local_tangents(extracted: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Trace cyan ridges at fine scan spacing, preserving close meridians until identity checks."""
    strong = np.asarray(extracted["observed_masks_internal"]["meridian"], np.uint8)
    weak = np.asarray(extracted["candidate_masks_internal"]["meridian"], np.uint8)
    mask = np.maximum(strong, weak)
    axis = _unit(np.asarray(extracted["axis"], np.float32))
    normal = _screen_normal(axis)
    ys, xs = np.where(mask > 0)
    if len(xs) < 20:
        return [], {"mode": "local_tangent_initial", "accepted": [], "rejected": [], "reason": "insufficient_cyan_evidence"}

    points = np.column_stack([xs, ys]).astype(np.float32)
    scan = points @ axis
    cross = points @ normal
    strong_at_points = strong[ys, xs] > 0
    step = 1.25
    origin = float(scan.min())
    bin_ids = np.floor((scan - origin) / step).astype(np.int32)
    order = np.argsort(bin_ids, kind="stable")
    sorted_bins = bin_ids[order]
    starts = np.searchsorted(sorted_bins, np.arange(int(bin_ids.max()) + 1), side="left")
    ends = np.searchsorted(sorted_bins, np.arange(int(bin_ids.max()) + 1), side="right")
    observations: list[list[dict[str, Any]]] = [[] for _ in range(int(bin_ids.max()) + 1)]
    for bin_id, (start, end) in enumerate(zip(starts, ends)):
        if end <= start:
            continue
        ids = order[start:end]
        ids = ids[np.argsort(cross[ids], kind="stable")]
        groups = np.split(ids, np.flatnonzero(np.diff(cross[ids]) > 2.15) + 1)
        for group in groups:
            if not len(group):
                continue
            xy = np.median(points[group], axis=0).astype(np.float32)
            observations[bin_id].append({
                "xy": xy,
                "cross": float(np.median(cross[group])),
                "strong_pixels": int(np.count_nonzero(strong_at_points[group])),
                "pixels": int(len(group)),
            })
        observations[bin_id].sort(key=lambda item: item["cross"])

    latitude_tracks = extracted.get("candidate_tracks_internal", {}).get("latitude", [])
    latitudes = extracted.get("tracks", {}).get("latitude", [])
    all_latitudes = list(latitudes) + list(latitude_tracks)
    lat_coords = sorted(float(item.get("order_coord", 0.0)) for item in all_latitudes)
    gaps = [b - a for a, b in zip(lat_coords[:-1], lat_coords[1:]) if b > 2.0]
    local_lat_pitch = float(np.median(gaps)) if gaps else 36.0
    max_gap_px = max(step * 2.0, min(local_lat_pitch, 42.0))
    max_gap_bins = max(1, int(np.ceil(max_gap_px / step)))
    active_limit = max(3.2, min(7.0, 0.42 * local_lat_pitch))
    tracks: list[dict[str, Any]] = []
    for bin_id, candidates in enumerate(observations):
        scan_value = origin + (bin_id + 0.5) * step
        active_ids = [i for i, item in enumerate(tracks) if bin_id - item["last_bin"] <= max_gap_bins + 1]
        for index in active_ids:
            tracks[index]["predicted_cross"] = _local_cross_prediction(tracks[index], scan_value, axis, normal)
        active_ids.sort(key=lambda i: tracks[i]["predicted_cross"])
        active = [tracks[i] for i in active_ids]
        matches = _ordered_ridge_matches(active, candidates, active_limit) if active and candidates else []
        matched = set()
        for ai, ci in matches:
            track = tracks[active_ids[ai]]
            item = candidates[ci]
            gap_bins = bin_id - track["last_bin"]
            if gap_bins > 1:
                track["inferred_gaps"].append([int(track["last_bin"]), int(bin_id)])
            track["points"].append(item["xy"])
            track["bins"].append(int(bin_id))
            track["point_confidence"].append(1.0 if item["strong_pixels"] else 0.62)
            track["strong_pixels"] += item["strong_pixels"]
            track["candidate_pixels"] += item["pixels"]
            track["last_bin"] = bin_id
            matched.add(ci)
        for ci, item in enumerate(candidates):
            if ci in matched:
                continue
            tracks.append({
                "points": [item["xy"]], "bins": [int(bin_id)], "last_bin": int(bin_id),
                "strong_pixels": item["strong_pixels"], "candidate_pixels": item["pixels"], "inferred_gaps": [],
                "point_confidence": [1.0 if item["strong_pixels"] else 0.62],
            })

    axis_span = float(scan.max() - scan.min())
    minimum_span = max(24.0, axis_span * 0.055)
    decision_records = []
    candidates_out = []
    for raw_id, item in enumerate(tracks):
        poly = np.asarray(item["points"], np.float32)
        span = float((item["bins"][-1] - item["bins"][0]) * step)
        arc = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()) if len(poly) > 1 else 0.0
        crossings = []
        if len(poly) >= 2:
            for latitude in all_latitudes:
                hits = _fast_polyline_crossings(poly, np.asarray(latitude["polyline"], np.float32))
                if len(hits) == 1:
                    crossings.append(str(latitude.get("id", "")))
        crossing_ids = sorted(set(crossings))
        reason = None
        if span < minimum_span:
            reason = "short_visible_span"
        elif item["strong_pixels"] < 8:
            reason = "insufficient_strong_pixel_support"
        elif len(crossing_ids) < 2:
            reason = "fewer_than_two_latitude_crossings"
        decision_records.append({
            "candidate_id": f"tm{raw_id:04d}",
            "accepted": reason is None,
            "reason": reason,
            "span_px": round(span, 2),
            "length_px": round(arc, 2),
            "strong_pixels": int(item["strong_pixels"]),
            "candidate_pixels": int(item["candidate_pixels"]),
            "latitude_crossings": crossing_ids,
            "inferred_gaps": item["inferred_gaps"],
        })
        if reason is None:
            candidates_out.append({
                "family": "meridian", "polyline": poly.tolist(), "observed_polyline": poly.tolist(),
                "length_px": round(arc, 2), "order_coord": float(np.median(poly @ normal)),
                "source_fragments": [], "status": "observed_with_inferred_gaps" if item["inferred_gaps"] else "observed",
                "scan_bins": list(map(int, item["bins"])), "scan_bin_origin": origin, "scan_step": step,
                "inferred_gaps": item["inferred_gaps"], "point_confidence": item["point_confidence"],
                "pixel_support": {"strong": int(item["strong_pixels"]), "candidate": int(item["candidate_pixels"])},
                "latitude_crossings": crossing_ids,
            })

    candidates_out.sort(key=lambda rec: float(rec["order_coord"]))
    for index, item in enumerate(candidates_out):
        item["id"] = f"m{index:02d}"
    def coverage_mask(records: list[dict[str, Any]]) -> np.ndarray:
        coverage = np.zeros_like(strong, np.uint8)
        for record in records:
            poly = np.rint(np.asarray(record["polyline"], np.float32)).astype(np.int32).reshape(-1, 1, 2)
            if len(poly) >= 2:
                cv2.polylines(coverage, [poly], False, 255, 7, cv2.LINE_AA)
        return coverage

    accepted_mask = coverage_mask(candidates_out)
    legacy_mask = coverage_mask(extracted.get("tracks", {}).get("meridian", []))
    strong_covered = int(np.count_nonzero((accepted_mask > 0) & (strong > 0)))
    legacy_strong_covered = int(np.count_nonzero((legacy_mask > 0) & (strong > 0)))
    candidate_covered = int(np.count_nonzero((accepted_mask > 0) & (weak > 0)))
    strong_total = int(strong.sum())
    diagnostics = {
        "mode": "local_tangent_initial",
        "scan_step_px": step,
        "local_latitude_pitch_px": round(local_lat_pitch, 2),
        "max_inferred_gap_px": round(max_gap_px, 2),
        "candidate_count": len(decision_records),
        "accepted_count": len(candidates_out),
        "accepted": [item for item in decision_records if item["accepted"]],
        "rejected": [item for item in decision_records if not item["accepted"]],
        "pixel_coverage": {
            "strong_total": strong_total,
            "strong_covered": strong_covered,
            "strong_uncovered": max(0, strong_total - strong_covered),
            "strong_coverage_ratio": round(strong_covered / max(1, strong_total), 4),
            "legacy_strong_covered": legacy_strong_covered,
            "legacy_strong_coverage_ratio": round(legacy_strong_covered / max(1, strong_total), 4),
            "candidate_total": int(weak.sum()),
            "candidate_covered": candidate_covered,
            "candidate_coverage_ratio": round(candidate_covered / max(1, int(weak.sum())), 4),
        },
        "identity_rule": "ordered_local_tangent_plus_two_latitude_crossings",
    }
    return candidates_out, diagnostics


def _scan_prediction(poly: np.ndarray, scan_axis: np.ndarray, scan_value: float) -> np.ndarray:
    coords = np.asarray(poly, np.float32) @ scan_axis
    order = np.argsort(coords, kind="stable")
    coords, points = coords[order], np.asarray(poly, np.float32)[order]
    if len(points) == 1:
        return points[0].copy()
    if coords[0] <= scan_value <= coords[-1]:
        return np.asarray([np.interp(scan_value, coords, points[:, k]) for k in range(2)], np.float32)
    edge = points[: min(5, len(points))] if scan_value < coords[0] else points[-min(5, len(points)):]
    edge_coords = coords[: len(edge)] if scan_value < coords[0] else coords[-len(edge):]
    delta = edge_coords - float(np.mean(edge_coords))
    den = float(np.dot(delta, delta))
    if den < 1e-6:
        return points[0 if scan_value < coords[0] else -1].copy()
    slope = (delta[:, None] * (edge - edge.mean(axis=0))).sum(axis=0) / den
    anchor = points[0] if scan_value < coords[0] else points[-1]
    anchor_coord = coords[0] if scan_value < coords[0] else coords[-1]
    return anchor + slope * (float(scan_value) - float(anchor_coord))


def _join_local_track_fragments(
    candidates: list[dict[str, Any]],
    extracted: dict[str, Any],
    *,
    family: str,
    scan_axis: np.ndarray,
    cross_axis: np.ndarray,
    max_bridge_gap_px: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    opposite_family = "latitude" if family == "meridian" else "meridian"
    opposite = extracted.get("tracks", {}).get(opposite_family, [])
    target = extracted.get("tracks", {}).get(family, [])
    opposite_positions = sorted(float(item.get("order_coord", 0.0)) for item in opposite)
    target_positions = sorted(float(item.get("order_coord", 0.0)) for item in target)
    opposite_gaps = [b - a for a, b in zip(opposite_positions[:-1], opposite_positions[1:]) if b > 2.0]
    target_gaps = [b - a for a, b in zip(target_positions[:-1], target_positions[1:]) if b > 2.0]
    opposite_pitch = float(np.median(opposite_gaps)) if opposite_gaps else 24.0
    target_pitch = float(np.median(target_gaps)) if target_gaps else 20.0
    # Keep the search window separate from the bridge cap. The evidence
    # extractor supplies a local-pitch cap; historical callers retain theirs.
    max_scan_gap = max(8.0, min(80.0, opposite_pitch))
    max_bridge_gap = max_scan_gap * 1.2 if max_bridge_gap_px is None else max(0.25, float(max_bridge_gap_px))
    endpoints: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        poly = np.asarray(candidate["polyline"], np.float32)
        if len(poly) >= 2 and float(poly[0] @ scan_axis) > float(poly[-1] @ scan_axis):
            poly = poly[::-1].copy()
        if len(poly) < 8:
            endpoints.append({"poly": poly, "valid": False})
            continue
        k = min(7, max(3, len(poly) // 4))
        start_tangent = _unit(poly[k] - poly[0])
        end_tangent = _unit(poly[-1] - poly[-k - 1])
        endpoints.append({
            "poly": poly,
            "valid": True,
            "start_scan": float(poly[0] @ scan_axis),
            "end_scan": float(poly[-1] @ scan_axis),
            "start_cross": float(poly[0] @ cross_axis),
            "end_cross": float(poly[-1] @ cross_axis),
            "start_tangent": start_tangent,
            "end_tangent": end_tangent,
            "candidate_index": index,
        })

    possible: list[dict[str, Any]] = []
    rejected_long_bridges: list[dict[str, Any]] = []
    for i, first in enumerate(endpoints):
        if not first.get("valid"):
            continue
        for j, second in enumerate(endpoints):
            if i == j or not second.get("valid"):
                continue
            scan_gap = second["start_scan"] - first["end_scan"]
            if scan_gap < -1.5 or scan_gap > max_scan_gap:
                continue
            delta = second["poly"][0] - first["poly"][-1]
            gap = float(np.linalg.norm(delta))
            if gap < 1e-4:
                gap_dir = _unit(scan_axis)
            else:
                gap_dir = delta / gap
            ahead = float(np.dot(first["end_tangent"], gap_dir))
            arrival = float(np.dot(second["start_tangent"], gap_dir))
            tangent_agreement = float(np.dot(first["end_tangent"], second["start_tangent"]))
            if min(ahead, arrival, tangent_agreement) < 0.70:
                continue
            cross_change = second["start_cross"] - first["end_cross"]
            scan_component = max(0.2, abs(float(np.dot(first["end_tangent"], scan_axis))))
            predicted_change = scan_gap * float(np.dot(first["end_tangent"], cross_axis)) / scan_component
            residual = abs(cross_change - predicted_change)
            residual_limit = max(2.5, min(3.5, target_pitch * 0.12))
            if residual > residual_limit:
                continue
            if gap > max_bridge_gap:
                rejected_long_bridges.append({
                    "from": str(candidates[i].get("id", i)),
                    "to": str(candidates[j].get("id", j)),
                    "gap_px": round(gap, 2),
                    "scan_gap_px": round(scan_gap, 2),
                    "maximum_bridge_gap_px": round(max_bridge_gap, 2),
                    "reason": "bridge_exceeds_local_line_spacing_limit",
                })
                continue
            score = gap + residual * 1.2 + (1.0 - tangent_agreement) * 5.0
            possible.append({"from": i, "to": j, "gap_px": gap, "scan_gap_px": scan_gap, "residual_px": residual, "score": score})

    def unique_best(edges: list[dict[str, Any]], key: str) -> dict[int, dict[str, Any]]:
        by_endpoint: dict[int, list[dict[str, Any]]] = {}
        for edge in edges:
            by_endpoint.setdefault(int(edge[key]), []).append(edge)
        chosen = {}
        for endpoint, choices in by_endpoint.items():
            choices.sort(key=lambda edge: float(edge["score"]))
            if len(choices) > 1 and float(choices[1]["score"] - choices[0]["score"]) < max(2.0, 0.12 * float(choices[0]["score"])):
                continue
            chosen[endpoint] = choices[0]
        return chosen

    best_out = unique_best(possible, "from")
    best_in = unique_best(possible, "to")
    joins = []
    for source, edge in best_out.items():
        target = int(edge["to"])
        reverse = best_in.get(target)
        if reverse is edge or (reverse and int(reverse["from"]) == source):
            joins.append(edge)
    joins.sort(key=lambda edge: (float(edge["score"]), int(edge["from"]), int(edge["to"])))
    outgoing: dict[int, dict[str, Any]] = {}
    incoming: set[int] = set()
    for edge in joins:
        source, target = int(edge["from"]), int(edge["to"])
        if source in outgoing or target in incoming:
            continue
        outgoing[source] = edge
        incoming.add(target)

    def bridge_points(p0: np.ndarray, p1: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
        distance = float(np.linalg.norm(p1 - p0))
        count = max(1, int(np.ceil(distance / 3.0)))
        u = np.linspace(0.0, 1.0, count + 2, dtype=np.float32)[1:-1]
        if not len(u):
            return np.empty((0, 2), np.float32)
        m0, m1 = t0 * distance, t1 * distance
        h00 = (2 * u**3 - 3 * u**2 + 1)[:, None]
        h10 = (u**3 - 2 * u**2 + u)[:, None]
        h01 = (-2 * u**3 + 3 * u**2)[:, None]
        h11 = (u**3 - u**2)[:, None]
        return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

    def merge_chain(start: int) -> dict[str, Any]:
        chain = [start]
        while chain[-1] in outgoing and len(chain) <= len(candidates):
            next_index = int(outgoing[chain[-1]]["to"])
            if next_index in chain:
                break
            chain.append(next_index)
        source_records = [candidates[index] for index in chain]
        points = []
        confidence = []
        point_sources = []
        inferred_links = []
        for part_index, source_index in enumerate(chain):
            segment = endpoints[source_index]["poly"]
            segment_confidence = list(source_records[part_index].get("point_confidence", [0.62] * len(segment)))
            segment_sources = [
                "strong_color" if value >= 0.8 else "weak_color" if value >= 0.5 else "paint_ridge"
                for value in segment_confidence
            ]
            if part_index == 0:
                points.extend(segment.tolist())
                confidence.extend(segment_confidence)
                point_sources.extend(segment_sources)
                continue
            previous_index = chain[part_index - 1]
            link = outgoing[previous_index]
            p0 = endpoints[previous_index]["poly"][-1]
            p1 = segment[0]
            bridge = bridge_points(p0, p1, endpoints[previous_index]["end_tangent"], endpoints[source_index]["start_tangent"])
            points.extend(bridge.tolist())
            confidence.extend([0.35] * len(bridge))
            point_sources.extend(["inferred_connection"] * len(bridge))
            inferred_links.append({
                "from": p0.tolist(), "to": p1.tolist(), "gap_px": round(float(link["gap_px"]), 2),
                "bridge_polyline": bridge.tolist(),
            })
            points.extend(segment.tolist())
            confidence.extend(segment_confidence)
            point_sources.extend(segment_sources)
        combined = dict(source_records[0])
        combined_poly = np.asarray(points, np.float32)
        source_ids = [str(item.get("id", "")) for item in source_records]
        fine_support_intervals = sorted(
            (deepcopy(interval) for item in source_records
             for interval in item.get("fine_support_intervals", [])),
            key=lambda interval: float(interval["scan_start_px"]),
        )
        fine_inferred_gaps = [
            {
                "from_scan_px": float(first["scan_end_px"]),
                "to_scan_px": float(second["scan_start_px"]),
                "missing_length_px": float(max(0.0, second["scan_start_px"] - first["scan_end_px"])),
            }
            for first, second in zip(fine_support_intervals[:-1], fine_support_intervals[1:])
        ]
        source_scan_bins = sorted({
            int(value) for item in source_records for value in item.get("scan_bins", [])
        })
        source_scan_observations = sorted(
            (deepcopy(observation) for item in source_records
             for observation in item.get("scan_observations", [])),
            key=lambda observation: (int(observation.get("bin", -1)), float(observation.get("cross", 0.0))),
        )
        source_confidence = [
            (float(item.get("confidence", 0.62)), max(1, len(item.get("polyline", []))))
            for item in source_records
        ]
        combined_confidence = sum(value * weight for value, weight in source_confidence) / max(
            1, sum(weight for _, weight in source_confidence),
        )
        combined.update({
            "id": source_ids[0],
            "_source_indices": chain,
            "polyline": combined_poly.tolist(),
            "observed_segments": [endpoints[index]["poly"].tolist() for index in chain],
            "source_candidate_ids": source_ids,
            "source_ridge_ids": sorted({int(ridge_id) for item in source_records for ridge_id in item.get("source_ridge_ids", [])}),
            "source_fragments": sorted({
                int(fragment_id) for item in source_records for fragment_id in item.get("source_fragments", [])
            }),
            "inferred_links": inferred_links,
            "local_trace_inferred_links": inferred_links,
            "length_px": round(float(np.linalg.norm(np.diff(combined_poly, axis=0), axis=1).sum()), 2),
            "order_coord": float(np.median(combined_poly @ cross_axis)),
            "confidence": float(combined_confidence),
            "scan_observations": source_scan_observations,
            "fine_observations": sorted(
                (deepcopy(observation) for item in source_records
                 for observation in item.get("fine_observations", [])),
                key=lambda observation: (int(observation.get("fine_bin", -1)),
                                         float(observation.get("scan_value_px", 0.0))),
            ),
            "source_scan_bins": source_scan_bins,
            "inferred_gaps": [
                [int(first), int(second)]
                for first, second in zip(source_scan_bins[:-1], source_scan_bins[1:])
                if second - first > 1
            ],
            "point_confidence": confidence,
            "point_source": point_sources,
            "fine_observation_count": sum(int(item.get("fine_observation_count", 0)) for item in source_records),
            "fine_support_intervals": fine_support_intervals,
            "fine_inferred_gaps": fine_inferred_gaps,
            "pixel_support": {
                "strong": sum(int(item.get("pixel_support", {}).get("strong", 0)) for item in source_records),
                "ridge_points": sum(int(item.get("pixel_support", {}).get("ridge_points", 0)) for item in source_records),
            },
        })
        if inferred_links:
            combined.pop("scan_bins", None)
            combined["status"] = "observed_with_inferred_gaps"
        else:
            combined["observed_polyline"] = combined_poly.tolist()
        return combined

    starts = [i for i in range(len(candidates)) if i not in incoming]
    joined, visited = [], set()
    for start in starts + list(range(len(candidates))):
        if start in visited:
            continue
        record = merge_chain(start)
        visited.update(record.pop("_source_indices", [start]))
        joined.append(record)
    diag = {
        "family": family,
        "raw_fragment_count": len(candidates),
        "joined_candidate_count": len(joined),
        "accepted_join_count": sum(len(item.get("inferred_links", [])) for item in joined),
        "unresolved_candidate_link_count": len(possible) - len(joins),
        "opposite_track_pitch_px": round(opposite_pitch, 2),
        # Keep maximum_gap_px as the supported bridge limit for older
        # diagnostic readers; the scan search window is reported separately.
        "maximum_gap_px": round(max_bridge_gap, 2),
        "maximum_scan_gap_px": round(max_scan_gap, 2),
        "maximum_bridge_gap_px": round(max_bridge_gap, 2),
        "bridge_limit_source": "legacy_scan_window" if max_bridge_gap_px is None else "explicit_local_pitch_limit",
        "rejected_long_bridge_count": len(rejected_long_bridges),
        "rejected_long_bridges": rejected_long_bridges,
        "joins": [
            {"from": candidates[int(edge["from"])]["id"], "to": candidates[int(edge["to"])]["id"], "gap_px": round(float(edge["gap_px"]), 2), "residual_px": round(float(edge["residual_px"]), 2)}
            for edge in joins if outgoing.get(int(edge["from"])) is edge
        ],
    }
    return joined, diag


def _join_local_meridian_fragments(
    candidates: list[dict[str, Any]], extracted: dict[str, Any], axis: np.ndarray, normal: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return _join_local_track_fragments(
        candidates, extracted, family="meridian", scan_axis=axis, cross_axis=normal,
    )


def local_tangent_meridian_candidates(
    extracted: dict[str, Any], rgb: np.ndarray
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    score_started = time.perf_counter()
    strong = np.asarray(extracted["observed_masks_internal"]["meridian"], np.uint8)
    weak = np.asarray(extracted["candidate_masks_internal"]["meridian"], np.uint8)
    paint_score = _family_paint_score(rgb, "meridian", weak)
    soft_support = paint_score > 0.05
    color_score_s = time.perf_counter() - score_started
    trace_started = time.perf_counter()
    traced = trace_color_ridges(strong, weak, paint_score=paint_score, min_path_points=3)
    ridge_trace_s = time.perf_counter() - trace_started
    axis = _unit(np.asarray(extracted["axis"], np.float32))
    normal = _screen_normal(axis)
    axis_span = float(np.hypot(*strong.shape))
    candidates, rejected = [], []
    for index, poly in enumerate(traced["paths"]):
        length = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
        direction = _principal_direction(poly)
        alignment = abs(float(np.dot(direction, axis)))
        scan_span = float(np.ptp(poly @ axis)) if len(poly) else 0.0
        reason = None
        if length < 8.0 or scan_span < 4.0:
            reason = "short_ridge_fragment"
        pixels = np.rint(poly).astype(np.int32)
        pixels[:, 0] = np.clip(pixels[:, 0], 0, strong.shape[1] - 1)
        pixels[:, 1] = np.clip(pixels[:, 1], 0, strong.shape[0] - 1)
        strong_support = strong[pixels[:, 1], pixels[:, 0]] > 0
        source_ridge_ids = [int(traced["path_source_ids"][index])]
        candidates.append({
            "id": f"tm{index:04d}", "family": "meridian", "polyline": poly.tolist(),
            "length_px": round(length, 2), "order_coord": float(np.median(poly @ normal)),
            "source_fragments": [], "source_ridge_ids": source_ridge_ids,
            "point_confidence": np.where(strong_support, 1.0, 0.62).astype(float).tolist(),
            "status": "observed_local_tangent", "axis_alignment": round(alignment, 3),
            "identity_eligible": reason is None, "rejection_reason": reason,
            "pixel_support": {"strong": int(np.count_nonzero(strong_support)), "soft_color": int(np.count_nonzero(soft_support[pixels[:, 1], pixels[:, 0]])), "ridge_points": int(len(poly))},
        })
        if reason:
            rejected.append({"candidate_id": f"tm{index:04d}", "reason": reason, "length_px": round(length, 2), "axis_alignment": round(alignment, 3)})

    def coverage(records: list[np.ndarray]) -> tuple[int, int]:
        mask = np.zeros_like(strong, np.uint8)
        for poly in records:
            points = np.rint(poly).astype(np.int32).reshape(-1, 1, 2)
            if len(points) >= 2:
                cv2.polylines(mask, [points], False, 255, 7, cv2.LINE_AA)
        return int(np.count_nonzero((mask > 0) & (strong > 0))), int(np.count_nonzero((mask > 0) & (weak > 0)))

    all_strong, all_candidate = coverage(traced["paths"])
    raw_candidates = candidates
    joinable = [item for item in raw_candidates if item["identity_eligible"]]
    join_started = time.perf_counter()
    joined_candidates, join_diag = _join_local_meridian_fragments(joinable, extracted, axis, normal)
    fragment_join_s = time.perf_counter() - join_started
    short_candidates = []
    for item in raw_candidates:
        if item["identity_eligible"]:
            continue
        record = dict(item)
        record.update({"source_candidate_ids": [item["id"]], "observed_segments": [item["polyline"]], "inferred_links": []})
        short_candidates.append(record)
    candidates = joined_candidates + short_candidates
    meridian_strong, meridian_candidate = coverage([
        np.asarray(poly, np.float32)
        for item in candidates for poly in item.get("observed_segments", [item["polyline"]])
    ])
    total_strong, total_candidate = int(strong.sum()), int(weak.sum())
    diagnostics = {
        "mode": "p1_soft_cyan_hessian_tangent_trace",
        "color_score": "clip((g+b)/2-r,0,1); gray in (0.18,0.985); threshold 0.05 for source components",
        "raw_ridge_pixels": traced["ridge_pixels"],
        "raw_trace_count": len(traced["paths"]),
        "meridian_candidate_count": len(raw_candidates),
        "identity_eligible_count": len(joinable),
        "short_fragment_count": len(short_candidates),
        "joined_line_candidate_count": len(candidates),
        "timings": {
            "soft_color_score_s": round(color_score_s, 4),
            "ridge_trace_s": round(ridge_trace_s, 4),
            "fragment_join_s": round(fragment_join_s, 4),
            "total_s": round(time.perf_counter() - score_started, 4),
        },
        "fragment_joining": join_diag,
        "rejected_fragments": rejected,
        "pixel_coverage": {
            "strong_total": total_strong,
            "strong_covered_all_ridges": all_strong,
            "strong_covered_meridian_candidates": meridian_strong,
            "strong_uncovered_by_meridians": max(0, total_strong - meridian_strong),
            "strong_ratio_all_ridges": round(all_strong / max(1, total_strong), 4),
            "strong_ratio_meridian_candidates": round(meridian_strong / max(1, total_strong), 4),
            "candidate_total": total_candidate,
            "candidate_covered_all_ridges": all_candidate,
            "candidate_covered_meridian_candidates": meridian_candidate,
            "candidate_ratio_meridian_candidates": round(meridian_candidate / max(1, total_candidate), 4),
        },
        "assignment_rule": "p1_soft_score_ridges_then_unique_endpoint_join_then_crossing_and_ordered_slot",
    }
    return candidates, diagnostics, raw_candidates


def render_meridian_initial_comparison(
    rgb: np.ndarray,
    legacy: dict[str, Any],
    candidates: list[dict[str, Any]],
    identity: dict[str, Any],
) -> np.ndarray:
    left, right = faded_source(rgb), faded_source(rgb)
    for track in legacy.get("tracks", {}).get("meridian", []):
        poly = np.rint(np.asarray(track.get("polyline", []), np.float32)).astype(np.int32).reshape(-1, 1, 2)
        if len(poly) >= 2:
            cv2.polylines(left, [poly], False, (20, 155, 230), 2, cv2.LINE_AA)
    rebuilt, support, added = set(), set(), set()
    for item in identity.get("attached", []):
        ids = set(map(str, item.get("source_candidate_ids", [item.get("candidate_id", "")])))
        if item.get("state") == "geometry_rebuilt":
            rebuilt.update(ids)
        elif item.get("state") == "support_only":
            support.update(ids)
    for item in identity.get("added_tracks", []):
        added.update(map(str, item.get("source_candidate_ids", [item.get("candidate_id", "")])))
    rejected = {}
    for item in identity.get("rejected", []):
        for candidate_id in item.get("source_candidate_ids", [item.get("candidate_id", "")]):
            rejected[str(candidate_id)] = str(item.get("reason", "rejected"))
    for item in candidates:
        candidate_id = str(item.get("id", ""))
        source_ids = set(map(str, item.get("source_candidate_ids", [candidate_id])))
        if source_ids & (rebuilt | added):
            color, width = (35, 190, 75), 2
        elif source_ids & support:
            color, width = (180, 110, 25), 1
        elif not any(source_id in rejected for source_id in source_ids) or any(
            rejected.get(source_id) in {"no_unique_grid_slot", "crossing_anchors_too_close", "fewer_than_two_crossing_anchors", "insufficient_independent_latitude_support", "insufficient_visible_meridian_span"}
            for source_id in source_ids
        ):
            color, width = (245, 155, 25), 1
        else:
            color, width = (220, 70, 65), 1
        for observed in item.get("observed_segments", [item.get("polyline", [])]):
            poly = np.rint(np.asarray(observed, np.float32)).astype(np.int32).reshape(-1, 1, 2)
            if len(poly) >= 2:
                cv2.polylines(right, [poly], False, color, width, cv2.LINE_AA)
        for link in item.get("inferred_links", []):
            p0 = np.rint(np.asarray(link["from"], np.float32)).astype(int)
            p1 = np.rint(np.asarray(link["to"], np.float32)).astype(int)
            steps = max(2, int(np.linalg.norm(p1 - p0) // 5))
            for part in range(0, steps, 2):
                a = p0 + (p1 - p0) * (part / steps)
                b = p0 + (p1 - p0) * (min(part + 1, steps) / steps)
                cv2.line(right, tuple(a.astype(int)), tuple(b.astype(int)), (30, 150, 220), 1, cv2.LINE_AA)
    cv2.rectangle(left, (0, 0), (250, 34), (255, 255, 255), -1)
    cv2.rectangle(right, (0, 0), (760, 54), (255, 255, 255), -1)
    cv2.putText(left, f"CURRENT SLICED: {len(legacy.get('tracks', {}).get('meridian', []))}", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 55, 60), 1, cv2.LINE_AA)
    raw_fragments = sum(len(item.get("source_candidate_ids", [item.get("id")])) for item in candidates)
    cv2.putText(right, f"LOCAL TANGENT: {raw_fragments} fragments / {len(candidates)} chains", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 55, 60), 1, cv2.LINE_AA)
    legend = [
        ((35, 190, 75), "rebuilt / new"),
        ((180, 110, 25), "support only"),
        ((245, 155, 25), "unresolved"),
        ((220, 70, 65), "rejected"),
        ((30, 150, 220), "inferred gap"),
    ]
    x = 8
    for color, label in legend:
        cv2.line(right, (x, 43), (x + 15, 43), color, 2, cv2.LINE_AA)
        cv2.putText(right, label, (x + 20, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (50, 60, 60), 1, cv2.LINE_AA)
        x += 138
    return np.concatenate([left, right], axis=1)


def render_meridian_raw_comparison(
    rgb: np.ndarray,
    legacy: dict[str, Any],
    raw_candidates: list[dict[str, Any]],
) -> np.ndarray:
    left, right = faded_source(rgb), faded_source(rgb)
    for track in legacy.get("tracks", {}).get("meridian", []):
        poly = np.rint(np.asarray(track.get("polyline", []), np.float32)).astype(np.int32).reshape(-1, 1, 2)
        if len(poly) >= 2:
            cv2.polylines(left, [poly], False, (20, 155, 230), 2, cv2.LINE_AA)
    palette = [(25, 135, 235), (35, 175, 85), (220, 90, 45), (155, 85, 205), (15, 155, 165), (210, 155, 25)]
    for index, item in enumerate(raw_candidates):
        poly = np.rint(np.asarray(item.get("polyline", []), np.float32)).astype(np.int32).reshape(-1, 1, 2)
        if len(poly) >= 2:
            color = palette[index % len(palette)]
            cv2.polylines(right, [poly], False, color, 2, cv2.LINE_AA)
            if not item.get("identity_eligible", True):
                cv2.circle(right, tuple(poly[0, 0]), 3, (40, 45, 235), -1, cv2.LINE_AA)
                cv2.circle(right, tuple(poly[-1, 0]), 3, (40, 45, 235), -1, cv2.LINE_AA)
    for panel, title in ((left, f"SL2 SLICED: {len(legacy.get('tracks', {}).get('meridian', []))}"), (right, f"P1-STYLE SOFT SCORE: {len(raw_candidates)} traces")):
        cv2.rectangle(panel, (0, 0), (min(panel.shape[1], 520), 32), (255, 255, 255), -1)
        cv2.putText(panel, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 55, 60), 1, cv2.LINE_AA)
    return np.concatenate([left, right], axis=1)


def _track_tangent(poly: np.ndarray, at_start: bool) -> np.ndarray:
    points = np.asarray(poly, np.float32)
    edge = points[: min(5, len(points))] if at_start else points[-min(5, len(points)):]
    tangent = edge[-1] - edge[0]
    return _unit(tangent if at_start else -tangent)


def _segment_hits(a: np.ndarray, b: np.ndarray, *, fast: bool = False) -> list[tuple[np.ndarray, float]]:
    """Return intersections between two polylines with the crossing angle evidence."""
    if not fast:
        hits: list[tuple[np.ndarray, float]] = []
        for p0, p1 in zip(a[:-1], a[1:]):
            r = p1 - p0
            for q0, q1 in zip(b[:-1], b[1:]):
                s = q1 - q0
                den = float(r[0] * s[1] - r[1] * s[0])
                if abs(den) < 1e-5:
                    continue
                delta = q0 - p0
                t = float((delta[0] * s[1] - delta[1] * s[0]) / den)
                u = float((delta[0] * r[1] - delta[1] * r[0]) / den)
                if -1e-4 <= t <= 1.0001 and -1e-4 <= u <= 1.0001:
                    sine = abs(den) / max(float(np.linalg.norm(r) * np.linalg.norm(s)), 1e-6)
                    if sine >= 0.22:
                        hits.append((p0 + t * r, sine))
        hits.sort(key=lambda item: (float(item[0][0]), float(item[0][1])))
        unique: list[tuple[np.ndarray, float]] = []
        for point, sine in hits:
            if not unique or float(np.linalg.norm(point - unique[-1][0])) > 2.5:
                unique.append((point, sine))
        return unique
    aa = cv2.approxPolyDP(np.asarray(a, np.float32).reshape(-1, 1, 2), 0.8, False).reshape(-1, 2)
    bb = cv2.approxPolyDP(np.asarray(b, np.float32).reshape(-1, 1, 2), 0.8, False).reshape(-1, 2)
    if len(aa) < 2 or len(bb) < 2:
        return []
    a0, r = aa[:-1], aa[1:] - aa[:-1]
    b0, s = bb[:-1], bb[1:] - bb[:-1]
    bmin, bmax = np.minimum(b0, b0 + s), np.maximum(b0, b0 + s)
    hit_points: list[np.ndarray] = []
    hit_sines: list[np.ndarray] = []
    for start in range(0, len(a0), 128):
        p = a0[start:start + 128]
        v = r[start:start + 128]
        amin, amax = np.minimum(p, p + v), np.maximum(p, p + v)
        overlap = np.all(bmax[None, :, :] >= amin[:, None, :] - 1.0, axis=2) & np.all(
            bmin[None, :, :] <= amax[:, None, :] + 1.0, axis=2
        )
        pairs = np.argwhere(overlap)
        if not len(pairs):
            continue
        pi, qi = pairs[:, 0], pairs[:, 1]
        pv, qv = v[pi], s[qi]
        den = pv[:, 0] * qv[:, 1] - pv[:, 1] * qv[:, 0]
        nonparallel = np.abs(den) > 1e-5
        if not np.any(nonparallel):
            continue
        pi, qi, pv, qv, den = pi[nonparallel], qi[nonparallel], pv[nonparallel], qv[nonparallel], den[nonparallel]
        delta = b0[qi] - p[pi]
        t = (delta[:, 0] * qv[:, 1] - delta[:, 1] * qv[:, 0]) / den
        u = (delta[:, 0] * pv[:, 1] - delta[:, 1] * pv[:, 0]) / den
        sine = np.abs(den) / np.maximum(np.linalg.norm(pv, axis=1) * np.linalg.norm(qv, axis=1), 1e-6)
        valid = (t >= -1e-4) & (t <= 1.0001) & (u >= -1e-4) & (u <= 1.0001) & (sine >= 0.22)
        if np.any(valid):
            hit_points.append(p[pi[valid]] + t[valid, None] * pv[valid])
            hit_sines.append(sine[valid])
    if not hit_points:
        return []
    points = np.concatenate(hit_points).astype(np.float32)
    sines = np.concatenate(hit_sines).astype(np.float32)
    order = np.lexsort((points[:, 1], points[:, 0]))
    points, sines = points[order], sines[order]
    hits: list[tuple[np.ndarray, float]] = []
    for point, sine in zip(points, sines):
        if not hits or float(np.linalg.norm(point - hits[-1][0])) > 2.5:
            hits.append((point, float(sine)))
    return hits


def recover_candidate_tracks(
    extracted: dict[str, Any],
    *,
    allow_short_new_meridian: bool = False,
    replace_local_trace_geometry: bool = False,
    preserve_evidence_provenance: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Attach weak color paths to the ordered grid, admitting new lines only with crossing evidence."""
    result = dict(extracted)
    result["tracks"] = deepcopy(extracted.get("tracks", {}))
    result["fragment_links"] = list(extracted.get("fragment_links", []))
    candidate_sets = extracted.get("candidate_tracks_internal", {})
    diag: dict[str, Any] = {"attempted": 0, "attached": [], "added_tracks": [], "rejected": [], "provenance_alignment_issues": []}
    for family in ("meridian", "latitude"):
        primary = result["tracks"].get(family, [])
        for track in primary:
            track.setdefault("source_track_id", str(track.get("id", "")))
        candidates = candidate_sets.get(family, [])
        if family == "meridian" and replace_local_trace_geometry:
            candidates = sorted(
                candidates,
                key=lambda item: float(np.ptp(np.asarray(item.get("polyline", []), np.float32) @ np.asarray(extracted["axis"], np.float32)))
                if len(item.get("polyline", [])) >= 2 else 0.0,
                reverse=True,
            )
        assigned_local_targets: set[str] = set()
        opposite = result["tracks"].get("latitude" if family == "meridian" else "meridian", [])
        scan_axis = np.asarray(extracted["axis"] if family == "meridian" else extracted["normal"], np.float32)
        cross_axis = np.asarray(extracted["normal"] if family == "meridian" else extracted["axis"], np.float32)
        step = max(3.0, min(5.0, max(extracted["image_size"]["width"], extracted["image_size"]["height"]) / 220.0))
        primary_coords = sorted(float(track.get("order_coord", 0.0)) for track in primary)
        primary_gaps = [b - a for a, b in zip(primary_coords[:-1], primary_coords[1:]) if b > a]
        pitch = float(np.median(primary_gaps)) if primary_gaps else 24.0
        merge_limit = max(4.0, min(step * 1.8, pitch * 0.22))
        ordered_primary = sorted(primary, key=lambda item: float(item.get("order_coord", 0.0)))
        for candidate in candidates:
            diag["attempted"] += 1
            source_candidate_ids = list(candidate.get("source_candidate_ids", [candidate["id"]]))
            poly = np.asarray(candidate["polyline"], np.float32)
            if len(poly) < 4:
                diag["rejected"].append({"family": family, "candidate_id": candidate["id"], "source_candidate_ids": source_candidate_ids, "reason": "candidate_too_short"})
                continue
            candidate["order_coord"] = float(np.median(poly @ cross_axis))
            local_trace = candidate.get("status") == "observed_local_tangent"
            ranked = sorted(
                (_track_match_error(poly, np.asarray(track["polyline"], np.float32), scan_axis, fast=local_trace), i)
                for i, track in enumerate(ordered_primary)
            )
            closest = ranked[0][0][0] if ranked else float("inf")
            unambiguous = len(ranked) == 1 or ranked[1][0][0] - closest >= max(1.75, step * 0.35)
            min_alignment = 0.48 if candidate.get("status") == "observed_local_tangent" else 0.72
            attach_limit = min(merge_limit, 1.75) if local_trace else merge_limit
            match_ok = bool(ranked and closest <= attach_limit and ranked[0][0][1] <= attach_limit * 2.0 and ranked[0][0][4] >= min_alignment)
            if local_trace:
                match_ok = match_ok and ranked[0][0][2] <= 5.0 and ranked[0][0][3] <= 8.0
            if match_ok and unambiguous:
                target = ordered_primary[ranked[0][1]]
                if local_trace:
                    target_id = str(target["id"])
                    target_poly = np.asarray(target["polyline"], np.float32)
                    target_span = float(np.ptp(target_poly @ scan_axis)) if len(target_poly) >= 2 else 0.0
                    candidate_span = float(np.ptp(poly @ scan_axis)) if len(poly) >= 2 else 0.0
                    span_ratio = candidate_span / max(target_span, 1.0)
                    if (
                        replace_local_trace_geometry
                        and target_id not in assigned_local_targets
                        and span_ratio >= 0.58
                        and ranked[0][0][2] <= 4.0
                        and ranked[0][0][3] <= 6.0
                    ):
                        old_scan = target_poly @ scan_axis
                        old_order = np.argsort(old_scan, kind="stable")
                        old_sorted = target_poly[old_order]
                        old_scan = old_scan[old_order]
                        candidate_scan = poly @ scan_axis
                        candidate_confidence = list(candidate.get("point_confidence", [0.62] * len(poly)))
                        candidate_sources = list(candidate.get("point_source", []))
                        base_confidence = list(target.get("point_confidence", [1.0] * len(target_poly)))
                        base_sources = list(target.get("point_source", []))
                        base_geometry_sources = list(target.get("point_geometry_source", ["extracted_center"] * len(target_poly)))
                        candidate_geometry_sources = list(candidate.get("point_geometry_source", ["local_trace_center"] * len(poly)))
                        if preserve_evidence_provenance:
                            alignment = {
                                "target_id": target_id,
                                "candidate_id": candidate.get("id"),
                                "target_points": len(target_poly),
                                "target_confidence": len(base_confidence),
                                "target_sources": len(base_sources),
                                "target_geometry_sources": len(base_geometry_sources),
                                "candidate_points": len(poly),
                                "candidate_confidence": len(candidate_confidence),
                                "candidate_sources": len(candidate_sources),
                                "candidate_geometry_sources": len(candidate_geometry_sources),
                            }
                            if (
                                len(base_confidence) != len(target_poly)
                                or len(base_sources) != len(target_poly)
                                or len(base_geometry_sources) != len(target_poly)
                                or len(candidate_confidence) != len(poly)
                                or len(candidate_sources) != len(poly)
                                or len(candidate_geometry_sources) != len(poly)
                            ):
                                diag["provenance_alignment_issues"].append({
                                    **alignment,
                                    "reason": "local_trace_rebuild_point_metadata_length_mismatch",
                                })
                                diag["rejected"].append({
                                    "family": family,
                                    "candidate_id": candidate.get("id"),
                                    "source_candidate_ids": source_candidate_ids,
                                    "target_id": target_id,
                                    "reason": "point_metadata_alignment_mismatch",
                                })
                                continue
                        if candidate_scan[0] > candidate_scan[-1]:
                            poly = poly[::-1].copy()
                            candidate_scan = candidate_scan[::-1]
                            candidate_confidence.reverse()
                            if preserve_evidence_provenance:
                                candidate_sources.reverse()
                                candidate_geometry_sources.reverse()
                        candidate_smooth = gaussian_filter1d(poly, sigma=1.2, axis=0, mode="nearest")
                        old_prediction = np.column_stack([
                            np.interp(candidate_scan, old_scan, old_sorted[:, dimension])
                            for dimension in range(2)
                        ]).astype(np.float32)
                        poly = 0.65 * candidate_smooth + 0.35 * old_prediction
                        lo, hi = float(candidate_scan.min()), float(candidate_scan.max())
                        prefix = old_sorted[old_scan < lo - 1.5]
                        suffix = old_sorted[old_scan > hi + 1.5]
                        merged_poly = np.vstack([prefix, poly, suffix]).astype(np.float32)
                        old_confidence = [base_confidence[int(index)] for index in old_order]
                        old_sources = [base_sources[int(index)] for index in old_order] if preserve_evidence_provenance else []
                        old_geometry_sources = [base_geometry_sources[int(index)] for index in old_order] if preserve_evidence_provenance else []
                        prefix_count = len(prefix)
                        suffix_count = len(suffix)
                        merged_confidence = (
                            old_confidence[:prefix_count]
                            + ([min(max(float(value), 0.0), 0.74) for value in candidate_confidence] if preserve_evidence_provenance else candidate_confidence)
                            + old_confidence[len(old_confidence) - suffix_count:] if suffix_count else
                            old_confidence[:prefix_count]
                            + ([min(max(float(value), 0.0), 0.74) for value in candidate_confidence] if preserve_evidence_provenance else candidate_confidence)
                        )
                        if preserve_evidence_provenance:
                            merged_sources = old_sources[:prefix_count] + candidate_sources + (old_sources[len(old_sources) - suffix_count:] if suffix_count else [])
                            merged_geometry_sources = (
                                old_geometry_sources[:prefix_count]
                                + ["local_trace_blend" for _ in candidate_geometry_sources]
                                + (old_geometry_sources[len(old_geometry_sources) - suffix_count:] if suffix_count else [])
                            )
                        target["observed_polyline"] = target_poly.tolist()
                        target["polyline"] = merged_poly.tolist()
                        target["point_confidence"] = merged_confidence
                        if preserve_evidence_provenance:
                            target["point_source"] = merged_sources
                            target["point_geometry_source"] = merged_geometry_sources
                        target["length_px"] = round(float(np.linalg.norm(np.diff(merged_poly, axis=0), axis=1).sum()), 2)
                        target["order_coord"] = float(np.median(merged_poly @ cross_axis))
                        target["candidate_source_ids"] = source_candidate_ids
                        target["local_trace_observed_polyline"] = candidate.get("polyline", [])
                        target["local_trace_inferred_links"] = list(candidate.get("local_trace_inferred_links", []))
                        target["status"] = "observed_local_tangent_rebuilt"
                        assigned_local_targets.add(target_id)
                        diag["attached"].append({
                            "family": family,
                            "candidate_id": candidate["id"],
                            "source_candidate_ids": source_candidate_ids,
                            "target_id": target_id,
                            "added_samples": len(poly),
                            "refined_samples": 0,
                            "distance_px": round(float(closest), 2),
                            "p95_error_px": round(float(ranked[0][0][2]), 2),
                            "max_error_px": round(float(ranked[0][0][3]), 2),
                            "candidate_span_px": round(candidate_span, 2),
                            "target_span_px": round(target_span, 2),
                            "span_ratio": round(span_ratio, 3),
                            "geometry_changed": True,
                            "state": "geometry_rebuilt",
                        })
                        continue
                    diag["attached"].append({
                        "family": family,
                        "candidate_id": candidate["id"],
                        "source_candidate_ids": source_candidate_ids,
                        "target_id": target["id"],
                        "added_samples": 0,
                        "refined_samples": 0,
                        "distance_px": round(float(closest), 2),
                        "p95_error_px": round(float(ranked[0][0][2]), 2),
                        "max_error_px": round(float(ranked[0][0][3]), 2),
                        "geometry_changed": False,
                        "state": "support_only",
                        "span_ratio": round(span_ratio, 3),
                        "reason": "target_already_rebuilt" if target_id in assigned_local_targets else "candidate_span_too_short",
                    })
                    continue
                target_poly = np.asarray(target["polyline"], np.float32)
                existing_bins = set(map(int, target.get("scan_bins", [])))
                existing_index = {int(value): index for index, value in enumerate(target.get("scan_bins", []))}
                candidate_scan = poly @ scan_axis
                additions = []
                refinements: dict[int, list[np.ndarray]] = {}
                origin = float(target.get("scan_bin_origin", float(np.min(target_poly @ scan_axis))))
                scan_step = float(target.get("scan_step", step))
                candidate_confidences = np.asarray(candidate.get("point_confidence", []), np.float32).reshape(-1)
                if len(candidate_confidences) != len(poly):
                    candidate_confidences = np.full(len(poly), 0.62, np.float32)
                candidate_sources = candidate.get("point_source", [])
                if len(candidate_sources) != len(poly):
                    candidate_sources = ["candidate_color_support"] * len(poly)
                for point_index, (point, scan_value) in enumerate(zip(poly, candidate_scan)):
                    predicted = _scan_prediction(target_poly, scan_axis, float(scan_value))
                    if float(np.linalg.norm(point - predicted)) > merge_limit:
                        continue
                    bin_id = int(np.floor((float(scan_value) - origin) / scan_step))
                    if bin_id in existing_bins:
                        old_index = existing_index.get(bin_id)
                        if old_index is not None and float(np.linalg.norm(point - target_poly[old_index])) <= min(1.5, merge_limit):
                            refinements.setdefault(bin_id, []).append(point)
                        continue
                    additions.append((bin_id, point, float(candidate_confidences[point_index]), str(candidate_sources[point_index])))
                    existing_bins.add(bin_id)
                if additions or refinements:
                    base_bins = list(map(int, target.get("scan_bins", [])))
                    base_confidence = list(target.get("point_confidence", [1.0] * len(target_poly)))
                    base_sources = list(target.get("point_source", []))
                    base_geometry_sources = list(target.get("point_geometry_source", ["extracted_center"] * len(target_poly)))
                    if preserve_evidence_provenance and len(base_sources) != len(target_poly):
                        diag["provenance_alignment_issues"].append({
                            "family": family, "target_id": target.get("id"),
                            "reason": "target_point_source_length_mismatch",
                            "points": len(target_poly), "sources": len(base_sources),
                        })
                        diag["rejected"].append({
                            "family": family, "candidate_id": candidate["id"],
                            "source_candidate_ids": source_candidate_ids,
                            "reason": "point_source_alignment_mismatch",
                        })
                        continue
                    if preserve_evidence_provenance and (
                        len(base_confidence) != len(target_poly)
                        or len(base_geometry_sources) != len(target_poly)
                    ):
                        diag["provenance_alignment_issues"].append({
                            "family": family, "target_id": target.get("id"),
                            "reason": "target_point_metadata_length_mismatch",
                            "points": len(target_poly), "confidence": len(base_confidence),
                            "geometry_sources": len(base_geometry_sources),
                        })
                        diag["rejected"].append({
                            "family": family, "candidate_id": candidate["id"],
                            "source_candidate_ids": source_candidate_ids,
                            "reason": "point_metadata_alignment_mismatch",
                        })
                        continue
                    refined = target_poly.copy()
                    merged_geometry_sources = list(base_geometry_sources) if preserve_evidence_provenance else []
                    for bin_id, points in refinements.items():
                        index = existing_index[bin_id]
                        evidence_point = np.median(np.asarray(points, np.float32), axis=0)
                        refined[index] = 0.5 * refined[index] + 0.5 * evidence_point
                        if preserve_evidence_provenance:
                            merged_geometry_sources[index] = "candidate_color_refinement"
                        else:
                            base_confidence[index] = max(base_confidence[index], 0.92)
                    added_points = np.asarray([point for _, point, _, _ in additions], np.float32).reshape(-1, 2)
                    merged = np.vstack([refined, added_points])
                    added_confidence = [min(max(confidence, 0.0), 0.74) for _, _, confidence, _ in additions] if preserve_evidence_provenance else [0.85] * len(additions)
                    merged_confidence = base_confidence + added_confidence
                    merged_bins = base_bins + [bin_id for bin_id, _, _, _ in additions]
                    merged_sources = base_sources + [source for _, _, _, source in additions] if preserve_evidence_provenance else []
                    if preserve_evidence_provenance:
                        merged_geometry_sources.extend(["candidate_track_recovery"] * len(additions))
                    order = np.argsort(merged_bins, kind="stable")
                    merged_bins = [merged_bins[int(i)] for i in order]
                    target["polyline"] = merged[order].tolist()
                    target["point_confidence"] = [merged_confidence[int(i)] for i in order]
                    if preserve_evidence_provenance:
                        target["point_source"] = [merged_sources[int(i)] for i in order]
                        target["point_geometry_source"] = [merged_geometry_sources[int(i)] for i in order]
                    target["scan_bins"] = merged_bins
                    target["inferred_gaps"] = [[int(a), int(b)] for a, b in zip(merged_bins[:-1], merged_bins[1:]) if b - a > 1]
                    target.setdefault("observed_polyline", target_poly.tolist())
                    target["length_px"] = round(float(np.linalg.norm(np.diff(np.asarray(target["polyline"], np.float32), axis=0), axis=1).sum()), 2)
                    target["candidate_source_fragments"] = sorted(set(target.get("candidate_source_fragments", [])) | set(candidate.get("source_fragments", [])))
                    target["candidate_source_ids"] = sorted(set(target.get("candidate_source_ids", [])) | {str(candidate["id"])})
                    target["status"] = "observed_with_local_ridge_support"
                    diag["attached"].append({"family": family, "candidate_id": candidate["id"], "source_candidate_ids": source_candidate_ids, "target_id": target["id"], "added_samples": len(additions), "refined_samples": len(refinements), "distance_px": round(float(closest), 2)})
                elif not refinements:
                    diag["rejected"].append({"family": family, "candidate_id": candidate["id"], "source_candidate_ids": source_candidate_ids, "reason": "no_supported_extension", "distance_px": round(float(closest), 2)})
                continue

            crossings = []
            median_length = float(np.median([float(track.get("length_px", 0.0)) for track in primary])) if primary else 0.0
            short_meridian_path = family == "meridian" and allow_short_new_meridian
            if not primary or (not short_meridian_path and float(candidate.get("length_px", 0.0)) < max(18.0, 0.35 * median_length)):
                diag["rejected"].append({"family": family, "candidate_id": candidate["id"], "source_candidate_ids": source_candidate_ids, "reason": "candidate_too_short_for_new_line", "length_px": round(float(candidate.get("length_px", 0.0)), 2)})
                continue
            for other in opposite:
                hits = _segment_hits(poly, np.asarray(other["polyline"], np.float32), fast=local_trace)
                if len(hits) == 1:
                    crossings.append((float(np.median([float(p @ scan_axis) for p, _ in hits])), other.get("id"), hits[0][0]))
            crossings.sort(key=lambda item: item[0])
            unique_crossings = []
            seen_other = set()
            for cross_scan, other_id, point in crossings:
                if other_id not in seen_other:
                    unique_crossings.append((cross_scan, other_id, point))
                    seen_other.add(other_id)
            if len(unique_crossings) < 2:
                diag["rejected"].append({"family": family, "candidate_id": candidate["id"], "source_candidate_ids": source_candidate_ids, "reason": "fewer_than_two_crossing_anchors", "crossings": len(unique_crossings)})
                continue
            if short_meridian_path:
                latitude_positions = sorted(float(item.get("order_coord", 0.0)) for item in opposite)
                latitude_gaps = [b - a for a, b in zip(latitude_positions[:-1], latitude_positions[1:]) if b > 2.0]
                latitude_pitch = float(np.median(latitude_gaps)) if latitude_gaps else 18.0
                anchor_span = max(item[0] for item in unique_crossings) - min(item[0] for item in unique_crossings)
                latitude_count = len(opposite)
                meridian_spans = [
                    float(np.ptp(np.asarray(track.get("polyline", []), np.float32) @ scan_axis))
                    for track in primary if len(track.get("polyline", [])) >= 2
                ]
                reference_span = float(np.median(meridian_spans)) if meridian_spans else 0.0
                candidate_span = float(np.ptp(poly @ scan_axis)) if len(poly) >= 2 else 0.0
                expected_rows = min(float(latitude_count), candidate_span / max(latitude_pitch, 1.0))
                required_crossings = min(latitude_count, max(3, int(np.ceil(expected_rows * 0.45))))
                minimum_anchor_span = max(8.0, latitude_pitch * 2.5, reference_span * 0.28)
                if len(unique_crossings) < required_crossings:
                    diag["rejected"].append({
                        "family": family, "candidate_id": candidate["id"],
                        "source_candidate_ids": source_candidate_ids,
                        "reason": "insufficient_independent_latitude_support",
                        "crossings": len(unique_crossings), "required_crossings": required_crossings,
                        "crossing_ids": [str(item[1]) for item in unique_crossings],
                    })
                    continue
                if anchor_span < minimum_anchor_span or candidate_span < reference_span * 0.28:
                    diag["rejected"].append({
                        "family": family, "candidate_id": candidate["id"],
                        "source_candidate_ids": source_candidate_ids,
                        "reason": "insufficient_visible_meridian_span",
                        "anchor_span_px": round(anchor_span, 2),
                        "minimum_anchor_span_px": round(minimum_anchor_span, 2),
                        "candidate_span_px": round(candidate_span, 2),
                        "reference_span_px": round(reference_span, 2),
                    })
                    continue
            ordered_primary = sorted(primary, key=lambda item: float(item.get("order_coord", 0.0)))
            coord = float(candidate["order_coord"])
            positions = [float(track.get("order_coord", 0.0)) for track in ordered_primary]
            slot = int(np.searchsorted(positions, coord))
            local_gaps = [b - a for a, b in zip(positions[:-1], positions[1:]) if b > a]
            local_pitch = float(np.median(local_gaps)) if local_gaps else 24.0
            minimum_edge_gap = _minimum_edge_slot_gap(local_pitch)
            if slot == 0:
                gap = positions[0] - coord if positions else 0.0
                within_slot = minimum_edge_gap <= gap <= 1.35 * local_pitch
                if short_meridian_path:
                    within_slot = max(minimum_edge_gap, 2.0, 0.16 * local_pitch) <= gap <= 1.35 * local_pitch
            elif slot >= len(positions):
                gap = coord - positions[-1] if positions else 0.0
                within_slot = minimum_edge_gap <= gap <= 1.35 * local_pitch
                if short_meridian_path:
                    within_slot = max(minimum_edge_gap, 2.0, 0.16 * local_pitch) <= gap <= 1.35 * local_pitch
            else:
                gap = positions[slot] - positions[slot - 1]
                offset = coord - positions[slot - 1]
                within_slot = gap >= 1.55 * local_pitch and 0.18 * gap <= offset <= 0.82 * gap
                if short_meridian_path:
                    local_neighbors = [
                        positions[index + 1] - positions[index]
                        for index in range(max(0, slot - 2), min(len(positions) - 1, slot + 1))
                        if index != slot - 1 and positions[index + 1] - positions[index] > 2.0
                    ]
                    local_pitch = float(np.median(local_neighbors)) if local_neighbors else local_pitch
                    min_offset = max(3.0, 0.20 * local_pitch)
                    within_slot = min_offset <= offset <= gap - min_offset
            if not within_slot:
                reason = "edge_candidate_too_close_to_existing_line" if (slot == 0 or slot >= len(positions)) and gap < minimum_edge_gap else "no_unique_grid_slot"
                diag["rejected"].append({"family": family, "candidate_id": candidate["id"], "source_candidate_ids": source_candidate_ids, "reason": reason, "slot_gap_px": round(float(gap), 2), "minimum_edge_gap_px": round(minimum_edge_gap, 2), "local_pitch_px": round(local_pitch, 2)})
                continue
            candidate["status"] = "observed_candidate_line"
            candidate["point_confidence"] = [0.62] * len(poly)
            if preserve_evidence_provenance:
                candidate["point_source"] = ["candidate_color_support"] * len(poly)
                candidate["evidence_status"] = "weak_supported"
            candidate["candidate_source_fragments"] = list(candidate.get("source_fragments", []))
            candidate.setdefault("source_track_id", str(candidate.get("id", "")))
            candidate["anchor_crossings"] = [{"other_id": other_id, "xy": [round(float(point[0]), 2), round(float(point[1]), 2)]} for _, other_id, point in unique_crossings]
            added = deepcopy(candidate)
            added["candidate_track_id"] = candidate["id"]
            primary.append(added)
            diag["added_tracks"].append({"family": family, "candidate_id": candidate["id"], "source_candidate_ids": source_candidate_ids, "anchor_count": len(unique_crossings), "order_coord": round(coord, 2)})
            ordered_primary = sorted(primary, key=lambda item: float(item.get("order_coord", 0.0)))

        ordered_primary.sort(key=lambda item: float(item.get("order_coord", 0.0)))
        for i, track in enumerate(ordered_primary):
            track["id"] = f"{family[0]}{i:02d}"
        result["tracks"][family] = ordered_primary
    diag["attached_count"] = len(diag["attached"])
    diag["added_track_count"] = len(diag["added_tracks"])
    return result, diag


LEGACY_EXTRACTION_MODE = "legacy-color-scan-v1"
EVIDENCE_TRACE_EXTRACTION_MODE = "evidence-trace-v1"


def _evidence_trace_family(
    extracted: dict[str, Any], rgb: np.ndarray, family: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Trace one line family and keep every unaccepted ridge as reviewable evidence."""
    started = time.perf_counter()
    strong = np.asarray(extracted["observed_masks_internal"][family], np.uint8)
    weak = np.asarray(extracted["candidate_masks_internal"][family], np.uint8)
    axis = _unit(np.asarray(extracted["axis"], np.float32))
    normal = _screen_normal(axis)
    scan_axis, cross_axis = (axis, normal) if family == "meridian" else (normal, axis)

    paint_score = _family_paint_score(rgb, family, weak)
    trace_started = time.perf_counter()
    trace = trace_color_ridges(
        strong, weak, paint_score=paint_score,
        ridge_percentile=0.0, min_path_points=2,
    )
    trace_s = time.perf_counter() - trace_started

    opposite_family = "latitude" if family == "meridian" else "meridian"
    opposite_tracks = extracted.get("tracks", {}).get(opposite_family, [])
    legacy_tracks = extracted.get("tracks", {}).get(family, [])
    raw_records: list[dict[str, Any]] = []
    joinable: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for path_index, path in enumerate(trace.get("paths", [])):
        poly = np.asarray(path, np.float32).reshape(-1, 2)
        ridge_id = int(trace.get("path_source_ids", [path_index] * len(trace.get("paths", [])))[path_index])
        if len(poly):
            pixel = np.rint(poly).astype(np.int32)
            pixel[:, 0] = np.clip(pixel[:, 0], 0, strong.shape[1] - 1)
            pixel[:, 1] = np.clip(pixel[:, 1], 0, strong.shape[0] - 1)
            strong_support = strong[pixel[:, 1], pixel[:, 0]] > 0
            weak_support = weak[pixel[:, 1], pixel[:, 0]] > 0
            confidence = np.where(strong_support, 1.0, np.where(weak_support, 0.62, 0.35)).astype(np.float32)
            component_labels = np.asarray(extracted["candidate_fragment_labels_internal"][family], np.int32)
            color_fragment_ids = sorted({int(value) for value in component_labels[pixel[:, 1], pixel[:, 0]] if int(value) > 0})
        else:
            strong_support = weak_support = np.zeros(0, bool)
            confidence = np.zeros(0, np.float32)
            color_fragment_ids = []
        scan = poly @ scan_axis if len(poly) else np.zeros(0, np.float32)
        length = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()) if len(poly) > 1 else 0.0
        record = {
            "id": f"{family[0]}ridge{ridge_id:05d}", "family": family,
            "polyline": poly.tolist(), "observed_polyline": poly.tolist(),
            "length_px": length, "scan_span_px": float(np.ptp(scan)) if len(scan) else 0.0,
            "order_coord": float(np.median(poly @ cross_axis)) if len(poly) else 0.0,
            "source_ridge_ids": [ridge_id], "source_fragments": [],
            "source_color_fragment_ids": color_fragment_ids,
            "point_confidence": confidence.tolist(),
            "pixel_support": {"strong": int(np.count_nonzero(strong_support)),
                              "candidate": int(np.count_nonzero(weak_support)),
                              "ridge_points": int(len(poly))},
            "status": "observed_local_tangent", "inferred_gaps": [],
        }
        raw_records.append(record)
        if len(poly) < 8 or record["scan_span_px"] < 6.0:
            rejected.append({"candidate_id": record["id"], "reason": "short_unjoined_ridge_fragment",
                             "polyline": poly.tolist(), "pixel_support": record["pixel_support"]})
        else:
            joinable.append(record)

    join_started = time.perf_counter()
    target_positions = sorted(float(item.get("order_coord", 0.0)) for item in legacy_tracks)
    target_gaps = [b - a for a, b in zip(target_positions[:-1], target_positions[1:]) if b > 2.0]
    target_pitch = float(np.median(target_gaps)) if target_gaps else 20.0
    evidence_bridge_limit = max(8.0, min(24.0, 0.75 * target_pitch))
    joined, join_diag = _join_local_track_fragments(
        joinable, extracted, family=family, scan_axis=scan_axis, cross_axis=cross_axis,
        max_bridge_gap_px=evidence_bridge_limit,
    )
    ridge_owner_by_id: dict[int, str] = {}
    for joined_track in joined:
        owner_id = str(joined_track.get("id", ""))
        for ridge_id in joined_track.get("source_ridge_ids", []):
            ridge_owner_by_id[int(ridge_id)] = owner_id
    for ridge_record in raw_records:
        ridge_id = int(ridge_record.get("source_ridge_ids", [-1])[0])
        ridge_owner_by_id.setdefault(ridge_id, str(ridge_record.get("id", "")))
    join_s = time.perf_counter() - join_started

    scan_started = time.perf_counter()
    pixel_scan_tracks, scan_links, scan_rejected = _scan_tracks(
        strong, axis, family,
        min_component_area=1,
        min_track_length_px=max(24.0, 0.055 * float(np.hypot(*strong.shape))),
        min_span_bins=3,
        relative_min_fraction=0.0,
        max_empty_bins=4,
        point_confidence=1.0,
        cross_gap_px=1.25,
    )
    scan_s = time.perf_counter() - scan_started
    track_decisions = []
    accepted = []
    candidate_tracks: list[dict[str, Any]] = []
    used_legacy_ids: set[str] = set()
    labels = np.asarray(extracted["candidate_fragment_labels_internal"][family], np.int32)
    strong_distance = cv2.distanceTransform((strong == 0).astype(np.uint8), cv2.DIST_L2, 3)
    weak_distance = cv2.distanceTransform((weak == 0).astype(np.uint8), cv2.DIST_L2, 3)
    ridge_points, ridge_tangents, ridge_owners = [], [], []
    for ridge_record in raw_records:
        ridge_poly = np.asarray(ridge_record.get("polyline", []), np.float32).reshape(-1, 2)
        if len(ridge_poly) < 5:
            continue
        ridge_id = int(ridge_record.get("source_ridge_ids", [-1])[0])
        owner_id = ridge_owner_by_id.get(ridge_id, str(ridge_record.get("id", "")))
        for point_index, point in enumerate(ridge_poly):
            tangent = _unit(ridge_poly[min(len(ridge_poly) - 1, point_index + 3)] - ridge_poly[max(0, point_index - 3)])
            if float(np.linalg.norm(tangent)) >= 0.5:
                ridge_points.append(point)
                ridge_tangents.append(tangent)
                ridge_owners.append(owner_id)
    ridge_points = np.asarray(ridge_points, np.float32).reshape(-1, 2)
    ridge_tangents = np.asarray(ridge_tangents, np.float32).reshape(-1, 2)
    scan_tracks, ownership_diag = _ridge_owned_scan_tracks(
        pixel_scan_tracks, ridge_points, ridge_tangents, ridge_owners,
        scan_axis, cross_axis,
    )
    scan_tracks, trajectory_splits = _split_scan_tracks_at_transverse_jumps(
        scan_tracks, scan_axis, cross_axis,
    )
    ridge_tree = cKDTree(ridge_points) if len(ridge_points) else None
    scan_tracks.sort(key=lambda item: (-float(item.get("length_px", 0.0)), float(item.get("order_coord", 0.0))))
    for scan_index, scan_candidate in enumerate(scan_tracks):
        original_poly = np.asarray(scan_candidate.get("polyline", []), np.float32).reshape(-1, 2)
        poly = original_poly.copy()
        if len(poly) < 2:
            continue
        candidate = dict(scan_candidate)
        candidate_id = f"{family[0]}scan{scan_index:04d}"
        candidate["source_candidate_ids"] = sorted(set(map(str, candidate.get("source_candidate_ids", [candidate.get("id", candidate_id)]))))
        candidate["ridge_owner_id"] = str(candidate.get("id", ""))
        candidate["pixel_scan_polyline"] = original_poly.tolist()
        ridge_refined = np.zeros(len(poly), dtype=bool)
        ridge_refinement_distance = np.full(len(poly), np.inf, np.float32)
        if ridge_tree is not None:
            nearest_distance, nearest_index = ridge_tree.query(poly, k=1)
            candidate_tangents = np.asarray([
                _unit(poly[min(len(poly) - 1, index + 2)] - poly[max(0, index - 2)])
                for index in range(len(poly))
            ], np.float32)
            alignment = np.abs(np.sum(candidate_tangents * ridge_tangents[nearest_index], axis=1))
            ridge_refined = (nearest_distance <= 1.25) & (alignment >= 0.65)
            ridge_refinement_distance = nearest_distance.astype(np.float32)
            if np.any(ridge_refined):
                delta = (ridge_points[nearest_index[ridge_refined]] - poly[ridge_refined]) @ cross_axis
                poly[ridge_refined] += delta[:, None] * cross_axis[None, :]
        bins = [int(value) for value in candidate.get("scan_bins", [])]
        gap_pairs = {tuple(map(int, pair)) for pair in candidate.get("inferred_gaps", [])}
        direct_segments, inferred_links = [], []
        segment_start, bad_gap = 0, False
        for point_index in range(len(poly) - 1):
            if (bins[point_index], bins[point_index + 1]) not in gap_pairs:
                continue
            direct_segments.append(poly[segment_start:point_index + 1].tolist())
            before = _unit(poly[point_index] - poly[max(0, point_index - 2)])
            direction = _unit(poly[point_index + 1] - poly[point_index])
            after = _unit(poly[min(len(poly) - 1, point_index + 3)] - poly[point_index + 1])
            if min(float(np.dot(before, direction)), float(np.dot(direction, after)), float(np.dot(before, after))) < 0.45:
                bad_gap = True
            inferred_links.append({
                "from": poly[point_index].tolist(), "to": poly[point_index + 1].tolist(),
                "gap_px": round(float(np.linalg.norm(poly[point_index + 1] - poly[point_index])), 3),
                "bridge_polyline": poly[point_index:point_index + 2].tolist(),
                "from_bin": bins[point_index], "to_bin": bins[point_index + 1],
            })
            segment_start = point_index + 1
        direct_segments.append(poly[segment_start:].tolist())
        direct_segments = [segment for segment in direct_segments if len(segment) >= 2]
        pixels = np.rint(poly).astype(np.int32)
        pixels[:, 0] = np.clip(pixels[:, 0], 0, strong.shape[1] - 1)
        pixels[:, 1] = np.clip(pixels[:, 1], 0, strong.shape[0] - 1)
        strong_support = strong[pixels[:, 1], pixels[:, 0]] > 0
        weak_support = weak[pixels[:, 1], pixels[:, 0]] > 0
        near_strong = strong_distance[pixels[:, 1], pixels[:, 0]] <= 1.25
        near_weak = weak_distance[pixels[:, 1], pixels[:, 0]] <= 1.25
        near_color = near_strong | near_weak
        source_components = sorted({int(value) for value in labels[pixels[:, 1], pixels[:, 0]] if int(value) > 0})
        point_confidence = np.where(strong_support, 1.0, np.where(weak_support, 0.62, 0.35)).astype(np.float32)
        point_source = np.where(strong_support, "strong_color", np.where(weak_support, "weak_color", "ridge_center")).astype(object)
        bins_array = np.asarray(bins, np.int32)
        for link in inferred_links:
            gap_mask = (bins_array >= int(link["from_bin"])) & (bins_array <= int(link["to_bin"]))
            point_source[gap_mask] = "inferred_connection"
            point_confidence[gap_mask] = 0.35
        candidate.update({
            "id": candidate_id,
            "family": family,
            "polyline": poly.tolist(),
            "length_px": round(float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()), 3),
            "order_coord": float(np.median(poly @ cross_axis)),
            "observed_segments": direct_segments,
            "inferred_links": inferred_links,
            "local_trace_inferred_links": inferred_links,
            "source_candidate_ids": list(candidate.get("source_candidate_ids", [candidate_id])),
            "source_color_fragment_ids": source_components,
            "point_confidence": point_confidence.tolist(),
            "point_source": [str(value) for value in point_source],
            "ridge_support_fraction": round(float(np.mean(ridge_refined)), 4),
            "color_support_fraction": round(float(np.mean(near_color)), 4),
            "center_refinement": {
                "status": "local_ridge_refined" if np.any(ridge_refined) else "color_scan_center",
                "refined_point_count": int(np.count_nonzero(ridge_refined)),
                "p95_snap_distance_px": round(float(np.percentile(ridge_refinement_distance[ridge_refined], 95)), 3) if np.any(ridge_refined) else None,
            },
            "pixel_support": {
                "strong": int(np.count_nonzero(strong_support | near_strong)),
                "candidate": int(np.count_nonzero((weak_support | near_weak) & ~(strong_support | near_strong))),
                "ridge_refined_points": int(np.count_nonzero(ridge_refined)),
            },
            "scan_gap_tangent_ok": not bad_gap,
        })
        if inferred_links:
            candidate.pop("observed_polyline", None)
        else:
            candidate["observed_polyline"] = poly.tolist()

        crossing_ids = []
        for other in opposite_tracks:
            other_poly = np.asarray(other.get("polyline", []), np.float32)
            hits = [
                point
                for segment in direct_segments
                for point in _fast_polyline_crossings(np.asarray(segment, np.float32), other_poly)
            ]
            unique_hits = []
            for point in hits:
                if not any(float(np.linalg.norm(point - prior)) <= 2.5 for prior in unique_hits):
                    unique_hits.append(point)
            if len(unique_hits) == 1:
                crossing_ids.append(str(other.get("id", "")))
        crossing_ids = sorted(set(crossing_ids))
        support = candidate.get("pixel_support", {})
        strong_count = int(support.get("strong", 0))
        weak_count = int(support.get("candidate", 0))
        scan = poly @ scan_axis if len(poly) else np.zeros(0, np.float32)
        span = float(np.ptp(scan)) if len(scan) else 0.0
        path_span_ratio = float(candidate.get("length_px", 0.0)) / max(span, 1e-6)
        maximum_inferred_gap = max((float(link.get("gap_px", 0.0)) for link in inferred_links), default=0.0)
        maximum_supported_gap = float(join_diag.get("maximum_bridge_gap_px", join_diag.get("maximum_gap_px", 8.0)))
        old_ranked = sorted(
            (_track_match_error(poly, np.asarray(item.get("polyline", []), np.float32), scan_axis, fast=True), index)
            for index, item in enumerate(legacy_tracks)
            if len(item.get("polyline", [])) >= 2 and len(poly) >= 2
        )
        nearest = old_ranked[0][0] if old_ranked else None
        old_match = None
        if nearest and nearest[0] <= 2.5 and nearest[2] <= 6.0 and nearest[3] <= 10.0 and nearest[4] >= 0.48:
            unambiguous = len(old_ranked) == 1 or old_ranked[1][0][0] - nearest[0] >= 1.5
            if unambiguous:
                old_match = legacy_tracks[old_ranked[0][1]]
        if old_match is not None and str(old_match.get("id", "")) in used_legacy_ids:
            old_match = None
        correspondence_ambiguous = bool(old_ranked and nearest and nearest[0] <= 4.0 and old_match is None)
        if span < max(24.0, 0.055 * float(np.hypot(*strong.shape))):
            reason = "short_visible_span"
        elif path_span_ratio > 1.8:
            reason = "oscillatory_or_switched_scan_path"
        elif maximum_inferred_gap > maximum_supported_gap:
            reason = "inferred_gap_exceeds_supported_limit"
        elif bad_gap:
            reason = "ambiguous_scan_gap_tangent"
        elif strong_count < 8 and weak_count < 8:
            reason = "insufficient_direct_color_support"
        elif len(crossing_ids) < 2 and not (strong_count >= 0.70 * len(poly) and float(candidate["ridge_support_fraction"]) >= 0.70):
            reason = "fewer_than_two_independent_crossings"
        else:
            reason = None
        record = {**candidate, "family": family, "crossing_ids": crossing_ids,
                  "track_rejection_reason": reason,
                  "identity_status": "matched_legacy" if old_match else "new_supported" if reason is None else "unresolved",
                  "legacy_correspondence_status": "ambiguous" if correspondence_ambiguous else "unique" if old_match else "new_line",
                  "evidence_status": "direct_plus_inference" if strong_count >= 8 and inferred_links else "direct" if strong_count >= 8 else "weak_supported" if weak_count >= 8 and len(crossing_ids) >= 2 else "insufficient",
                  "legacy_track_id": old_match.get("id") if old_match else None,
                   "status": "observed_scan_with_inferred_links" if inferred_links else "observed_scan",
                  "source_candidate_ids": candidate.get("source_candidate_ids", [candidate.get("id")]),
                  "crossing_ids": crossing_ids}
        track_decisions.append({
            "candidate_id": candidate_id, "accepted": reason is None, "reason": reason,
            "scan_span_px": round(span, 3), "strong_pixels": strong_count, "weak_pixels": weak_count,
            "path_length_to_scan_span_ratio": round(path_span_ratio, 4),
            "maximum_inferred_gap_px": round(maximum_inferred_gap, 3),
            "maximum_supported_gap_px": round(maximum_supported_gap, 3),
            "crossing_ids": crossing_ids, "identity_status": record["identity_status"],
            "legacy_track_id": record["legacy_track_id"],
            "inferred_links": inferred_links,
            "ridge_support_fraction": record["ridge_support_fraction"],
            "color_support_fraction": record["color_support_fraction"],
            "center_refinement": record["center_refinement"],
            "source_ridge_ids": record.get("source_ridge_ids", []),
        })
        candidate_tracks.append(record)
        if reason:
            rejected.append({"candidate_id": candidate_id, "reason": reason,
                             "polyline": candidate.get("polyline", []), "crossing_ids": crossing_ids,
                             "pixel_support": support, "identity_status": record["identity_status"],
                             "inferred_links": inferred_links})
            continue
        record["id"] = candidate_id
        record["order_coord"] = float(np.median(poly @ cross_axis))
        accepted.append(record)
        if old_match:
            used_legacy_ids.add(str(old_match.get("id", "")))

    deduplicated = []
    for candidate in sorted(accepted, key=lambda item: -float(item.get("length_px", 0.0))):
        candidate_poly = np.asarray(candidate.get("polyline", []), np.float32).reshape(-1, 2)
        candidate_scan = candidate_poly @ scan_axis
        duplicate_of = None
        for prior in deduplicated:
            prior_poly = np.asarray(prior.get("polyline", []), np.float32).reshape(-1, 2)
            prior_scan = prior_poly @ scan_axis
            short_span = max(min(float(np.ptp(candidate_scan)), float(np.ptp(prior_scan))), 1e-6)
            overlap = max(0.0, min(float(np.max(candidate_scan)), float(np.max(prior_scan))) - max(float(np.min(candidate_scan)), float(np.min(prior_scan))))
            if overlap / short_span < 0.75:
                continue
            shorter, longer = (candidate_poly, prior_poly) if len(candidate_poly) <= len(prior_poly) else (prior_poly, candidate_poly)
            median, p95, overlap_ratio = _shared_scan_track_error(shorter, longer, scan_axis)
            alignment = abs(float(np.dot(_principal_direction(shorter), _principal_direction(longer))))
            if median <= 0.9 and p95 <= 1.6 and overlap_ratio >= 0.75 and alignment >= 0.9:
                duplicate_of = str(prior.get("id", ""))
                break
        if duplicate_of:
            rejected.append({"candidate_id": candidate["id"], "reason": "duplicate_center_path", "duplicate_of": duplicate_of, "polyline": candidate.get("polyline", [])})
            for decision in track_decisions:
                if decision["candidate_id"] == candidate["id"]:
                    decision["accepted"] = False
                    decision["reason"] = "duplicate_center_path"
                    decision["duplicate_of"] = duplicate_of
            candidate["identity_status"] = "duplicate"
            continue
        deduplicated.append(candidate)
    accepted = deduplicated
    accepted, coverage_reconciliation = _reconcile_legacy_coverage(accepted, legacy_tracks, scan_axis)
    complete_matches = {
        record["candidate_ids"][0]: record["legacy_track_id"]
        for record in coverage_reconciliation
        if record.get("state") == "replaced_by_evidence_trace"
    }
    legacy_by_id = {track["id"]: track for track in legacy_tracks}
    accepted = [
        _retained_scan_track(legacy_by_id[complete_matches[track["id"]]], "legacy_base_for_segment_review")
        if track["id"] in complete_matches else track
        for track in accepted
    ]
    accepted, segment_adoption = _adopt_partial_evidence_segments(
        accepted, candidate_tracks, legacy_tracks, scan_axis, (strong, weak), cross_axis=cross_axis,
    )
    accepted.sort(key=lambda item: float(item["order_coord"]))
    for left, right in zip(accepted[:-1], accepted[1:]):
        if float(right["order_coord"]) <= float(left["order_coord"]) + 1e-4:
            rejected.extend([
                {"candidate_id": left["id"], "reason": "line_order_conflict", "polyline": left["polyline"]},
                {"candidate_id": right["id"], "reason": "line_order_conflict", "polyline": right["polyline"]},
            ])
            left["identity_status"] = right["identity_status"] = "unresolved"
            accepted = [item for item in accepted if item not in (left, right)]
            break

    rejected.extend({"candidate_id": f"{family[0]}pixel{index:05d}", **record} for index, record in enumerate(scan_rejected))
    for record in raw_records:
        if len(record.get("polyline", [])) < 8:
            rejected.append({"candidate_id": record["id"], "reason": "short_unjoined_ridge_fragment", "polyline": record["polyline"], "pixel_support": record["pixel_support"]})
    labels = np.asarray(extracted["candidate_fragment_labels_internal"][family], np.int32)
    ys, xs = np.nonzero(labels)
    component_ids = labels[ys, xs]
    order = np.argsort(component_ids, kind="stable")
    sorted_ids = component_ids[order]
    sorted_xy = np.column_stack([xs[order], ys[order]])
    component_points: dict[int, list[list[int]]] = {}
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1]
    ends = np.r_[starts[1:], len(sorted_ids)]
    for start, end in zip(starts, ends):
        component_points[int(sorted_ids[start])] = sorted_xy[start:end].astype(int).tolist()
    diagnostics = {
        "family": family, "mode": EVIDENCE_TRACE_EXTRACTION_MODE,
        "ridge_percentile": 0.0, "scan_cross_gap_px": 1.25,
        "raw_ridge_count": len(raw_records), "joined_candidate_count": len(candidate_tracks),
        "pixel_scan_candidate_count": len(pixel_scan_tracks),
        "ridge_ownership": ownership_diag,
        "trajectory_splits": trajectory_splits,
        "legacy_coverage_reconciliation": coverage_reconciliation,
        "segment_adoption": segment_adoption,
        "adopted_segment_count": sum(item["state"] == "adopted" for item in segment_adoption),
        "ridge_assignments": [
            {"candidate_id": item["candidate_id"], "source_ridge_ids": item.get("source_ridge_ids", []),
             "accepted": item["accepted"], "center_refinement": item["center_refinement"]}
            for item in track_decisions
        ],
        "accepted_track_count": len(accepted), "decisions": track_decisions,
        "rejected_fragments": rejected, "fragment_joining": join_diag,
        "paint_pixel_count": int(np.count_nonzero(paint_score > 0.05)),
        "strong_evidence_pixels": int(strong.sum()), "weak_evidence_pixels": int(weak.sum()),
        "trace_ridge_pixels": int(trace.get("ridge_pixels", 0)),
        "timings": {
            "ridge_trace_s": round(trace_s, 4),
            "fragment_join_s": round(join_s, 4),
            "pixel_center_scan_s": round(scan_s, 4),
            "total_s": round(time.perf_counter() - started, 4),
        },
        "ridge_fragments": raw_records,
        "color_components": [
            {
                **component,
                "source": "weak_color_component",
                "pixels_xy": component_points.get(int(component["fragment_id"]), []),
            }
            for component in extracted.get("candidate_fragment_records", {}).get(family, [])
        ],
        "identity_rule": "strict-color cross-section centers; ordered track identities, at least two independent crossings, direct and inferred samples remain distinct",
    }
    return accepted, diagnostics


def extract_grid(
    image_path: str,
    *,
    extraction_mode: str = LEGACY_EXTRACTION_MODE,
    association_revision: str | None = None,
) -> dict[str, Any]:
    if extraction_mode not in {LEGACY_EXTRACTION_MODE, EVIDENCE_TRACE_EXTRACTION_MODE}:
        raise ValueError("invalid_extraction_mode")
    if association_revision not in {None, NEAR_LINE_ASSOCIATION_REVISION}:
        raise ValueError("invalid_association_revision")
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot_read_image:{image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    observation_source_id = (
        _rgb_source_identity(rgb)
        if association_revision == NEAR_LINE_ASSOCIATION_REVISION else None
    )
    masks = _color_masks(rgb)
    candidate_masks = _candidate_color_masks(rgb)
    axis = _main_axis(masks["meridian"])
    normal = _screen_normal(axis)
    tracks: dict[str, list[dict[str, Any]]] = {}
    all_links = []
    all_fragments = []
    candidate_tracks: dict[str, list[dict[str, Any]]] = {}
    candidate_fragment_tracks: dict[str, list[dict[str, Any]]] = {}
    candidate_fragment_labels: dict[str, np.ndarray] = {}
    candidate_fragment_records: dict[str, list[dict[str, Any]]] = {}
    mask_preview = np.zeros_like(rgb)
    mask_preview[masks["meridian"] > 0] = (0, 230, 245)
    mask_preview[masks["latitude"] > 0] = (255, 30, 220)
    for family, mask in masks.items():
        family_tracks, links, fragments = _scan_tracks(
            mask, axis, family, association_revision=association_revision,
            observation_source_id=observation_source_id,
        )
        all_links.extend({"family": family, **x} for x in links)
        all_fragments.extend(fragments)
        tracks[family] = family_tracks
        weak_tracks, weak_links, weak_fragments = _scan_tracks(
            candidate_masks[family], axis, family,
            min_component_area=2,
            min_track_length_px=max(16.0, 0.015 * float(np.hypot(*rgb.shape[:2]))),
            min_span_bins=3,
            relative_min_fraction=0.0,
            max_empty_bins=4,
            point_confidence=0.62,
            association_revision=association_revision,
            observation_source_id=observation_source_id,
        )
        for index, track in enumerate(weak_tracks):
            track["id"] = f"c{family[0]}{index:03d}"
        candidate_tracks[family] = weak_tracks
        # Keep short candidate paths for the global route without changing the
        # established candidate recovery path used by legacy runs.
        fragment_tracks, _, fragment_evidence = _scan_tracks(
            candidate_masks[family], axis, family,
            min_component_area=1,
            min_track_length_px=4.0,
            min_span_bins=1,
            relative_min_fraction=0.0,
            max_empty_bins=4,
            point_confidence=0.42,
            association_revision=association_revision,
            observation_source_id=observation_source_id,
        )
        for index, track in enumerate(fragment_tracks):
            track["id"] = f"f{family[0]}{index:04d}"
        candidate_fragment_tracks[family] = fragment_tracks
        component_count, component_labels, component_stats, component_centroids = cv2.connectedComponentsWithStats(
            candidate_masks[family].astype(np.uint8), connectivity=8
        )
        candidate_fragment_labels[family] = component_labels.astype(np.int32, copy=False)
        strong_fragment_counts = np.bincount(
            component_labels[masks[family] > 0], minlength=component_count
        )
        candidate_fragment_records[family] = [
            {
                "fragment_id": int(fragment_id),
                "pixel_count": int(component_stats[fragment_id, cv2.CC_STAT_AREA]),
                "strong_pixel_count": int(strong_fragment_counts[fragment_id]),
                "bbox": [
                    int(component_stats[fragment_id, cv2.CC_STAT_LEFT]),
                    int(component_stats[fragment_id, cv2.CC_STAT_TOP]),
                    int(component_stats[fragment_id, cv2.CC_STAT_WIDTH]),
                    int(component_stats[fragment_id, cv2.CC_STAT_HEIGHT]),
                ],
                "centroid": [round(float(x), 2) for x in component_centroids[fragment_id]],
            }
            for fragment_id in range(1, component_count)
        ]
        all_fragments.extend({"family": family, **item, "candidate_pass": True} for item in weak_fragments)
        all_links.extend({"family": family, **item, "candidate_pass": True} for item in weak_links)
    result = {
        "schema_version": 2,
        "observation_source_identity": observation_source_id,
        "image_size": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "axis": [float(axis[0]), float(axis[1])],
        "normal": [float(normal[0]), float(normal[1])],
        "color_masks": {k: int(v.sum()) for k, v in masks.items()},
        "observed_masks_internal": masks,
        "candidate_masks_internal": candidate_masks,
        "candidate_tracks_internal": candidate_tracks,
        "candidate_fragment_tracks_internal": candidate_fragment_tracks,
        "candidate_fragment_labels_internal": candidate_fragment_labels,
        "candidate_fragment_records": candidate_fragment_records,
        "tracks": tracks,
        "fragment_links": all_links,
        "fragment_evidence": all_fragments,
        "mask_preview_rgb": mask_preview,
    }
    result["extraction_mode"] = extraction_mode
    result["extraction_revision"] = extraction_mode
    result["association_revision"] = association_revision
    if extraction_mode == EVIDENCE_TRACE_EXTRACTION_MODE:
        legacy_tracks = {family: deepcopy(records) for family, records in tracks.items()}
        evidence_tracks: dict[str, list[dict[str, Any]]] = {}
        evidence_diagnostics: dict[str, Any] = {}
        for family in ("meridian", "latitude"):
            family_tracks, family_diag = _evidence_trace_family(result, rgb, family)
            evidence_tracks[family] = family_tracks
            evidence_diagnostics[family] = family_diag
        result["legacy_tracks_internal"] = legacy_tracks
        result["tracks"] = evidence_tracks
        result["extraction_diagnostics"] = evidence_diagnostics
        result["extraction_preparation_revision"] = "segment-adoption-v1"
        result["fragment_evidence"] = all_fragments + [
            {"family": family, **record}
            for family, family_diag in evidence_diagnostics.items()
            for record in family_diag["rejected_fragments"]
        ]
    return result


def render_candidate_evidence(
    rgb: np.ndarray,
    extracted: dict[str, Any],
    recovery: dict[str, Any],
    global_diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    """Overlay strong/weak pixels and show the identity decision for each fragment path."""
    out = faded_source(rgb)
    strict = _color_masks(rgb)
    weak = extracted.get("candidate_masks_internal", {})
    overlay = out.copy()
    for family, strong_color, weak_color in (
        ("meridian", (0, 225, 245), (115, 195, 205)),
        ("latitude", (255, 35, 220), (220, 145, 205)),
    ):
        strong_mask = strict[family] > 0
        weak_only = (weak.get(family, np.zeros(out.shape[:2], np.uint8)) > 0) & ~strong_mask
        overlay[strong_mask] = strong_color
        overlay[weak_only] = weak_color
    out = cv2.addWeighted(overlay, 0.78, out, 0.22, 0)

    accepted = {rec["candidate_id"] for key in ("attached", "added_tracks") for rec in recovery.get(key, [])}
    rejected = {rec["candidate_id"] for rec in recovery.get("rejected", [])}
    decisions_by_family = (global_diagnostics or {}).get("fragment_decisions", {})
    fragment_records = extracted.get("candidate_fragment_records", {})
    family_colors = {"assigned": (25, 175, 85), "partially_assigned": (20, 170, 210), "ambiguous": (20, 165, 245), "unassigned": (45, 55, 235)}
    display_tracks = extracted.get("candidate_fragment_tracks_internal", {}) if global_diagnostics else extracted.get("candidate_tracks_internal", {})
    for family, records in display_tracks.items():
        decisions = {int(item["fragment_id"]): item for item in decisions_by_family.get(family, [])}
        for rec in records:
            poly = np.round(np.asarray(rec.get("polyline", []), np.float32)).astype(np.int32).reshape(-1, 1, 2)
            if len(poly) < 2:
                continue
            source_ids = [int(value) for value in rec.get("source_fragments", [])]
            states = [decisions[key].get("state") for key in source_ids if key in decisions]
            if states:
                state = "assigned" if all(x == "assigned" for x in states) else "ambiguous" if "ambiguous" in states else "partially_assigned" if "partially_assigned" in states else "unassigned"
                color = family_colors[state]
            else:
                candidate_id = rec.get("id")
                color = (25, 175, 85) if candidate_id in accepted else (45, 55, 235) if candidate_id in rejected else (20, 165, 245)
            cv2.polylines(out, [poly], False, color, 1, cv2.LINE_AA)
    if global_diagnostics:
        for family, records in fragment_records.items():
            decisions = {int(item["fragment_id"]): item for item in decisions_by_family.get(family, [])}
            for fragment in records:
                decision = decisions.get(int(fragment["fragment_id"]))
                if not decision or decision.get("state") not in {"unassigned", "ambiguous", "partially_assigned"}:
                    continue
                if int(fragment.get("pixel_count", 0)) < 8:
                    continue
                x, y = np.rint(fragment["centroid"]).astype(int)
                color = family_colors[decision["state"]]
                cv2.drawMarker(out, (int(x), int(y)), color, cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
        for family, recovery in global_diagnostics.get("short_track_recovery", {}).items():
            for candidate in recovery.get("candidate_tracks", []):
                state = candidate.get("recovery_state", "unassigned")
                if state in {"already_covered_existing_line", "attached_existing_line"}:
                    continue
                poly = np.rint(np.asarray(candidate.get("polyline", []), np.float32)).astype(np.int32).reshape(-1, 1, 2)
                if len(poly) < 2:
                    continue
                if state == "new_line_candidate":
                    color, thickness = (35, 210, 105), 2
                elif state in {"ambiguous", "ambiguous_existing_line"}:
                    color, thickness = (25, 170, 240), 1
                else:
                    color, thickness = (40, 90, 245), 1
                cv2.polylines(out, [poly], False, color, thickness, cv2.LINE_AA)
    return out


def render_extraction_evidence(rgb: np.ndarray, extracted: dict[str, Any]) -> np.ndarray:
    """Show raw color support, accepted center paths, inferred links, and rejected candidates."""
    out = faded_source(rgb)
    overlay = out.copy()
    masks = extracted.get("observed_masks_internal", {})
    weak_masks = extracted.get("candidate_masks_internal", {})
    for family, color in (("meridian", (0, 215, 235)), ("latitude", (235, 45, 205))):
        strong = np.asarray(masks.get(family, np.zeros(out.shape[:2], np.uint8))) > 0
        weak = np.asarray(weak_masks.get(family, np.zeros(out.shape[:2], np.uint8))) > 0
        overlay[strong] = color
        overlay[weak & ~strong] = tuple(int(0.55 * value + 0.45 * 210) for value in color)
    out = cv2.addWeighted(overlay, 0.68, out, 0.32, 0)
    for family, accepted_color in (("meridian", (30, 160, 245)), ("latitude", (225, 90, 40))):
        diagnostics = extracted.get("extraction_diagnostics", {}).get(family, {})
        rejected = {str(item.get("candidate_id", "")): str(item.get("reason", "unresolved")) for item in diagnostics.get("rejected_fragments", [])}
        for track in extracted.get("tracks", {}).get(family, []):
            color = accepted_color if track.get("evidence_status") == "direct" else (40, 180, 210)
            for segment in track.get("observed_segments", [track.get("polyline", [])]):
                poly = np.rint(np.asarray(segment, np.float32)).astype(np.int32).reshape(-1, 1, 2)
                if len(poly) >= 2:
                    cv2.polylines(out, [poly], False, color, 2, cv2.LINE_AA)
            for link in track.get("inferred_links", []):
                bridge = np.rint(np.asarray(link.get("bridge_polyline", []), np.float32)).astype(np.int32).reshape(-1, 1, 2)
                if len(bridge) >= 2:
                    for index in range(len(bridge) - 1):
                        if index % 2 == 0:
                            cv2.line(out, tuple(bridge[index, 0]), tuple(bridge[index + 1, 0]), (0, 145, 255), 2, cv2.LINE_AA)
        shown = set()
        for fragment in diagnostics.get("rejected_fragments", []):
            candidate_id = str(fragment.get("candidate_id", ""))
            if candidate_id in shown:
                continue
            shown.add(candidate_id)
            poly = np.rint(np.asarray(fragment.get("polyline", []), np.float32)).astype(np.int32).reshape(-1, 1, 2)
            if len(poly) >= 2:
                color = (25, 170, 240) if "ambiguous" in str(fragment.get("reason", "")) else (45, 65, 240)
                cv2.polylines(out, [poly], False, color, 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 700), 36), (255, 255, 255), -1)
    meridians = len(extracted.get("tracks", {}).get("meridian", []))
    latitudes = len(extracted.get("tracks", {}).get("latitude", []))
    cv2.putText(out, f"EVIDENCE TRACE: {meridians} meridians / {latitudes} latitudes", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (30, 55, 60), 1, cv2.LINE_AA)
    return out
