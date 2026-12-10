from __future__ import annotations

from copy import deepcopy
import time
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import median_filter

from .extract import _principal_direction, _scan_tracks, _screen_normal, _segment_hits


def _ordered_assignment(predictions: list[float], observations: list[dict[str, Any]], limit: float) -> list[tuple[int, int]]:
    n, m = len(predictions), len(observations)
    skip = limit * 0.58
    cost = np.full((n + 1, m + 1), np.inf, np.float32)
    move = np.zeros((n + 1, m + 1), np.uint8)
    cost[0, :] = np.arange(m + 1, dtype=np.float32) * skip
    cost[:, 0] = np.arange(n + 1, dtype=np.float32) * skip
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [(cost[i - 1, j] + skip, 1), (cost[i, j - 1] + skip, 2)]
            delta = abs(predictions[i - 1] - float(observations[j - 1]["cross"]))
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


def _projected_track(track: dict[str, Any], scan_axis: np.ndarray, cross_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
    if not len(poly):
        return np.zeros(0, np.float32), np.zeros(0, np.float32), poly
    scan = poly @ scan_axis
    cross = poly @ cross_axis
    order = np.argsort(scan, kind="stable")
    scan, cross, poly = scan[order], cross[order], poly[order]
    unique, inverse = np.unique(np.round(scan, 3), return_inverse=True)
    if len(unique) != len(scan):
        c = np.asarray([np.median(cross[inverse == i]) for i in range(len(unique))], np.float32)
        p = np.asarray([np.median(poly[inverse == i], axis=0) for i in range(len(unique))], np.float32)
        scan, cross, poly = unique.astype(np.float32), c, p
    return scan, cross, poly


def _pixel_observations(
    mask: np.ndarray,
    strong_mask: np.ndarray,
    component_labels: np.ndarray,
    scan_axis: np.ndarray,
    cross_axis: np.ndarray,
    step: float,
    family: str,
) -> tuple[float, list[list[dict[str, Any]]]]:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return 0.0, []
    points = np.column_stack([xs, ys]).astype(np.float32)
    scan_values, cross_values = points @ scan_axis, points @ cross_axis
    origin = float(scan_values.min())
    bins = np.floor((scan_values - origin) / step).astype(np.int32)
    order = np.argsort(bins, kind="stable")
    sorted_bins = bins[order]
    starts = np.searchsorted(sorted_bins, np.arange(int(sorted_bins.max()) + 1), side="left")
    ends = np.searchsorted(sorted_bins, np.arange(int(sorted_bins.max()) + 1), side="right")
    observations: list[list[dict[str, Any]]] = [[] for _ in range(int(sorted_bins.max()) + 1)]
    # Keep distinct connected strokes separate even when their centers are close.
    # The pixel component identity is stronger evidence than a fixed screen-space gap.
    cross_gap = max(3.0, step * 0.8)
    for bin_id, (start, end) in enumerate(zip(starts, ends)):
        if end <= start:
            continue
        local = order[start:end]
        local = local[np.argsort(cross_values[local], kind="stable")]
        local_labels = component_labels[ys[local], xs[local]]
        split_at = np.flatnonzero(
            (np.diff(cross_values[local]) > cross_gap)
            | (local_labels[:-1] != local_labels[1:])
        ) + 1
        groups = np.split(local, split_at)
        for group_index, group in enumerate(groups):
            if not len(group):
                continue
            xy = np.median(points[group], axis=0).astype(np.float32)
            widths = np.percentile(cross_values[group], 90) - np.percentile(cross_values[group], 10)
            ids, counts = np.unique(component_labels[ys[group], xs[group]], return_counts=True)
            source_fragments = [int(fid) for fid in ids if fid > 0]
            strong_points = strong_mask[ys[group], xs[group]] > 0
            strong_labels, strong_counts = np.unique(
                component_labels[ys[group][strong_points], xs[group][strong_points]],
                return_counts=True,
            )
            observations[bin_id].append({
                "group_id": f"{family}:b{bin_id}:g{group_index}",
                "xy": xy,
                "cross": float(np.median(cross_values[group])),
                "width": max(1.0, float(widths)),
                "strong": bool(np.any(strong_mask[ys[group], xs[group]] > 0)),
                "pixel_count": int(len(group)),
                "strong_pixel_count": int(np.count_nonzero(strong_mask[ys[group], xs[group]] > 0)),
                "weak_pixel_count": int(len(group) - np.count_nonzero(strong_mask[ys[group], xs[group]] > 0)),
                "source_fragments": source_fragments,
                "fragment_pixel_counts": {str(int(fid)): int(count) for fid, count in zip(ids, counts) if fid > 0},
                "fragment_strong_pixel_counts": {str(int(fid)): int(count) for fid, count in zip(strong_labels, strong_counts) if fid > 0},
                "bbox": [
                    int(np.min(xs[group])), int(np.min(ys[group])),
                    int(np.max(xs[group]) - np.min(xs[group]) + 1),
                    int(np.max(ys[group]) - np.min(ys[group]) + 1),
                ],
            })
        observations[bin_id].sort(key=lambda item: item["cross"])
    return origin, observations


def _fragment_chains(
    fragments: list[dict[str, Any]],
    tracks: list[dict[str, Any]],
    opposite: list[dict[str, Any]],
    scan_axis: np.ndarray,
    cross_axis: np.ndarray,
    *,
    origin: float,
    step: float,
    track_pitch: float,
    along_pitch: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join short observed paths in scan order and admit only uniquely anchored grid lines."""
    prepared = []
    decisions = []
    duplicate_limit = max(3.0, min(step * 1.8, track_pitch * 0.22))
    for fragment in fragments:
        poly = np.asarray(fragment.get("polyline", []), np.float32).reshape(-1, 2)
        if len(poly) < 2:
            decisions.append({"fragment_id": fragment.get("id"), "source_fragments": fragment.get("source_fragments", []), "state": "unassigned", "reason": "fewer_than_two_observations"})
            continue
        scan = poly @ scan_axis
        order = np.argsort(scan, kind="stable")
        poly, scan = poly[order], scan[order]
        scan_span = float(scan[-1] - scan[0])
        arc_length = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
        if scan_span < max(step * 1.25, arc_length * 0.5):
            decisions.append({
                "fragment_id": fragment.get("id"),
                "source_fragments": fragment.get("source_fragments", []),
                "state": "unassigned",
                "reason": "fragment_direction_not_along_line_family",
                "scan_span_px": round(scan_span, 2),
                "arc_length_px": round(arc_length, 2),
            })
            continue
        duplicate_errors = []
        for track in tracks:
            tscan, tcross, _ = _projected_track(track, scan_axis, cross_axis)
            if len(tscan) < 2:
                continue
            inside = (scan >= tscan[0]) & (scan <= tscan[-1])
            if np.count_nonzero(inside) < max(2, int(np.ceil(len(scan) * 0.35))):
                continue
            errors = np.abs(poly[inside] @ cross_axis - np.interp(scan[inside], tscan, tcross))
            duplicate_errors.append((float(np.median(errors)), str(track.get("id", ""))))
        if duplicate_errors and min(duplicate_errors)[0] <= duplicate_limit:
            duplicate_error, duplicate_track = min(duplicate_errors)
            duplicate_record = next(track for track in tracks if str(track.get("id", "")) == duplicate_track)
            decisions.append({"fragment_id": fragment.get("id"), "source_fragments": fragment.get("source_fragments", []), "state": "duplicate_existing_line", "track_id": duplicate_track, "target_order_coord": float(duplicate_record.get("order_coord", 0.0)), "distance_px": round(duplicate_error, 2)})
            continue
        prepared.append({
            "id": fragment.get("id"),
            "polyline": poly,
            "scan": scan,
            "cross": poly @ cross_axis,
            "source_fragments": sorted(set(map(int, fragment.get("source_fragments", [])))),
            "pixel_count": int(fragment.get("pixel_count", 0)),
        })

    # Build only one-to-one, forward connections. A branch or close alternative
    # remains separate and is reported as ambiguous instead of being forced.
    outgoing: dict[int, tuple[int, float]] = {}
    incoming: dict[int, tuple[int, float]] = {}
    ranked_out: dict[int, list[tuple[float, int]]] = {}
    ranked_in: dict[int, list[tuple[float, int]]] = {}
    ambiguous_nodes: set[int] = set()
    join_limit = max(3.0, min(track_pitch * 0.28, max(4.0, step * 1.8)))
    for i, left in enumerate(prepared):
        p0, p1 = left["polyline"][-min(5, len(left["polyline"]))], left["polyline"][-1]
        tangent = p1 - p0
        scan_rate = float(np.dot(tangent, scan_axis))
        if scan_rate <= 1e-4:
            continue
        cross_rate = float(np.dot(tangent, cross_axis)) / scan_rate
        options = []
        for j, right in enumerate(prepared):
            if i == j:
                continue
            gap = float(right["scan"][0] - left["scan"][-1])
            if gap <= step * 0.25 or gap > along_pitch:
                continue
            q0, q1 = right["polyline"][0], right["polyline"][min(4, len(right["polyline"]) - 1)]
            next_tangent = q1 - q0
            if float(np.dot(tangent, next_tangent)) <= 0:
                continue
            alignment = float(np.dot(tangent, next_tangent) / max(1e-6, np.linalg.norm(tangent) * np.linalg.norm(next_tangent)))
            if alignment < 0.68:
                continue
            predicted = float(left["cross"][-1] + cross_rate * gap)
            error = abs(predicted - float(right["cross"][0]))
            if error > join_limit:
                continue
            options.append((error + gap * 0.12 + (1.0 - alignment) * step, j))
        options.sort()
        ranked_out[i] = options
    for i, options in ranked_out.items():
        for score, j in options:
            ranked_in.setdefault(j, []).append((score, i))
    for options in ranked_in.values():
        options.sort()
    for i, options in ranked_out.items():
        if not options:
            continue
        score, j = options[0]
        margin = max(1.0, step * 0.25)
        if len(options) > 1 and options[1][0] - score < margin:
            ambiguous_nodes.add(i)
            ambiguous_nodes.update(target for _, target in options if target != j)
            ambiguous_nodes.add(j)
            decisions.append({"fragment_id": prepared[i]["id"], "source_fragments": prepared[i]["source_fragments"], "state": "ambiguous", "reason": "multiple_forward_fragments"})
            continue
        reverse = ranked_in.get(j, [])
        if not reverse or reverse[0][1] != i or (len(reverse) > 1 and reverse[1][0] - reverse[0][0] < margin):
            ambiguous_nodes.add(i)
            ambiguous_nodes.add(j)
            ambiguous_nodes.update(source for _, source in reverse)
            continue
        outgoing[i] = (j, score)
        incoming[j] = (i, score)

    chains = []
    visited = set()
    for start in range(len(prepared)):
        if start in incoming or start in visited or start in ambiguous_nodes:
            continue
        indices = [start]
        while indices[-1] in outgoing:
            nxt = outgoing[indices[-1]][0]
            if nxt in visited or nxt in indices:
                break
            indices.append(nxt)
        visited.update(indices)
        points = []
        states = []
        source_ids = set()
        links = []
        for position, index in enumerate(indices):
            record = prepared[index]
            poly = record["polyline"]
            if position:
                previous = prepared[indices[position - 1]]["polyline"][-1]
                first = poly[0]
                gap_px = float(np.dot(first - previous, scan_axis))
                count = max(0, int(np.ceil(gap_px / max(step, 1.0))) - 1)
                if count:
                    for k in range(1, count + 1):
                        t = k / (count + 1)
                        points.append(((1.0 - t) * previous + t * first).astype(np.float32))
                        states.append("inferred")
                links.append({"from": prepared[indices[position - 1]]["id"], "to": record["id"], "gap_px": round(gap_px, 2)})
            points.extend(poly)
            states.extend(["observed"] * len(poly))
            source_ids.update(record["source_fragments"])
        if len(points) < 2:
            continue
        poly = np.asarray(points, np.float32)
        cross_hits = []
        for other in opposite:
            hits = _segment_hits(poly, np.asarray(other.get("polyline", []), np.float32).reshape(-1, 2))
            if len(hits) == 1:
                cross_hits.append((other.get("id"), hits[0][0]))
        unique_hits = {other_id: point for other_id, point in cross_hits}
        coord = float(np.median(poly @ cross_axis))
        positions = [float(track.get("order_coord", 0.0)) for track in tracks]
        slot = int(np.searchsorted(positions, coord))
        local_gaps = [b - a for a, b in zip(positions[:-1], positions[1:]) if b > a]
        local_pitch = float(np.median(local_gaps)) if local_gaps else track_pitch
        if slot == 0:
            gap = positions[0] - coord if positions else 0.0
            unique_slot = 0 < gap <= 1.35 * local_pitch
        elif slot >= len(positions):
            gap = coord - positions[-1] if positions else 0.0
            unique_slot = 0 < gap <= 1.35 * local_pitch
        else:
            gap = positions[slot] - positions[slot - 1]
            offset = coord - positions[slot - 1]
            supported_midpoint = len(unique_hits) >= 4 and gap >= 1.4 * local_pitch and 0.30 * gap <= offset <= 0.70 * gap
            unique_slot = supported_midpoint or (gap >= 1.55 * local_pitch and 0.18 * gap <= offset <= 0.82 * gap)
        if len(unique_hits) < 2 or not unique_slot:
            decisions.append({"fragment_ids": [prepared[i]["id"] for i in indices], "source_fragments": sorted(source_ids), "state": "unassigned", "reason": "insufficient_crossing_anchors" if len(unique_hits) < 2 else "no_unique_grid_slot", "crossing_anchors": len(unique_hits)})
            continue
        candidate_length = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
        reference_lengths = [float(track.get("length_px", 0.0)) for track in tracks if float(track.get("length_px", 0.0)) > 0]
        minimum_line_length = max(18.0, 0.35 * float(np.median(reference_lengths))) if reference_lengths else 18.0
        if candidate_length < minimum_line_length:
            decisions.append({
                "fragment_ids": [prepared[i]["id"] for i in indices],
                "source_fragments": sorted(source_ids),
                "state": "unassigned",
                "reason": "short_support_cannot_establish_full_line",
                "crossing_anchors": len(unique_hits),
                "length_px": round(candidate_length, 2),
                "required_length_px": round(minimum_line_length, 2),
            })
            continue
        new_track = {
            "id": "pending",
            "family": fragments[0].get("family", "") if fragments else "",
            "polyline": poly.tolist(),
            "observed_polyline": [point.tolist() for point, state in zip(poly, states) if state == "observed"],
            "point_confidence": [0.35 if state == "inferred" else 0.42 for state in states],
            "global_point_states": states,
            "length_px": round(candidate_length, 2),
            "order_coord": coord,
            "source_fragments": sorted(source_ids),
            "status": "observed_fragment_chain",
            "candidate_fragment_ids": [prepared[i]["id"] for i in indices],
            "anchor_crossings": [{"other_id": key, "xy": point.tolist()} for key, point in unique_hits.items()],
            "scan_bins": [int(np.floor((float(value) - origin) / step)) for value in poly @ scan_axis],
            "scan_bin_origin": origin,
            "scan_step": step,
        }
        tracks.append(new_track)
        decisions.append({"fragment_ids": new_track["candidate_fragment_ids"], "source_fragments": new_track["source_fragments"], "state": "new_line_candidate", "track_id": "pending", "pixel_support": sum(int(prepared[i].get("pixel_count", 0)) for i in indices), "crossing_anchors": len(unique_hits), "joined_gaps": links})
        chains.append(new_track)

    tracks.sort(key=lambda item: float(item.get("order_coord", 0.0)))
    for i, track in enumerate(tracks):
        track["id"] = f"{track.get('family', 'm')[0]}{i:02d}"
    for decision in decisions:
        if decision.get("track_id") == "pending":
            source_set = set(decision.get("source_fragments", []))
            decision["track_id"] = next((t["id"] for t in chains if source_set == set(t.get("source_fragments", []))), None)
    return chains, decisions




def _recover_fast_short_tracks(
    mask: np.ndarray,
    axis: np.ndarray,
    family: str,
    tracks: list[dict[str, Any]],
    sample_maps: list[dict[int, tuple[np.ndarray, float, str]]],
    anchor_bins_by_track: list[set[int]],
    *,
    origin: float,
    step: float,
    pitch: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retain coherent strong-color tracks excluded only by the primary length gate."""
    started = time.perf_counter()
    candidates, _, _ = _scan_tracks(
        mask,
        axis,
        family,
        min_component_area=1,
        min_track_length_px=max(16.0, step * 3.0),
        min_span_bins=3,
        relative_min_fraction=0.0,
        max_empty_bins=4,
        point_confidence=0.82,
    )
    cross_axis = _screen_normal(axis) if family == "meridian" else axis
    scan_axis = axis if family == "meridian" else _screen_normal(axis)
    merge_limit = max(4.0, min(step * 1.8, pitch * 0.22))
    margin = max(1.75, step * 0.35)
    short_fragments: list[dict[str, Any]] = []
    candidate_paths: list[dict[str, Any]] = []
    decisions = []
    labels_count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    target_models = []
    for track in tracks:
        target_scan, target_cross, target_poly = _projected_track(track, scan_axis, cross_axis)
        target_models.append((target_scan, target_cross, _principal_direction(target_poly)))
    for index, candidate in enumerate(candidates):
        poly = np.asarray(candidate.get("polyline", []), np.float32).reshape(-1, 2)
        candidate_id = f"short_{family[0]}{index:03d}"
        candidate["id"] = candidate_id
        candidate["family"] = family
        source_ids = list(map(int, candidate.get("source_fragments", [])))
        candidate["source_fragments"] = []
        # _scan_tracks component IDs use the same connected-component ordering as this pass.
        candidate["evidence_source_components"] = source_ids
        candidate["pixel_count"] = sum(int(stats[sid, cv2.CC_STAT_AREA]) for sid in source_ids if 0 < sid < labels_count)
        candidate["status"] = "strong_short_track_candidate"
        ranked = []
        candidate_scan = poly @ scan_axis if len(poly) else np.zeros(0, np.float32)
        candidate_cross = poly @ cross_axis if len(poly) else np.zeros(0, np.float32)
        candidate_direction = _principal_direction(poly)
        for track_index, (target_scan, target_cross, target_direction) in enumerate(target_models):
            overlap = (candidate_scan >= float(target_scan.min())) & (candidate_scan <= float(target_scan.max())) if len(target_scan) >= 2 else np.zeros(len(poly), bool)
            if np.count_nonzero(overlap) < max(3, int(np.ceil(len(poly) * 0.45))):
                continue
            errors = np.abs(candidate_cross[overlap] - np.interp(candidate_scan[overlap], target_scan, target_cross))
            error = (float(np.median(errors)), float(np.percentile(errors, 80)), abs(float(np.dot(candidate_direction, target_direction))))
            ranked.append((error, track_index))
        ranked.sort(key=lambda item: item[0][0])
        closest = ranked[0][0] if ranked else None
        unique = len(ranked) < 2 or ranked[1][0][0] - ranked[0][0][0] >= margin
        if closest and closest[0] <= merge_limit and closest[1] <= merge_limit * 2 and closest[2] >= 0.72:
            if not unique:
                candidate["recovery_state"] = "ambiguous_existing_line"
                decisions.append({"candidate_id": candidate_id, "state": "ambiguous", "reason": "multiple_existing_tracks", "distance_px": round(float(closest[0]), 2)})
                continue
            track_index = ranked[0][1]
            target_scan, target_cross, _ = target_models[track_index]
            existing = sample_maps[track_index]
            additions = 0
            for point, scan_value in zip(poly, candidate_scan):
                bin_id = int(np.floor((float(scan_value) - origin) / step))
                if bin_id in existing or bin_id in anchor_bins_by_track[track_index]:
                    continue
                predicted_cross = float(np.interp(float(scan_value), target_scan, target_cross))
                if abs(float(point @ cross_axis) - predicted_cross) > merge_limit * 1.7:
                    continue
                existing[bin_id] = (point.astype(np.float32), 1.2, "weak")
                additions += 1
            state = "attached_existing_line" if additions else "already_covered_existing_line"
            candidate["recovery_state"] = state
            decisions.append({
                "candidate_id": candidate_id,
                "state": state,
                "track_index": track_index,
                "added_samples": additions,
                "distance_px": round(float(closest[0]), 2),
                "pixel_support": candidate["pixel_count"],
            })
            continue
        if closest and closest[0] <= merge_limit * 1.5:
            candidate["recovery_state"] = "ambiguous_existing_line"
            candidate_paths.append(candidate)
            decisions.append({"candidate_id": candidate_id, "state": "ambiguous", "reason": "near_existing_line_without_unique_fit", "distance_px": round(float(closest[0]), 2)})
            continue
        candidate["recovery_state"] = "awaiting_grid_slot"
        short_fragments.append(candidate)
        candidate_paths.append(candidate)
        decisions.append({
            "candidate_id": candidate_id,
            "state": "awaiting_grid_slot",
            "pixel_support": candidate["pixel_count"],
            "length_px": round(float(candidate.get("length_px", 0.0)), 2),
            "order_coord": round(float(candidate.get("order_coord", 0.0)), 2),
        })
    return short_fragments, {
        "method": "permissive_scan_tracks",
        "scan_candidates": len(candidates),
        "grid_slot_candidates": len(short_fragments),
        "attached_count": sum(item["state"] == "attached_existing_line" for item in decisions),
        "added_samples": sum(int(item.get("added_samples", 0)) for item in decisions),
        "elapsed_s": round(time.perf_counter() - started, 4),
        "decisions": decisions,
        "candidate_tracks": candidate_paths,
    }


def _joint_spacing_smooth(
    tracks: list[dict[str, Any]],
    seed_track_ids: list[str],
    chart: dict[str, Any],
    mask: np.ndarray,
    family: str,
    scan_axis: np.ndarray,
    cross_axis: np.ndarray,
    origin: float,
    step: float,
) -> tuple[int, float]:
    """Remove isolated cross-track spacing kinks while pinning observed crossings."""
    seed_to_current = {str(track.get("seed_track_id")): index for index, track in enumerate(tracks) if track.get("seed_track_id") is not None}
    anchors: dict[int, set[int]] = {}
    axis_key = "meridian" if family == "meridian" else "latitude"
    for hit in chart.get("intersections", []):
        if hit.get("state") != "observed":
            continue
        seed_index = int(hit[axis_key])
        if seed_index >= len(seed_track_ids):
            continue
        current_index = seed_to_current.get(seed_track_ids[seed_index])
        if current_index is None:
            continue
        center_bin = int(np.floor((float(np.dot(np.asarray(hit["xy"], np.float32), scan_axis)) - origin) / step))
        anchors.setdefault(current_index, set()).update((center_bin - 1, center_bin, center_bin + 1))

    by_bin: dict[int, list[tuple[int, int, float, np.ndarray]]] = {}
    for track_index, track in enumerate(tracks):
        poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
        if len(poly) < 2:
            continue
        bins = track.get("scan_bins")
        if not isinstance(bins, list) or len(bins) != len(poly):
            bins = np.floor(((poly @ scan_axis) - origin) / step).astype(np.int32).tolist()
        seen_bins = set()
        for point_index, (point, raw_bin) in enumerate(zip(poly, bins)):
            bin_id = int(raw_bin)
            if bin_id in seen_bins:
                continue
            seen_bins.add(bin_id)
            by_bin.setdefault(bin_id, []).append((track_index, point_index, float(np.dot(point, cross_axis)), point))

    distance = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
    updated = [np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2).copy() for track in tracks]
    moved = 0
    max_shift_seen = 0.0
    for bin_id, samples in by_bin.items():
        if len(samples) < 4:
            continue
        samples.sort(key=lambda item: item[2])
        crosses = np.asarray([item[2] for item in samples], np.float32)
        gaps = np.diff(crosses)
        positive = gaps[gaps > 0]
        if len(positive) < 3:
            continue
        baseline_pitch = float(np.median(positive))
        target_gaps = gaps.copy()
        changed = False
        for gap_index, gap in enumerate(gaps):
            if gap < 0.55 * baseline_pitch or gap > 1.55 * baseline_pitch:
                continue
            nearby = [float(gaps[j]) for j in (gap_index - 1, gap_index + 1) if 0 <= j < len(gaps) and 0.55 * baseline_pitch <= gaps[j] <= 1.55 * baseline_pitch]
            if len(nearby) < 2:
                continue
            target = float(np.median(nearby))
            if abs(nearby[0] - nearby[1]) > max(1.0, target * 0.18):
                continue
            if abs(float(gap) - target) <= max(1.25, baseline_pitch * 0.32):
                continue
            correction = float(np.clip((target - float(gap)) * 0.25, -0.75, 0.75))
            target_gaps[gap_index] += correction
            changed = True
        if not changed or np.any(target_gaps <= 0):
            continue
        rebuilt = np.concatenate(([0.0], np.cumsum(target_gaps))).astype(np.float32)
        rebuilt += float(np.mean(crosses - rebuilt))
        for sample_index, (track_index, point_index, old_cross, point) in enumerate(samples):
            if track_index in {0, len(tracks) - 1}:
                continue
            if bin_id in anchors.get(track_index, set()):
                continue
            delta = float(np.clip(rebuilt[sample_index] - old_cross, -0.75, 0.75))
            if abs(delta) < 0.35:
                continue
            candidate = point + cross_axis * delta
            x, y = np.rint(candidate).astype(int)
            if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]) or float(distance[y, x]) > 2.5:
                continue
            updated[track_index][point_index] = candidate
            moved += 1
            max_shift_seen = max(max_shift_seen, abs(delta))
    for track, poly in zip(tracks, updated):
        if len(poly):
            track["polyline"] = poly.tolist()
            track["order_coord"] = float(np.median(poly @ cross_axis))
    return moved, round(max_shift_seen, 2)


def _anchor_bins(chart: dict[str, Any], family: str, index: int, scan_axis: np.ndarray, origin: float, step: float) -> set[int]:
    result = set()
    for hit in chart.get("intersections", []):
        if hit.get("state") != "observed":
            continue
        if int(hit["meridian" if family == "meridian" else "latitude"]) != index:
            continue
        center_bin = int(np.floor((float(np.dot(np.asarray(hit["xy"], np.float32), scan_axis)) - origin) / step))
        result.update((center_bin - 1, center_bin, center_bin + 1))
    return result


def _smooth_supported_track(
    samples: list[tuple[int, np.ndarray, float, str]],
    *,
    family: str,
    index: int,
    chart: dict[str, Any],
    mask: np.ndarray,
    scan_axis: np.ndarray,
    cross_axis: np.ndarray,
    origin: float,
    step: float,
    pitch: float,
) -> tuple[list[tuple[int, np.ndarray, float, str]], int]:
    samples.sort(key=lambda item: item[0])
    if len(samples) < 5:
        return samples, 0
    xy = np.asarray([sample[1] for sample in samples], np.float32)
    cross = xy @ cross_axis
    trend = median_filter(cross, size=5, mode="nearest")
    widths = [sample[2] for sample in samples if sample[3] == "observed"]
    stroke = float(np.median(widths)) if widths else 1.5
    max_shift = min(max(0.75, stroke * 0.9), max(0.75, pitch * 0.16))
    anchor_bins = _anchor_bins(chart, family, index, scan_axis, origin, step)
    distance = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
    updated = list(samples)
    moved = 0
    for i, (bin_id, point, width, state) in enumerate(samples):
        if state != "observed" or bin_id in anchor_bins:
            continue
        delta = float(np.clip((trend[i] - cross[i]) * 0.55, -max_shift, max_shift))
        if abs(delta) < 0.35:
            continue
        candidate = point + cross_axis * delta
        x, y = np.round(candidate).astype(int)
        if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]):
            continue
        if float(distance[y, x]) > max(2.0, width * 0.8):
            continue
        updated[i] = (bin_id, candidate.astype(np.float32), width, state)
        moved += 1
    return updated, moved


def repair_global_tracks(extracted: dict[str, Any], anchor_chart: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reassign weak-color pixel groups to existing ordered line identities, then repair short gaps."""
    result = deepcopy(extracted)
    axis = np.asarray(extracted.get("axis", [0.0, 1.0]), np.float32)
    normal = np.asarray(extracted.get("normal", _screen_normal(axis)), np.float32)
    strong_masks = extracted.get("observed_masks_internal", {})
    weak_masks = extracted.get("candidate_masks_internal", {})
    fragment_labels = extracted.get("candidate_fragment_labels_internal", {})
    fragment_records = extracted.get("candidate_fragment_records", {})
    max_dim = max(int(extracted["image_size"]["width"]), int(extracted["image_size"]["height"]))
    step = max(3.0, min(5.0, max_dim / 220.0))
    diagnostics: dict[str, Any] = {
        "mode": "global_ordered_retrace",
        "gap_policy": "two_sided_within_local_pitch",
        "families": {},
        "short_track_recovery": {},
        "accepted_connections": [],
        "rejected_connections": [],
        "fragment_decisions": {},
        "pixel_coverage": {},
    }

    for family in ("meridian", "latitude"):
        family_started = time.perf_counter()
        scan_axis, cross_axis = (axis, normal) if family == "meridian" else (normal, axis)
        mask = np.asarray(weak_masks.get(family), np.uint8)
        strong = np.asarray(strong_masks.get(family, mask), np.uint8)
        labels = np.asarray(fragment_labels.get(family, np.zeros_like(mask)), np.int32)
        if labels.shape != mask.shape:
            _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        tracks = sorted(result["tracks"].get(family, []), key=lambda item: float(item.get("order_coord", 0.0)))
        if len(tracks) < 1 or mask.ndim != 2:
            diagnostics["families"][family] = {"seed_tracks": len(tracks), "status": "insufficient_tracks"}
            continue
        seed_track_count = len(tracks)
        seed_track_ids = [str(track.get("id", f"{family[0]}{index:02d}")) for index, track in enumerate(tracks)]
        for track, seed_id in zip(tracks, seed_track_ids):
            track["seed_track_id"] = seed_id
        track_gaps = [float(b["order_coord"]) - float(a["order_coord"]) for a, b in zip(tracks[:-1], tracks[1:]) if float(b["order_coord"]) > float(a["order_coord"])]
        track_pitch = float(np.median(track_gaps)) if track_gaps else 24.0
        opposite = result["tracks"].get("latitude" if family == "meridian" else "meridian", [])
        opposite_coords = sorted(float(track.get("order_coord", 0.0)) for track in opposite)
        along_gaps = [b - a for a, b in zip(opposite_coords[:-1], opposite_coords[1:]) if b > a]
        along_pitch = float(np.median(along_gaps)) if along_gaps else max(12.0, track_pitch)
        match_limit = min(max(5.5, step * 1.8), max(5.5, track_pitch * 0.34))
        phase_started = time.perf_counter()
        origin, observations = _pixel_observations(mask, strong, labels, scan_axis, cross_axis, step, family)
        pixel_observation_s = time.perf_counter() - phase_started
        component_info = {int(rec["fragment_id"]): dict(rec) for rec in fragment_records.get(family, [])}
        if not component_info:
            count, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            strong_counts = np.bincount(labels[strong > 0], minlength=count)
            component_info = {
                fragment_id: {
                    "fragment_id": fragment_id,
                    "pixel_count": int(stats[fragment_id, cv2.CC_STAT_AREA]),
                    "strong_pixel_count": int(strong_counts[fragment_id]),
                    "bbox": [int(stats[fragment_id, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)],
                    "centroid": [round(float(x), 2) for x in centers[fragment_id]],
                }
                for fragment_id in range(1, count)
            }
        fragment_decisions = {
            fragment_id: {
                **info,
                "assigned_pixel_count": 0,
                "assigned_strong_pixel_count": 0,
                "target_track_ids": [],
                "rejection_reasons": {},
            }
            for fragment_id, info in component_info.items()
        }
        assigned_strong_by_fragment = {fragment_id: 0 for fragment_id in component_info}

        def note_group(group: dict[str, Any], *, state: str, track_id: str | None = None, reason: str | None = None) -> None:
            for raw_id, raw_count in group.get("fragment_pixel_counts", {}).items():
                fragment_id = int(raw_id)
                record = fragment_decisions.get(fragment_id)
                if record is None:
                    continue
                count = int(raw_count)
                strong_count = int(group.get("fragment_strong_pixel_counts", {}).get(str(raw_id), 0))
                record["group_count"] = int(record.get("group_count", 0)) + 1
                if state in {"assigned", "observed_anchor"}:
                    record["assigned_pixel_count"] += count
                    record["assigned_strong_pixel_count"] += strong_count
                    assigned_strong_by_fragment[fragment_id] += strong_count
                    if track_id and track_id not in record["target_track_ids"]:
                        record["target_track_ids"].append(track_id)
                elif reason:
                    reasons = record["rejection_reasons"]
                    reasons[reason] = int(reasons.get(reason, 0)) + count

        seed_coords = [_projected_track(track, scan_axis, cross_axis) for track in tracks]
        anchor_bins_by_track = [
            _anchor_bins(anchor_chart, family, index, scan_axis, origin, step)
            for index in range(len(tracks))
        ]
        sample_maps: list[dict[int, tuple[np.ndarray, float, str]]] = [dict() for _ in tracks]
        ambiguous_bins: list[set[int]] = [set() for _ in tracks]
        for track_index, track in enumerate(tracks):
            scan_values = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2) @ scan_axis
            points = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
            old_confidence = track.get("point_confidence", [1.0] * len(points))
            for point_index, point in enumerate(points):
                bin_id = int(np.floor((float(scan_values[point_index]) - origin) / step))
                confidence = float(old_confidence[point_index]) if point_index < len(old_confidence) else 1.0
                sample_maps[track_index].setdefault(bin_id, (point, 1.0, "observed" if confidence >= 0.99 else "weak"))
        seed_bins = [set(samples) for samples in sample_maps]

        assigned_count = 0
        ambiguous_count = 0
        ambiguous_gap_count = 0
        anchor_preserved_count = 0
        phase_started = time.perf_counter()
        for bin_id, groups in enumerate(observations):
            scan_center = origin + (bin_id + 0.5) * step
            active: list[tuple[int, float]] = []
            for i, (track_scan, track_cross, _) in enumerate(seed_coords):
                if len(track_scan) < 2 or scan_center < float(track_scan[0]) or scan_center > float(track_scan[-1]):
                    continue
                predicted = float(np.interp(scan_center, track_scan, track_cross))
                active.append((i, predicted))
            if not groups:
                continue
            if not active:
                for group in groups:
                    note_group(group, state="rejected", reason="no_seed_track_at_scan")
                continue
            active.sort(key=lambda item: item[1])
            predictions = [item[1] for item in active]
            pairs = _ordered_assignment(predictions, groups, match_limit)
            for active_index, observation_index in pairs:
                track_index = active[active_index][0]
                group = groups[observation_index]
                delta = abs(predictions[active_index] - float(group["cross"]))
                track_errors = sorted(abs(value - float(group["cross"])) for value in predictions)
                group_errors = sorted(abs(predictions[active_index] - float(other["cross"])) for other in groups)
                margin = max(1.0, step * 0.2)
                track_unique = len(track_errors) < 2 or track_errors[1] - track_errors[0] >= margin
                group_unique = len(group_errors) < 2 or group_errors[1] - group_errors[0] >= margin
                if delta > match_limit:
                    note_group(group, state="rejected", reason="outside_track_gate")
                    continue
                if not (track_unique and group_unique):
                    note_group(group, state="ambiguous", reason="ambiguous_ordered_assignment")
                    ambiguous_bins[track_index].add(bin_id)
                    ambiguous_count += 1
                    if len(diagnostics["rejected_connections"]) < 1500:
                        diagnostics["rejected_connections"].append({
                            "family": family,
                            "track_id": tracks[track_index]["id"],
                            "bin": int(bin_id),
                            "xy": group["xy"].tolist(),
                            "reason": "ambiguous_ordered_assignment",
                            "distance_px": round(delta, 2),
                        })
                    continue
                if bin_id in anchor_bins_by_track[track_index]:
                    anchor_preserved_count += 1
                    note_group(group, state="observed_anchor", track_id=str(tracks[track_index]["id"]))
                    continue
                state = "observed" if group["strong"] else "weak"
                sample_maps[track_index][bin_id] = (group["xy"], float(group["width"]), state)
                assigned_count += 1
                note_group(group, state="assigned", track_id=str(tracks[track_index]["id"]))
                if (state == "weak" or bin_id not in seed_bins[track_index]) and len(diagnostics["accepted_connections"]) < 500:
                    diagnostics["accepted_connections"].append({
                        "family": family,
                        "track_id": tracks[track_index]["id"],
                        "bin": int(bin_id),
                        "xy": group["xy"].tolist(),
                        "distance_px": round(delta, 2),
                        "evidence": state,
                    })
            matched_group_indices = {group_index for _, group_index in pairs}
            for group_index, group in enumerate(groups):
                if group_index not in matched_group_indices:
                    note_group(group, state="rejected", reason="no_unique_track_match")

        assignment_s = time.perf_counter() - phase_started

        fast_fragments, fast_recovery_diag = _recover_fast_short_tracks(
            strong, axis, family, tracks, sample_maps, anchor_bins_by_track,
            origin=origin, step=step, pitch=track_pitch,
        )

        phase_started = time.perf_counter()
        inferred_count = 0
        smoothed_count = 0
        for track_index, track in enumerate(tracks):
            old_poly = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
            track["observed_polyline"] = old_poly.tolist()
            samples = [(bin_id, value[0], value[1], value[2]) for bin_id, value in sorted(sample_maps[track_index].items())]
            samples, moved = _smooth_supported_track(
                samples, family=family, index=track_index, chart=anchor_chart, mask=mask,
                scan_axis=scan_axis, cross_axis=cross_axis, origin=origin, step=step, pitch=track_pitch,
            )
            smoothed_count += moved
            expanded: list[tuple[int, np.ndarray, float, str]] = []
            for left, right in zip(samples[:-1], samples[1:]):
                expanded.append(left)
                gap_bins = right[0] - left[0] - 1
                scan_gap = float(np.linalg.norm((right[1] - left[1]) @ scan_axis))
                supported_gap = 0 < gap_bins and scan_gap <= along_pitch + step
                crosses_ambiguity = any(b in ambiguous_bins[track_index] for b in range(left[0] + 1, right[0]))
                if supported_gap and not crosses_ambiguity:
                    for missing_bin in range(left[0] + 1, right[0]):
                        t = (missing_bin - left[0]) / (right[0] - left[0])
                        point = ((1.0 - t) * left[1] + t * right[1]).astype(np.float32)
                        expanded.append((missing_bin, point, 0.0, "inferred"))
                        inferred_count += 1
                        diagnostics["accepted_connections"].append({
                            "family": family,
                            "track_id": track["id"],
                            "bin": int(missing_bin),
                            "reason": "two_sided_gap_within_local_pitch",
                            "span_px": round(scan_gap, 2),
                            "xy": point.tolist(),
                        })
                elif gap_bins > 0 and crosses_ambiguity:
                    ambiguous_gap_count += 1
                    if len(diagnostics["rejected_connections"]) < 1500:
                        diagnostics["rejected_connections"].append({
                            "family": family,
                            "track_id": track["id"],
                            "from_bin": int(left[0]),
                            "to_bin": int(right[0]),
                            "reason": "ambiguous_evidence_inside_gap",
                        })
            if samples:
                expanded.append(samples[-1])
            expanded.sort(key=lambda item: item[0])
            poly = np.asarray([item[1] for item in expanded], np.float32)
            track["polyline"] = poly.tolist()
            track["scan_bins"] = [int(item[0]) for item in expanded]
            track["scan_bin_origin"] = origin
            track["scan_step"] = step
            track["point_confidence"] = [0.35 if item[3] == "inferred" else 0.62 if item[3] == "weak" else 1.0 for item in expanded]
            track["inferred_gaps"] = [[int(a[0]), int(b[0])] for a, b in zip(expanded[:-1], expanded[1:]) if b[0] - a[0] > 1 or a[3] == "inferred" or b[3] == "inferred"]
            track["global_point_states"] = [item[3] for item in expanded]
            track["global_smoothing_moved_points"] = moved
            track["length_px"] = round(float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()), 2) if len(poly) > 1 else 0.0
            track["order_coord"] = float(np.median(poly @ cross_axis)) if len(poly) else float(track.get("order_coord", 0.0))
            track["status"] = "observed_with_global_repair" if moved or any(item[3] == "inferred" for item in expanded) else track.get("status", "observed")
        sample_repair_s = time.perf_counter() - phase_started
        for i, track in enumerate(tracks):
            track["id"] = f"{family[0]}{i:02d}"

        short_fragments = list(fast_fragments)
        for record in extracted.get("candidate_fragment_tracks_internal", {}).get(family, []):
            item = deepcopy(record)
            item["pixel_count"] = sum(component_info.get(int(fid), {}).get("pixel_count", 0) for fid in item.get("source_fragments", []))
            short_fragments.append(item)
        phase_started = time.perf_counter()
        new_lines, chain_decisions = _fragment_chains(
            short_fragments, tracks, opposite, scan_axis, cross_axis,
            origin=origin, step=step, track_pitch=track_pitch, along_pitch=along_pitch,
        )
        for decision in chain_decisions:
            decision["family"] = family
            for fragment_id in decision.get("source_fragments", []):
                record = fragment_decisions.get(int(fragment_id))
                if record is None:
                    continue
                state = decision.get("state")
                if state in {"new_line_candidate", "duplicate_existing_line"}:
                    if state == "new_line_candidate":
                        record["assigned_pixel_count"] = max(record["assigned_pixel_count"], int(record["pixel_count"]))
                        record["assigned_strong_pixel_count"] = max(record["assigned_strong_pixel_count"], int(record.get("strong_pixel_count", 0)))
                        assigned_strong_by_fragment[int(fragment_id)] = max(assigned_strong_by_fragment.get(int(fragment_id), 0), int(record.get("strong_pixel_count", 0)))
                    target_id = decision.get("track_id")
                    if target_id and target_id not in record["target_track_ids"]:
                        record["target_track_ids"].append(target_id)
                elif state == "ambiguous" or state == "unassigned":
                    reason = str(decision.get("reason", state))
                    record["rejection_reasons"][reason] = max(1, int(record["rejection_reasons"].get(reason, 0)))
        chain_states = {}
        for decision in chain_decisions:
            for fragment_id in decision.get("fragment_ids", []):
                chain_states[str(fragment_id)] = {
                    "state": decision.get("state", "unassigned"),
                    "reason": decision.get("reason"),
                    "crossing_anchors": decision.get("crossing_anchors"),
                }
        for candidate in fast_recovery_diag["candidate_tracks"]:
            final = chain_states.get(str(candidate.get("id")))
            if final:
                candidate["recovery_state"] = final["state"]
                candidate["grid_decision"] = final
        fast_recovery_diag["decisions"] = [
            {**decision, **({"grid_decision": chain_states[decision["candidate_id"]]} if decision.get("candidate_id") in chain_states else {})}
            for decision in fast_recovery_diag["decisions"]
        ]
        diagnostics["short_track_recovery"][family] = fast_recovery_diag
        fragment_chain_s = time.perf_counter() - phase_started
        for i, track in enumerate(tracks):
            track["id"] = f"{family[0]}{i:02d}"
        for decision in chain_decisions:
            if decision.get("state") == "new_line_candidate":
                source_set = set(decision.get("source_fragments", []))
                decision["track_id"] = next((track["id"] for track in new_lines if set(track.get("source_fragments", [])) == source_set), decision.get("track_id"))
            elif decision.get("state") == "duplicate_existing_line" and "target_order_coord" in decision:
                target = min(tracks, key=lambda track: abs(float(track.get("order_coord", 0.0)) - float(decision["target_order_coord"])))
                decision["track_id"] = target["id"]
        phase_started = time.perf_counter()
        joint_moved, joint_max_shift = _joint_spacing_smooth(
            tracks, seed_track_ids, anchor_chart, mask, family,
            scan_axis, cross_axis, origin, step,
        )
        joint_spacing_s = time.perf_counter() - phase_started
        for fragment_id, record in fragment_decisions.items():
            if not record.get("group_count") and not record["target_track_ids"] and not record["rejection_reasons"]:
                record["rejection_reasons"]["no_track_candidate_from_pixels"] = int(record["pixel_count"])
            assigned_pixels = min(int(record["pixel_count"]), int(record["assigned_pixel_count"]))
            record["assigned_pixel_count"] = assigned_pixels
            record["unassigned_pixel_count"] = int(record["pixel_count"]) - assigned_pixels
            record["state"] = "assigned" if assigned_pixels == int(record["pixel_count"]) else "partially_assigned" if assigned_pixels else "ambiguous" if any(key.startswith("ambiguous") for key in record["rejection_reasons"]) else "unassigned"
            if record["state"] == "unassigned" and record["rejection_reasons"]:
                record["primary_reason"] = max(record["rejection_reasons"], key=record["rejection_reasons"].get)
            record["target_track_ids"] = sorted(record["target_track_ids"])
        diagnostics["fragment_decisions"][family] = [fragment_decisions[key] for key in sorted(fragment_decisions)]
        pixel_total = sum(int(record["pixel_count"]) for record in fragment_decisions.values())
        strong_total = sum(int(record.get("strong_pixel_count", 0)) for record in fragment_decisions.values())
        assigned_total = sum(int(record["assigned_pixel_count"]) for record in fragment_decisions.values())
        strong_assigned = sum(int(assigned_strong_by_fragment.get(key, 0)) for key in fragment_decisions)
        diagnostics["pixel_coverage"][family] = {
            "candidate_pixels": pixel_total,
            "assigned_pixels": assigned_total,
            "unassigned_pixels": max(0, pixel_total - assigned_total),
            "strong_pixels": strong_total,
            "assigned_strong_pixels": min(strong_total, strong_assigned),
            "unassigned_strong_pixels": max(0, strong_total - strong_assigned),
            "candidate_fragments": len(fragment_decisions),
            "unassigned_fragments": sum(record["state"] == "unassigned" for record in fragment_decisions.values()),
            "ambiguous_fragments": sum(record["state"] == "ambiguous" for record in fragment_decisions.values()),
        }
        result["tracks"][family] = tracks
        diagnostics["families"][family] = {
            "seed_tracks": seed_track_count,
            "result_tracks": len(tracks),
            "scan_bins": len(observations),
            "assigned_pixel_groups": assigned_count,
            "ambiguous_assignments": ambiguous_count,
            "preserved_crossing_anchors": anchor_preserved_count,
            "ambiguous_gaps": ambiguous_gap_count,
            "smoothed_points": smoothed_count,
            "inferred_gap_points": inferred_count,
            "local_track_pitch_px": round(track_pitch, 2),
            "local_along_pitch_px": round(along_pitch, 2),
            "new_fragment_chains": len(new_lines),
            "joint_spacing_smoothed_points": joint_moved,
            "joint_spacing_max_shift_px": joint_max_shift,
            "fragment_chain_decisions": chain_decisions,
            "timings": {
                "pixel_observations_s": round(pixel_observation_s, 4),
                "line_assignment_s": round(assignment_s, 4),
                "sample_repair_s": round(sample_repair_s, 4),
                "fragment_chain_s": round(fragment_chain_s, 4),
                "joint_spacing_s": round(joint_spacing_s, 4),
                "family_total_s": round(time.perf_counter() - family_started, 4),
            },
        }
    diagnostics["accepted_connection_count"] = sum(
        family.get("assigned_pixel_groups", 0) + family.get("inferred_gap_points", 0)
        for family in diagnostics["families"].values()
    )
    diagnostics["rejected_connection_count"] = sum(
        family.get("ambiguous_assignments", 0) + family.get("ambiguous_gaps", 0)
        for family in diagnostics["families"].values()
    )
    diagnostics["accepted_connection_sample_count"] = len(diagnostics["accepted_connections"])
    diagnostics["rejected_connection_sample_count"] = len(diagnostics["rejected_connections"])
    result["global_repair"] = diagnostics
    result["fragment_links"] = list(result.get("fragment_links", [])) + [
        {"family": item["family"], "track_id": item["track_id"], "bin": item["bin"], "status": item.get("evidence", item.get("reason", "accepted"))}
        for item in diagnostics["accepted_connections"]
    ]
    return result, diagnostics
