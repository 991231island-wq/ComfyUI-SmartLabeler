from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .extract import (
    NEAR_LINE_ASSOCIATION_REVISION,
    extract_grid,
    local_tangent_meridian_candidates,
    recover_candidate_tracks,
    render_candidate_evidence,
    render_meridian_initial_comparison,
    render_meridian_raw_comparison,
)
from .grid import build_grid, dense_chart, render_grid_overlay
from .joint_spline import COHERENT_SURFACE_REVISIONS, COHERENT_SURFACE_REVISION, LATITUDE_PARAMETER_REVISION, MERIDIAN_CORRESPONDENCE_REVISION, fit_joint_spline_chart, fit_meridian_correspondence
from .joint_smooth import joint_smooth_chart
from .preview import BOTTOM_BOUNDARY_LEGACY_TURN, BOTTOM_BOUNDARY_MESH, MAPPING_CIRCUMFERENTIAL, MAPPING_CONTINUOUS_GRID, MAPPING_CONTINUOUS_SCALE, MAPPING_GLOBAL_MEAN, MAPPING_VISUAL_METRIC, continuous_scale_coordinates, dense_checks, render_initial_label, render_label, resolve_bottom_boundary_policy, uses_continuous_coordinates, visual_wrap_boundary
from .reconstruct import reconstruct_missing_nodes
from .surface import build_surface_chart
from .diagnostic import faded_source


def _safe_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return value.item()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(_safe_json(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _build_whole_line_surface_candidate(
    rgb: np.ndarray,
    extracted: dict[str, Any],
    anchor_chart: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build a same-input Stage 3 baseline before using it as a protected chart."""
    baseline_started = time.perf_counter()
    baseline, baseline_diag, baseline_rendered = build_surface_chart(rgb, extracted, anchor_chart)
    baseline_elapsed = time.perf_counter() - baseline_started
    baseline_info = {
        "status": baseline.get("status"),
        "reason": baseline.get("reason") or baseline_diag.get("reason"),
        "rows": len(baseline.get("latitudes", [])),
        "columns": len(baseline.get("meridians", [])),
        "parameter_u_count": len(baseline.get("parameter_u", [])),
        "parameter_v_count": len(baseline.get("parameter_v", [])),
        "elapsed_s": baseline_elapsed,
        "source": "current_input_stage3_baseline",
    }
    if baseline.get("status") != "validated" or not baseline_diag.get("ok"):
        failed_diag = dict(baseline_diag)
        failed_diag.update({
            "reason": baseline_diag.get("reason") or baseline.get("reason") or "protected_baseline_generation_failed",
            "failure_stage": baseline_diag.get("failure_stage") or "protected_baseline_generation",
            "protected_baseline": baseline_info,
        })
        return baseline, failed_diag, baseline_rendered

    candidate_started = time.perf_counter()
    candidate, candidate_diag, candidate_rendered = build_surface_chart(
        rgb,
        extracted,
        anchor_chart,
        latitude_edge_revision="whole-line-trend-v6",
        path_recovery_revision="primary-latitude-v1",
        edge_construction_revision="corner-aware-handoff-v1",
        protected_chart=baseline,
        incomplete_latitude_policy="drop-post-fit-exterior-v2",
    )
    candidate_diag = dict(candidate_diag)
    candidate_diag["protected_baseline"] = baseline_info
    timings = dict(candidate_diag.get("stage3_timings_s") or {})
    timings["protected_baseline_build_s"] = baseline_elapsed
    timings["whole_line_candidate_build_s"] = time.perf_counter() - candidate_started
    timings["total_with_protected_baseline_s"] = time.perf_counter() - baseline_started
    candidate_diag["stage3_timings_s"] = timings
    return candidate, candidate_diag, candidate_rendered


def _allow_review_candidate_for_output(
    chart: dict[str, Any], diagnostic: dict[str, Any], *, enabled: bool,
) -> bool:
    if not enabled or chart.get("status") != "candidate_review":
        return False
    acceptance = diagnostic.get("whole_line_trend_acceptance") or {}
    ready = bool(
        diagnostic.get("ok")
        and diagnostic.get("geometry_safe")
        and chart.get("reason") == "manual_visual_acceptance_pending"
        and acceptance.get("all_rows_applied")
        and not acceptance.get("long_extrapolation_requires_manual_review")
        and not acceptance.get("unresolved_completeness_rows")
    )
    if not ready:
        return False
    review = {
        "status": "pending",
        "reason": "stage3_candidate_requires_manual_visual_acceptance",
        "scope": "preview_and_label_evaluation_only",
    }
    chart["status"] = "validated"
    chart["reason"] = None
    chart["manual_visual_acceptance"] = review
    diagnostic["manual_visual_acceptance"] = review
    diagnostic["review_candidate_allowed_for_output"] = True
    return True


def _write_dense_surface_npz(
    path: Path, dense: dict[str, Any], chart: dict[str, Any], surface_diag: dict[str, Any],
    geometry_mode: str, joint_smoothing_diag: dict[str, Any] | None,
    experimental_revision: str | None,
) -> None:
    spline_arrays: dict[str, np.ndarray] = {}
    compatibility_arrays: dict[str, np.ndarray] = {}
    if geometry_mode == "joint-spline-v2" and isinstance(chart.get("joint_spline"), dict):
        spec = chart["joint_spline"]
        spline_arrays = {
            "geometry_mode": np.asarray([geometry_mode]),
            "geometry_revision": np.asarray([chart.get("geometry_revision", LATITUDE_PARAMETER_REVISION)]),
            "spline_degree": np.asarray([spec["degree"]], np.int32),
            "spline_u_knots": np.asarray(spec["u_knots"], np.float32),
            "spline_v_knots": np.asarray(spec["v_knots"], np.float32),
            "spline_control_points": np.asarray(spec["control_points"], np.float32),
        }
        warp = spec.get("horizontal_warp")
        if isinstance(warp, dict):
            spline_arrays.update({
                "horizontal_warp_degree": np.asarray([warp["degree"]], np.int32),
                "horizontal_warp_u_knots": np.asarray(warp["u_knots"], np.float32),
                "horizontal_warp_v_knots": np.asarray(warp["v_knots"], np.float32),
                "horizontal_warp_control_points": np.asarray(warp["control_points"], np.float32),
            })
        metadata = {
            "geometry_mode": geometry_mode,
            "geometry_revision": chart.get("geometry_revision", LATITUDE_PARAMETER_REVISION),
            "bottom_boundary_policy": resolve_bottom_boundary_policy(dense),
            "joint_spline": surface_diag.get("joint_spline"),
            "meridian_correspondence": surface_diag.get("meridian_correspondence"),
            "experimental_revision": experimental_revision,
        }
        compatibility_arrays["geometry_diagnostics_json"] = np.frombuffer(
            json.dumps(_safe_json(metadata), ensure_ascii=False).encode("utf-8"), dtype=np.uint8,
        )
    elif geometry_mode == "joint-smooth-v1":
        metadata = {"geometry_mode": geometry_mode, "joint_smoothing": joint_smoothing_diag}
        compatibility_arrays = {
            "geometry_mode": np.asarray([geometry_mode], dtype="U24"),
            "geometry_diagnostics_json": np.frombuffer(json.dumps(_safe_json(metadata), ensure_ascii=False).encode("utf-8"), dtype=np.uint8),
        }
    schema = 11 if experimental_revision in COHERENT_SURFACE_REVISIONS else 10 if isinstance((chart.get("joint_spline") or {}).get("horizontal_warp"), dict) else 9 if geometry_mode == "joint-spline-v2" else 8 if geometry_mode == "joint-smooth-v1" else 7
    np.savez_compressed(
        path, schema_version=np.asarray([schema], np.int32), cells=dense["cells"], valid_mask=dense["valid_mask"],
        source_valid_mask=dense["source_valid_mask"], placement_mask=dense["placement_mask"],
        render_mask=dense["render_mask"], row_offset=dense["row_offset"], col_offset=dense["col_offset"],
        samples_per_cell=dense["samples_per_cell"],
        bottom_boundary_policy=np.asarray([resolve_bottom_boundary_policy(dense) or BOTTOM_BOUNDARY_LEGACY_TURN], dtype="U32"),
        **{key: dense[key] for key in ("u_knots", "v_knots", "u_edge_lengths_px", "v_edge_lengths_px", "u_support", "v_support") if key in dense},
        **spline_arrays, **compatibility_arrays,
    )


def _reconstruction_regressed(baseline: dict[str, Any], candidate: dict[str, Any], max_shift_px: float = 3.0) -> dict[str, Any]:
    old = [np.asarray(h["xy"], np.float32) for h in baseline.get("intersections", []) if h.get("state") == "observed"]
    new = [np.asarray(h["xy"], np.float32) for h in candidate.get("intersections", [])]
    pairs = sorted((float(np.linalg.norm(a - b)), i, j) for i, a in enumerate(old) for j, b in enumerate(new))
    matched_old, matched_new, distances = set(), set(), {}
    for distance, i, j in pairs:
        if i in matched_old or j in matched_new:
            continue
        matched_old.add(i)
        matched_new.add(j)
        distances[i] = distance
    lost = [i for i in range(len(old)) if i not in distances or distances[i] > max_shift_px]
    shifted = [{"baseline_node": i, "shift_px": round(distances[i], 2)} for i in range(len(old)) if i in distances and distances[i] > max_shift_px]
    baseline_mask = np.asarray(baseline.get("cell_mask", []), dtype=bool)
    candidate_mask = np.asarray(candidate.get("cell_mask", []), dtype=bool)
    lost_cells: list[list[int]] = []
    cell_mask_comparable = baseline_mask.shape == candidate_mask.shape and baseline_mask.ndim == 2
    if cell_mask_comparable:
        lost_cells = np.argwhere(baseline_mask & ~candidate_mask).astype(int).tolist()
    return {
        "ok": not lost and not shifted and cell_mask_comparable and not lost_cells,
        "lost_observed_nodes": lost,
        "shifted_observed_nodes": shifted,
        "lost_valid_cells": lost_cells,
        "baseline_cell_mask_shape": list(baseline_mask.shape),
        "candidate_cell_mask_shape": list(candidate_mask.shape),
        "cell_masks_comparable": cell_mask_comparable,
        "matched_observed_nodes": len(distances),
        "protected_observed_nodes": len(old),
        "unprotected_inferred_nodes": sum(h.get("state") != "observed" for h in baseline.get("intersections", [])),
        "max_observed_shift_px": round(max(distances.values(), default=0.0), 2),
    }


def _ordered_track_map(old_tracks: list[dict[str, Any]], new_tracks: list[dict[str, Any]], scan_axis: np.ndarray, cross_axis: np.ndarray) -> tuple[dict[int, int], list[dict[str, Any]]]:
    if not old_tracks:
        return {}, []
    if len(new_tracks) < len(old_tracks):
        return {}, [{"reason": "fewer_global_tracks", "legacy_count": len(old_tracks), "global_count": len(new_tracks)}]
    coords = [float(track.get("order_coord", 0.0)) for track in old_tracks]
    gaps = [b - a for a, b in zip(coords[:-1], coords[1:]) if b > a]
    pitch = float(np.median(gaps)) if gaps else 24.0
    skip_cost = max(2.0, pitch * 0.35)
    max_pair_cost = max(3.0, pitch * 0.40)
    errors = np.full((len(old_tracks), len(new_tracks)), np.inf, np.float32)
    for i, old in enumerate(old_tracks):
        old_poly = np.asarray(old.get("polyline", []), np.float32).reshape(-1, 2)
        old_scan = old_poly @ scan_axis
        old_cross = old_poly @ cross_axis
        for j, new in enumerate(new_tracks):
            new_poly = np.asarray(new.get("observed_polyline", new.get("polyline", [])), np.float32).reshape(-1, 2)
            if len(old_poly) < 2 or len(new_poly) < 2:
                continue
            new_scan = new_poly @ scan_axis
            new_cross = new_poly @ cross_axis
            order = np.argsort(new_scan, kind="stable")
            new_scan, new_cross = new_scan[order], new_cross[order]
            lo, hi = max(float(old_scan.min()), float(new_scan.min())), min(float(old_scan.max()), float(new_scan.max()))
            if hi <= lo:
                continue
            samples = old_scan[(old_scan >= lo) & (old_scan <= hi)]
            if len(samples) < 2:
                samples = np.linspace(lo, hi, 5, dtype=np.float32)
            error = float(np.median(np.abs(old_cross[(old_scan >= lo) & (old_scan <= hi)] - np.interp(samples, new_scan, new_cross)))) if np.count_nonzero((old_scan >= lo) & (old_scan <= hi)) >= 2 else float("inf")
            coverage = (hi - lo) / max(1.0, min(float(np.ptp(old_scan)), float(np.ptp(new_scan))))
            errors[i, j] = error + max(0.0, 1.0 - coverage) * pitch * 0.2

    n, m = errors.shape
    costs = np.full((n + 1, m + 1), np.inf, np.float32)
    moves = np.zeros((n + 1, m + 1), np.uint8)
    costs[0, :] = np.arange(m + 1, dtype=np.float32) * skip_cost
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            skip = costs[i, j - 1] + skip_cost
            match = costs[i - 1, j - 1] + errors[i - 1, j - 1] if errors[i - 1, j - 1] <= max_pair_cost else np.inf
            if match <= skip:
                costs[i, j], moves[i, j] = match, 2
            else:
                costs[i, j], moves[i, j] = skip, 1
    mapping: dict[int, int] = {}
    i, j = n, m
    while i:
        if j <= 0:
            break
        if moves[i, j] == 2:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        else:
            j -= 1
    issues = []
    if len(mapping) != len(old_tracks):
        issues.append({"reason": "legacy_track_identity_unmatched", "matched": len(mapping), "legacy_count": len(old_tracks)})
    for old_index, new_index in mapping.items():
        ranked = np.sort(errors[old_index][np.isfinite(errors[old_index])])
        if len(ranked) > 1 and ranked[1] - ranked[0] < max(1.5, pitch * 0.08):
            issues.append({"reason": "track_identity_ambiguous", "legacy_index": old_index, "global_index": new_index, "best_error_px": round(float(ranked[0]), 2), "runner_up_error_px": round(float(ranked[1]), 2)})
        if errors[old_index, new_index] > max_pair_cost:
            issues.append({"reason": "track_identity_drift", "legacy_index": old_index, "global_index": new_index, "error_px": round(float(errors[old_index, new_index]), 2)})
    return mapping, issues


def _global_route_regression(baseline: dict[str, Any], candidate: dict[str, Any], axis: np.ndarray, normal: np.ndarray, max_shift_px: float = 3.0) -> dict[str, Any]:
    mer_map, mer_issues = _ordered_track_map(baseline.get("meridians", []), candidate.get("meridians", []), axis, normal)
    lat_map, lat_issues = _ordered_track_map(baseline.get("latitudes", []), candidate.get("latitudes", []), normal, axis)
    new_hits = {(int(h["meridian"]), int(h["latitude"])): np.asarray(h["xy"], np.float32) for h in candidate.get("intersections", [])}
    old = [h for h in baseline.get("intersections", []) if h.get("state") == "observed"]
    missing, shifted = [], []
    distances = []
    for hit in old:
        mi, wi = int(hit["meridian"]), int(hit["latitude"])
        if mi not in mer_map or wi not in lat_map:
            missing.append({"meridian": mi, "latitude": wi, "reason": "track_identity_unmatched"})
            continue
        key = (mer_map[mi], lat_map[wi])
        point = new_hits.get(key)
        if point is None:
            missing.append({"meridian": mi, "latitude": wi, "reason": "intersection_missing"})
            continue
        distance = float(np.linalg.norm(np.asarray(hit["xy"], np.float32) - point))
        distances.append(distance)
        if distance > max_shift_px:
            shifted.append({"meridian": mi, "latitude": wi, "shift_px": round(distance, 2)})

    old_mask = np.asarray(baseline.get("cell_mask", []), dtype=bool)
    new_mask = np.asarray(candidate.get("cell_mask", []), dtype=bool)
    has_legacy_mask = old_mask.ndim == 2
    lost_cells = []
    comparable = False
    if has_legacy_mask and new_mask.ndim == 2:
        comparable = True
        for r, c in zip(*np.where(old_mask)):
            if r not in lat_map or r + 1 not in lat_map or c not in mer_map or c + 1 not in mer_map:
                lost_cells.append({"legacy_row": int(r), "legacy_col": int(c), "reason": "cell_track_identity_unmatched"})
                continue
            r0, r1 = sorted((lat_map[r], lat_map[r + 1]))
            c0, c1 = sorted((mer_map[c], mer_map[c + 1]))
            region = new_mask[r0:r1, c0:c1]
            if region.size == 0 or not np.all(region):
                lost_cells.append({"legacy_row": int(r), "legacy_col": int(c), "global_subcells": int(region.size), "reason": "legacy_cell_not_fully_covered"})
    elif not has_legacy_mask and old_mask.size == 0:
        comparable = True
    identity_issues = mer_issues + lat_issues
    return {
        "ok": not identity_issues and not missing and not shifted and comparable and not lost_cells,
        "lost_observed_nodes": missing,
        "shifted_observed_nodes": shifted,
        "lost_valid_cells": lost_cells,
        "cell_masks_comparable_by_track_identity": comparable,
        "cell_check_skipped_no_legacy_mask": not has_legacy_mask,
        "track_identity_issues": identity_issues,
        "legacy_to_global_meridian_indices": {str(k): v for k, v in mer_map.items()},
        "legacy_to_global_latitude_indices": {str(k): v for k, v in lat_map.items()},
        "protected_observed_nodes": len(old),
        "max_observed_shift_px": round(max(distances, default=0.0), 2),
    }


def _apply_dense_acceptance(chart: dict[str, Any], dense: dict[str, Any], dense_diag: dict[str, Any]) -> None:
    full_valid = np.asarray(dense_diag["valid_mask"], bool)
    dense["valid_mask"] = full_valid
    dense["cells"][~full_valid] = np.nan
    dense["cell_indices"] = np.argwhere(full_valid).astype(np.int32)
    for rec in chart["cell_status"]:
        r, c = rec["row"], rec["col"]
        if not full_valid[r, c] and rec["ok"]:
            rec.update({"ok": False, "reason": "dense_rejected"})
    chart["cell_mask"] = full_valid.copy()
    components = [[(int(r), int(c)) for r, c in component] for component in dense_diag["components"]]
    chart["components"] = [{"id": i, "cell_count": len(cells), "cells": [list(x) for x in cells]} for i, cells in enumerate(components)]
    chart["selected_component_id"] = 0
    chart["selected_cell_count"] = len(components[0])
    primary = components[0]
    r0, r1 = min(r for r, _ in primary), max(r for r, _ in primary) + 1
    c0, c1 = min(c for _, c in primary), max(c for _, c in primary) + 1
    placement = np.zeros((r1 - r0, c1 - c0), bool)
    for r, c in primary:
        placement[r - r0, c - c0] = True
    dense.update({"placement_mask": placement, "render_mask": placement.copy(), "row_offset": r0, "col_offset": c0})
    chart["row_range"] = [r0, r1]
    chart["col_range"] = [c0, c1]
    component_by_cell = {cell: i for i, component in enumerate(components) for cell in component}
    for rec in chart["cell_status"]:
        rec["component_id"] = component_by_cell.get((rec["row"], rec["col"]))
    chart["n_cells"] = int(dense_diag["valid_cells"])
    chart["valid_cell_count"] = int(dense_diag["valid_cells"])
    chart["status"] = "validated"
    chart["quality"] = {"grid": "passed", "dense": dense_diag}


def _render_global_overlay(rgb: np.ndarray, extracted: dict[str, Any], chart: dict[str, Any], diagnostics: dict[str, Any]) -> np.ndarray:
    out = render_grid_overlay(rgb, extracted, chart)
    for record in diagnostics.get("accepted_connections", []):
        point = record.get("xy")
        if point is not None:
            cv2.circle(out, tuple(np.rint(point).astype(int)), 2, (20, 190, 85), -1, cv2.LINE_AA)
    for record in diagnostics.get("rejected_connections", []):
        point = record.get("xy")
        if point is not None:
            cv2.drawMarker(out, tuple(np.rint(point).astype(int)), (40, 45, 235), cv2.MARKER_TILTED_CROSS, 7, 1, cv2.LINE_AA)
    return out


def _render_surface_review(rgb: np.ndarray, extracted: dict[str, Any], chart: dict[str, Any], rendered: dict[str, Any]) -> np.ndarray:
    h, w = rgb.shape[:2]
    base = faded_source(rgb)
    tracks = {"tracks": {"meridian": chart.get("meridians", []), "latitude": chart.get("latitudes", [])}}
    grid = render_grid_overlay(rgb, tracks, chart)
    target = base.copy()
    target_mask = np.asarray(rendered.get("target_mask", np.zeros((h, w))), bool)
    target[target_mask] = (target[target_mask].astype(np.uint16) * 3 // 4 + np.asarray([210, 250, 226], np.uint16) // 4).astype(np.uint8)
    boundary = np.asarray(rendered.get("boundary", []), np.float32).reshape(-1, 2)
    if len(boundary) >= 2:
        cv2.polylines(target, [np.rint(boundary).astype(np.int32)], True, (0, 190, 160), 2, cv2.LINE_AA)

    anchors = grid.copy()
    actual = np.asarray(rendered.get("anchor_points", []), np.float32).reshape(-1, 2)
    fitted = np.asarray(rendered.get("anchor_fitted", []), np.float32).reshape(-1, 2)
    for a, b in zip(actual, fitted):
        pa, pb = tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int))
        cv2.line(anchors, pa, pb, (235, 115, 20), 1, cv2.LINE_AA)
        cv2.circle(anchors, pa, 3, (20, 90, 230), -1, cv2.LINE_AA)
        cv2.circle(anchors, pb, 2, (20, 160, 70), -1, cv2.LINE_AA)

    uncovered = base.copy()
    missing = np.asarray(rendered.get("uncovered_mask", np.zeros((h, w))), bool)
    interior = np.asarray(rendered.get("interior_uncovered_mask", np.zeros((h, w))), bool)
    uncovered[missing] = (245, 155, 145)
    uncovered[interior] = (220, 35, 45)
    if len(boundary) >= 2:
        cv2.polylines(uncovered, [np.rint(boundary).astype(np.int32)], True, (0, 130, 220), 2, cv2.LINE_AA)

    panels = [("TARGET DOMAIN", target), ("RELIABLE ANCHORS", anchors), ("CORRECTED GRID", grid), ("UNCOVERED PIXELS", uncovered)]
    scale = min(1.0, 720.0 / max(w, h))
    tile_w, tile_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    gap, header = 12, 28
    canvas = np.full((2 * tile_h + 2 * header + 3 * gap, 2 * tile_w + 3 * gap, 3), 246, np.uint8)
    for index, (title, panel) in enumerate(panels):
        resized = cv2.resize(panel, (tile_w, tile_h), interpolation=cv2.INTER_AREA) if scale < 1 else panel.copy()
        row, col = divmod(index, 2)
        x, y = gap + col * (tile_w + gap), gap + row * (tile_h + header + gap)
        cv2.putText(canvas, title, (x, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (45, 70, 62), 1, cv2.LINE_AA)
        canvas[y + header:y + header + tile_h, x:x + tile_w] = resized
    return canvas


def _render_joint_smooth_comparison(rgb: np.ndarray, before: dict[str, Any], after: dict[str, Any]) -> np.ndarray:
    def draw(chart: dict[str, Any], fitted: bool) -> np.ndarray:
        image = faded_source(rgb)
        for family, original_color, fitted_color in (
            ("meridians", (220, 95, 30), (35, 150, 35)),
            ("latitudes", (210, 40, 190), (20, 125, 245)),
        ):
            for old, new in zip(before.get(family, []), chart.get(family, [])):
                old_points = np.asarray(old.get("polyline", []), np.float32).reshape(-1, 2)
                new_points = np.asarray(new.get("polyline", []), np.float32).reshape(-1, 2)
                if len(old_points) >= 2:
                    cv2.polylines(image, [np.rint(old_points).astype(np.int32)], False, original_color, 1, cv2.LINE_AA)
                if fitted and len(new_points) >= 2:
                    cv2.polylines(image, [np.rint(new_points).astype(np.int32)], False, fitted_color, 2, cv2.LINE_AA)
        if fitted:
            old_hits = {(int(hit["latitude"]), int(hit["meridian"])): hit for hit in before.get("intersections", [])}
            for hit in chart.get("intersections", []):
                key = (int(hit["latitude"]), int(hit["meridian"]))
                old = old_hits.get(key)
                if old is None:
                    continue
                start = np.asarray(old["xy"], np.float32)
                end = np.asarray(hit["xy"], np.float32)
                if np.linalg.norm(end - start) > 0.15:
                    cv2.arrowedLine(image, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)), (0, 115, 250), 1, cv2.LINE_AA, tipLength=0.25)
                    cv2.circle(image, tuple(np.rint(start).astype(int)), 2, (30, 30, 235), -1, cv2.LINE_AA)
                    cv2.circle(image, tuple(np.rint(end).astype(int)), 2, (35, 155, 40), -1, cv2.LINE_AA)
        return image

    panels = [draw(before, False), draw(after, True)]
    h, w = panels[0].shape[:2]
    scale = min(1.0, 780.0 / max(w, h))
    tile_w, tile_h = max(1, round(w * scale)), max(1, round(h * scale))
    gap, header = 12, 30
    canvas = np.full((tile_h + header + 2 * gap, 2 * tile_w + 3 * gap, 3), 247, np.uint8)
    titles = ["现行曲线", "联合平顺曲线 · 橙箭头为交点位移"]
    for col, panel in enumerate(panels):
        tile = cv2.resize(panel, (tile_w, tile_h), interpolation=cv2.INTER_AREA) if scale < 1 else panel
        x, y = gap + col * (tile_w + gap), gap
        cv2.putText(canvas, titles[col], (x, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (45, 70, 62), 1, cv2.LINE_AA)
        canvas[y + header:y + header + tile_h, x:x + tile_w] = tile
    return canvas


def _render_latitude_repair(rgb: np.ndarray, extracted: dict[str, Any], chart: dict[str, Any]) -> np.ndarray:
    """Overlay source wefts, repaired lines, and boundary endpoint corrections."""
    image = faded_source(rgb)
    tracks = extracted.get("tracks", {})
    for track in tracks.get("meridian", []):
        points = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
        if len(points) >= 2:
            cv2.polylines(image, [np.rint(points).astype(np.int32)], False, (195, 190, 35), 1, cv2.LINE_AA)
    source_decisions = {
        int(track.get("source_track", -1)): track.get("source_segment_diagnostics", [])
        for track in chart.get("latitudes", []) if track.get("source_segment_diagnostics")
    }
    for source_index, track in enumerate(tracks.get("latitude", [])):
        decisions = source_decisions.get(source_index, [])
        if decisions:
            for item in decisions:
                if item.get("state") == "inferred":
                    continue
                color = (220, 80, 190) if item.get("state") == "retained" else (30, 70, 235)
                points = np.asarray([item.get("start"), item.get("end")], np.float32).reshape(-1, 2)
                if len(points) >= 2:
                    cv2.line(image, tuple(np.rint(points[0]).astype(int)), tuple(np.rint(points[1]).astype(int)), color, 2, cv2.LINE_AA)
        else:
            points = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
            if len(points) >= 2:
                cv2.polylines(image, [np.rint(points).astype(np.int32)], False, (220, 80, 190), 2, cv2.LINE_AA)
    for track in chart.get("latitudes", []):
        points = np.asarray(track.get("polyline", []), np.float32).reshape(-1, 2)
        if len(points) >= 2:
            cv2.polylines(image, [np.rint(points).astype(np.int32)], False, (235, 80, 30), 2, cv2.LINE_AA)
        for segment in track.get("inferred_edge_segments", []):
            points = np.asarray(segment, np.float32).reshape(-1, 2)
            if len(points) < 2:
                continue
            for index in range(0, len(points) - 1, 2):
                cv2.line(image, tuple(np.rint(points[index]).astype(int)), tuple(np.rint(points[index + 1]).astype(int)), (15, 135, 245), 3, cv2.LINE_AA)
    boundary = chart.get("boundary_parameterization", {})
    for side, side_data in boundary.get("sides", {}).items():
        for record in side_data.get("rows", []):
            source = record.get("source_endpoint_xy")
            target = record.get("fitted_target_xy")
            if source is None or target is None:
                continue
            start = np.rint(np.asarray(source, np.float32)).astype(int)
            end = np.rint(np.asarray(target, np.float32)).astype(int)
            tier = str(record.get("tier", "unverified"))
            source_color = (230, 60, 45) if tier != "unverified" else (160, 70, 170)
            cv2.circle(image, tuple(start), 4, source_color, 1, cv2.LINE_AA)
            cv2.circle(image, tuple(end), 3, (40, 180, 45), -1, cv2.LINE_AA)
            if np.linalg.norm(end - start) >= 1.0:
                cv2.arrowedLine(image, tuple(start), tuple(end), (0, 125, 255), 2, cv2.LINE_AA, tipLength=0.35)
                label = f"{side[0].upper()}{int(record['row'])}"
                cv2.putText(image, label, tuple(start + np.asarray([4, -4])), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (20, 70, 100), 1, cv2.LINE_AA)
    legend = [
        ("Kept source latitude", (220, 80, 190)), ("Repaired latitude", (235, 80, 30)),
        ("Inferred curve", (15, 135, 245)), ("Rejected source", (30, 70, 235)),
        ("Fixed meridian", (195, 190, 35)), ("Endpoint shift / fitted target", (0, 125, 255)),
    ]
    scale = min(1.0, 1100.0 / max(image.shape[:2]))
    if scale < 1.0:
        image = cv2.resize(image, (int(round(image.shape[1] * scale)), int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    pad = 80
    canvas = np.full((image.shape[0] + pad, image.shape[1], 3), 246, np.uint8)
    canvas[pad:] = image
    column_width = max(1, image.shape[1] // 2)
    for index, (label, color) in enumerate(legend):
        column, row = index % 2, index // 2
        x, y = 12 + column * column_width, 17 + row * 26
        cv2.line(canvas, (x, y - 4), (x + 26, y - 4), color, 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (x + 33, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (45, 65, 60), 1, cv2.LINE_AA)
    return canvas


def _measure_dense_surface(surface_diag: dict[str, Any], rendered: dict[str, Any], dense: dict[str, Any]) -> dict[str, Any]:
    target = np.asarray(rendered.get("target_mask"), np.uint8)
    h, w = target.shape
    covered = np.zeros((h, w), np.uint8)
    for row, col in zip(*np.where(np.asarray(dense["valid_mask"], bool))):
        patch = np.asarray(dense["cells"][row, col], np.float32)
        border = np.concatenate((patch[0], patch[1:, -1], patch[-1, -2::-1], patch[-2:0:-1, 0]))
        border = np.rint(border * 16.0).astype(np.int32)
        cv2.fillPoly(covered, [border], 1, shift=4)
    covered = cv2.morphologyEx(covered, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    uncovered = (target > 0) & (covered == 0)
    stroke = float(surface_diag.get("stroke_width_px", 1.0))
    interior = cv2.distanceTransform(target, cv2.DIST_L2, 3) > stroke
    interior_uncovered = uncovered & interior
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(interior_uncovered.astype(np.uint8), 8)
    hole_regions = [
        {
            "area_px": int(stats[index, cv2.CC_STAT_AREA]),
            "bbox_xywh": [int(stats[index, cv2.CC_STAT_LEFT]), int(stats[index, cv2.CC_STAT_TOP]), int(stats[index, cv2.CC_STAT_WIDTH]), int(stats[index, cv2.CC_STAT_HEIGHT])],
            "centroid_xy": [round(float(value), 2) for value in centroids[index]],
        }
        for index in sorted(range(1, count), key=lambda value: int(stats[value, cv2.CC_STAT_AREA]), reverse=True)[:12]
    ]
    target_outline = cv2.morphologyEx(target, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    covered_outline = cv2.morphologyEx(covered, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    to_covered = cv2.distanceTransform((~covered_outline).astype(np.uint8), cv2.DIST_L2, 3)
    to_target = cv2.distanceTransform((~target_outline).astype(np.uint8), cv2.DIST_L2, 3)
    distances = np.concatenate((to_covered[target_outline], to_target[covered_outline]))
    p95 = float(np.percentile(distances, 95)) if distances.size else float("inf")
    maximum = float(np.max(distances)) if distances.size else float("inf")
    target_pixels = int(target.sum())
    reasons = [reason for reason in surface_diag.get("rejection_reasons", []) if reason not in {
        "target_surface_has_uncovered_pixels", "surface_boundary_p95_exceeds_local_stroke", "surface_boundary_max_exceeds_two_strokes",
    }]
    if int(interior_uncovered.sum()) > 0:
        reasons.append("target_surface_has_uncovered_pixels")
    if p95 > stroke:
        reasons.append("surface_boundary_p95_exceeds_local_stroke")
    if maximum > stroke * 2:
        reasons.append("surface_boundary_max_exceeds_two_strokes")
    surface_diag.update({
        "ok": not reasons, "reason": None if not reasons else reasons[0], "rejection_reasons": reasons,
        "target_pixels": target_pixels, "uncovered_pixels": int(uncovered.sum()),
        "uncovered_ratio": float(uncovered.sum() / max(target_pixels, 1)),
        "interior_uncovered_pixels": int(interior_uncovered.sum()),
        "interior_uncovered_regions": hole_regions,
        "boundary_error_p95_px": p95, "boundary_error_max_px": maximum,
        "coverage_source": "dense_cells",
    })
    rendered.update({
        "covered_mask": covered, "uncovered_mask": uncovered.astype(np.uint8),
        "interior_uncovered_mask": interior_uncovered.astype(np.uint8),
    })
    return surface_diag


def run_pipeline(image_path: str | Path, label_path: str | Path, out_dir: str | Path, *, margin: float = 0.08, size: float = 0.6, algorithm_route: str = "legacy", geometry_mode: str = "existing", mapping_mode: str | None = None, placement_mode: str = "contained", experimental_revision: str | None = None, build_only: bool = False, allow_review_candidate_for_output: bool = False, association_revision: str | None = None) -> dict[str, Any]:
    if algorithm_route not in {"legacy", "global", "compare", "surface"}:
        raise ValueError("invalid_algorithm_route")
    if geometry_mode not in {"existing", "joint-smooth-v1", "joint-spline-v2"}:
        raise ValueError("invalid_geometry_mode")
    if algorithm_route != "surface" and geometry_mode != "existing":
        raise ValueError("geometry_mode_requires_surface_route")
    if experimental_revision not in {None, MERIDIAN_CORRESPONDENCE_REVISION, *COHERENT_SURFACE_REVISIONS}:
        raise ValueError("invalid_experimental_revision")
    if experimental_revision is not None and (algorithm_route != "surface" or geometry_mode != "joint-spline-v2"):
        raise ValueError("experimental_revision_requires_joint_spline_surface")
    if association_revision not in {None, NEAR_LINE_ASSOCIATION_REVISION}:
        raise ValueError("invalid_association_revision")
    if build_only and algorithm_route != "surface":
        raise ValueError("build_only_requires_surface_route")
    if allow_review_candidate_for_output and (
            algorithm_route != "surface" or geometry_mode != "joint-spline-v2" or
            experimental_revision not in COHERENT_SURFACE_REVISIONS):
        raise ValueError("review_candidate_output_requires_experimental_joint_surface")
    if mapping_mode is not None and mapping_mode not in {MAPPING_GLOBAL_MEAN, MAPPING_VISUAL_METRIC, MAPPING_CONTINUOUS_SCALE, MAPPING_CONTINUOUS_GRID, MAPPING_CIRCUMFERENTIAL}:
        raise ValueError("invalid_mapping_mode")
    if placement_mode not in {"contained", "visual-wrap"}:
        raise ValueError("invalid_placement_mode")
    if algorithm_route != "surface" and (mapping_mode not in {None, MAPPING_GLOBAL_MEAN} or placement_mode != "contained"):
        raise ValueError("surface_mapping_requires_surface_route")
    started = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    phases: dict[str, float] = {}
    t = time.perf_counter()
    extracted = extract_grid(str(image_path), association_revision=association_revision)
    phases["extract_s"] = time.perf_counter() - t
    if association_revision == NEAR_LINE_ASSOCIATION_REVISION:
        _write_json(out / "extraction_association.json", {
            "revision": association_revision,
            "image_size": extracted["image_size"],
            "axis": extracted["axis"],
            "normal": extracted["normal"],
            "track_counts": {family: len(records) for family, records in extracted["tracks"].items()},
            "tracks": {
                family: [{
                    "id": track.get("id"),
                    "polyline": track.get("polyline", []),
                    "scan_bins": track.get("scan_bins", []),
                    "scan_step": track.get("scan_step"),
                    "scan_bin_origin": track.get("scan_bin_origin"),
                    "source_fragments": track.get("source_fragments", []),
                    "status": track.get("status"),
                    "inferred_gaps": track.get("inferred_gaps", []),
                    "scan_observations": track.get("scan_observations", []),
                    "fine_observation_count": track.get("fine_observation_count", 0),
                    "fine_observations": track.get("fine_observations", []),
                    "fine_support_intervals": track.get("fine_support_intervals", []),
                    "fine_inferred_gaps": track.get("fine_inferred_gaps", []),
                } for track in records]
                for family, records in extracted["tracks"].items()
            },
            "association_events": [
                event for event in extracted.get("fragment_evidence", [])
                if event.get("state") in {"association_ambiguous", "association_contested"}
            ],
            "fragment_links": extracted.get("fragment_links", []),
        })
    t = time.perf_counter()
    baseline_chart = build_grid(extracted)
    phases["group_and_grid_s"] = time.perf_counter() - t
    if algorithm_route == "surface":
        candidate_extracted = reconstructed_extracted = extracted
        candidate_chart = reconstructed_chart = baseline_chart
        line_recovery_diag = {"attempted": 0, "attached_count": 0, "added_track_count": 0, "attached": [], "added_tracks": [], "rejected": []}
        reconstruction_diag = {"accepted": [], "reason": "skipped_for_surface_route"}
        reconstruction_regression = {"ok": True, "mode": "not_applicable"}
        phases.update({"line_recovery_s": 0.0, "reconstruct_s": 0.0, "reconstructed_grid_s": 0.0})
    else:
        t = time.perf_counter()
        candidate_extracted, line_recovery_diag = recover_candidate_tracks(extracted)
        candidate_chart = build_grid(candidate_extracted)
        phases["line_recovery_s"] = time.perf_counter() - t
        t = time.perf_counter()
        reconstructed_extracted, reconstruction_diag = reconstruct_missing_nodes(candidate_extracted, candidate_chart)
        phases["reconstruct_s"] = time.perf_counter() - t
        t = time.perf_counter()
        reconstructed_chart = build_grid(reconstructed_extracted)
        phases["reconstructed_grid_s"] = time.perf_counter() - t
        reconstruction_regression = _reconstruction_regressed(baseline_chart, reconstructed_chart)
    baseline_cells = int(baseline_chart.get("valid_cell_count", 0))
    reconstructed_cells = int(reconstructed_chart.get("valid_cell_count", 0))
    use_reconstruction = algorithm_route != "surface" and (
        reconstructed_chart.get("status") == "validated"
        and reconstruction_regression["ok"]
        and (baseline_chart.get("status") != "validated" or reconstructed_cells >= baseline_cells)
    )
    active_extracted = reconstructed_extracted if use_reconstruction else extracted
    chart = reconstructed_chart if use_reconstruction else baseline_chart
    reconstruction_diag.update({
        "mode": "global_reconstruction" if use_reconstruction else "baseline_fallback",
        "line_recovery": line_recovery_diag,
        "candidate_chart_status": candidate_chart.get("status"),
        "candidate_chart_cells": int(candidate_chart.get("valid_cell_count", 0)),
        "baseline_valid_cells": baseline_cells,
        "reconstructed_valid_cells": reconstructed_cells,
        "regression_check": reconstruction_regression,
    })
    mask_img = np.zeros_like(rgb)
    # The masks are reconstructed from detected paths, keeping the evidence distinct by family.
    from .extract import _color_masks
    masks = _color_masks(rgb)
    mask_img[masks["meridian"] > 0] = (0, 225, 245)
    mask_img[masks["latitude"] > 0] = (255, 30, 220)
    Image.fromarray(mask_img).save(out / "color_evidence.jpg", quality=92)
    Image.fromarray(render_grid_overlay(rgb, extracted, baseline_chart)).save(out / "grid_overlay_baseline.jpg", quality=92)
    Image.fromarray(render_candidate_evidence(rgb, extracted, line_recovery_diag)).save(out / "candidate_evidence.jpg", quality=92)
    Image.fromarray(render_grid_overlay(rgb, candidate_extracted, candidate_chart)).save(out / "grid_overlay_line_recovery.jpg", quality=92)
    Image.fromarray(render_grid_overlay(rgb, reconstructed_extracted, reconstructed_chart)).save(out / "grid_overlay_reconstructed.jpg", quality=92)
    status = "failed"
    preview_diag = {"ok": False, "reason": chart.get("reason") or "chart_not_built"}
    dense_diag = {"ok": False, "reason": "chart_not_built"}
    if chart.get("status") == "validated":
        t = time.perf_counter()
        dense = dense_chart(chart)
        dense_diag = dense_checks(dense)
        phases["dense_s"] = time.perf_counter() - t
        if not dense_diag.get("ok") and use_reconstruction and baseline_chart.get("status") == "validated":
            candidate_dense_reason = dense_diag.get("reason") or "dense_rejected"
            use_reconstruction = False
            active_extracted, chart = extracted, baseline_chart
            reconstruction_diag.update({"mode": "baseline_fallback_dense", "dense_fallback_reason": candidate_dense_reason})
            t = time.perf_counter()
            dense = dense_chart(chart)
            dense_diag = dense_checks(dense)
            phases["dense_fallback_s"] = time.perf_counter() - t
            phases["dense_s"] += phases["dense_fallback_s"]
        if dense_diag.get("ok"):
            _apply_dense_acceptance(chart, dense, dense_diag)
            if algorithm_route != "surface":
                label = np.asarray(Image.open(label_path).convert("RGBA"))
                t = time.perf_counter()
                preview, preview_diag, layer = render_initial_label(rgb, dense, label, margin=margin, size=size)
                phases["render_s"] = time.perf_counter() - t
                if preview_diag.get("ok"):
                    Image.fromarray(preview).save(out / "label_preview.png")
                    Image.fromarray(layer, "RGBA").save(out / "label_layer.png")
                    status = "success"
                np.savez_compressed(out / "dense_surface.npz", schema_version=np.asarray([5], np.int32), cells=dense["cells"], valid_mask=dense["valid_mask"], source_valid_mask=dense["source_valid_mask"], placement_mask=dense["placement_mask"], render_mask=dense["render_mask"], row_offset=dense["row_offset"], col_offset=dense["col_offset"], samples_per_cell=dense["samples_per_cell"])
            else:
                phases["render_s"] = 0.0
        else:
            chart["status"] = "rejected"
            chart["reason"] = dense_diag.get("reason")
    else:
        phases["dense_s"] = 0.0
        phases["render_s"] = 0.0

    global_route_diag = None
    active_reconstruction_used = use_reconstruction
    legacy_dense_cells = int(dense_diag.get("valid_cells", chart.get("n_cells", 0)))
    if algorithm_route in {"global", "compare"}:
        global_started = time.perf_counter()
        t = time.perf_counter()
        local_candidates, initial_meridian_diag, raw_meridian_candidates = local_tangent_meridian_candidates(extracted, rgb)
        local_trace_s = time.perf_counter() - t
        t = time.perf_counter()
        experimental_input = dict(candidate_extracted)
        experimental_input["tracks"] = dict(candidate_extracted.get("tracks", {}))
        experimental_input["tracks"]["meridian"] = extracted.get("tracks", {}).get("meridian", [])
        experimental_input["candidate_tracks_internal"] = {
            **candidate_extracted.get("candidate_tracks_internal", {}),
            "meridian": local_candidates,
            "latitude": [],
        }
        global_seed, global_track_diag = recover_candidate_tracks(
            experimental_input,
            allow_short_new_meridian=True,
            replace_local_trace_geometry=True,
        )
        global_identity_s = time.perf_counter() - t
        t = time.perf_counter()
        global_grid = build_grid(global_seed)
        global_build_grid_s = time.perf_counter() - t
        t = time.perf_counter()
        global_reconstructed, global_reconstruction_diag = reconstruct_missing_nodes(global_seed, global_grid)
        global_reconstruction_s = time.perf_counter() - t
        t = time.perf_counter()
        global_chart = build_grid(global_reconstructed)
        global_final_grid_s = time.perf_counter() - t
        global_valid_cells = int(global_chart.get("valid_cell_count", 0))
        legacy_valid_cells = int(chart.get("n_cells", chart.get("valid_cell_count", 0)))
        global_dense_diag: dict[str, Any] = {"ok": False, "reason": "chart_not_built"}
        global_preview_diag: dict[str, Any] = {"ok": False, "reason": "chart_not_built"}
        global_dense = None
        global_preview = None
        global_layer = None
        global_cells_after_dense = 0
        global_rendered = False
        global_dense_s = 0.0
        global_preview_s = 0.0
        if global_chart.get("status") == "validated":
            t = time.perf_counter()
            global_dense = dense_chart(global_chart)
            global_dense_diag = dense_checks(global_dense)
            global_dense_s = time.perf_counter() - t
            if global_dense_diag.get("ok"):
                _apply_dense_acceptance(global_chart, global_dense, global_dense_diag)
                global_cells_after_dense = int(global_dense_diag.get("valid_cells", 0))
                label = np.asarray(Image.open(label_path).convert("RGBA"))
                t = time.perf_counter()
                global_preview, global_preview_diag, global_layer = render_initial_label(rgb, global_dense, label, margin=margin, size=size)
                global_preview_s = time.perf_counter() - t
                global_rendered = bool(global_preview_diag.get("ok"))
        global_grid_regression = _global_route_regression(
            chart, global_chart,
            np.asarray(global_reconstructed.get("axis", [0.0, 1.0]), np.float32),
            np.asarray(global_reconstructed.get("normal", [1.0, 0.0]), np.float32),
        )
        minimum_cells = legacy_dense_cells
        guard_reasons = []
        if global_chart.get("status") != "validated":
            guard_reasons.append(global_chart.get("reason") or "global_grid_not_validated")
        if global_chart.get("status") == "validated" and global_valid_cells < legacy_valid_cells:
            guard_reasons.append("grid_cell_count_regressed")
        if not global_dense_diag.get("ok"):
            guard_reasons.append(global_dense_diag.get("reason") or "global_dense_rejected")
        if global_dense_diag.get("ok") and global_cells_after_dense < minimum_cells:
            guard_reasons.append("dense_cell_count_regressed")
        if not global_rendered:
            guard_reasons.append(global_preview_diag.get("reason") or "global_preview_rejected")
        global_accepted = not guard_reasons
        resolved_route = "legacy"
        if algorithm_route == "global" and global_accepted:
            resolved_route = "global"
            active_extracted = global_reconstructed
            chart = global_chart
            dense_diag = global_dense_diag
            preview_diag = global_preview_diag
            status = "success" if global_rendered else "failed"
            active_reconstruction_used = bool(global_reconstruction_diag.get("accepted"))
            if global_rendered:
                Image.fromarray(global_preview).save(out / "label_preview.png")
                Image.fromarray(global_layer, "RGBA").save(out / "label_layer.png")
                np.savez_compressed(out / "dense_surface.npz", schema_version=np.asarray([5], np.int32), cells=global_dense["cells"], valid_mask=global_dense["valid_mask"], source_valid_mask=global_dense["source_valid_mask"], placement_mask=global_dense["placement_mask"], render_mask=global_dense["render_mask"], row_offset=global_dense["row_offset"], col_offset=global_dense["col_offset"], samples_per_cell=global_dense["samples_per_cell"])
            reconstruction_diag = {
                **global_reconstruction_diag,
                "mode": "global_local_tangent_accepted",
                "initial_meridian": initial_meridian_diag,
                "meridian_identity": global_track_diag,
                "regression_check": global_grid_regression,
            }
        if algorithm_route == "global" and not global_accepted:
            resolved_route = "legacy_fallback"
        global_route_diag = {
            "requested": algorithm_route,
            "resolved": resolved_route if algorithm_route == "global" else "legacy_compare",
            "accepted": global_accepted,
            "rejection_reasons": guard_reasons,
            "legacy_grid_cells": legacy_valid_cells,
            "global_grid_cells": global_valid_cells,
            "legacy_dense_cells": legacy_dense_cells,
            "global_dense_cells": global_cells_after_dense,
            "track_repair": global_track_diag,
            "initial_meridian": initial_meridian_diag,
            "identity_assignment": global_track_diag,
            "reconstruction": global_reconstruction_diag,
            "regression_check": global_grid_regression,
            "line_counts": {
                "meridians": len(global_chart.get("meridians", [])),
                "latitudes": len(global_chart.get("latitudes", [])),
            },
            "unique_intersections": int(global_chart.get("intersection_count", len(global_chart.get("intersections", [])))),
            "inferred_intersections": len(global_reconstruction_diag.get("accepted", [])),
            "dense": global_dense_diag,
            "preview": global_preview_diag,
            "timings": {
                "soft_color_score_s": initial_meridian_diag.get("timings", {}).get("soft_color_score_s", 0.0),
                "initial_meridian_trace_s": initial_meridian_diag.get("timings", {}).get("ridge_trace_s", 0.0),
                "fragment_join_s": initial_meridian_diag.get("timings", {}).get("fragment_join_s", 0.0),
                "initial_meridian_total_s": round(local_trace_s, 4),
                "identity_assignment_s": round(global_identity_s, 4),
                "initial_grid_s": round(global_build_grid_s, 4),
                "node_reconstruction_s": round(global_reconstruction_s, 4),
                "final_grid_s": round(global_final_grid_s, 4),
                "dense_s": round(global_dense_s, 4),
                "preview_s": round(global_preview_s, 4),
                "total_s": round(time.perf_counter() - global_started, 4),
            },
        }
        _write_json(out / "grid_graph_global.json", {
            "schema_version": 5,
            "axis": global_reconstructed.get("axis"),
            "tracks": global_reconstructed.get("tracks", {}),
            "observed_tracks": extracted.get("tracks", {}),
            "local_tangent_candidates": local_candidates,
            "raw_local_tangent_candidates": raw_meridian_candidates,
            "fragment_links": global_reconstructed.get("fragment_links", []),
            "initial_meridian": initial_meridian_diag,
            "identity_assignment": global_track_diag,
            "reconstruction": global_reconstruction_diag,
        })
        _write_json(out / "validated_chart_global.json", {
            "schema_version": 5,
            "status": global_chart.get("status"),
            "reason": global_chart.get("reason"),
            "row_range": global_chart.get("row_range"),
            "col_range": global_chart.get("col_range"),
            "cell_mask": global_chart.get("cell_mask"),
            "components": global_chart.get("components", []),
            "cell_status": global_chart.get("cell_status", []),
            "intersections": global_chart.get("intersections", []),
            "quality": global_chart.get("quality"),
        })
        _write_json(out / "line_identity_diagnostics.json", {
            "schema_version": 2,
            "mode": initial_meridian_diag.get("mode"),
            "pixel_coverage": initial_meridian_diag.get("pixel_coverage", {}),
            "meridian_candidates": [
                {key: value for key, value in item.items() if key not in {"polyline", "point_confidence"}}
                for item in local_candidates
            ],
            "raw_meridian_fragments": [
                {key: value for key, value in item.items() if key not in {"polyline", "point_confidence"}}
                for item in raw_meridian_candidates
            ],
            "rejected_fragments": initial_meridian_diag.get("rejected_fragments", []),
            "identity_assignment": global_track_diag,
            "added_tracks": global_track_diag.get("added_tracks", []),
            "attached_fragments": global_track_diag.get("attached", []),
            "rejected_assignments": global_track_diag.get("rejected", []),
            "grid_regression_diagnostic_only": global_grid_regression,
        })
        Image.fromarray(render_meridian_initial_comparison(rgb, extracted, local_candidates, global_track_diag)).save(out / "meridian_initial_comparison.jpg", quality=92)
        Image.fromarray(render_meridian_raw_comparison(rgb, extracted, raw_meridian_candidates)).save(out / "meridian_initial_raw.jpg", quality=92)
        Image.fromarray(_render_global_overlay(rgb, global_reconstructed, global_chart, global_track_diag)).save(out / "grid_overlay_global.jpg", quality=92)
        if global_rendered:
            Image.fromarray(global_preview).save(out / "label_preview_global.jpg", quality=94)
        phases["global_soft_color_score_s"] = initial_meridian_diag.get("timings", {}).get("soft_color_score_s", 0.0)
        phases["global_meridian_trace_s"] = initial_meridian_diag.get("timings", {}).get("ridge_trace_s", 0.0)
        phases["global_fragment_join_s"] = initial_meridian_diag.get("timings", {}).get("fragment_join_s", 0.0)
        phases["global_identity_s"] = global_identity_s
        phases["global_route_s"] = time.perf_counter() - global_started

    surface_route_diag = None
    joint_smooth_candidate = None
    joint_smooth_diag = None
    if algorithm_route == "surface":
        surface_started = time.perf_counter()
        t = time.perf_counter()
        surface_chart, surface_diag, surface_rendered = _build_whole_line_surface_candidate(
            rgb, extracted, baseline_chart,
        )
        stage3_review_candidate_used = _allow_review_candidate_for_output(
            surface_chart, surface_diag, enabled=allow_review_candidate_for_output,
        )
        surface_chart_before_joint = surface_chart
        if geometry_mode == "joint-smooth-v1" and surface_chart.get("status") == "validated" and surface_diag.get("ok"):
            t = time.perf_counter()
            smoothed_chart, joint_smooth_diag = joint_smooth_chart(surface_chart, float(surface_diag.get("stroke_width_px", 1.0)))
            phases["joint_smooth_s"] = time.perf_counter() - t
            surface_diag["joint_smoothing"] = joint_smooth_diag
            if smoothed_chart is None:
                surface_chart = {**surface_chart, "status": "rejected", "reason": joint_smooth_diag.get("reason", "joint_smoothing_failed")}
                surface_diag.update({"ok": False, "reason": joint_smooth_diag.get("reason", "joint_smoothing_failed"), "rejection_reasons": [*surface_diag.get("rejection_reasons", []), joint_smooth_diag.get("reason", "joint_smoothing_failed")]})
            else:
                joint_smooth_candidate = smoothed_chart
                surface_chart = smoothed_chart
                surface_diag["geometry_mode"] = "joint-smooth-v1"
        if geometry_mode == "joint-spline-v2" and surface_chart.get("status") == "validated":
            surface_chart, spline_diag = fit_joint_spline_chart(
                surface_chart, rgb, extracted, float(surface_diag.get("stroke_width_px", 2.0)),
                coherent_surface=experimental_revision in COHERENT_SURFACE_REVISIONS,
                coherent_revision=experimental_revision if experimental_revision in COHERENT_SURFACE_REVISIONS else None,
            )
            surface_diag = {**surface_diag, "joint_spline": spline_diag, "geometry_mode": geometry_mode, "reason": None if spline_diag.get("ok") else spline_diag.get("reason")}
            if experimental_revision == MERIDIAN_CORRESPONDENCE_REVISION and isinstance(surface_chart.get("joint_spline"), dict):
                pre_warp_status = surface_chart.get("status")
                pre_warp_reason = surface_chart.get("reason")
                surface_chart, meridian_diag = fit_meridian_correspondence(
                    surface_chart, extracted, rgb, float(surface_diag.get("stroke_width_px", 2.0)),
                )
                surface_diag["meridian_correspondence"] = meridian_diag
                if meridian_diag.get("ok"):
                    surface_chart["geometry_revision"] = MERIDIAN_CORRESPONDENCE_REVISION
                    surface_chart["joint_spline_candidate"] = pre_warp_status != "validated"
                    if pre_warp_status != "validated":
                        surface_chart["status"] = pre_warp_status
                        surface_chart["reason"] = pre_warp_reason
                else:
                    surface_chart["status"] = "rejected"
                    surface_chart["reason"] = meridian_diag.get("reason", "meridian_correspondence_rejected")
                    surface_diag.update({"ok": False, "reason": surface_chart["reason"]})
        else:
            surface_diag = {**surface_diag, "geometry_mode": geometry_mode}
        surface_fit_s = time.perf_counter() - t
        surface_dense_diag: dict[str, Any] = {"ok": False, "reason": "surface_chart_not_validated", "valid_cells": 0, "rejected_cells": []}
        surface_preview_diag: dict[str, Any] = {"ok": False, "reason": "surface_chart_not_validated"}
        surface_dense = None
        if surface_chart.get("status") == "validated" and surface_diag.get("ok"):
            t = time.perf_counter()
            surface_dense = dense_chart(
                surface_chart,
                samples_per_cell=64 if isinstance(surface_chart.get("joint_spline", {}).get("horizontal_warp"), dict) else 8,
            )
            if experimental_revision == COHERENT_SURFACE_REVISION:
                surface_dense["bottom_boundary_policy"] = np.asarray([BOTTOM_BOUNDARY_MESH], dtype="U32")
            surface_dense_diag = dense_checks(surface_dense)
            if geometry_mode == "joint-spline-v2":
                interpolation_error = float(surface_dense.get("geometry_interpolation_error_px", float("inf")))
                surface_dense_diag["geometry_interpolation_error_px"] = interpolation_error
                surface_dense_diag["samples_per_cell"] = int(surface_dense.get("samples_per_cell", 0))
                if interpolation_error > 0.125:
                    surface_dense_diag.update({"ok": False, "reason": "joint_spline_dense_sampling_error_exceeded"})
            phases["surface_dense_s"] = time.perf_counter() - t
            if surface_dense_diag.get("ok") and int(surface_dense_diag.get("valid_cells", 0)) != int(surface_chart.get("n_cells", 0)):
                surface_dense_diag = {**surface_dense_diag, "ok": False, "reason": "surface_dense_incomplete"}
            if surface_dense_diag.get("ok"):
                surface_diag = _measure_dense_surface(surface_diag, surface_rendered, surface_dense)
                if not surface_diag.get("ok"):
                    surface_dense_diag = {**surface_dense_diag, "ok": False, "reason": surface_diag.get("reason") or "surface_coverage_rejected"}
            if surface_dense_diag.get("ok"):
                _apply_dense_acceptance(surface_chart, surface_dense, surface_dense_diag)
                try:
                    coordinates = continuous_scale_coordinates(surface_dense)
                    surface_dense.update(coordinates)
                    surface_diag["continuous_scale_mapping"] = {
                        "ok": True,
                        "kind": MAPPING_CONTINUOUS_SCALE,
                        "u_knot_count": len(coordinates["u_knots"]),
                        "v_knot_count": len(coordinates["v_knots"]),
                        "u_support_min": int(np.min(coordinates["u_support"])),
                        "v_support_min": int(np.min(coordinates["v_support"])),
                    }
                except ValueError as exc:
                    surface_diag["continuous_scale_mapping"] = {"ok": False, "reason": str(exc)}
                if experimental_revision is not None and surface_diag.get("continuous_scale_mapping", {}).get("ok"):
                    _write_dense_surface_npz(out / "dense_surface.npz", surface_dense, surface_chart, surface_diag, geometry_mode, joint_smooth_diag, experimental_revision)
                if build_only:
                    surface_preview_diag = {"ok": True, "mode": "skipped_for_geometry_only_build"}
                    phases["surface_render_s"] = 0.0
                    status = "success"
                else:
                    label = np.asarray(Image.open(label_path).convert("RGBA"))
                    t = time.perf_counter()
                    surface_preview, surface_preview_diag, surface_layer = render_initial_label(rgb, surface_dense, label, margin=margin, size=size, mapping_mode=mapping_mode or MAPPING_CONTINUOUS_SCALE, placement_mode=placement_mode)
                    phases["surface_render_s"] = time.perf_counter() - t
                    if surface_preview_diag.get("ok"):
                        Image.fromarray(surface_preview).save(out / "label_preview.png")
                        Image.fromarray(surface_layer, "RGBA").save(out / "label_layer.png")
                        if experimental_revision is None:
                            _write_dense_surface_npz(out / "dense_surface.npz", surface_dense, surface_chart, surface_diag, geometry_mode, joint_smooth_diag, experimental_revision)
                        status = "success"
                    else:
                        surface_chart["status"] = "rejected"
                        surface_chart["reason"] = surface_preview_diag.get("reason")
            else:
                surface_chart["status"] = "rejected"
                surface_chart["reason"] = surface_dense_diag.get("reason")
        else:
            phases["surface_dense_s"] = 0.0
            phases["surface_render_s"] = 0.0
            if surface_chart.get("status") == "validated":
                surface_chart["status"] = "rejected"
                surface_chart["reason"] = surface_diag.get("reason") or "surface_quality_rejected"
        if status != "success":
            for stale in ("label_preview.png", "label_preview.jpg", "label_layer.png"):
                (out / stale).unlink(missing_ok=True)
            preserve_diagnostic_dense = bool(
                experimental_revision is not None
                and surface_dense_diag.get("ok")
                and (out / "dense_surface.npz").is_file()
            )
            if not preserve_diagnostic_dense:
                (out / "dense_surface.npz").unlink(missing_ok=True)
        chart = surface_chart
        active_extracted = {"axis": extracted.get("axis"), "normal": extracted.get("normal"), "tracks": {"meridian": surface_chart.get("meridians", []), "latitude": surface_chart.get("latitudes", [])}}
        dense_diag = surface_dense_diag
        preview_diag = surface_preview_diag
        active_reconstruction_used = False
        reconstruction_diag = {"mode": "surface_experimental", "accepted": [], "surface": surface_diag}
        phases["surface_fit_s"] = surface_fit_s
        phases["surface_total_s"] = time.perf_counter() - surface_started
        if experimental_revision == COHERENT_SURFACE_REVISION:
            surface_diag["coherent_surface"] = surface_diag.get("joint_spline", {}).get("surface_fit_policy")
        meridian_diag = surface_diag.get("meridian_correspondence") if experimental_revision == MERIDIAN_CORRESPONDENCE_REVISION else None
        if meridian_diag is not None:
            fixed = meridian_diag.get("fixed_region_metrics", {})
            roughness = fixed.get("m06_roughness_zones", {})
            required_roughness = [
                float(roughness[zone][metric])
                for zone in ("shoulder", "middle", "lower")
                for metric in ("turning_jitter_reduction_ratio", "log_scale_jitter_reduction_ratio")
                if zone in roughness and metric in roughness[zone]
            ]
            roughness_pass = bool(required_roughness) and all(float(value) >= 0.5 for value in required_roughness)
            endpoint_pass = float(fixed.get("m06_endpoint_reduction_ratio") or 0.0) >= 0.5
            geometry_safe = bool(surface_diag.get("ok") and surface_dense_diag.get("ok") and dense_diag.get("nonadjacent_overlap", {}).get("ok", False))
            meridian_improved = bool(meridian_diag.get("ok") and endpoint_pass and roughness_pass and float(meridian_diag.get("meridian_evidence_reduction_ratio") or 0.0) > 0.0)
            experimental_acceptance = {
                "geometry_safety": {"status": "passed" if geometry_safe else "failed", "reason": None if geometry_safe else surface_diag.get("reason") or surface_dense_diag.get("reason")},
                "meridian_improvement": {"status": "passed" if meridian_improved else "failed", "endpoint_reduction_pass": endpoint_pass, "fixed_region_roughness_pass": roughness_pass, "evidence_reduction_ratio": meridian_diag.get("meridian_evidence_reduction_ratio")},
                "manual_acceptance": {"status": "pending"},
            }
        else:
            experimental_acceptance = None
        surface_route_diag = {
            "requested": "surface", "resolved": "surface" if status == "success" else "surface_failed",
            "geometry_mode": geometry_mode,
            "geometry_revision": surface_chart.get("geometry_revision", LATITUDE_PARAMETER_REVISION) if geometry_mode == "joint-spline-v2" else None,
            "experimental_revision": experimental_revision,
            "experimental_acceptance": experimental_acceptance,
            "manual_visual_acceptance": surface_diag.get("manual_visual_acceptance", {"status": "not_required"}),
            "accepted": status == "success", "reason": None if status == "success" else surface_diag.get("reason") or surface_dense_diag.get("reason") or surface_preview_diag.get("reason"),
            "stage3_review_candidate_used_for_output": stage3_review_candidate_used,
            "surface": surface_diag, "joint_smoothing": joint_smooth_diag,
            "dense": {k: v for k, v in surface_dense_diag.items() if k not in {"valid_mask", "components"}},
            "preview": surface_preview_diag, "timings": {"surface_fit_s": round(surface_fit_s, 4), "joint_smooth_s": round(phases.get("joint_smooth_s", 0.0), 4), "dense_s": round(phases.get("surface_dense_s", 0.0), 4), "render_s": round(phases.get("surface_render_s", 0.0), 4), "total_s": round(phases["surface_total_s"], 4)},
        }
        Image.fromarray(render_grid_overlay(rgb, active_extracted, chart)).save(out / "grid_overlay_surface.jpg", quality=92)
        Image.fromarray(_render_surface_review(rgb, extracted, chart, surface_rendered)).save(out / "surface_diagnostics.jpg", quality=92)
        Image.fromarray(_render_latitude_repair(rgb, extracted, chart)).save(out / "latitude_repair.jpg", quality=94)
        if joint_smooth_candidate is not None:
            Image.fromarray(_render_joint_smooth_comparison(rgb, surface_chart_before_joint, joint_smooth_candidate)).save(out / "joint_smooth_comparison.jpg", quality=94)
        _write_json(out / "surface_diagnostics.json", {"schema_version": 1, "status": surface_chart.get("status"), "route": surface_route_diag, "cell_status": surface_chart.get("cell_status", []), "intersections": surface_chart.get("intersections", [])})
        _write_json(out / "validated_chart_surface.json", {"schema_version": 3 if experimental_revision else 2, "status": surface_chart.get("status"), "reason": surface_chart.get("reason"), "row_range": surface_chart.get("row_range"), "col_range": surface_chart.get("col_range"), "cell_mask": surface_chart.get("cell_mask"), "components": surface_chart.get("components", []), "cell_status": surface_chart.get("cell_status", []), "intersections": surface_chart.get("intersections", []), "quality": surface_chart.get("quality"), "geometry_mode": geometry_mode, "geometry_revision": surface_route_diag.get("geometry_revision"), "experimental_revision": experimental_revision, "boundary_parameterization": surface_chart.get("boundary_parameterization"), "joint_smoothing": joint_smooth_diag, "meridian_correspondence": surface_diag.get("meridian_correspondence"), "experimental_acceptance": experimental_acceptance})

    if chart.get("status") == "validated" and isinstance(chart.get("cell_mask"), np.ndarray):
        chart["cell_mask"] = chart["cell_mask"].tolist()
    Image.fromarray(render_grid_overlay(rgb, active_extracted, chart)).save(out / "grid_overlay.jpg", quality=92)
    phases["total_s"] = time.perf_counter() - started
    summary = {
        "schema_version": 11 if surface_route_diag and surface_route_diag.get("experimental_revision") == COHERENT_SURFACE_REVISION else 10 if surface_route_diag and surface_route_diag.get("experimental_revision") == MERIDIAN_CORRESPONDENCE_REVISION else 9 if surface_route_diag and surface_route_diag.get("geometry_mode") == "joint-spline-v2" else (8 if surface_route_diag and surface_route_diag.get("geometry_mode") == "joint-smooth-v1" else (7 if surface_route_diag else 5)),
        "geometry_revision": surface_route_diag.get("geometry_revision") if surface_route_diag else None,
        "experimental_revision": surface_route_diag.get("experimental_revision") if surface_route_diag else None,
        "association_revision": association_revision,
        "algorithm_route": surface_route_diag or global_route_diag,
        "status": status,
        "image_size": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "counts": {
            "meridians": len(active_extracted["tracks"].get("meridian", [])),
            "latitudes": len(active_extracted["tracks"].get("latitude", [])),
            "recovered_meridians": max(0, len(active_extracted["tracks"].get("meridian", [])) - len(extracted["tracks"].get("meridian", []))),
            "recovered_latitudes": max(0, len(active_extracted["tracks"].get("latitude", [])) - len(extracted["tracks"].get("latitude", []))),
            "candidate_tracks_considered": int(line_recovery_diag.get("attempted", 0)),
            "candidate_tracks_attached": int(line_recovery_diag.get("attached_count", 0)),
            "candidate_tracks_added": int(line_recovery_diag.get("added_track_count", 0)),
            "inferred_joins": len(extracted.get("fragment_links", [])),
            "unique_intersections": chart.get("intersection_count", len(chart.get("intersections", []))),
            "chart_cells": chart.get("n_cells", 0),
            "valid_cells_before_dense": chart.get("source_valid_cell_count", 0),
            "selected_component_cells": chart.get("selected_cell_count", 0),
            "connected_components": len(chart.get("components", [])),
            "inferred_intersections": len(reconstruction_diag.get("accepted", [])) if active_reconstruction_used else 0,
            "inferred_cells": sum(bool(rec.get("ok") and any(rec.get("inferred_nodes", []))) for rec in chart.get("cell_status", [])) if active_reconstruction_used else 0,
            "baseline_chart_cells": baseline_cells,
            "reconstructed_chart_cells": reconstructed_cells,
            "recovered_cells": max(0, int(chart.get("n_cells", 0)) - baseline_cells),
            "surface_cells": int(chart.get("n_cells", 0)) if surface_route_diag else 0,
            "surface_inferred_intersections": int(chart.get("inferred_intersection_count", 0)) if surface_route_diag else 0,
        },
        "reason": None if status == "success" else chart.get("reason") or dense_diag.get("reason") or preview_diag.get("reason"),
        "grid": {k: v for k, v in chart.items() if k not in ("meridians", "latitudes", "intersections", "pair_status", "cell_status") and not k.startswith("_")},
        "reconstruction": reconstruction_diag,
        "quality": {"grid_status": chart.get("status"), "dense": dense_diag, "preview": preview_diag},
        "timings": {k: round(float(v), 4) for k, v in phases.items()},
        "artifacts": {"grid_overlay": "grid_overlay.jpg", "grid_overlay_baseline": "grid_overlay_baseline.jpg", "grid_overlay_line_recovery": "grid_overlay_line_recovery.jpg", "grid_overlay_reconstructed": "grid_overlay_reconstructed.jpg", "grid_overlay_global": "grid_overlay_global.jpg" if global_route_diag else None, "grid_overlay_surface": "grid_overlay_surface.jpg" if surface_route_diag else None, "joint_smooth_comparison": "joint_smooth_comparison.jpg" if joint_smooth_candidate is not None else None, "grid_graph_global": "grid_graph_global.json" if global_route_diag else None, "validated_chart_global": "validated_chart_global.json" if global_route_diag else None, "candidate_identity": "meridian_initial_comparison.jpg" if global_route_diag else None, "meridian_initial_comparison": "meridian_initial_comparison.jpg" if global_route_diag else None, "meridian_initial_raw": "meridian_initial_raw.jpg" if global_route_diag else None, "identity_report": "line_identity_diagnostics.json" if global_route_diag else None, "global_label_preview": "label_preview_global.jpg" if global_route_diag and global_route_diag.get("preview", {}).get("ok") else None, "surface_diagnostics": "surface_diagnostics.jpg" if surface_route_diag else None, "latitude_repair": "latitude_repair.jpg" if surface_route_diag else None, "surface_report": "surface_diagnostics.json" if surface_route_diag else None, "validated_chart_surface": "validated_chart_surface.json" if surface_route_diag else None, "dense_surface": "dense_surface.npz" if status == "success" or (experimental_revision is not None and (out / "dense_surface.npz").is_file()) else None, "dense_surface_diagnostic_only": bool(status != "success" and experimental_revision is not None and (out / "dense_surface.npz").is_file()), "candidate_evidence": "candidate_evidence.jpg", "color_evidence": "color_evidence.jpg", "label_preview": "label_preview.png" if (out / "label_preview.png").is_file() else None, "label_layer": "label_layer.png" if (out / "label_layer.png").is_file() else None},
        "track_summary": {
            fam: [{k: v for k, v in track.items() if k not in {"polyline", "observed_polyline", "scan_bins"}} for track in records]
            for fam, records in active_extracted["tracks"].items()
        },
        "fragment_links": active_extracted.get("fragment_links", []),
        "pair_status": chart.get("pair_status", []),
        "cell_status": chart.get("cell_status", []),
    }
    _write_json(out / "grid_graph.json", {"schema_version": 6 if surface_route_diag else 5, "association_revision": association_revision, "axis": active_extracted["axis"], "tracks": active_extracted["tracks"], "observed_tracks": extracted["tracks"], "candidate_tracks": extracted.get("candidate_tracks_internal", {}), "fragment_links": active_extracted.get("fragment_links", []), "fragment_evidence": extracted.get("fragment_evidence", []), "reconstruction": reconstruction_diag})
    _write_json(out / "validated_chart.json", {"schema_version": 5, "status": chart.get("status"), "reason": chart.get("reason"), "row_range": chart.get("row_range"), "col_range": chart.get("col_range"), "cell_mask": chart.get("cell_mask"), "components": chart.get("components", []), "cell_status": chart.get("cell_status", []), "intersections": chart.get("intersections", []), "quality": chart.get("quality"), "reconstruction": reconstruction_diag})
    _write_json(out / "run.json", summary)
    return _safe_json(summary)


def rerender_preview(image_path: str | Path, label_path: str | Path, out_dir: str | Path, *, margin: float, size: float, center_uv: tuple[float, float], strict_center: bool = False, placement_mode: str = "contained", mapping_mode: str = MAPPING_GLOBAL_MEAN) -> dict[str, Any]:
    out = Path(out_dir)
    summary = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if summary.get("status") != "success":
        raise ValueError("chart_not_validated")
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    label = np.asarray(Image.open(label_path).convert("RGBA"))
    sparse_path = out / "dense_surface.npz"
    if sparse_path.is_file():
        with np.load(sparse_path, allow_pickle=False) as stored:
            dense = {name: stored[name] for name in stored.files}
        dense["schema_version"] = int(np.asarray(dense.get("schema_version", [summary.get("schema_version", 4)])).reshape(-1)[0])
    else:
        dense = np.load(out / "dense_surface.npy", allow_pickle=False)
    surface_route = summary.get("algorithm_route", {}).get("requested") == "surface"
    if mapping_mode not in {MAPPING_GLOBAL_MEAN, MAPPING_VISUAL_METRIC, MAPPING_CONTINUOUS_SCALE, MAPPING_CONTINUOUS_GRID, MAPPING_CIRCUMFERENTIAL}:
        raise ValueError("invalid_mapping_mode")
    if mapping_mode in {MAPPING_VISUAL_METRIC, MAPPING_CONTINUOUS_SCALE, MAPPING_CONTINUOUS_GRID, MAPPING_CIRCUMFERENTIAL} and (not surface_route or not isinstance(dense, dict)):
        raise ValueError("surface_mapping_requires_surface_route")
    if (uses_continuous_coordinates(mapping_mode) or mapping_mode == MAPPING_CIRCUMFERENTIAL) and ("u_knots" not in dense or "v_knots" not in dense):
        dense.update(continuous_scale_coordinates(dense))
    if placement_mode not in {"contained", "visual-wrap"}:
        raise ValueError("invalid_placement_mode")
    if placement_mode == "visual-wrap" and (not surface_route or not isinstance(dense, dict)):
        raise ValueError("visual_wrap_requires_surface_route")
    t = time.perf_counter()
    wrap = visual_wrap_boundary(dense) if placement_mode == "visual-wrap" else {"enabled": False, "bottom_v": 1.0}
    preview, diag, layer = render_label(rgb, dense, label, margin=margin, size=size, center_uv=center_uv, strict_center=strict_center, placement_mode=placement_mode, wrap_bottom_v=wrap["bottom_v"], bottom_wrap_enabled=wrap["enabled"], mapping_mode=mapping_mode)
    if not diag.get("ok"):
        raise ValueError(diag.get("reason") or "preview_failed")
    Image.fromarray(preview).save(out / "label_preview.png")
    Image.fromarray(layer, "RGBA").save(out / "label_layer.png")
    summary["quality"]["preview"] = diag
    summary["bottom_boundary_policy"] = diag["bottom_boundary_policy"]
    summary.setdefault("artifacts", {})["label_preview"] = "label_preview.png"
    summary["timings"]["rerender_s"] = round(time.perf_counter() - t, 4)
    _write_json(out / "run.json", summary)
    return summary
