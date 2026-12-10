from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .diagnostic import faded_source


def _arc(poly: np.ndarray) -> np.ndarray:
    if len(poly) < 2:
        return np.zeros(len(poly), np.float32)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]).astype(np.float32)


def _nearest_arc(poly: np.ndarray, point: np.ndarray) -> float:
    seg = poly[1:] - poly[:-1]
    den = np.sum(seg * seg, axis=1)
    t = np.clip(np.sum((point - poly[:-1]) * seg, axis=1) / np.maximum(den, 1e-9), 0.0, 1.0)
    proj = poly[:-1] + seg * t[:, None]
    idx = int(np.argmin(np.sum((proj - point) ** 2, axis=1)))
    return float(_arc(poly)[idx] + t[idx] * np.sqrt(den[idx]))


def _cross(a0, a1, b0, b1) -> tuple[float, float] | None:
    r, s = a1 - a0, b1 - b0
    den = float(r[0] * s[1] - r[1] * s[0])
    if abs(den) < 1e-8:
        return None
    q = b0 - a0
    t = float((q[0] * s[1] - q[1] * s[0]) / den)
    u = float((q[0] * r[1] - q[1] * r[0]) / den)
    if -1e-5 <= t <= 1.00001 and -1e-5 <= u <= 1.00001:
        return t, u
    return None


def _pair_intersections(a: np.ndarray, b: np.ndarray) -> list[dict[str, Any]]:
    aa = cv2.approxPolyDP(a.reshape(-1, 1, 2), 0.7, False).reshape(-1, 2).astype(np.float32)
    bb = cv2.approxPolyDP(b.reshape(-1, 1, 2), 0.7, False).reshape(-1, 2).astype(np.float32)
    found = []
    if len(aa) < 2 or len(bb) < 2:
        return found
    b0, b1 = bb[:-1], bb[1:]
    bmin, bmax = np.minimum(b0, b1), np.maximum(b0, b1)
    for i, (a0, a1) in enumerate(zip(aa[:-1], aa[1:])):
        amin, amax = np.minimum(a0, a1), np.maximum(a0, a1)
        ix = np.where(np.all(bmax >= amin - 1.0, axis=1) & np.all(bmin <= amax + 1.0, axis=1))[0]
        for j in ix:
            tu = _cross(a0, a1, b0[j], b1[j])
            if tu is None:
                continue
            t, u = tu
            xy = a0 + t * (a1 - a0)
            found.append({"xy": xy, "s_mer": _nearest_arc(a, xy), "s_weft": _nearest_arc(b, xy)})
    clusters: list[list[dict[str, Any]]] = []
    for h in found:
        target = next((c for c in clusters if np.linalg.norm(h["xy"] - c[0]["xy"]) <= 3.0), None)
        if target is None:
            clusters.append([h])
        else:
            target.append(h)
    out = []
    for group in clusters:
        xy = np.median(np.asarray([h["xy"] for h in group]), axis=0)
        out.append({
            "xy": [float(xy[0]), float(xy[1])],
            "s_mer": float(np.median([h["s_mer"] for h in group])),
            "s_weft": float(np.median([h["s_weft"] for h in group])),
        })
    out.sort(key=lambda h: h["s_mer"])
    return out


def _area(poly: np.ndarray) -> float:
    return float(0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)))


def _self_crosses(poly: np.ndarray) -> bool:
    n = len(poly)
    for i in range(n):
        a0, a1 = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _cross(a0, a1, poly[j], poly[(j + 1) % n]) is not None:
                return True
    return False


def _hit_uses_inferred_gap(track: dict[str, Any], point: np.ndarray) -> bool:
    if track.get("status") == "observed_local_tangent_rebuilt":
        for link in track.get("local_trace_inferred_links", []):
            a = np.asarray(link.get("from", []), np.float32).reshape(-1)
            b = np.asarray(link.get("to", []), np.float32).reshape(-1)
            if len(a) != 2 or len(b) != 2:
                continue
            delta = b - a
            t = float(np.clip(np.dot(point - a, delta) / max(float(np.dot(delta, delta)), 1e-8), 0.0, 1.0))
            if float(np.linalg.norm(point - (a + t * delta))) <= 4.5:
                return True
    source = track.get("polyline", []) if track.get("global_point_states") else track.get("observed_polyline", track.get("polyline", []))
    poly = np.asarray(source, np.float32).reshape(-1, 2)
    bins = track.get("scan_bins", [])
    gaps = {tuple(map(int, pair)) for pair in track.get("inferred_gaps", [])}
    if len(poly) < 2 or len(bins) != len(poly) or not gaps:
        return False
    seg = poly[1:] - poly[:-1]
    den = np.sum(seg * seg, axis=1)
    t = np.clip(np.sum((point - poly[:-1]) * seg, axis=1) / np.maximum(den, 1e-8), 0.0, 1.0)
    proj = poly[:-1] + t[:, None] * seg
    idx = int(np.argmin(np.sum((proj - point) ** 2, axis=1)))
    return (int(bins[idx]), int(bins[idx + 1])) in gaps


def _cell_components(valid: np.ndarray) -> list[list[tuple[int, int]]]:
    seen = np.zeros_like(valid, dtype=bool)
    components = []
    for r, c in zip(*np.where(valid)):
        if seen[r, c]:
            continue
        seen[r, c] = True
        stack, cells = [(int(r), int(c))], []
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < valid.shape[0] and 0 <= nx < valid.shape[1] and valid[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        components.append(cells)
    components.sort(key=lambda cells: (-len(cells), min(cells)))
    return components


def build_grid(extracted: dict[str, Any]) -> dict[str, Any]:
    mers = extracted["tracks"].get("meridian", [])
    wefts = extracted["tracks"].get("latitude", [])
    if len(mers) < 3 or len(wefts) < 3:
        return {"status": "failed", "reason": "too_few_tracks", "n_meridians": len(mers), "n_latitudes": len(wefts)}
    mer_xy = [np.asarray(x["polyline"], np.float32) for x in mers]
    weft_xy = [np.asarray(x["polyline"], np.float32) for x in wefts]
    hits: dict[tuple[int, int], dict[str, Any]] = {}
    inferred_pairs = {tuple(map(int, pair)) for pair in extracted.get("inferred_intersections", [])}
    pair_status = []
    for i, mer in enumerate(mer_xy):
        for j, weft in enumerate(weft_xy):
            found = _pair_intersections(mer, weft)
            status = "unique" if len(found) == 1 else "missing" if len(found) == 0 else "multi"
            pair_status.append({"meridian": i, "latitude": j, "status": status, "state": "ambiguous" if status == "multi" else "observed" if status == "unique" else "missing", "n_hits": len(found)})
            if status == "unique":
                hit = found[0]
                mer_track, weft_track = mers[i], wefts[j]
                hit.update({
                    "meridian_id": mer_track["id"],
                    "latitude_id": weft_track["id"],
                    "source_fragments": {
                        "meridian": mer_track.get("source_fragments", []),
                        "latitude": weft_track.get("source_fragments", []),
                    },
                    "state": "inferred" if (i, j) in inferred_pairs or _hit_uses_inferred_gap(mer_track, np.asarray(hit["xy"], np.float32)) or _hit_uses_inferred_gap(weft_track, np.asarray(hit["xy"], np.float32)) else "observed",
                })
                hits[(i, j)] = hit
    quads = []
    cell_valid = np.zeros((len(wefts) - 1, len(mers) - 1), bool)
    cell_area = np.zeros(cell_valid.shape, np.float32)
    for r in range(len(wefts) - 1):
        for c in range(len(mers) - 1):
            keys = ((c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1))
            if any(k not in hits for k in keys):
                quads.append({"row": r, "col": c, "ok": False, "reason": "missing_or_ambiguous_node"})
                continue
            poly = np.asarray([hits[k]["xy"] for k in keys], np.float32)
            area = _area(poly)
            valid = abs(area) >= 8.0 and not _self_crosses(poly) and min(np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)) >= 2.0
            cell_area[r, c] = area
            cell_valid[r, c] = valid
            quads.append({"row": r, "col": c, "ok": bool(valid), "reason": None if valid else "degenerate_or_crossed_cell", "area": round(area, 3), "nodes": poly.tolist(), "inferred_nodes": [bool(hits[k].get("state") == "inferred") for k in keys]})
    signs = np.sign(cell_area[cell_valid])
    if len(signs):
        sign = 1 if float(np.sum(signs)) >= 0 else -1
        mismatched = cell_valid & (np.sign(cell_area) != sign)
        cell_valid[mismatched] = False
        for rec in quads:
            if mismatched[rec["row"], rec["col"]]:
                rec.update({"ok": False, "reason": "orientation_mismatch"})
    components = _cell_components(cell_valid)
    valid_count = int(cell_valid.sum())
    if not components or len(components[0]) < 4:
        return {
            "status": "failed", "reason": "no_connected_valid_surface",
            "n_meridians": len(mers), "n_latitudes": len(wefts), "pair_status": pair_status,
            "cell_status": quads, "intersection_count": len(hits), "valid_cell_count": valid_count,
        }
    for component_id, cells in enumerate(components):
        for r, c in cells:
            quads[r * (len(mers) - 1) + c]["component_id"] = component_id
    selected = components[0]
    rows = [r for r, _ in selected]
    cols = [c for _, c in selected]
    r0, r1, c0, c1 = min(rows), max(rows) + 1, min(cols), max(cols) + 1
    component_records = [{"id": i, "cell_count": len(cells), "cells": [list(x) for x in cells]} for i, cells in enumerate(components)]
    return {
        "status": "validated", "reason": None,
        "row_range": [r0, r1], "col_range": [c0, c1],
        "n_rows": len(wefts), "n_cols": len(mers),
        "n_cells": valid_count, "valid_cell_count": valid_count, "source_valid_cell_count": valid_count,
        "selected_cell_count": len(selected), "selected_component_id": 0,
        "cell_mask": cell_valid.tolist(), "components": component_records,
        "meridians": mers, "latitudes": wefts,
        "intersections": [{"meridian": i, "latitude": j, **h} for (i, j), h in hits.items()],
        "pair_status": pair_status, "cell_status": quads,
        "inferred_intersection_count": sum(h.get("state") == "inferred" for h in hits.values()),
        "chart_area_px2": round(float(np.sum(np.abs(cell_area[cell_valid]))), 2),
        "orientation_sign": int(signs[0]) if len(signs) else 0,
    }


def _resample(pts: np.ndarray, n: int) -> np.ndarray:
    if len(pts) < 2:
        return np.repeat(pts[:1], n, axis=0)
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if d[-1] <= 1e-8:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(t, d, pts[:, k]) for k in range(2)]).astype(np.float32)


def _between(poly: np.ndarray, s0: float, s1: float, n: int) -> np.ndarray:
    arc = _arc(poly)
    lo, hi = sorted((float(s0), float(s1)))
    inside = poly[(arc > lo) & (arc < hi)]
    p0 = np.asarray([np.interp(lo, arc, poly[:, k]) for k in range(2)], np.float32)
    p1 = np.asarray([np.interp(hi, arc, poly[:, k]) for k in range(2)], np.float32)
    pts = np.vstack([p0, inside, p1])
    if s1 < s0:
        pts = pts[::-1]
    return _resample(pts, n)


def dense_chart(chart: dict[str, Any], samples_per_cell: int = 8) -> dict[str, Any]:
    if chart.get("geometry_mode") == "joint-spline-v2" and isinstance(chart.get("joint_spline"), dict):
        from .joint_spline import evaluate_joint_spline

        us = np.asarray(chart["parameter_u"], np.float32)
        vs = np.asarray(chart["parameter_v"], np.float32)
        mask = np.asarray(chart["cell_mask"], bool)
        rows, cols = mask.shape
        error_px = float("inf")
        cells = None
        selected_k = 64
        minimum_k = min(64, max(8, int(samples_per_cell)))
        for k in (value for value in (8, 16, 32, 64) if value >= minimum_k):
            current = np.zeros((*mask.shape, k + 1, k + 1, 2), np.float32)
            current[~mask] = np.nan
            max_error = 0.0
            for r, c in zip(*np.where(mask)):
                fine_u = np.linspace(us[c], us[c + 1], 2 * k + 1, dtype=np.float32)
                fine_v = np.linspace(vs[r], vs[r + 1], 2 * k + 1, dtype=np.float32)
                uu, vv = np.meshgrid(fine_u, fine_v)
                fine = evaluate_joint_spline(chart["joint_spline"], uu, vv)
                current[r, c] = fine[::2, ::2]
                horizontal = 0.5 * (fine[::2, :-2:2] + fine[::2, 2::2])
                vertical = 0.5 * (fine[:-2:2, ::2] + fine[2::2, ::2])
                center = 0.25 * (fine[:-2:2, :-2:2] + fine[:-2:2, 2::2] + fine[2::2, :-2:2] + fine[2::2, 2::2])
                max_error = max(
                    max_error,
                    float(np.max(np.linalg.norm(fine[::2, 1::2] - horizontal, axis=-1))),
                    float(np.max(np.linalg.norm(fine[1::2, ::2] - vertical, axis=-1))),
                    float(np.max(np.linalg.norm(fine[1::2, 1::2] - center, axis=-1))),
                )
            error_px, cells, selected_k = max_error, current, k
            if error_px <= 0.125:
                break
        primary = chart["components"][0]["cells"]
        primary_rows = [cell[0] for cell in primary]
        primary_cols = [cell[1] for cell in primary]
        r0, r1 = min(primary_rows), max(primary_rows) + 1
        c0, c1 = min(primary_cols), max(primary_cols) + 1
        placement = np.zeros((r1 - r0, c1 - c0), bool)
        for r, c in primary:
            placement[r - r0, c - c0] = True
        return {
            "schema_version": 10 if isinstance(chart["joint_spline"].get("horizontal_warp"), dict) else 9, "geometry_mode": "joint-spline-v2", "cells": cells, "valid_mask": mask.copy(),
            "source_valid_mask": mask.copy(), "placement_mask": placement,
            "render_mask": placement.copy(), "cell_indices": np.argwhere(mask).astype(np.int32),
            "row_offset": r0, "col_offset": c0, "samples_per_cell": selected_k,
            "cell_shape": list(mask.shape), "geometry_interpolation_error_px": float(error_px),
        }

    mers = [np.asarray(m["polyline"], np.float32) for m in chart["meridians"]]
    wefts = [np.asarray(w["polyline"], np.float32) for w in chart["latitudes"]]
    hit = {(h["meridian"], h["latitude"]): h for h in chart["intersections"]}
    k = int(max(4, samples_per_cell))
    mask = np.asarray(chart["cell_mask"], bool)
    cells = np.zeros((*mask.shape, k + 1, k + 1, 2), np.float32)
    cells[~mask] = np.nan
    joint_surface = chart.get("_joint_surface_sampler")
    joint_u = np.asarray(chart.get("_joint_surface_u", []), np.float64)
    joint_v = np.asarray(chart.get("_joint_surface_v", []), np.float64)
    local_samples = np.linspace(0.0, 1.0, k + 1)
    for r, c in zip(*np.where(mask)):
        if callable(joint_surface):
            sample_u = joint_u[c] + local_samples * (joint_u[c + 1] - joint_u[c])
            sample_v = joint_v[r] + local_samples * (joint_v[r + 1] - joint_v[r])
            grid_u, grid_v = np.meshgrid(sample_u, sample_v)
            cells[r, c] = joint_surface(grid_u, grid_v)
            continue
        h00, h10, h11, h01 = hit[(c, r)], hit[(c + 1, r)], hit[(c + 1, r + 1)], hit[(c, r + 1)]
        top = _between(wefts[r], h00["s_weft"], h10["s_weft"], k + 1)
        bottom = _between(wefts[r + 1], h01["s_weft"], h11["s_weft"], k + 1)
        left = _between(mers[c], h00["s_mer"], h01["s_mer"], k + 1)
        right = _between(mers[c + 1], h10["s_mer"], h11["s_mer"], k + 1)
        p00, p10, p11, p01 = top[0], top[-1], bottom[-1], bottom[0]
        for iv, v in enumerate(np.linspace(0.0, 1.0, k + 1)):
            for iu, u in enumerate(np.linspace(0.0, 1.0, k + 1)):
                val = (1-v)*top[iu] + v*bottom[iu] + (1-u)*left[iv] + u*right[iv]
                bil = (1-u)*(1-v)*p00 + u*(1-v)*p10 + u*v*p11 + (1-u)*v*p01
                cells[r, c, iv, iu] = val - bil
    primary = chart["components"][0]["cells"]
    primary_rows = [cell[0] for cell in primary]
    primary_cols = [cell[1] for cell in primary]
    r0, r1, c0, c1 = min(primary_rows), max(primary_rows) + 1, min(primary_cols), max(primary_cols) + 1
    placement = np.zeros((r1 - r0, c1 - c0), bool)
    for r, c in primary:
        placement[r - r0, c - c0] = True
    return {"schema_version": 5, "cells": cells, "valid_mask": mask.copy(), "source_valid_mask": mask.copy(), "placement_mask": placement, "render_mask": placement.copy(), "cell_indices": np.argwhere(mask).astype(np.int32), "row_offset": r0, "col_offset": c0, "samples_per_cell": k, "cell_shape": list(mask.shape)}


def render_grid_overlay(rgb: np.ndarray, extracted: dict[str, Any], chart: dict[str, Any]) -> np.ndarray:
    out = faded_source(rgb)
    for fam, color in (("meridian", (0, 225, 245)), ("latitude", (255, 30, 220))):
        for rec in extracted["tracks"].get(fam, []):
            poly = np.asarray(rec["polyline"], np.float32).reshape(-1, 2)
            confidence = rec.get("point_confidence", [1.0] * len(poly))
            bins = rec.get("scan_bins", [])
            gaps = {tuple(map(int, pair)) for pair in rec.get("inferred_gaps", [])}
            for i, (a, b) in enumerate(zip(poly[:-1], poly[1:])):
                pa, pb = np.round(a).astype(int), np.round(b).astype(int)
                inferred_gap = len(bins) == len(poly) and (int(bins[i]), int(bins[i + 1])) in gaps
                weak_evidence = len(confidence) == len(poly) and min(float(confidence[i]), float(confidence[i + 1])) < 0.99
                segment_color = (0, 145, 255) if inferred_gap or weak_evidence else color
                if inferred_gap:
                    length = float(np.linalg.norm(pb - pa))
                    for t in np.arange(0.0, 1.0, 6.0 / max(length, 1.0)):
                        p = np.round(pa + t * (pb - pa)).astype(int)
                        cv2.circle(out, tuple(p), 1, segment_color, -1, cv2.LINE_AA)
                else:
                    cv2.line(out, tuple(pa), tuple(pb), segment_color, 1, cv2.LINE_AA)
    if chart.get("status") == "validated":
        hit = {(h["meridian"], h["latitude"]): h for h in chart["intersections"]}
        overlay = out.copy()
        for rec in chart.get("cell_status", []):
            r, c = rec["row"], rec["col"]
            keys = ((c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1))
            present = [hit[k]["xy"] for k in keys if k in hit]
            if rec["ok"] and len(present) == 4:
                poly = np.round(np.asarray(present)).astype(np.int32)
                cv2.fillConvexPoly(overlay, poly, (40, 190, 110), cv2.LINE_AA)
                if any(rec.get("inferred_nodes", [])):
                    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
                        length = float(np.linalg.norm(b - a))
                        for t in np.arange(0.0, 1.0, 7.0 / max(length, 1.0)):
                            p = np.round(a + t * (b - a)).astype(int)
                            cv2.circle(out, tuple(p), 1, (0, 145, 255), -1, cv2.LINE_AA)
                else:
                    cv2.polylines(out, [poly.reshape(-1, 1, 2)], True, (20, 150, 70), 1, cv2.LINE_AA)
            elif present:
                center = tuple(np.round(np.mean(present, axis=0)).astype(int))
                cv2.drawMarker(out, center, (0, 130, 255), cv2.MARKER_TILTED_CROSS, 7, 1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.13, out, 0.87, 0)
        for h in chart["intersections"]:
            color = (0, 145, 255) if h.get("state") == "inferred" else (30, 40, 255)
            cv2.circle(out, tuple(np.round(h["xy"]).astype(int)), 3 if h.get("state") == "inferred" else 2, color, -1, cv2.LINE_AA)
    return out
