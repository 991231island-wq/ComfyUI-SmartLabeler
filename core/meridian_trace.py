from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree


def _ridge_map(
    paint: np.ndarray,
    percentile: float = 74.0,
    min_component_area: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    blurred = gaussian_filter(paint.astype(np.float32), sigma=0.85)
    iy, ix = np.gradient(blurred)
    iyy, iyx = np.gradient(iy)
    ixy, ixx = np.gradient(ix)
    root = np.sqrt((ixx - iyy) ** 2 + 4.0 * ixy * ixy)
    lam_min = 0.5 * (ixx + iyy - root)
    strength = np.maximum(-lam_min, 0.0).astype(np.float32)
    vx, vy = ixy, lam_min - ixx
    norm = np.maximum(np.hypot(vx, vy), 1e-8)
    nx, ny = (vx / norm).astype(np.float32), (vy / norm).astype(np.float32)
    h, w = strength.shape
    yy, xx = np.mgrid[0:h, 0:w]
    x1 = np.clip(np.rint(xx + nx).astype(np.int32), 0, w - 1)
    y1 = np.clip(np.rint(yy + ny).astype(np.int32), 0, h - 1)
    x2 = np.clip(np.rint(xx - nx).astype(np.int32), 0, w - 1)
    y2 = np.clip(np.rint(yy - ny).astype(np.int32), 0, h - 1)
    nms = (strength >= strength[y1, x1]) & (strength >= strength[y2, x2])
    denom = ixx * nx * nx + 2.0 * ixy * nx * ny + iyy * ny * ny
    denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
    offset = -(ix * nx + iy * ny) / denom
    ridge = nms & (np.abs(offset) <= 0.55)
    values = strength[ridge & (strength > 1e-6)]
    threshold = float(np.percentile(values, percentile)) if values.size else 1.0
    binary = (ridge & (strength >= threshold)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(1, int(min_component_area))
    binary = keep[labels].astype(np.uint8)
    return binary, strength, nx, ny


def _claim(used: np.ndarray, owner: np.ndarray, nx: np.ndarray, ny: np.ndarray, x: int, y: int, track_id: int) -> None:
    used[y, x] = 1
    owner[y, x] = track_id


def _tangent(nx: np.ndarray, ny: np.ndarray, x: int, y: int, binary: np.ndarray) -> tuple[float, float]:
    tx, ty = -float(ny[y, x]), float(nx[y, x])
    norm = float(np.hypot(tx, ty))
    if norm >= 1e-4:
        return tx / norm, ty / norm
    h, w = binary.shape
    ys, xs = np.where(binary[max(0, y - 4):min(h, y + 5), max(0, x - 4):min(w, x + 5)] > 0)
    if len(xs) >= 4:
        points = np.column_stack([xs, ys]).astype(np.float32)
        points -= points.mean(axis=0, keepdims=True)
        _, vectors = np.linalg.eigh(points.T @ points)
        direction = vectors[:, -1]
        norm = float(np.linalg.norm(direction))
        if norm >= 1e-6:
            return float(direction[0] / norm), float(direction[1] / norm)
    return 1.0, 0.0


def _next_point(
    binary: np.ndarray, paint: np.ndarray, strength: np.ndarray, nx: np.ndarray, ny: np.ndarray,
    used: np.ndarray, x: int, y: int, tx: float, ty: float,
) -> tuple[int, int] | None:
    h, w = binary.shape
    best, best_score = None, 0.50
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if (dx == 0 and dy == 0) or dx * dx + dy * dy > 2.3 * 2.3:
                continue
            x2, y2 = x + dx, y + dy
            if not (0 <= x2 < w and 0 <= y2 < h) or used[y2, x2]:
                continue
            alignment = (dx * tx + dy * ty) / np.hypot(dx, dy)
            if alignment < 0.50 or (binary[y2, x2] == 0 and paint[y2, x2] <= 0.04):
                continue
            score = alignment + (0.40 if binary[y2, x2] else 0.0) + 0.12 * float(strength[y2, x2] / (strength[y, x] + 1e-6))
            if score > best_score:
                best_score, best = score, (x2, y2)
    return best


def _seed_same_stroke(
    x: int, y: int, nx: np.ndarray, ny: np.ndarray, trees: list[cKDTree], paths: list[np.ndarray], width: float,
) -> bool:
    point = np.asarray([float(x), float(y)])
    tx, ty = _tangent(nx, ny, x, y, np.zeros(nx.shape, np.uint8))
    # Width is inflated when two neighboring strokes share one color component;
    # it must not become a radius that suppresses the second ridge.
    threshold = max(1.25, min(2.25, 0.42 * max(width, 1.0)))
    for tree, path in zip(trees, paths):
        distance, index = tree.query(point)
        if float(distance) > threshold:
            continue
        index = int(index)
        lo, hi = max(0, index - 3), min(len(path) - 1, index + 3)
        if hi <= lo:
            return True
        direction = path[hi] - path[lo]
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6 or abs(float(np.dot(direction / norm, [tx, ty]))) >= 0.72:
            return True
    return False


def trace_color_ridges(
    strong_mask: np.ndarray,
    candidate_mask: np.ndarray,
    *,
    paint_score: np.ndarray | None = None,
    ridge_percentile: float = 74.0,
    min_path_points: int = 8,
    min_seed_path_points: int = 28,
) -> dict:
    strong = np.asarray(strong_mask, bool)
    candidate = np.asarray(candidate_mask, bool)
    if paint_score is None:
        paint = np.where(strong, 1.0, np.where(candidate, 0.62, 0.0)).astype(np.float32)
    else:
        paint = np.clip(np.asarray(paint_score, np.float32), 0.0, 1.0)
        if paint.shape != strong.shape:
            raise ValueError("paint_score_shape_mismatch")
    percentile = float(ridge_percentile)
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("ridge_percentile_out_of_range")
    binary, strength, nx, ny = _ridge_map(paint, percentile=percentile, min_component_area=4)
    ys, xs = np.where(binary > 0)
    used = np.zeros(binary.shape, np.uint8)
    owner = np.full(binary.shape, -1, np.int32)
    if not len(xs):
        return {"paths": [], "path_source_ids": [], "binary": binary, "used": used, "owner": owner, "ridge_pixels": 0}

    distance = distance_transform_edt(paint > 0.05)
    order = np.lexsort((xs, ys, -strength[ys, xs]))
    paths: list[np.ndarray] = []
    trees: list[cKDTree] = []
    next_track_id = 0
    raw_source_ids: list[int] = []

    def grow(x: int, y: int, sign: float, track_id: int) -> list[tuple[int, int]]:
        points = []
        tx, ty = _tangent(nx, ny, x, y, binary)
        tx, ty = sign * tx, sign * ty
        px, py = float(x), float(y)
        for _ in range(20000):
            next_xy = _next_point(binary, paint, strength, nx, ny, used, x, y, tx, ty)
            if next_xy is None:
                break
            x, y = next_xy
            _claim(used, owner, nx, ny, x, y, track_id)
            points.append((x, y))
            tx, ty = _tangent(nx, ny, x, y, binary)
            vx, vy = float(x) - px, float(y) - py
            if tx * vx + ty * vy < 0:
                tx, ty = -tx, -ty
            px, py = float(x), float(y)
        return points

    raw_paths = []
    for index in order:
        x, y = int(xs[index]), int(ys[index])
        if used[y, x]:
            continue
        local_width = 2.0 * float(distance[y, x]) + 1.0
        if _seed_same_stroke(x, y, nx, ny, trees, paths, local_width):
            used[y, x] = 1
            continue
        track_id = next_track_id
        next_track_id += 1
        _claim(used, owner, nx, ny, x, y, track_id)
        forward = grow(x, y, 1.0, track_id)
        backward = grow(x, y, -1.0, track_id)
        points = np.asarray(list(reversed(backward)) + [(x, y)] + forward, np.float32)
        if len(points) < max(2, int(min_path_points)):
            continue
        raw_paths.append(points)
        raw_source_ids.append(track_id)
        if len(points) >= max(2, int(min_seed_path_points)):
            path = points.astype(np.float64)
            paths.append(path)
            trees.append(cKDTree(path))
            path_pixels = np.rint(points).astype(np.int32)
            path_pixels[:, 0] = np.clip(path_pixels[:, 0], 0, paint.shape[1] - 1)
            path_pixels[:, 1] = np.clip(path_pixels[:, 1], 0, paint.shape[0] - 1)
            local_width = float(np.median(2.0 * distance[path_pixels[:, 1], path_pixels[:, 0]] + 1.0))
            polyline = path_pixels.reshape(-1, 1, 2)
            cv2.polylines(used, [polyline], False, 1, thickness=max(1, int(round(0.9 * local_width))))

    return {"paths": raw_paths, "path_source_ids": raw_source_ids, "binary": binary, "used": used, "owner": owner, "ridge_pixels": int(binary.sum()), "paint_pixels": int(np.count_nonzero(paint))}
