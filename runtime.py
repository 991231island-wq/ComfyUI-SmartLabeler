from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .core.mesh import build_display_mesh
from .core.pipeline import run_pipeline
from .core.extract import NEAR_LINE_ASSOCIATION_REVISION
from .core.joint_spline import SOLVER_CONTINUATION_REVISION
from .core.preview import (
    MAPPING_CIRCUMFERENTIAL,
    render_label,
    resolve_bottom_boundary_policy,
    visual_wrap_boundary,
)


ALGORITHM_VERSION = "smartlabeler-oct15-comfyui-near-line-v4-boundary-preparation-v1"
BOUNDARY_PREPARATION_REVISION = "cold-start-v1"
GEOMETRY_CONFIG = {
    "algorithm_route": "surface",
    "geometry_mode": "joint-spline-v2",
    "experimental_revision": "coherent-surface-v2",
    "stage3": "whole-line-trend-v6+corner-aware-handoff-v1",
    "stage4": "coherent-surface-v2",
    "boundary_preparation_revision": BOUNDARY_PREPARATION_REVISION,
    "mapping_mode": MAPPING_CIRCUMFERENTIAL,
    "placement_mode": "visual-wrap",
    "bottom_boundary_policy": "mesh-boundary-v1",
    "build_only": True,
    "allow_review_candidate_for_output": True,
    "association_revision": NEAR_LINE_ASSOCIATION_REVISION,
    "solver_continuation_revision": SOLVER_CONTINUATION_REVISION,
}

_registry_lock = threading.RLock()
_cache_locks: dict[str, threading.RLock] = defaultdict(threading.RLock)
_scenes: dict[str, dict[str, Any]] = {}
_latest_by_node: dict[str, str] = {}
_generation_by_node: dict[str, int] = defaultdict(int)
_run_counts: dict[str, int] = defaultdict(int)
_fit_counts: dict[str, int] = defaultdict(int)


def _core_fingerprint() -> str:
    digest = hashlib.sha256()
    core_dir = Path(__file__).resolve().parent / "core"
    for path in sorted(core_dir.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    runtime_path = Path(__file__).resolve()
    digest.update(runtime_path.name.encode("utf-8"))
    digest.update(runtime_path.read_bytes())
    return digest.hexdigest()


def _cache_root() -> Path:
    override = os.environ.get("SMARTLABELER_CACHE_DIR")
    if override:
        root = Path(override)
    else:
        import folder_paths
        root = Path(folder_paths.get_temp_directory()) / "smartlabeler"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _hash_image(image: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode("ascii"))
    digest.update(image.tobytes(order="C"))
    return digest.hexdigest()


def _load_dense(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as stored:
        dense = {name: stored[name] for name in stored.files}
    dense["schema_version"] = int(np.asarray(dense.get("schema_version", [11])).reshape(-1)[0])
    if resolve_bottom_boundary_policy(dense) != "mesh-boundary-v1":
        raise ValueError("cached_geometry_bottom_boundary_policy_mismatch")
    return dense


def geometry_for(grid_rgb: np.ndarray) -> tuple[Path, dict[str, Any], dict[str, Any], bool]:
    source_hash = _hash_image(grid_rgb)
    core_hash = _core_fingerprint()
    key_payload = {"source": source_hash, "core": core_hash, "config": GEOMETRY_CONFIG}
    cache_key = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()
    cache_dir = _cache_root() / "geometry" / cache_key
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    with _cache_locks[cache_key]:
        meta_path = cache_dir / "cache.json"
        dense_path = cache_dir / "dense_surface.npz"
        summary_path = cache_dir / "run.json"
        mesh_path = cache_dir / "display_mesh.json"
        if cache_dir.is_dir() and meta_path.is_file() and dense_path.is_file() and summary_path.is_file():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if (metadata.get("algorithm_version") == ALGORITHM_VERSION
                    and metadata.get("source_sha256") == source_hash and metadata.get("core_sha256") == core_hash
                    and metadata.get("config") == GEOMETRY_CONFIG):
                dense = _load_dense(dense_path)
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if not mesh_path.is_file():
                    mesh = build_display_mesh(dense, cache_key, grid_rgb.shape[1], grid_rgb.shape[0])
                    temporary_mesh = mesh_path.with_name(f"display_mesh.{uuid.uuid4().hex}.tmp")
                    temporary_mesh.write_text(json.dumps(mesh, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                    os.replace(temporary_mesh, mesh_path)
                return cache_dir, dense, summary, True
            raise ValueError("geometry_cache_identity_mismatch")
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)

        stage = Path(tempfile.mkdtemp(prefix=f"{cache_key[:12]}_", dir=str(cache_dir.parent)))
        try:
            grid_path = stage / "grid.png"
            Image.fromarray(grid_rgb, "RGB").save(grid_path)
            started = time.perf_counter()
            summary = run_pipeline(
                grid_path, grid_path, stage / "pipeline_output",
                margin=0.04, size=0.35,
                algorithm_route="surface",
                geometry_mode="joint-spline-v2",
                mapping_mode=MAPPING_CIRCUMFERENTIAL,
                placement_mode="visual-wrap",
                experimental_revision="coherent-surface-v2",
                build_only=True,
                allow_review_candidate_for_output=True,
                association_revision=NEAR_LINE_ASSOCIATION_REVISION,
            )
            fit_elapsed = time.perf_counter() - started
            run_dir = stage / "pipeline_output"
            dense_path_stage = run_dir / "dense_surface.npz"
            if summary.get("status") != "success" or not dense_path_stage.is_file():
                route = summary.get("algorithm_route") or {}
                surface_diag = route.get("surface") or {}
                detail = surface_diag.get("reason") or route.get("reason") or summary.get("reason") or "geometry_build_failed"
                stage_name = surface_diag.get("failure_stage") or route.get("failure_stage") or "surface_pipeline"
                if not surface_diag.get("reason"):
                    dense_diag = route.get("dense") or {}
                    detail = dense_diag.get("reason") or route.get("preview", {}).get("reason") or detail
                (stage / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
                (stage / "failure.json").write_text(json.dumps({
                    "status": "failed",
                    "failure_stage": stage_name,
                    "reason": detail,
                    "source_sha256": source_hash,
                    "core_sha256": core_hash,
                    "config": GEOMETRY_CONFIG,
                    "first_failure_details": surface_diag.get("failure_details", {}),
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                raise RuntimeError(f"{stage_name}:{detail}")
            dense = _load_dense(dense_path_stage)
            mesh = build_display_mesh(dense, cache_key, grid_rgb.shape[1], grid_rgb.shape[0])
            shutil.copy2(dense_path_stage, stage / "dense_surface.npz")
            (stage / "run.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
            (stage / "display_mesh.json").write_text(json.dumps(mesh, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            metadata = {
                "algorithm_version": ALGORITHM_VERSION,
                "source_sha256": source_hash,
                "core_sha256": core_hash,
                "config": GEOMETRY_CONFIG,
                "fit_s": fit_elapsed,
                "status": "success",
            }
            (stage / "cache.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                os.replace(stage, cache_dir)
            except FileExistsError:
                shutil.rmtree(stage, ignore_errors=True)
                metadata = json.loads((cache_dir / "cache.json").read_text(encoding="utf-8"))
                if metadata.get("source_sha256") != source_hash or metadata.get("core_sha256") != core_hash:
                    raise ValueError("geometry_cache_identity_mismatch")
                dense = _load_dense(cache_dir / "dense_surface.npz")
                summary = json.loads((cache_dir / "run.json").read_text(encoding="utf-8"))
                return cache_dir, dense, summary, True
            _fit_counts[cache_key] += 1
            return cache_dir, dense, summary, False
        except Exception as exc:
            if stage.exists():
                failure_root = _cache_root() / "failures"
                failure_root.mkdir(parents=True, exist_ok=True)
                failure_dir = failure_root / f"{cache_key[:16]}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
                failure_record = {
                    "status": "failed",
                    "error": str(exc),
                    "source_sha256": source_hash,
                    "core_sha256": core_hash,
                    "config": GEOMETRY_CONFIG,
                }
                try:
                    (stage / "failure.json").write_text(json.dumps(failure_record, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(stage, failure_dir)
                except OSError:
                    failure_dir = stage
                raise RuntimeError(f"{exc}; diagnostics_preserved={failure_dir}") from exc
            raise


def render_output(
    original_rgb: np.ndarray,
    label_rgba: np.ndarray,
    dense: dict[str, Any],
    *,
    center_uv: tuple[float, float],
    size: float,
    margin: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    output, diagnostic, _label_layer = render_output_with_layer(
        original_rgb, label_rgba, dense,
        center_uv=center_uv, size=size, margin=margin,
    )
    return output, diagnostic


def render_output_with_layer(
    original_rgb: np.ndarray,
    label_rgba: np.ndarray,
    dense: dict[str, Any],
    *,
    center_uv: tuple[float, float],
    size: float,
    margin: float,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    if resolve_bottom_boundary_policy(dense) != "mesh-boundary-v1":
        raise ValueError("mesh_boundary_v1_required")
    wrap = visual_wrap_boundary(dense)
    if not wrap.get("enabled"):
        raise ValueError(wrap.get("reason") or "mesh_bottom_boundary_unavailable")
    output, diagnostic, label_layer = render_label(
        original_rgb, dense, label_rgba,
        margin=margin, alpha=0.92, center_uv=center_uv, size=size,
        strict_center=True, placement_mode="visual-wrap",
        wrap_bottom_v=float(wrap["bottom_v"]),
        bottom_wrap_enabled=bool(wrap["enabled"]),
        mapping_mode=MAPPING_CIRCUMFERENTIAL,
    )
    if not diagnostic.get("ok"):
        raise ValueError(diagnostic.get("reason") or "label_render_failed")
    return output, diagnostic, label_layer


def begin_node_run(node_id: str) -> int:
    node_id = str(node_id)
    with _registry_lock:
        previous = _latest_by_node.pop(node_id, None)
        if previous:
            _delete_scene_locked(previous)
        _run_counts[node_id] += 1
        _generation_by_node[node_id] += 1
        return _generation_by_node[node_id]


def _delete_scene_locked(scene_id: str) -> None:
    scene = _scenes.pop(str(scene_id), None)
    if scene is None:
        return
    scene_root = Path(scene["original_path"]).parent
    shutil.rmtree(scene_root, ignore_errors=True)
    Path(scene["output_path"]).unlink(missing_ok=True)


def save_scene(
    node_id: str,
    generation: int,
    cache_dir: Path,
    original_rgb: np.ndarray,
    label_rgba: np.ndarray,
    mesh: dict[str, Any],
    output_png: Path,
    visual_review: dict[str, Any] | None = None,
) -> str:
    scene_id = uuid.uuid4().hex
    root = _cache_root() / "scenes" / scene_id
    root.mkdir(parents=True, exist_ok=False)
    original_path, label_path, mesh_path = root / "original.png", root / "label.png", root / "mesh.json"
    Image.fromarray(original_rgb, "RGB").save(original_path)
    Image.fromarray(label_rgba, "RGBA").save(label_path)
    mesh_path.write_text(json.dumps(mesh, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    scene = {
        "scene_id": scene_id,
        "node_id": str(node_id),
        "cache_dir": str(cache_dir),
        "original_path": str(original_path),
        "label_path": str(label_path),
        "mesh_path": str(mesh_path),
        "visual_review": visual_review or {"status": "not_required"},
        "output_path": str(output_png),
        "created_at": time.time(),
        "mesh": mesh,
    }
    (root / "scene.json").write_text(json.dumps({key: value for key, value in scene.items() if key != "mesh"}, indent=2), encoding="utf-8")
    with _registry_lock:
        if _generation_by_node.get(str(node_id)) != generation:
            shutil.rmtree(root, ignore_errors=True)
            raise RuntimeError("stale_node_execution_discarded")
        previous = _latest_by_node.get(str(node_id))
        if previous:
            _delete_scene_locked(previous)
        _scenes[scene_id] = scene
        _latest_by_node[str(node_id)] = scene_id
    return scene_id


def scene_for_node(node_id: str) -> dict[str, Any] | None:
    with _registry_lock:
        scene_id = _latest_by_node.get(str(node_id))
        if not scene_id:
            return None
        return _scenes.get(scene_id)


def scene_by_id(scene_id: str, node_id: str | None = None) -> dict[str, Any] | None:
    with _registry_lock:
        scene = _scenes.get(str(scene_id))
        if scene is None or (node_id is not None and scene.get("node_id") != str(node_id)):
            return None
        if _latest_by_node.get(scene["node_id"]) != scene["scene_id"]:
            return None
        return scene


def dispose_scene(scene_id: str, node_id: str) -> bool:
    with _registry_lock:
        scene = _scenes.get(str(scene_id))
        if scene is None or scene.get("node_id") != str(node_id):
            return False
        if _latest_by_node.get(str(node_id)) == str(scene_id):
            _latest_by_node.pop(str(node_id), None)
        _delete_scene_locked(str(scene_id))
        return True


def runtime_counts() -> dict[str, dict[str, int]]:
    with _registry_lock:
        return {
            node_id: {"runs": int(_run_counts[node_id]), "latest_generation": int(_generation_by_node[node_id])}
            for node_id in _run_counts
        }


def geometry_fit_count() -> int:
    return int(sum(_fit_counts.values()))
