from __future__ import annotations

import io
import hashlib
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from aiohttp import web
from PIL import Image

from . import runtime
from .alignment import height_center_transform, transform_dense


def _scene_or_404(scene_id: str, node_id: str | None) -> dict[str, Any]:
    scene = runtime.scene_by_id(scene_id, node_id)
    if scene is None:
        raise web.HTTPNotFound(text="smartlabeler_scene_not_found")
    return scene


def _url(scene_id: str, asset: str, node_id: str) -> str:
    suffix = "" if asset == "" else f"/{asset}"
    return f"/smartlabeler/v1/scene/{scene_id}{suffix}?node_id={node_id}"


def _package_source_fingerprint() -> str:
    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    included = {".py", ".js", ".json"}
    for path in sorted(package_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in included:
            continue
        if "__pycache__" in path.parts or path.name == "FILE_MANIFEST.json":
            continue
        relative = path.relative_to(package_root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _scene_dense_for_preview(scene: dict[str, Any], original: np.ndarray, dense: dict[str, Any]) -> dict[str, Any]:
    alignment = scene.get("mesh", {}).get("alignment")
    if alignment is None:
        # Compatibility for scenes created before alignment metadata.
        image_size = scene.get("mesh", {}).get("image_size", {})
        alignment = height_center_transform(
            (int(image_size.get("width", original.shape[1])), int(image_size.get("height", original.shape[0]))),
            (original.shape[1], original.shape[0]),
        )
    return transform_dense(dense, alignment)


def register_routes() -> None:
    try:
        from server import PromptServer
        prompt_server = PromptServer.instance
    except Exception:
        return
    if prompt_server is None or getattr(prompt_server, "_smartlabeler_routes_registered", False):
        return
    routes = prompt_server.routes

    @routes.get("/smartlabeler/v1/diagnostics/runtime")
    async def runtime_identity(_request: web.Request) -> web.Response:
        """Read-only identity for the node package loaded by this ComfyUI process."""
        return web.json_response({
            "pid": os.getpid(),
            "python": str(Path(sys.executable).resolve()),
            "node_package": str(Path(__file__).resolve().parent),
            "algorithm_version": runtime.ALGORITHM_VERSION,
            "boundary_preparation_revision": runtime.BOUNDARY_PREPARATION_REVISION,
            "near_line_association_revision": runtime.NEAR_LINE_ASSOCIATION_REVISION,
            "solver_continuation_revision": runtime.SOLVER_CONTINUATION_REVISION,
            "core_fingerprint": runtime._core_fingerprint(),
            "package_source_fingerprint": _package_source_fingerprint(),
        })

    @routes.get("/smartlabeler/v1/scene/latest")
    async def latest_scene(request: web.Request) -> web.Response:
        node_id = request.query.get("node_id", "")
        if not node_id:
            raise web.HTTPBadRequest(text="node_id_required")
        scene = runtime.scene_for_node(node_id)
        if scene is None:
            raise web.HTTPNotFound(text="smartlabeler_scene_not_found")
        return web.json_response({"scene_id": scene["scene_id"], "node_id": node_id})

    @routes.get("/smartlabeler/v1/scene/{scene_id}")
    async def scene_info(request: web.Request) -> web.Response:
        node_id = request.query.get("node_id")
        scene = _scene_or_404(request.match_info["scene_id"], node_id)
        mesh = scene["mesh"]
        return web.json_response({
            "scene_id": scene["scene_id"],
            "node_id": scene["node_id"],
            "image_size": mesh["image_size"],
            "mesh": mesh,
            "original_url": _url(scene["scene_id"], "original", scene["node_id"]),
            "label_url": _url(scene["scene_id"], "label", scene["node_id"]),
            "preview_url": _url(scene["scene_id"], "preview", scene["node_id"]),
            "created_at": scene["created_at"],
            "visual_review": scene.get("visual_review", {"status": "not_required"}),
        })

    async def send_asset(request: web.Request, asset_key: str) -> web.FileResponse:
        scene = _scene_or_404(request.match_info["scene_id"], request.query.get("node_id"))
        asset = Path(scene[asset_key])
        if not asset.is_file():
            raise web.HTTPNotFound(text="smartlabeler_scene_asset_missing")
        return web.FileResponse(asset)

    @routes.get("/smartlabeler/v1/scene/{scene_id}/original")
    async def scene_original(request: web.Request) -> web.FileResponse:
        return await send_asset(request, "original_path")

    @routes.get("/smartlabeler/v1/scene/{scene_id}/label")
    async def scene_label(request: web.Request) -> web.FileResponse:
        return await send_asset(request, "label_path")

    @routes.get("/smartlabeler/v1/scene/{scene_id}/preview")
    async def scene_preview(request: web.Request) -> web.FileResponse:
        return await send_asset(request, "output_path")

    @routes.post("/smartlabeler/v1/scene/{scene_id}/render")
    async def render_scene(request: web.Request) -> web.Response:
        payload = await request.json()
        scene = _scene_or_404(request.match_info["scene_id"], str(payload.get("node_id", "")))
        try:
            center = (float(payload["center_u"]), float(payload["center_v"]))
            size = float(payload["size"])
            margin = float(payload["margin"])
            values = (*center, size, margin)
            if not all(math.isfinite(value) for value in values):
                raise ValueError("non_finite_placement")
            if not (0 <= center[0] <= 1 and 0 <= center[1] <= 1 and 0.1 <= size <= 1.5 and 0 <= margin <= 0.3):
                raise ValueError("placement_out_of_range")
            original = np.asarray(Image.open(scene["original_path"]).convert("RGB"))
            label = np.asarray(Image.open(scene["label_path"]).convert("RGBA"))
            dense = runtime._load_dense(Path(scene["cache_dir"]) / "dense_surface.npz")
            dense = _scene_dense_for_preview(scene, original, dense)
            output, _diagnostic = runtime.render_output(
                original, label, dense, center_uv=center, size=size, margin=margin,
            )
            stream = io.BytesIO()
            Image.fromarray(output, "RGB").save(stream, format="PNG")
            return web.Response(body=stream.getvalue(), content_type="image/png", headers={"Cache-Control": "no-store"})
        except (KeyError, TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=f"preview_render_failed:{exc}") from exc
        except Exception as exc:
            raise web.HTTPInternalServerError(text=f"preview_render_failed:{exc}") from exc

    @routes.post("/smartlabeler/v1/scene/{scene_id}/dispose")
    async def dispose_scene(request: web.Request) -> web.Response:
        node_id = request.query.get("node_id", "")
        if not node_id:
            raise web.HTTPBadRequest(text="node_id_required")
        removed = runtime.dispose_scene(request.match_info["scene_id"], node_id)
        return web.json_response({"disposed": removed})

    prompt_server._smartlabeler_routes_registered = True

