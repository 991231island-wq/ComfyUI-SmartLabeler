from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from . import runtime
from .alignment import ALIGNMENT_REVISION, height_center_transform, transform_dense
from .core.mesh import build_display_mesh


def _tensor_image(value: torch.Tensor, name: str) -> tuple[np.ndarray, np.ndarray | None]:
    if not isinstance(value, torch.Tensor) or value.ndim != 4 or value.shape[0] != 1:
        raise ValueError(f"{name}:single_image_batch_required")
    data = value.detach().to(device="cpu", dtype=torch.float32).numpy()[0]
    if data.ndim != 3 or data.shape[2] not in (3, 4):
        raise ValueError(f"{name}:expected_rgb_or_rgba_image")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{name}:non_finite_pixels")
    alpha = data[:, :, 3] if data.shape[2] == 4 else None
    rgb = np.clip(data[:, :, :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if alpha is not None:
        alpha = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return rgb, alpha


def _label_rgba(label_image: torch.Tensor, label_mask: torch.Tensor | None) -> np.ndarray:
    rgb, image_alpha = _tensor_image(label_image, "label_image")
    height, width = rgb.shape[:2]
    if label_mask is None:
        alpha = image_alpha if image_alpha is not None else np.full((height, width), 255, np.uint8)
        return np.dstack((rgb, alpha))
    if not isinstance(label_mask, torch.Tensor):
        raise ValueError("label_mask:expected_mask_tensor")
    mask = label_mask.detach().to(device="cpu", dtype=torch.float32).numpy()
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError("label_mask:expected_single_mask")
    if not np.all(np.isfinite(mask)):
        raise ValueError("label_mask:non_finite_pixels")
    mask = np.clip(mask, 0.0, 1.0)
    # Comfy Load Image emits an all-zero default mask for opaque images, sometimes at 64x64.
    if float(np.max(mask, initial=0.0)) <= 1e-7:
        mask_alpha = np.full((height, width), 255, np.uint8)
    else:
        if mask.shape != (height, width):
            raise ValueError("label_mask:dimensions_must_match_label")
        mask_alpha = np.clip((1.0 - mask) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if image_alpha is not None:
        mask_alpha = ((image_alpha.astype(np.uint16) * mask_alpha.astype(np.uint16) + 127) // 255).astype(np.uint8)
    return np.dstack((rgb, mask_alpha))


class SmartLabelerApply:
    CATEGORY = "image/SmartLabeler"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "label_layer")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "grid_image": ("IMAGE",),
                "label_image": ("IMAGE",),
                "center_u": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001}),
                "center_v": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001}),
                "size": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 1.5, "step": 0.001}),
                "margin": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.3, "step": 0.005}),
            },
            "optional": {"label_mask": ("MASK",)},
            "hidden": {"node_id": "UNIQUE_ID"},
        }

    def apply(
        self,
        original_image: torch.Tensor,
        grid_image: torch.Tensor,
        label_image: torch.Tensor,
        center_u: float,
        center_v: float,
        size: float,
        margin: float,
        label_mask: torch.Tensor | None = None,
        node_id: str | int | None = None,
    ):
        owner = str(node_id or uuid.uuid4().hex)
        generation = runtime.begin_node_run(owner)
        original_rgb, _ = _tensor_image(original_image, "original_image")
        grid_rgb, _ = _tensor_image(grid_image, "grid_image")
        label_rgba = _label_rgba(label_image, label_mask)
        center = (float(center_u), float(center_v))
        size_value, margin_value = float(size), float(margin)
        if not all(math.isfinite(value) for value in (*center, size_value, margin_value)):
            raise ValueError("stage0_input_validation:placement_values_must_be_finite")
        if not (0.0 <= center[0] <= 1.0 and 0.0 <= center[1] <= 1.0):
            raise ValueError("stage0_input_validation:center_out_of_range")
        if not (0.1 <= size_value <= 1.5 and 0.0 <= margin_value <= 0.3):
            raise ValueError("stage0_input_validation:size_or_margin_out_of_range")

        try:
            cache_dir, dense, summary, cache_hit = runtime.geometry_for(grid_rgb)
        except Exception as exc:
            raise RuntimeError(f"geometry_build_failed:{exc}") from exc
        alignment = height_center_transform(
            (grid_rgb.shape[1], grid_rgb.shape[0]),
            (original_rgb.shape[1], original_rgb.shape[0]),
        )
        scene_dense = transform_dense(dense, alignment)
        try:
            output, render_diag, label_layer = runtime.render_output_with_layer(
                original_rgb, label_rgba, scene_dense,
                center_uv=center, size=size_value, margin=margin_value,
            )
        except Exception as exc:
            raise RuntimeError(f"label_render_failed:{exc}") from exc

        import folder_paths
        preview_root = Path(folder_paths.get_temp_directory()) / "smartlabeler"
        preview_root.mkdir(parents=True, exist_ok=True)
        preview_name = f"{uuid.uuid4().hex}.png"
        preview_path = preview_root / preview_name
        Image.fromarray(output, "RGB").save(preview_path)
        try:
            if alignment["identity"]:
                # Preserve the exact cached mesh on the legacy same-size path.
                mesh_path = cache_dir / "display_mesh.json"
                if mesh_path.is_file():
                    mesh = json.loads(mesh_path.read_text(encoding="utf-8"))
                else:
                    mesh = build_display_mesh(scene_dense, cache_dir.name, original_rgb.shape[1], original_rgb.shape[0])
            else:
                # Build this scene mesh in output-image pixels, without writing
                # it over the shared source-grid cache mesh.
                mesh = build_display_mesh(scene_dense, cache_dir.name, original_rgb.shape[1], original_rgb.shape[0])
            mesh["alignment"] = alignment
            visual_review = summary.get("algorithm_route", {}).get("manual_visual_acceptance", {"status": "not_required"})
            scene_id = runtime.save_scene(
                owner, generation, cache_dir, original_rgb, label_rgba, mesh, preview_path,
                visual_review=visual_review,
            )
        except Exception as exc:
            preview_path.unlink(missing_ok=True)
            raise RuntimeError(f"interactive_scene_failed:{exc}") from exc

        output_tensor = torch.from_numpy(output.astype(np.float32) / 255.0).unsqueeze(0)
        label_layer_tensor = torch.from_numpy(label_layer.astype(np.float32) / 255.0).unsqueeze(0)
        ui = {
            "smartlabeler_scene_id": [scene_id],
            "smartlabeler_node_id": [owner],
            "geometry_cache_hit": [bool(cache_hit)],
            "geometry_revision": ["coherent-surface-v2"],
            "grid_alignment_revision": [ALIGNMENT_REVISION],
            "mapping_mode": ["circumferential-grid-v1"],
            "bottom_boundary_policy": ["mesh-boundary-v1"],
            "preview_center_uv": [list(center)],
            "preview_size": [size_value],
            "preview_margin": [margin_value],
            "render_diagnostic": [render_diag],
            "fit_timings": [summary.get("timings", {})],
            "manual_visual_acceptance": [visual_review],
        }
        return {"ui": ui, "result": (output_tensor, label_layer_tensor)}


NODE_CLASS_MAPPINGS = {"SmartLabelerApply": SmartLabelerApply}
NODE_DISPLAY_NAME_MAPPINGS = {"SmartLabelerApply": "SmartLabeler Interactive Labeling"}
