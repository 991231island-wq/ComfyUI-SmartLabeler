# ComfyUI SmartLabeler

[简体中文](README.zh-CN.md) · **0.1.0 experimental test release**

Place a label on a bottle using a clean product image and a corresponding cyan/magenta grid image. Adjust the label directly inside the ComfyUI node, then confirm to produce a composite and an aligned transparent label layer.

## Features

- One `SmartLabelerApply` node with an embedded preview: drag the label to move it and scroll over its content to resize it. Scroll outside the label to zoom the ComfyUI canvas.
- Three visible controls: horizontal position, vertical position and label size. Changes remain drafts until **Confirm and update output**.
- English and Simplified Chinese follow the ComfyUI language setting.
- Grid extraction and fitting run at the grid image resolution. The mesh is scaled to the original image height and horizontally centered; a high-resolution original does not trigger high-resolution refitting.
- Separate RGB composite and same-canvas RGBA label layer outputs. Connect each to a Save Image node to save PNGs.

## Compatibility

The recorded validation target is Windows x64, Python 3.12, ComfyUI v0.42.0 (commit `355cd6b14c92c19ac3188fe528e47a3f21ef5178`) and frontend 1.55.18. Other operating systems and ComfyUI versions have not been verified. This is an experimental release, not a promise that arbitrary grid images will build successfully.

## Install

In your ComfyUI `custom_nodes` directory:

```sh
git clone https://github.com/991231island-wq/ComfyUI-SmartLabeler.git comfyui_smartlabeler
```

Use **the Python executable that runs your ComfyUI** to install the node requirements:

```sh
<ComfyUI-Python> -m pip install -r custom_nodes/comfyui_smartlabeler/requirements.txt
```

For a Windows portable install, run its bundled Python from the portable root:

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\comfyui_smartlabeler\requirements.txt
```

For ZIP installation, extract the repository and rename the node folder to `comfyui_smartlabeler` under `custom_nodes`. Ensure `__init__.py`, `node.py`, `core` and `web` sit directly in that folder, without an extra nested directory. Restart ComfyUI and refresh the browser. Do not install a second copy alongside an existing SmartLabeler node.

## Inputs and example workflow

Open [examples/workflow.json](examples/workflow.json), then select your own files in its three Load Image nodes:

| Input | Content |
| --- | --- |
| `original_image` | Clean product photograph |
| `grid_image` | Corresponding image with cyan meridians and magenta latitudes |
| `label_image` | Flat label artwork; RGB or transparent PNG |
| `label_mask` (optional) | Connect Load Image MASK for transparent labels; alpha = 1 − mask |

The example is a wiring template: its `original.png`, `grid.png` and `label.png` are placeholders. No user-uploaded or training images are distributed. Choose all three files before running.

The node does not generate grid annotations. Both images must depict the same product and compatible framing. Automatic height alignment does not estimate registration, correct a different bottle shape, or recover cropping by a previous generation step. Equal dimensions do not prove alignment.

Run once to build geometry and load the scene. Drag, scroll, or adjust sliders; **Cancel** restores the last confirmed placement. **Reset** restores the default position and size. Confirm to update the workflow and both outputs. Replacing labels and changing placement reuse matching geometry; draft interaction does not enqueue fitting.

The mouse-wheel shrink floor is 0.40; the size slider still supports 0.1–1.5. The legacy `margin` parameter is retained internally for old workflows; new nodes use zero inset and show only three controls.

## Outputs

| Index | Name | Data |
| --- | --- | --- |
| 0 | `image` | RGB composite, original image dimensions |
| 1 | `label_layer` | RGBA warped label on a transparent canvas of the same dimensions |

The layer includes the renderer's existing 0.92 opacity and visibility clipping. Overlay it directly onto the same original without further scaling. The node shows one interactive preview; downstream Save Image nodes can display their saved outputs.

## Algorithm and validation

The algorithm is bundled in `core/`; `node.py`, `runtime.py`, `alignment.py`, `server_ext.py` and `web/` adapt it to ComfyUI. There is no separate algorithm service or model download.

This snapshot includes `near-line-association-v4`, `cold-start-v1`, `active-set-resume-v1` and `height-center-v1`. Geometry and source fingerprints keep incompatible cache entries separate. See [validation and known limitations](docs/VALIDATION.md) for the scope of recorded checks.

First-time geometry can be expensive: Stage 4 preparation and solving share the existing 180-second / eight-call budget. A matching geometry cache avoids refitting, but rendering and saving larger originals still require more time and memory. Batch inputs are not supported.

## Troubleshooting and removal

A failed build reports its actual stage; it does not silently substitute another image's mesh. If the scene is unavailable after a service restart, execute the workflow to recreate it. If a frontend update appears stale, refresh the browser.

To uninstall, stop ComfyUI and remove only `custom_nodes/comfyui_smartlabeler`. Shared dependencies, input images, workflows and outputs are not removed. Node cache is stored under ComfyUI's configured temporary directory, or `SMARTLABELER_CACHE_DIR` if configured.

## Rights and dependencies

No project open-source license has been selected for this initial source publication; no additional reuse license is granted here. Third-party packages retain their respective licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
