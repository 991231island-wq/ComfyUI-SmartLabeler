# SmartLabeler2 algorithm guide

[简体中文](ALGORITHM.zh-CN.md) · [Project overview](../README.md)

## Purpose and representation

SmartLabeler2 estimates a product's visible surface coordinates from a supplied colored meridian/latitude drawing. It constructs a reusable map from grid coordinates `(u, v)` to image coordinates `(x, y)`, then samples label artwork through the selected mapping. It does not infer grid annotations from a clean photograph, train a neural network, or recover a complete 3D object.

The application has two layers. `core/` contains image processing, geometry and rendering routines. The ComfyUI adapter converts input tensors, manages caches and interactive scenes, maps geometry to the clean original and exposes image outputs.

## Processing stages

1. **Evidence extraction.** `extract.py` separates color families, estimates a dominant direction and scans for supported color intervals. Fine observation records retain their input source and physical interval identity.
2. **Identity association.** Ordered matching and local trajectory history continue curve identities across scans. Mature identities and provisional fragments have different roles. Shared or merged intervals retain ambiguity until independent evidence resolves them; inferred connections are not relabeled as direct pixel observations.
3. **Curve chart and parameters.** `surface.py` estimates whole-line trends and intersections and establishes monotone curve correspondences. Physical positions along a curve and its saved parameters must refer to the same samples; vertex indices alone are not physical arc length.
4. **Joint fitting.** `joint_spline.py` fits one tensor-product B-spline surface. Both line families and their shared intersections are evaluated from that surface. Boundary preparation can refine the knot space before solving; continuation carries compiled constraints and the compatible safe state into the next call. The code checks Jacobian and sampled cell orientation as part of its geometric safeguards.
5. **Dense mesh and checks.** `grid.py`, `mesh.py` and the pipeline sample the chart, store UV and cell identities, and perform the implemented correspondence, completeness, orientation and overlap checks. A numerically safe or accepted mesh still needs visual review.
6. **Artwork mapping and rendering.** `preview.py` provides coordinate mappings, placement and RGBA rendering. The node uses the circumferential mapping, visual wrapping and actual mesh-bottom visibility policy. The rendered layer and RGB composition come from the same render result.

These are the conceptual stages of the active surface route. Source files also retain helper and experimental routes; their presence does not mean the node enables every historical experiment.

## Shared-surface model

The surface is represented by a tensor-product spline, conceptually:

```text
F(u, v) = Σ_i Σ_j C[i,j] B_i(u) B_j(v)
```

`C[i,j]` are two-dimensional pixel control points and `B` are spline basis functions. The data-fitting term measures weighted disagreement with target observations; the configured smoothing term and boundary/evidence conditions control the fitted surface. Actual weights and constraints are defined by the selected code path, not by this explanatory formula.

UV parameters describe positions in the chart, not pixel coordinates and not automatically measured physical millimetres. Joint fitting makes the two curve families share one geometric model rather than producing unrelated line overlays. It does not guarantee that imperfect input evidence will yield the desired visual trend.

## Active node configuration

The authoritative selection is `runtime.GEOMETRY_CONFIG`:

| Setting | Current value |
| --- | --- |
| Route / surface representation | `surface` / `joint-spline-v2` |
| Surface revision | `coherent-surface-v2` |
| Trend / corner handoff markers | `whole-line-trend-v6` / `corner-aware-handoff-v1` |
| Close-line association | `near-line-association-v4` |
| Cold-start boundary preparation | `cold-start-v1` |
| Solver continuation | `active-set-resume-v1` |
| Label mapping / placement | `circumferential-grid-v1` / `visual-wrap` |
| Bottom visibility | `mesh-boundary-v1` |

Geometry cache identity includes the decoded grid pixels, algorithm configuration and source fingerprint. Reusing that geometry when changing the label, placement or original resolution does not rerun the fit. Stage 4 preparation and solving share the existing 180-second / eight-call budget; a cache hit is separate from a cold-run result.

## Direct Python geometry entry point

For developer use, run this from the repository root in an environment with `requirements.txt` installed. Importing `core` directly avoids importing the ComfyUI node adapter:

```python
from core.pipeline import run_pipeline

summary = run_pipeline(
    image_path="grid.png",
    label_path="label.png",
    out_dir="output/geometry",
    algorithm_route="surface",
    geometry_mode="joint-spline-v2",
    experimental_revision="coherent-surface-v2",
    association_revision="near-line-association-v4",
    mapping_mode="circumferential-grid-v1",
    placement_mode="visual-wrap",
    build_only=True,
    allow_review_candidate_for_output=True,
)
print(summary.get("status"))
```

This example builds geometry. `label_path` remains a required argument in the function signature; the `build_only` surface path skips label rendering. Inspect the returned status and diagnostics before consuming outputs. Successful builds save `dense_surface.npz` and pipeline records in the output directory. This is a developer API example, not a separately packaged CLI or a second graphical application.

For clean-original composition and interactive placement, use the ComfyUI workflow; the adapter already performs the image alignment and consistent RGB/RGBA output handling. Lower-level rendering functions are in `core/preview.py`.

## Different image sizes

For grid dimensions `Wg × Hg` and original dimensions `Wo × Ho`, `alignment.py` uses:

```text
s  = Ho / Hg
dx = (Wo - s * Wg) / 2
x' = s * x + dx
y' = s * y
```

Geometry is built at grid resolution, then transformed for the scene; the source Dense cache stays in grid coordinates. Positive uniform scaling preserves the parameter identities. This alignment cannot repair a different crop, shifted bottle or different silhouette. Rendering is clipped to the original image canvas.

## Output and acceptance

The node returns an RGB composite and an RGBA label layer at the original image dimensions. Transparency, anti-aliasing, wrap visibility and the existing 0.92 label opacity are carried by the same render. No extra repositioning is needed when overlaying the layer on its original.

Input correspondence, geometric safety, numerical convergence and final appearance are distinct checks. Corner bulges, local waves or ambiguous observations can remain. See [validation and known limitations](VALIDATION.md). Historical test success on specified images is not a guarantee for unseen inputs or new ComfyUI versions.
