# GameSplat

GameSplat studies texture refinement for repeated planar materials in Gaussian splats.
It takes an already calibrated COLMAP/Nerfstudio dataset, trains a fixed-pose
Splatfacto initialization, finds repeated texture regions on reconstructed planes,
and jointly optimizes a shared Gaussian template.

```text
calibrated images + poses -> Splatfacto initialization -> periodic-material discovery -> shared-template refinement
```

## Setup

Use Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The input directory may be a Nerfstudio-compatible `transforms.json` export or a
native COLMAP layout with `images/` and `sparse/0/` calibration files. Camera poses
are held fixed. Native COLMAP text models are converted into the training metadata
and sparse initialization files without rerunning reconstruction.

## Run

Train and refine in one workflow:

```bash
gamesplat run --dataset data/scene --run-dir runs/scene-texture --config configs/default.yaml
```

For an existing Splatfacto run:

```bash
gamesplat texture --run-dir runs/scene-baseline --config configs/default.yaml
```

`train`, `texture`, `evaluate`, `render`, and `export` are also available as
individual commands. `evaluate`, `render`, and `export` use the texture result
by default; add `--baseline` to inspect the fixed-pose initialization.

The refinement stage writes its derived PLY to `RUN/texture/METHOD/splat.ply`,
then evaluates the baseline and every fitted method on the held-out validation
split. When the evidence does not certify a repeated material, `on_no_match: skip`
writes the unaltered baseline PLY and records the reason.

## Texture refinement

Texture discovery rectifies dominant planes from the calibrated sparse point cloud,
constructs atlases from sampled training views, and retrieves a bounded shortlist
of visually similar periodic patches. The observation audit checks both patches
across all training views to establish donor direction and verify the texture.
By default the donor must have at least 1.5× the receiver's sampling resolution.
Set `texture.proposal_priority: texture_error` to prioritize similar patches with
a large difference in high-frequency reconstruction error on the training atlas.
`recoverable_error` ranks pairs by how well the aligned donor predicts the
receiver's high-frequency rendering residual.
Only the highest-ranked `ownership_candidates` proceed to the rasterizer-gradient
ownership check. Template fits share Gaussian template
geometry and base appearance across a donor/receiver pair while retaining bounded
per-instance appearance and pose adjustments. All fitting uses training views.

### Inputs and outputs

The source run records the calibrated dataset and Splatfacto checkpoint. The source
checkpoint is read-only. Each refinement produces:

- `baseline.ply`: an exact export of the source Gaussian parameters.
- `periodic/discovery`: periodic material proposals from the rectified atlases.
- `periodic/observations` and `periodic/ownership`: training-view evidence used to
  select the shared group.
- `periodic/fit`: method PLYs and trainable parameters.
- `splat.ply`: the selected texture result.
- `inference`: a Nerfstudio checkpoint containing the selected standard parameters.
- `validation.json`: full-frame and fixed receiving-region PSNR for the baseline
  and every fitted method on held-out validation images.

### Shared-template fitting

The fitter identifies one donor/receiver material pair with independent visible
evidence. It preserves all non-selected background Gaussians. Selected regions are
represented by a common template and rigid instance transforms. The fit optimizes
template geometry, spherical-harmonic appearance, bounded transform updates, and
bounded per-instance lighting terms. `shared_material` shares DC color while each
instance retains higher-order directional appearance.

Methods are configured through `texture.method`:

| Method | Shared parameters |
| --- | --- |
| `independent_template` | No cross-instance sharing. |
| `shared_template` | Geometry and all spherical-harmonic coefficients. |
| `shared_material` | Geometry and DC color; directional appearance remains instance-specific. |
| `shared_color` | DC color only. |
| `donor_basis_self_color` | Donor geometry basis with receiver-specific appearance. |
| `donor_detail_residual` | Frequency-gated donor color correction on the original receiver Gaussians. |
| `donor_projected_fit` | Fit receiver colors to training photographs and the donor texture reprojected through the existing receiver splats. |
| `receiver_color_fit` | Matched color refit using receiver training photographs only. |
| `donor_projected_delta` | Add the color difference between the donor fit and the matched receiver-only fit to the original splat. |
| `donor_native_fit` | Fit colors with footprint-matched guide images at the receiver's training cameras. |
| `receiver_native_fit` | Matched native-view fit with receiver-only evidence. |
| `donor_layout_residual` | Add aligned donor footprints and fit their color and opacity from receiver images. |
| `donor_material_residual` | Initialize the added footprints with exposure-adjusted donor base colors. |
| `shifted_layout_residual` | Fit the same added footprints with their texture phase shifted as a control. |
| `receiver_layout_residual` | Place the same number of added footprints using receiver training residuals. |

`texture.compare_methods` writes additional outputs using the same selected
patches. Template methods share an optimization schedule. The residual method
keeps the original geometry and calibrates the color correction on training crops.
Use `configs/texture-donor-delta.yaml` to run the donor-only color correction.
It screens both donor strength and correction gain by rendering the baked
correction in the receiving region of training views excluded from the fit.
Use `configs/texture-donor-layout.yaml` to compare the aligned donor overlay
with shifted and receiver-only layouts at the same primitive count. Each method
fits the added splats and keeps the original primitives in the exported PLY.
For native-view fitting, `texture.native_texture_model: borrowed_lattice` uses
the donor to estimate the texel grid and the receiver to estimate its colors.
The control estimates both from the receiver.
`texture.native_bake_basis: surface` adds the same fine layer of planar splats
to both native-view fits. This lets the fit represent detail between existing
Gaussians and still exports a standard PLY. The default fits existing splats.
`texture.native_texture_model: native_texels` fits texel colors directly from
camera pixels by integrating each pixel's projected footprint over the lattice.
Both arms use the same lattice. The donor fit can also use the donor's colors.

### Evidence policy

The stage accepts planar repetitions only when atlas retrieval, independent
training-view checks, chart visibility, resolution advantage, and primitive
ownership all pass. It does not inspect held-out images while discovering or fitting
the template. After fitting, it evaluates each arm with the same receiver-region
mask derived from baseline geometry, depth, opacity, and visibility. With
`texture.on_no_match: skip`, the output PLY is the exact baseline; with `error`,
refinement stops without producing an active result.
