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
with discovery, ownership, fit, and provenance reports alongside it. When the
evidence does not certify a repeated material, `on_no_match: skip` writes the
unaltered baseline PLY and records the reason.

## Texture refinement

Texture discovery rectifies dominant planes from the calibrated sparse point cloud,
constructs a best-observed atlas from the training views, and accepts only periodic
patches with independent multiview support. The fit shares Gaussian template
geometry and base appearance across a donor/receiver pair while retaining bounded
per-instance appearance and pose adjustments. All fitting uses training views.

### Inputs and outputs

The source run records the calibrated dataset and Splatfacto checkpoint. The source
checkpoint is read-only. Each refinement produces:

- `baseline.ply`: an exact export of the source Gaussian parameters.
- `periodic/discovery`: rectified atlases and certified material matches.
- `periodic/observations` and `periodic/ownership`: training-view evidence used to
  select the shared group.
- `periodic/fit`: method PLYs, optimization traces, and trainable parameters.
- `splat.ply`: the selected texture result.
- `inference`: a Nerfstudio checkpoint containing the selected standard parameters.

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

`texture.compare_methods` writes matched additional method outputs from the same
evidence, group, initialization, and optimization schedule.

### Evidence policy

The stage accepts planar repetitions only when atlas retrieval, independent
training-view checks, chart visibility, resolution advantage, and primitive
ownership all pass. It does not inspect held-out images while discovering or fitting
the template. With `texture.on_no_match: skip`, the output PLY is the exact baseline;
with `error`, refinement stops without producing an active result.
