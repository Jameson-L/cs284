# GameSplat

GameSplat refines Gaussian splats of games with repeated textures and 3D assets.
It trains Splatfacto from calibrated COLMAP or Nerfstudio images and poses, then
uses better-observed repeats to refine weaker instances. The result is a standard
Gaussian-splat PLY.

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

Refinement writes a standard PLY to `RUN/texture/METHOD/splat.ply` and records
full-frame and receiving-region PSNR in `validation.json`. The refinement stage leaves the
source checkpoint and dataset read-only. With `on_no_match: skip`, the stage exports the
unrefined PLY when the training evidence does not support transfer.

## Texture presets

Pick one preset with `--config` on either `run` or `texture`.

| Preset in `configs/` | Transfer |
| --- | --- |
| `texture-donor-initialization.yaml` | Add low-opacity copies of verified donor Gaussians and resume ordinary Splatfacto. Both arms warm up for 2,000 steps and then train for another 1,920 steps from the same checkpoint. |
| `texture-donor-overlay.yaml` | Add aligned 3D donor Gaussians. Fit their color and opacity locally while preserving existing splats. |
| `texture-donor-photo-overlay.yaml` | Refit donor base colors from donor photographs before adding and locally fitting the copy. |
| `texture-donor-replacement.yaml` | Initialize with aligned 3D donor copies and jointly fit their opacity, color, a small placement adjustment, and attenuation of existing receiver splats. |
| `texture-donor-delta.yaml` | Rank donor color guides by their added value on reserved training views. Apply the difference between donor-assisted and receiver-only fits to the original Gaussian colors. |
| `texture-donor-layout.yaml` | Add aligned donor footprints using receiver colors. Compare with shifted donor footprints and an equal-count receiver-only overlay. |
| `texture-shared-material.yaml` | Share geometry, opacity, and base color across the copies. Keep directional appearance instance-specific and compare with independent fitting. |
| `texture-independent-template.yaml` | Copy donor geometry into each matched region and refine instances independently. Compare with a shared-material fit. |
| `texture-gaussian-union.yaml` | Compare donor-copy templates with a registered union of donor and receiver Gaussians. Includes shared and independent union fits and a donor-only control at the union's splat count. |
| `texture-donor-layout-screened.yaml` | Choose the layout using two held-back training folds and an equal-count receiver-only control before fitting the final overlay. |

The first four presets find matches using image features triangulated from
calibrated, undistorted training images and verify a 3D alignment at reserved
training camera positions. Donor initialization compares against ordinary
continuation with the same Adam state and learning-rate schedule. The other 3D
presets use a 2,000-step ordinary continuation control and accept local fits
that improve on reserved training positions. The settings
`repeat_maximum_frames`, `repeat_warmup_steps`, and `repeat_continuation_steps`
control frame sampling and continuation. The source checkpoint must be a
trainable Splatfacto checkpoint with its optimizer and scheduler state.

The atlas methods use plane charts to find material repeats. They still use
3D Gaussians for rendering and export. The default `shared_material` fits a
shared geometry and base color with separate directional appearance.
`independent_template` copies the donor basis and refines the two instances
independently. The template family also supports `shared_template` and `shared_color`.

The union ablation maps the receiver Gaussians into donor coordinates and pools
them with the original donor Gaussians. Both union arms start from the same pooled
template, use the same training crops and schedule, and export separate PLYs.
`shared_union` ties geometry, opacity, and base color while retaining separate
directional appearance. `independent_union` fits each copy independently.
`matched_donor_template` splits donor splats to match the union count while
preserving their initial combined peak opacity.

## Reproducing comparisons

Use the same baseline checkpoint, calibrated dataset, and preset on each rerun.
Give every comparison a new output directory.

```bash
gamesplat texture --run-dir runs/scene-baseline \
  --config configs/texture-donor-initialization.yaml \
  --output runs/scene-baseline/texture/donor-initialization
gamesplat texture-test --run-dir runs/scene-baseline
gamesplat export --run-dir runs/scene-baseline
```

On Modal use `--action texture`, the corresponding `--scene` and `--run-id`,
`--config`, and a fresh `--texture-output`. Use `--action texture-test` to score
an explicitly declared test split. The atlas presets can reuse matching
calibration and observations with `--evidence-from`.

| Experiment | Held-out receiving-region result |
| --- | --- |
| 3D donor initialization | **+0.43 dB native and +0.29 dB half-resolution on validation** over ordinary continuation in the integrated pipeline. Full-frame PSNR was effectively tied. |
| 3D overlay, donor-photo overlay, and partial replacement | **+0.50 to +0.54 dB native on test** over continuation. Validation scores decreased. |
| Donor color delta | **+0.084 dB on test** versus the frozen checkpoint. |
| Donor layout selected with held-back fitting | **+0.14 dB on test** over a receiver-only overlay on four views. |

Those scores are patch metrics. Receiving masks come from the same training
geometry for every evaluated arm. Validation and test images are excluded from
discovery, candidate selection, and fitting. The supplied-match sparse repair
runs are coverage ablations and their scores are separate from the automatic
pipeline results.
