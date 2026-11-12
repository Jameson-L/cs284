# GameSplat

GameSplat reconstructs a static game scene from gameplay video as a standard Gaussian-splat PLY. It uses screen-space masking for HUD and player-held geometry, COLMAP for poses, and Nerfstudio Splatfacto for training. An optional texture stage searches for repeated scene material and refines it without requiring a custom viewer.

```text
video -> frames + masks -> COLMAP -> Splatfacto -> optional texture refinement -> PLY / renders
```

## Setup

Use Python 3.11 locally. COLMAP is required for reconstruction; the Modal entry point supplies it in the remote image.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Use the default config as a starting point. Scene and run IDs are user-chosen names.

```bash
modal run --detach modal_app.py --action run \
  --scene my-scene --run-id splatfacto-30k \
  --video capture.mp4 --config configs/default.yaml
```

The local equivalent is:

```bash
gamesplat run --video capture.mp4 --dataset data/my-scene \
  --run-dir runs/splatfacto-30k --config configs/default.yaml
```

Individual stages are available through `prepare`, `reconstruct`, `train`, `evaluate`, `render`, and `export`. `gamesplat mask-editor` creates a local editor for manual mask corrections.

## Masking and reconstruction

Automatic masking excludes persistent HUD edges, uncertain HUD candidates, and screen-attached foreground patches. Masks are white for valid pixels and black for ignored pixels. Inspect `previews/` and `mask_report.json` before reconstruction.

Set `sfm.max_pose_rotation_deg` to enable broad-to-dense reconstruction. COLMAP first runs on the broad sample, selects a smooth pose interval, then reruns on a denser extraction of that interval. Automatic mask detection runs only on the broad sample; the dense pass reuses that policy unchanged.

Set `train.disagreement_refinement: true` to refine uncertain HUD candidates. The workflow becomes:

```text
broad COLMAP -> preliminary splat -> refined mask -> COLMAP -> final splat
```

With both options enabled, it runs broad and dense COLMAP before and after refinement. The refined pass may recover useful features, but should be compared against the conservative mask using pose reports and renders.

The full masking regimes, refinement decision, and diagnostics are described in [docs/ui-masking.md](docs/ui-masking.md). The COLMAP setup and broad-to-dense pose-track selection are described in [docs/coarse-to-fine-colmap.md](docs/coarse-to-fine-colmap.md).

## Texture refinement

Enable `texture.enabled` after a completed reconstruction. The stage discovers repeated material from the reconstruction, applies the selected method, and writes a standard PLY. It is optional: when no reliable matches are found, the original reconstruction remains available.

The supported methods and settings are described in [docs/texture-refinement.md](docs/texture-refinement.md).

## Outputs

Each run stores its training manifest, logs, exported `splat.ply`, evaluation renders, and flythrough under its run directory. The PLY can be opened in a normal Gaussian-splat viewer.
