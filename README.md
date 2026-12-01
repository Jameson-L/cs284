# GameSplat

GameSplat trains a fixed-pose Gaussian splat from calibrated game frames and
refines it using repeated 3D regions.

## Input

Download the Stronghold, sparse Stronghold, and Winery ZIPs from
[GitHub Releases](https://github.com/Jameson-L/cs284/releases). Extract a scene
before passing it to `--dataset`. Per-run results are in [`data/`](data/).

For your own scene, provide undistorted images and a Nerfstudio
`transforms.json` or a COLMAP text model in `sparse/0/` alongside `images/`.
GameSplat splits COLMAP input automatically. For a separate Nerfstudio test
split, declare `train_filenames`, `val_filenames`, and `test_filenames`.

## Run on Modal

Set up the client and upload each scene once.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[modal]"
modal setup

modal run modal_app.py --action upload --dataset data/scene --scene scene
modal run --detach modal_app.py --action run --scene scene --config configs/default.yaml
```

## Run locally

Use Python 3.11 on a CUDA machine with FFmpeg.

```bash
python -m pip install -e ".[gpu]" --extra-index-url https://download.pytorch.org/whl/cu121
python run.py --dataset data/scene --config configs/default.yaml
```

## Configuration

`--config` is required. Omit `texture` for baseline-only training. The two
seeds govern baseline training and the full texture stage, respectively.
[`configs/default.yaml`](configs/default.yaml) runs all three texture methods.

```yaml
train:
  seed: 42
  iterations: 30000

texture:
  methods: [color, donor, union]
  seed: 42
  iterations: 2000
  guidance_weight: 0.0
```

`color` transfers base color, `donor` adds aligned donor splats, and `union`
fits a shared template for each selected pair. [Splat and Replace, §4.3](https://repo-sam.inria.fr/nerphys/splat-and-replace/splat_and_replace.pdf#page=5)

A positive `guidance_weight` keeps `color` and `donor` refinement closer to
their transfer targets.

## Outputs

GameSplat derives a run ID from the scene and config and requires a new run
directory. Local runs use `runs/<run-id>/`. Modal runs use
`/runs/<scene>/<run-id>/` on the `gamesplat-data` volume.

```bash
modal volume get gamesplat-data /runs/scene/RUN_ID
```

```text
<run-id>/
├── run.json
├── baseline/
│   ├── splat.ply
│   └── flythrough.mp4
└── texture/
    ├── report.json
    ├── validation.json
    ├── test.json
    ├── <method>/
    │   ├── splat.ply
    │   └── flythrough.mp4
    └── <method>_control/
        ├── splat.ply
        └── flythrough.mp4
```

`run.json` points to the baseline's Nerfstudio config. `texture/report.json`
records method and control checkpoint paths and skips. The workflow and texture
reports record rendering errors. Scores cover full frames and selected regions.
`test.json` requires a separate test split.
