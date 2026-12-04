# GameSplat

GameSplat trains a fixed-pose Gaussian splat from calibrated game frames and
refines it using repeated 3D regions.

[Paper](https://laurierke.github.io/bread-tea-bowen-jaewoo-engine-CS284/final/paper/main.pdf)

## Input

Download the Stronghold, sparse Stronghold, and Winery ZIPs from
[GitHub Releases](https://github.com/Jameson-L/cs284/releases). Extract a scene
before passing it to `--dataset`. Per-run results are in [`data/`](data/).

For your own scene, provide undistorted images and a Nerfstudio
`transforms.json` or a COLMAP text model. The COLMAP layout uses `images/` and
`sparse/0/` with `cameras.txt`, `images.txt`, and `points3D.txt` containing
at least four usable sparse points. GameSplat splits COLMAP input automatically.
For a separate Nerfstudio test split, declare `train_filenames`,
`val_filenames`, and `test_filenames`.

## Run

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

For MineSplat captures, `train.surface_init: true` starts each seed Gaussian as
a flat disc lying in the block face its point was raycast onto, instead of a
randomly oriented sphere. The face comes from the point's world coordinates,
which lie on a 1/16-block plane along one axis, so existing captures work
unchanged. [`configs/surface.yaml`](configs/surface.yaml) trains such a
baseline; its run ID gains `-surface`.

## Outputs

GameSplat derives a run ID from the scene and config and requires a new run
directory under `runs/<run-id>/`.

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
