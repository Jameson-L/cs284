# GameSplat

GameSplat trains a fixed-pose Gaussian splat from calibrated game frames.
It can use repeated 3D regions to refine the scene. Each result includes a
standard Gaussian-splat PLY and renders an MP4 flythrough when possible.

## Input

Provide undistorted images and camera poses as a Nerfstudio `transforms.json`
dataset or a COLMAP text model in `sparse/0/` alongside `images/`. GameSplat
converts COLMAP text input and creates train, validation, and test splits.
For a Nerfstudio dataset, declare `train_filenames`, `val_filenames`, and
`test_filenames` to score a separate test split.

## Run on Modal

Install the client with Python 3.11 and sign in with `modal setup`. Upload a
calibrated dataset once, then choose a new run ID for each baseline.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
modal setup

modal run modal_app.py --action upload --dataset data/scene --scene scene
modal run --detach modal_app.py --action run --scene scene --run-id first
modal run --detach modal_app.py --action texture --scene scene --run-id first --config configs/default.yaml
```

`run` uses only the baseline by default. Pass `--config` to select texture
methods in the same job. `texture` compares selected methods on an existing
baseline. Use `--texture-output` to name another comparison on the same run.

## Run locally

On a CUDA machine, install `requirements.txt` and `requirements-gpu.txt`.
Install the PyTorch and torchvision CUDA wheels used in `modal_app.py`
before the rest of the GPU dependencies. Rendering requires FFmpeg.

```bash
gamesplat run --dataset data/scene --run-dir runs/first
gamesplat texture --run-dir runs/first --config configs/default.yaml
```

Flythroughs interpolate the training cameras.

## Texture configuration

Omit `texture` for baseline-only runs. List the methods to run from the same
baseline. The baseline defaults to 30,000 steps.

```yaml
train:
  seed: 42

texture:
  methods: [color, donor, union]
  repeat_maximum_frames: 700
  seed: 42
  refinement_iterations: 2000
  freeze: true
  guidance_weight: 0.0
```

All three methods use automatically verified 3D repeat matches and start from
the original baseline. By default, each method and its control freeze all
splats outside the edited regions. Use `methods: [color]` to run color-only
refinement on its own.

`train.seed` controls baseline training. `texture.seed` controls the entire
post-baseline pipeline, from repeat discovery and selection through refinement
and its matched controls. Both default to 42. Change `texture.seed` to repeat
those stages on the same trained baseline.

- `color` edits the base color of existing receiver splats. It screens matches
  on reserved training views using only the base-color edit and chooses a blend
  for each passing patch. Its control refines the same original receiver
  splats starting from their original colors.
- `donor` adds aligned donor splats and refines those seeds and the
  original receiver splats with Splatfacto. It screens each patch using the
  rendered donor overlay. Its control refines the same original receiver splats
  on the same schedule without adding seeds.
- `union` uses the shared representation from *Splat and Replace*. It takes
  eligible disjoint pairs from the common verified pool. Each pair pools its
  two instances' splats into a separate template with shared geometry and
  spherical harmonics, relative rigid pose, and per-instance appearance offsets.
  A single crop schedule fits all selected pairs. The control fits the
  original patches independently with the same rendering loss and crop order.
  The comparison uses the project refinement budget and fixed splat topology.
  [Paper, §4.3](https://repo-sam.inria.fr/nerphys/splat-and-replace/splat_and_replace.pdf#page=5)

`color` and `donor` try 6.25%, 12.5%, 25%, 50%, and 100% independently for
each patch. For `color`, this is the fraction of donor base color blended into
the receiver. For `donor`, it is the fraction of each seed's original alpha.
Each method chooses the percentage that reduces pooled error the most among
those that improve a majority of reserved training views. A patch must reduce
pooled error by more than 0.5%. After resolving overlaps, each method rechecks
the selected edits together.

With `freeze: true`, set a positive `texture.guidance_weight` to penalize
movement away from the transfer targets during Splatfacto refinement. The
penalty applies to the transferred base color for `color` and to the donor
seeds' color and geometry for `donor`. The default weight of zero uses the
transfer as initialization, followed by ordinary Splatfacto refinement.
Set `texture.freeze: false` with guidance weight zero to also refine the
surrounding splats in each method and its control.

## Outputs

- `run` exports `baseline/splat.ply` and renders `baseline/flythrough.mp4`.
- Each completed texture method exports `splat.ply` and renders `flythrough.mp4`
  in its own directory, such as `texture/donor/`. A standalone `texture` command
  puts the comparison in its own directory, such as `texture/donor-union/`.
- A single-method comparison writes `control/splat.ply`. With multiple
  methods, each completed method writes a control such as
  `color_control/splat.ply`. `report.json` records the controls, method
  status, skip reasons, and score files. A flythrough failure is recorded in
  the workflow or texture report and texture scoring can still complete.
- Scoring writes `validation.json` and, with a separate declared test split,
  `test.json`. Each file reports full-frame PSNR and PSNR over the edited
  regions. Each method and its matched control share the method's selected
  patches. Union scores also include the donor and receiver patches separately.
