# GameField

Optional repeated-texture refinement is documented in
[the texture-stage guide](docs/texture-refinement.md). It reuses detailed Gaussian
templates, supports five configurable fitting regimes and exports ordinary PLYs.
The measured Minecraft 2 improvement is local to one verified patch; the guide
records its controls, limitations and the unsuccessful Minecraft 3 preparation.

Turn a continuous gameplay recording into a renderable 3D Gaussian scene without manually supplied camera poses:

```text
video → sampled frames → HUD masks → COLMAP poses + sparse geometry
      → Nerfstudio / gsplat training → [optional texture refinement]
      → held-out renders, flythrough MP4, splat PLY
```

The main implementation uses **Gaussian splatting**, with Nerfstudio 1.1.5 and gsplat 1.4.0. It includes automatic HUD proposals, an offline manual mask editor, a matched baseline, and an experimental loss for cel-shaded images. Training runs on a Modal L4; preprocessing and COLMAP run on Modal CPU workers. No game engine integration, depth buffer, or labeled camera poses are required.

To run the complete pipeline on Modal with one command, including COLMAP, training, PLY export, and an interpolated flythrough:

```bash
modal run --detach modal_app.py --action run --scene wuwa-hud-angle30-v1 \
  --run-id splatfacto-hud-30k --video wuwa.mp4 \
  --config configs/wuwa-hud-refine-angle-30k.yaml
```

Use a new scene and run ID for each attempt. The workflow runs `prepare → reconstruct → train → export → render`, inserting `texture` after training when `texture.enabled: true`. With HUD refinement it additionally runs `hud_refine → reconstruct_refined` between initial reconstruction and final training. It stops on unexpected failures. `--action run` uploads the source video to the Modal Volume and starts a billable job. Inspect its progress and failure details via `modal volume get gamefield-data /workflows/wuwa-hud-angle30-v1/splatfacto-hud-30k.json workflow.json`; stage logs and outputs are under `/scenes/<scene>` and `/runs/<scene>/<run-id>`. A running status can remain if the orchestrator is interrupted abruptly; inspect the Modal app logs in that case. Failed workflows do not automatically resume.

On a Linux workstation with the project GPU environment and COLMAP installed, the equivalent local command is:

```bash
gamefield run --video wuwa.mp4 --dataset data/wuwa-hud-angle30-v1 \
  --run-dir runs/splatfacto-hud-30k --config configs/wuwa-hud-refine-angle-30k.yaml
```

It records progress in `runs/splatfacto-hud-30k-workflow.json`. Both commands accept `--manual` and `--camera-path`; the optional angle-refinement mode cannot be combined with manual polygons because it re-extracts frames. Separate stage commands remain available for reviewing or debugging intermediate results.

**Status:** baseline reconstructions and the texture experiments have run on Modal. Texture reuse has a controlled native-resolution improvement on one Minecraft 2 patch; it has not established broad scene-level improvement. See the [feature guide and findings](docs/texture-refinement.md) for the supported regimes and limitations.

## 1. Local environment

Use Python 3.11. Keep the lightweight local environment separate from the CUDA environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
gamefield --help
```

Alternatively, with `uv`:

```bash
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

`requirements.txt` installs the local tools and Modal client. `requirements-gpu.txt` specifies the remote Nerfstudio stack. `modal_app.py` installs CUDA PyTorch before Nerfstudio and includes the CUDA compiler for gsplat's first-use compilation. Do not install the GPU requirements on a Mac. A `.venv` has also been created in this workspace.

Set up your Modal authentication when ready; no credentials are stored in this repository. Run all examples from the repository root with the virtual environment active.

## 2. Record a suitable scene

Start with a 30–90 second continuous clip of a small, mostly static environment. Walk sideways and around objects, revisit views, keep substantial overlap, and hold field of view and resolution constant. Try a realistic scene before the harder cel-shaded scene. The defaults sample up to 300 frames at 6 FPS and resize to at most 1280 pixels wide.

Pure mouse-look rotation cannot recover useful scene depth. Avoid cuts, loading screens, zooming, motion blur, large animated crowds, weapon bobbing, and camera shake. A HUD or character that covers the same scene surface in every observation leaves that surface unobserved. Masking does not invent the missing geometry. Disable UI in-game when possible, but retain UI-on clips for the masking experiments.

The extractor uses frame-index/FPS timing. Transcode variable-frame-rate footage to constant frame rate first. Optional blur and duplicate filters are off by default: cel-shaded flat surfaces can otherwise be rejected as blurry. The pipeline does not automatically split cuts into separate scenes.

COLMAP uses one shared `SIMPLE_PINHOLE` camera for all frames. Its focal length,
principal point, and extra parameters are fixed during bundle adjustment: a game
capture normally has a fixed virtual FOV, and allowing intrinsics to drift can
hide bad correspondences by warping the camera instead of correcting pose or
geometry.

## 3. Prepare and inspect masks locally

```bash
gamefield prepare --video captures/scene.mp4 --dataset data/scene \
  --config configs/default.yaml
```

Inspect `data/scene/previews/` and `data/scene/mask_report.json`. Pink overlays show excluded pixels. RGB frames remain untouched. All mask PNGs use **white = valid scene, black = ignore**, for both reconstruction and training.

In `mask.mode: auto`, the first-person foreground proposal runs alongside hard HUD exclusions and uncertain HUD candidates. It matches local color-and-texture patches under small screen-space shifts across the entire image. A patch needs a nonzero best-match displacement; then each sufficiently large connected component is convex-hulled independently and dilated. This reconnects patch-level texture islands without bridging separate components. The resulting global patch mask is always a hard exclusion for COLMAP, preliminary training, and final training. This is deliberate: patch support is aggregated across views, while render disagreement votes are evaluated independently at fixed screen pixels. A moving arm may occupy any given screen pixel in too few views to fail a pixel-level test even when the patch detector correctly found the arm. `candidates.png` therefore contains only uncertain HUD pixels. Inspect the global binary proposal in `foreground_patch.png` and yellow regions in the previews before reconstructing.

For manual corrections, generate a self-contained editor and open the resulting HTML file in your browser:

```bash
gamefield mask-editor --image data/scene/images/frame_000000.png \
  --output data/scene/mask-editor.html
```

Drag exclusion rectangles around HUD regions. Use **Restore** to undo false automatic exclusions. Download the JSON, then rebuild the masks:

```bash
gamefield mask --dataset data/scene --config configs/default.yaml \
  --manual ~/Downloads/manual-mask.json
```

The editor exports normalized polygon coordinates; you can also edit arbitrary polygons in JSON. See `examples/manual-mask.json` for the schema, not a universal HUD layout. Include polygons restore pixels first, then exclude polygons take precedence. Corrections apply to every frame; inspect several previews.

Set `mask.mode: manual` for manual-only masking, or `mask.mode: none` for an unmasked ablation. YAML files can contain only the settings you want to override; other fields use defaults. By default, excluding more than 45% of a frame stops the pipeline. Raise `max_mask_fraction` explicitly if a large foreground character requires it.

Experimental `mask.mode: common` excludes pixels at screen coordinates whose RGB values stay within `temporal_std_threshold` (as a fraction of 255) across every extracted frame. This deliberately naive rule can remove static scene geometry, especially with little camera motion; inspect previews and the mask fraction. It does not perform render-based refinement or retraining.

`mask.mode: auto` always runs three global automatic sources: high-confidence stable HUD edges become hard exclusions; lower-confidence HUD edges become candidates; and the patch-shift foreground proposal becomes a hard exclusion. `candidates.png` contains only HUD candidates (white = candidate). Pink in previews shows hard exclusions; cyan shows HUD candidates; yellow shows the patch foreground proposal. Initial exclusions are kept at their measured pixels, while morphology-based closing/dilation is used only for lower-confidence candidates and the foreground patch proposal. **By default, auto masking trusts all three sources as hard exclusions for both COLMAP and training.**

For the optional experimental HUD refinement, set `train.disagreement_refinement: true` before preparing a new dataset. Initial COLMAP receives the full global union of hard exclusions and all candidates. Preliminary training keeps only HUD candidates visible until render disagreement confirms them. A candidate pixel becomes a hard exclusion when mean absolute RGB error exceeds `train.disagreement_threshold` in at least `train.disagreement_frame_fraction` of valid training views at every selected checkpoint, with at least `train.disagreement_min_frames` valid observations. Candidates without sufficient evidence remain conservatively masked. A closing operation of radius `train.disagreement_closing_pixels` fills tiny seams in the resulting union.

Mask detection itself happens exactly once, on the initial broad sample. This is a correctness requirement: a dense pose-track interval can cover only one unrepresentative part of the recording, so it must not redefine global screen-space HUD or foreground support. Its policy is saved under `mask_policies/initial/`; denser extracts reuse it byte-for-byte rather than redetecting from a short temporal subclip.

HUD refinement produces `mask_policies/hud_refined/`. The pipeline then reruns COLMAP before final splat training, which is deliberately a tradeoff rather than a claim of universal improvement. The initial conservative COLMAP mask is safer against HUD correspondences, but it can also suppress valid static scene features inside candidate regions. The refined mask can recover those matches and improve poses; conversely, an imperfect preliminary splat can incorrectly unmask a dynamic region and make the second reconstruction worse. Compare the reported registration/reprojection statistics and renders against the conservative pass. Thus, dense SfM alone runs broad then dense COLMAP; HUD refinement alone runs initial broad then refined broad COLMAP; enabling both runs broad `M0`, dense `M0`, broad `M1`, dense `M1`. The second dense pass uses the new broad pass's selected segment but never redetects masks. `sfm_passes.json` records the executed pass sequence. Preliminary artifacts and `refined_dataset/disagreement_report.json` live in the sibling run named `<run-id>-preliminary`; vote images and `disagreement_mask.png` permit inspection. This is an edge-based screen-space heuristic, not semantic UI detection; it can miss translucent panels or mask scene geometry. The pipeline stops if mask coverage exceeds `mask.max_mask_fraction`.

These options control the two-pass mask. Pixel distances are measured in the extracted frame, after resizing.

| Setting | Default | Effect |
| --- | --- | --- |
| `mask.sample_count` | `48` | Maximum evenly spaced frames sampled to find screen-fixed edges. |
| `mask.analysis_width` | `640` | Width used for edge and temporal analysis. |
| `mask.temporal_std_threshold` | `0.025` | Maximum mean RGB standard deviation for initial exclusions; the detector also abstains if median variation is at most 1.5 times this value. |
| `mask.edge_persistence` | `0.8` | Minimum fraction of sampled frames containing an edge for an initial exclusion. |
| `mask.candidate_edge_persistence` | `0.5` | Minimum edge fraction for a candidate; lower values produce more candidate regions. |
| `mask.border_fraction` | `0.25` | Width of the border prior as a fraction of each image dimension. |
| `mask.detect_center` / `mask.center_radius` | `true` / `0.035` | Enable a circular center prior and set its radius in normalized image coordinates. Candidate pixels there still require persistent-edge evidence. |
| `mask.candidate_dilation_pixels` | `12` | Margin around candidate edges. |
| `mask.max_mask_fraction` | `0.45` | Stop if the initial or refined mask exceeds this fraction. |
| `mask.foreground_sample_count` / `mask.foreground_analysis_width` | `32` / `256` | Number of evenly spaced frame samples and their matching resolution; their evidence is unioned into one global proposal. |
| `mask.foreground_shift_radius` / `mask.foreground_patch_size` / `mask.foreground_min_motion_pixels` | `14` / `13` / `1.0` | Maximum local displacement, odd patch width, and minimum best-match displacement in analysis pixels. The motion gate rejects stationary patch matches. |
| `mask.foreground_score_quantile` / `mask.foreground_minimum_score` | `0.78` / `0.22` | Per-sample score cutoff; increase either to be more selective. |
| `mask.foreground_dilation_pixels` / `mask.foreground_component_min_area` | `4` / `24` | Safety margin after independent component convex hulls, and minimum analysis-scale component area. |
| `train.preliminary_iterations` | `5000` | Preliminary steps; must be at least 2002 and long enough for the requested checkpoints. |
| `train.disagreement_threshold` | `0.15` | Mean absolute RGB error above which a valid pixel votes as disagreement, on a 0–1 scale. |
| `train.disagreement_frame_fraction` | `0.6` | Minimum fraction of valid training frames voting disagreement at every selected checkpoint. |
| `train.disagreement_checkpoints` | `2` | Number of most recent preliminary checkpoints to compare; at least two. |
| `train.disagreement_min_frames` | `3` | Minimum valid training observations per screen coordinate. |
| `train.disagreement_closing_pixels` | `2` | Radius of closing applied after all final training-mask exclusion sources are unioned. |

For a less conservative experiment, see `configs/wuwa-hud-refine-angle-30k.yaml`. It lowers the edge and disagreement thresholds and expands the border, center, and dilation regions. The center prior narrows where reticle edges may be considered, but never marks the full center region without edge evidence. Compare previews and report coverage before running COLMAP. A training-only `--iterations` override sets final iterations; it does not shorten the preliminary pass.

Masks cannot be changed after COLMAP has started in that dataset: feature extraction already depends on them. Use a new dataset/scene for a different masking experiment. A failed mask rebuild removes its success marker so reconstruction cannot use partially updated masks.

## 4. Run on Modal

First validate the CUDA rasterizer and plugin registration. This starts a billable GPU job after authentication:

```bash
modal run modal_app.py --action smoke
```

Upload the locally prepared and reviewed dataset:

```bash
modal run modal_app.py --action upload --scene scene --dataset data/scene
```

Alternatively, upload a video and prepare entirely on Modal CPU:

```bash
modal run modal_app.py --action prepare --scene scene \
  --video captures/scene.mp4 --config configs/default.yaml
modal volume get gamefield-data /scenes/scene/previews downloads/scene-previews
```

The cloud `prepare` action also accepts `--manual`, uploading it with the video. Use either `upload` or `prepare` for a given scene name. Existing files are not overwritten. To revise cloud-prepared masks, download the dataset, revise locally, then upload under a new scene name.

Estimate cameras, then train a short integration run before a full experiment:

```bash
modal run --detach modal_app.py --action reconstruct --scene scene
modal volume get gamefield-data /scenes/scene/sfm_report.json downloads/sfm_report.json

modal run --detach modal_app.py --action train --scene scene \
  --run-id integration --iterations 100
```

Wait for each detached job to finish in the Modal dashboard before launching the dependent stage. Reconstruction checks the largest connected COLMAP model, requires at least 12 registered images and a 50% registration fraction, and reports dropped frames and mean sparse-point reprojection error. Thresholds are configurable; lowering them does not fix bad poses. Review the report and inspect preliminary renders for misalignment.

### SfM matching controls

`sfm.overlap` is configurable in every YAML config and is passed to COLMAP's
sequential matcher. It is a frame-count limit, not an angle limit: at 4 FPS,
`overlap: 15` lets COLMAP consider pairs up to 3.75 seconds apart. Lower it to
`3`–`5` when the video is genuinely continuous but repeated game geometry makes
distant frames look deceptively similar; raise it only when consecutive views
do not overlap enough. The default matching policy is `sift_matching_max_ratio:
0.75` plus `guided_matching: true`. In the Minecraft 3 four-setting sweep this
registered every input frame and had the fewest large pose jumps. These options
improve correspondence verification but do not impose a temporal pose prior.

For videos with abrupt turns or repeated game geometry, opt into coarse-to-fine pose-track refinement:

```yaml
sfm:
  max_pose_rotation_deg: 30
```

With that setting, `prepare` preserves the source video. `reconstruct` first runs COLMAP on the normal full-video sample, splits each component's time-ordered registered poses wherever adjacent rotations exceed 30 degrees, selects the component containing the longest smooth track, and re-extracts that time interval at up to 2.5× the original sampling FPS while respecting `extract.max_frames`. It reuses the broad-pass mask policy unchanged and runs COLMAP again on the dense interval. The second reconstruction applies the same cap and exports **only its longest smooth pose segment** for training; discarded registered frames remain in the COLMAP output and are recorded in `sfm_report.json`. The default `null` leaves one-pass behavior unchanged. Manual polygons are preserved because they are part of the saved broad policy. It also stops if the selected interval cannot be sampled more densely within `extract.max_frames`.

Use the same config for preparation, reconstruction, and training. For the provided Wuthering Waves capture, the experiment config enables both angle and HUD refinement:

```bash
modal run modal_app.py --action prepare --scene wuwa-hud-angle30-v1 \
  --video wuwa.mp4 --config configs/wuwa-hud-refine-angle-30k.yaml
modal run --detach modal_app.py --action reconstruct --scene wuwa-hud-angle30-v1 \
  --config configs/wuwa-hud-refine-angle-30k.yaml
# Wait for reconstruction to complete, then:
modal run --detach modal_app.py --action train --scene wuwa-hud-angle30-v1 \
  --run-id splatfacto-hud-30k --config configs/wuwa-hud-refine-angle-30k.yaml
```

Run the stock reference and experimental method on the **same reconstructed dataset**:

```bash
modal run --detach modal_app.py --action train --scene scene \
  --run-id baseline-v1 --method splatfacto
modal run --detach modal_app.py --action train --scene scene \
  --run-id cel-v1 --method game-splat
```

For different seeds, loss weights, SH degree, pose refinement, or iteration counts, copy and edit `configs/default.yaml`, then pass `--config`. `--method` and `--iterations` override those two YAML settings. `splatfacto` is the unmodified Nerfstudio reference; `game-splat` is the masked cel-aware experimental model. The custom methods use the same optimizer rates, seed, and schedule. Pose refinement is enabled by default with conservative SO3×R3 regularization; set `train.refine_poses: false` for a fixed-pose ablation. The scheduler retains its standard 30,000-step horizon; a 100-step run only checks execution.

Each run ID is write-once. Use a new run ID for another attempt. Checkpoints are saved every 2,000 steps and at normal completion. Failed runs preserve logs and available checkpoints, but this wrapper does not implement automatic restart/resume. For advanced recovery, use Nerfstudio's `--load-dir` with the saved checkpoint directory in the same GPU environment and keep the original settings.

## 5. Evaluate, render, and download

After training completes:

```bash
modal run modal_app.py --action evaluate --scene scene --run-id cel-v1
modal run modal_app.py --action render --scene scene --run-id cel-v1
modal run modal_app.py --action export --scene scene --run-id cel-v1
modal volume get gamefield-data /runs/scene/cel-v1 downloads/cel-v1
```

Repeat `evaluate` for `baseline-v1`. Outputs include:

| Artifact | Purpose |
| --- | --- |
| `metrics.json` | Held-out test metrics and their across-image standard deviations |
| `evaluation/` | Per-view RGB renders and target/render comparisons; ignored areas appear magenta in comparisons |
| `flythrough.mp4` | Camera path interpolated between training views in capture order |
| `export/` | Gaussian PLY exported by Nerfstudio, suitable for compatible splat viewers |
| `outputs/**/config.yml` | Exact Nerfstudio configuration |
| `outputs/**/nerfstudio_models/` | Training checkpoints |
| `run.json`, `train.log`, other logs | Configuration, versions, transforms hash, runtime, commands, and diagnostics |

You can instead render a Nerfstudio viewer-exported camera path:

```bash
modal run modal_app.py --action render --scene scene --run-id cel-v1 \
  --camera-path camera_paths/demo.json
```

The path must use this model's normalized coordinate system. Arbitrary orbit paths often leave the observed scene; the default interpolation stays closer to captured views. A splat PLY is not a surface mesh. Portable MP4/PNG/PLY artifacts can be viewed locally; training YAML files retain absolute `/data/...` paths and need path changes if you move checkpoints to another machine. No public viewer service is deployed.

Everything persists in the `gamefield-data` Volume under `/scenes`, `/runs`, `/uploads`, and `/cache`. Raw uploaded videos remain there until you remove them through Modal's volume tools. CPU stages use 8 cores/32 GiB with a 2-hour timeout; GPU stages use one L4/32 GiB host memory with a 4-hour timeout. Both stage functions limit themselves to one container. Avoid simultaneous edits to the same scene. CUDA extension compilation is cached on the volume; changing GPU architecture requires updating `TORCH_CUDA_ARCH_LIST` and the cache. See [Modal's volume guide](https://modal.com/docs/guide/volumes) for persistence semantics.

## 6. What the custom parts do

### Automatic HUD proposals

`masks.py` samples a bounded set of frames, measures temporal RGB variation and persistent Canny edges in screen coordinates, and proposes stable edges near screen borders or the crosshair region. Morphological closing and dilation connect nearby UI strokes and add a safety margin. Low-motion clips cause the detector to abstain rather than label static world geometry as UI.

This is a conservative heuristic, not semantic UI segmentation. Translucent panels, animated health bars, subtitles, moving minimaps, and world-anchored labels can escape detection; stable world outlines can be false positives. It may mask text strokes without completely filling a panel. The preview and manual polygons are part of the intended workflow. During two-pass refinement, COLMAP receives the global union of conservative exclusions and candidate regions through its required `original_filename.png` mask naming convention; the preliminary model receives only conservative exclusions. See [COLMAP's masking documentation](https://github.com/colmap/colmap/blob/main/doc/faq.rst).

### Cel-aware objective

Cel shading does not inherently prevent a radiance field from fitting images. The harder issues include weak texture for SfM, sharp outlines, and view-dependent/nonphysical shading. Our hypothesis is that explicit image-edge supervision and a small flat-region penalty may preserve the style better than the matched appearance baseline. This is an experiment, not a proven solution to inconsistent 3D shading.

With target image `I`, render `R`, valid mask `M`, normalized RGB Sobel gradients `G`, and `E = max_channels(abs(G(I)))`, the implemented objective is:

```text
Lrgb  = weighted_mean(abs(R - I), M * (1 + edge_boost * E * M3))
Ledge = mean_valid(abs(G(R) - G(I)), M3)
Lflat = mean_valid(abs(G(R)), M3 AND E < flat_threshold)
L     = 0.8 * Lrgb + 0.2 * (1 - SSIM_valid)
        + edge_weight * Ledge + flat_weight * Lflat + scale_regularizer
```

`M3` requires all pixels in a 3×3 neighborhood to be valid. SSIM uses complete valid 11×11 windows and a uniform kernel. Mask downsampling follows Nerfstudio's exact image downsampling, rejecting partially masked blocks. Every masked mean normalizes by valid support, not the full image area. There is no black-target supervision or gradient penalty across a HUD boundary. The baseline sets `edge_boost`, `edge_weight`, and `flat_weight` to zero while retaining the same mask-safe RGB/SSIM implementation. It is a controlled baseline, not an exact reproduction of stock Splatfacto's masking behavior.

Defaults are `edge_weight=0.15`, `flat_weight=0.02`, `edge_boost=2.0`, and `flat_threshold=0.025`; tune on validation views. The flat penalty may erase weak texture, and edge supervision may amplify pose errors or compression noise. SH degree is separately configurable; lowering it is another ablation, not part of the default loss comparison. No global palette quantization is applied.

### Evaluation protocol

Registered frames are sorted by capture index. With `holdout_every=8`, remainder 0 goes to validation, remainder 4 goes to test, and the rest train. Validation is used during training; `ns-eval` uses test. No appearance training uses validation/test images. Sparse initialization retains points observed by at least two training cameras and uses neutral-gray colors instead of COLMAP's pooled colors.

COLMAP estimates poses and geometry using **all frames**, including held-out views: this is a transductive pose-estimation protocol. It is not a claim of reconstructing unseen geometry without test imagery. Nearby video holdouts are also an easy interpolation benchmark. For stronger conclusions, add separated camera-path segments or independently captured evaluation views and explicitly report how their poses were registered.

Metrics are valid-pixel PSNR/L1, valid-window SSIM, and RGB-gradient L1. They are averaged per image by Nerfstudio. `valid_fraction` and `ssim_valid_fraction` report support; zero SSIM support makes SSIM uninformative. This SSIM differs from Gaussian-window benchmark implementations. Masked LPIPS is deliberately not reported because arbitrary masking contaminates its receptive fields. Use the same evaluation masks and views across comparisons; otherwise one method can look better simply by ignoring more pixels.

## 7. Code map and tests

| File | Responsibility |
| --- | --- |
| `config.py` | Strict YAML sections and range validation |
| `frames.py` | Timestamp sampling, optional frame filters, extraction manifest |
| `masks.py`, `editor.py` | Global HUD proposals, mask previews, offline editor |
| `colmap.py` | Masked SIFT/matching/mapping, component selection, camera conversion, splits, PLY |
| `losses.py` | Differentiable masked RGB/SSIM, edge/flat losses, metrics |
| `ns/model.py`, `ns/method.py` | Custom Nerfstudio model and two registered methods |
| `pipeline.py`, `cli.py` | Local stages, subprocess commands, manifests and artifacts |
| `modal_app.py` | CPU/CUDA images, uploads, persistent volume, remote stages |
| `tests/` | Synthetic video, mask behavior, camera transforms, splits, gradients |

Paths in this table are relative to `src/gamefield` unless at the repository root. To run all local tests, install CPU-compatible PyTorch as well:

```bash
python -m pip install torch==2.4.1
pytest -q
ruff check src tests modal_app.py
```

Without PyTorch the loss tests skip; normal local preprocessing does not need it. Tests do not contact Modal or download neural models. The actual cloud rasterizer check is the separate `smoke` action. For a non-Modal Linux workstation with matching CUDA dependencies and COLMAP 3.7, the CLI also supports `gamefield reconstruct`, `train`, `evaluate`, `render`, and `export`.

Troubleshooting:

| Symptom | Next step |
| --- | --- |
| Few/no COLMAP cameras | Inspect masks, increase overlap, capture translation and textured objects; try `sfm.matcher: exhaustive` on a short clip |
| Disconnected reconstruction | Read `sfm_report.json`; recapture missing transitions rather than treating components as one scene |
| Distorted geometry | Check fixed FOV, camera cuts, dynamic subjects, and incorrect poses; losses cannot repair these reliably |
| UI floating in the scene | Add global polygons and rerun from a new dataset |
| Flat regions look oversmoothed | Lower `flat_weight` or compare to the baseline |
| CUDA out of memory | Lower `extract.max_width`/`max_frames` and create a new dataset; inspect Gaussian growth |
| CLI option mismatch | Use the pinned Nerfstudio stack and Ubuntu 22.04 COLMAP; modern COLMAP renamed several SIFT flags |
| Remote job fails | Download its stage log; image build logs live in Modal. The GPU image checks dependencies/plugin CLI at build time |

## 8. Class project and references

The [CS184/284A project page](https://cs184.eecs.berkeley.edu/fa26/project/) asks CS284A teams to center the work on a technical contribution and produce a 4–6 page paper in the SIGGRAPH format. Treat this repository as a research starting point: establish a baseline, test masking and style-loss hypotheses, report failures, and distinguish your contribution from COLMAP/Nerfstudio. The course also expects most project work to be your own; understand and disclose this generated starting code. See `docs/experiments.md` for a proposed evaluation plan.

Upstream foundations and implementation references:

- [3D Gaussian Splatting, Kerbl et al.](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) supplies the representation and optimization foundation; this project uses Nerfstudio's implementation.
- [Nerfstudio, Tancik et al.](https://arxiv.org/abs/2302.04264) supplies the training framework. [Splatfacto documentation](https://docs.nerf.studio/nerfology/methods/splat.html) describes its Gaussian implementation and export support.
- [Nerfstudio camera/data conventions](https://docs.nerf.studio/quickstart/data_conventions.html) define the OpenGL camera basis. The converter in this repository explicitly inverts COLMAP world-to-camera transforms and flips camera Y/Z axes.
- [COLMAP](https://colmap.github.io/) supplies camera estimation and sparse reconstruction.
- [NeRF, Mildenhall et al.](https://www.matthewtancik.com/nerf) is the related radiance-field formulation. This repository implements the Gaussian path; a custom NeRF trainer is not included.
- [Modal CUDA guide](https://modal.com/docs/guide/cuda) documents the cloud execution environment.

Custom work here comprises the gameplay preprocessing, mask proposal/override workflow, explicit dataset conversion and evaluation splits, mask-safe style losses/metrics, and Modal orchestration. It does not reimplement COLMAP, the Gaussian rasterizer, densification, or the Nerfstudio trainer.
