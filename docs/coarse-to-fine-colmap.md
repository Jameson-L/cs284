# Coarse-to-fine COLMAP reconstruction

GameSplat offers two pose-estimation regimes. Both use a fixed virtual camera model and masks before training starts; the optional coarse-to-fine regime narrows an unstable gameplay sequence to its longest temporally smooth trajectory before reconstructing it more densely.

## Shared COLMAP setup

Every pass uses CPU SIFT with a single `SIMPLE_PINHOLE` camera, the per-frame masks in `colmap_masks/`, and sequential or exhaustive matching according to `sfm.matcher`. Sequential matching considers `sfm.overlap` nearby frames. The matcher can use guided matching and a conservative SIFT ratio (`0.75` by default).

Bundle adjustment does not refine focal length, principal point, or extra camera parameters. Gameplay footage normally has a fixed virtual FOV, and letting intrinsics absorb bad correspondences can hide pose or geometry errors.

The exported dataset requires enough registered poses (`sfm.min_registered_images` and `sfm.min_registered_fraction`), disjoint periodic train/validation/test frame lists, non-coincident camera centers, and at least four sparse points seen by two training cameras. Sparse seed points are assigned neutral gray rather than COLMAP's averaged RGB, avoiding held-out-view appearance leakage.

## Single-pass reconstruction

Leave `sfm.max_pose_rotation_deg: null` for the standard path:

```text
extract broad frame stream -> build one mask policy -> COLMAP -> export transforms
```

COLMAP's component with the most registered images is exported after the quality gate. This is appropriate when the full capture is already a smooth, consistently tracked camera motion.

## Coarse-to-fine pose-track selection

Set a rotation cap to opt in:

```yaml
sfm:
  max_pose_rotation_deg: 30
```

The value is an adjacent-pose discontinuity threshold, not a target camera rotation. The pipeline then performs the following.

1. It preserves the source video and runs a **coarse** COLMAP pass on the original broad extraction. This pass writes under `coarse_colmap/` and can inspect incomplete registration without applying the final quality gate.
2. For each reconstructed component, it converts the registered poses, measures the relative rotation between each pair of temporally adjacent frames, and splits at angles above the cap. It chooses the component and contiguous interval with the longest smooth run, requiring at least three poses.
3. It re-extracts only that time interval at `min(2.5 × extract.fps, extract.max_frames / interval_duration)`. The second value prevents exceeding the frame budget. If the selected interval cannot be sampled more densely, the pipeline stops rather than silently running a duplicate pass.
4. It reapplies the saved broad mask policy without examining the dense frames again. It then runs the **dense** COLMAP pass, retains only the selected smooth temporal segment, and applies the regular export quality gate.

```text
broad frames + one mask policy
    -> coarse COLMAP -> longest smooth pose segment
    -> denser frames from that interval + reused policy
    -> dense COLMAP -> transforms and sparse initialization
```

The reuse is important: dense frames cover a non-representative temporal subset, so rerunning automatic HUD detection could change the masking policy solely because the sampling changed.

## Artifacts and combined workflow

The coarse pass is retained in `coarse_transforms.json` and `coarse_sfm_report.json`. `trajectory_refinement.json` records the selected frame names, time range, coarse pose angles, and dense FPS. `sfm_passes.json` records broad and dense passes along with the mask policy used by each.

When HUD candidate refinement is also enabled, the pipeline first completes broad-to-dense SfM with the initial policy, learns the refined HUD policy, and then repeats the appropriate reconstruction path with `hud_refined`. For a coarse-to-fine run, that means broad and dense SfM occur before and after refinement.

## Choosing and diagnosing a regime

Use the single-pass path when registration is stable over the entire intended sequence. Use coarse-to-fine when a long gameplay clip contains abrupt turns, tracking breaks, or multiple disconnected pose segments but includes a usable smooth interval.

- If no component contains three smooth poses, relax the cap or recapture with steadier motion.
- If the selected interval is almost as long as the broad stream, increase `extract.max_frames` or choose a shorter interval; otherwise it cannot become denser.
- Inspect `sfm_report.json` for registered and selected image counts, unregistered frames, seed-point count, reprojection error, and split sizes.
- A successful pose track still requires translation/parallax; pure camera rotation is rejected because camera centers coincide.

`configs/minecraft2-auto-hard-angle30-30k.yaml` and `configs/wuwa-hud-refine-angle-30k.yaml` are examples of the coarse-to-fine regime. The `*-single-sfm-*` configurations are matched single-pass references.
