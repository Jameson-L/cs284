# UI and foreground masking

GameSplat uses one global screen-space mask per dataset: white (`255`) pixels are valid scene observations and black (`0`) pixels are ignored. The same shape is written for every extracted frame. This deliberately favors a stable, inspectable policy over frame-specific segmentation, which can make SfM and training disagree about the scene.

Automatic preparation writes `masks/` for Splatfacto, `colmap_masks/` for COLMAP, `previews/`, and `mask_report.json`. Inspect the previews and report before reconstructing. A mask that excludes more than `mask.max_mask_fraction` (45% by default) is rejected.

## Automatic evidence

`mask.mode: auto` combines two independent proposals.

1. **Persistent HUD edges.** Sparse frames are resized for analysis. A pixel must be both low-variation in RGB and a persistent Canny edge, and must lie in a border prior or the optional center/reticle prior. The initial mask keeps only measured connected components; it does not dilate them.
2. **Camera-attached foreground.** Consecutive sparse frames are compared with color and locally normalized texture patches over a small translation window. A patch needs a good, unambiguous local match and nonzero displacement. Per-sample results are unioned, small components are discarded, surviving components are convex-hulled independently, and the result is dilated. This is intended for first-person hands, tools, and weapons.

The HUD detector also produces a lower-confidence **candidate** margin: less-persistent HUD-edge evidence is morphologically grown and dilated. It is intentionally separate from the measured initial exclusion. A nearly static capture causes the HUD detector to abstain rather than treating static scene geometry as UI.

Foreground evidence is always a hard exclusion. It aggregates patch support over time, so a global pixel-wise disagreement vote cannot reliably validate it later.

## Regimes

| Regime | Configuration | Training mask | COLMAP mask | Use case |
| --- | --- | --- | --- | --- |
| Hard automatic | `mask.mode: auto`, `train.disagreement_refinement: false` | Initial HUD, candidate margin, and foreground are all excluded. | Same full union. | Conservative default when UI is obvious. |
| Candidate refinement | `mask.mode: auto`, `train.disagreement_refinement: true` | Initially excludes measured HUD and foreground, but leaves candidate pixels available. | Excludes the full union from the outset. | Preserve uncertain features for a learned second decision. |
| Common-pixel baseline | `mask.mode: common` | Excludes pixels with little RGB range over all frames. | Same mask. | A simple baseline; it can confuse static scene geometry with UI. |
| Manual | `mask.mode: manual` plus `--manual` | User polygons only. | Same mask. | Known or unusual UI layouts. |
| Unmasked baseline | `mask.mode: none` | All pixels valid. | All pixels valid. | Ablations and captures without screen-attached content. |

Manual polygons use normalized `[x, y]` coordinates. Includes are applied first and exclusions second, so an exclusion wins on overlap:

```json
{
  "include": [[[0.04, 0.04], [0.25, 0.04], [0.25, 0.22], [0.04, 0.22]]],
  "exclude": [[[0.86, 0.84], [0.98, 0.84], [0.98, 0.98], [0.86, 0.98]]]
}
```

Use `gamesplat mask-editor --image frame.png` to create a local editor when hand-drawing these regions is easier.

## Candidate-disagreement refinement

When refinement is enabled, the workflow is:

```text
prepare broad masks -> first COLMAP -> preliminary splat -> candidate vote
    -> final mask policy -> rebuilt COLMAP -> final splat
```

The preliminary run uses `train.preliminary_iterations` (5,000 by default), disables camera-pose optimization for evaluation consistency, and retains checkpoints. At the latest `train.disagreement_checkpoints` checkpoints, it renders every training view and counts RGB errors above `train.disagreement_threshold`. A pixel must be observed in at least `train.disagreement_min_frames` views, cross `train.disagreement_frame_fraction` in every checkpoint, and lie inside the candidate mask to become a confirmed UI exclusion. Unobserved candidates remain conservatively excluded.

The final cleanup closes the union of pre-existing and newly confirmed exclusions. During this preliminary decision it writes refined masks only for training views, leaving validation and test masks unchanged for the checkpoint evaluations. The resulting global `hud_refined` policy is then saved and used identically by the rebuilt SfM pass and final training.

The workflow refuses to skip its dependencies: final training requires both the preliminary refinement result and the subsequent COLMAP rebuild.

## Tuning and diagnostics

Start from `configs/default.yaml`. `configs/minecraft2-hud-refine-single-sfm-30k.yaml` and `configs/wuwa-hud-refine-single-sfm-30k.yaml` enable candidate refinement without trajectory selection; the corresponding `*-angle30-*` configurations combine it with broad-to-dense SfM.

- Raise `edge_persistence` or lower `temporal_std_threshold` to make initial HUD proposals stricter.
- Increase `candidate_dilation_pixels` when the uncertain UI margin is too narrow; it does not enlarge the measured initial HUD mask.
- Tune the `foreground_*` controls only after inspecting the yellow foreground overlay in `previews/`.
- Use `mask_report.json`, `candidates.png`, and `foreground_patch.png` to distinguish a bad mask from an SfM or training failure.

Changing masks after a reconstruction is intentionally rejected: masks affect camera estimation. Prepare a new dataset, or use the refinement workflow so the dependent reconstruction is rebuilt.
