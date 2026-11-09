# Suggested CS284A experiments

## Research questions

1. Does excluding screen-space HUD improve camera registration and reconstruction quality?
2. Does edge supervision improve thin outlines in cel-shaded scenes at matched compute?
3. Does a small flat-region penalty reduce mottled colors without erasing useful texture?

The first task is to get a convincing baseline reconstruction. A failed SfM model is not evidence that the appearance loss failed. The proposed loss is a hypothesis and combines familiar image-space terms; do not claim novelty or effectiveness without comparisons and a literature review.

## Capture matrix

Capture at least two realistic and two cel-shaded static scenes, with translation and overlapping views. Include a mix of textured architecture, broad flat surfaces, and thin outlines. Prefer pairs with UI toggled on/off while following a comparable path. Record game/settings, clip duration, source resolution/FPS, FOV, camera behavior, and scene motion. Keep footage and usage permissions appropriate for the project.

| Condition | Pose masks | Training masks | Cel loss |
| --- | --- | --- | --- |
| Raw baseline | None | None | Off |
| Automatic HUD | Automatic | Automatic | Off |
| Corrected HUD | Automatic + manual corrections | Same | Off |
| Edge ablation | Same corrected poses | Same corrected masks | `edge_weight > 0`, `edge_boost = 0`, `flat_weight = 0` |
| Edge-weighted RGB | Same corrected poses | Same corrected masks | `edge_boost > 0`, other cel weights 0 |
| Full loss | Same corrected poses | Same corrected masks | All three terms |

Create separate datasets for pose-masking comparisons; changing masks after feature extraction would leave stale features. Use one fixed reconstructed dataset for loss ablations. Run at least three seeds when budget permits. Tune weights using validation only; reserve test views for the final table.

## Measurement

For masking, record annotation minutes, false-positive/false-negative examples, and mask IoU against a small manually annotated set. For SfM, report registered/extracted cameras, disconnected components, reprojection error, and sparse point count. A model can have low reprojection error but very limited coverage, so report both.

For appearance, report masked PSNR, SSIM, edge L1, number of Gaussians, training runtime, and side-by-side crops of outlines/flat surfaces. Use an identical manually reviewed evaluation mask for all conditions. The supplied `evaluate` command uses masks stored in each dataset, so its scores across differently masked datasets are not directly comparable. For that experiment, prepare a fixed evaluation protocol/dataset rather than comparing those raw JSON numbers. Even the custom edge metric favors the proposed edge objective; include visual judgments and RGB metrics too.

Periodic holdouts share nearby views and all frames contribute to SfM. State that protocol explicitly. A stronger extension would reconstruct on training frames and register separate test frames against the frozen model, without retriangulating geometry. That extension is not implemented here.

Avoid presenting rendered training trajectories as held-out accuracy. Use `evaluation/` images for quantitative comparisons and flythroughs as demonstrations. Save failed scenes and report why they failed. Screen-space outlines, reflections, particles, and animated shadows can violate static scene assumptions even with perfect UI masks.

## Suggested work allocation

| Workstream | Concrete outcome |
| --- | --- |
| Capture / SfM | Curated clips, reliable poses, reconstruction diagnostics |
| HUD masking | Manual annotations, automatic mask evaluation, failure analysis |
| Appearance | Loss ablations, tuning on validation, matched comparisons |
| Evaluation / presentation | Reproducible tables, visual crops, demonstration, paper |

These are workstreams, not claims of completed student contributions. Everyone should understand the pipeline and keep a record of their actual changes.

## Milestones

Start with one realistic scene and the mask-aware baseline. Next, get a cel-shaded scene reconstructing and inspect mask quality. Only then compare the loss terms. Finish with multiple scenes, fixed evaluation masks, repeat seeds, failure cases, and the report.

The [course schedule](https://cs184.eecs.berkeley.edu/fa26/project/) lists proposal November 10, milestone November 22, final deliverables December 6, and presentations December 7–8, 2026. Prepare the CS284A paper-format milestone early. The repository is the implementation starting point; proposal/report websites, videos, slides, actual results, and team attribution remain student deliverables.
