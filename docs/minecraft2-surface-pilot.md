# Minecraft 2: plane-constrained texture reuse

This experiment tests whether automatic texture reuse helps when a receiving
surface also receives smaller splats and limited geometry refinement. It reuses
the completed `minecraft2-auto-hard-angle30-v1/splatfacto-auto-hard-30k-v1`
checkpoint. Masking, COLMAP, the original checkpoint, and camera poses are unchanged.

```bash
modal run --detach material_modal.py --mode geometry \
  --scene minecraft2-auto-hard-angle30-v1 \
  --source-run splatfacto-auto-hard-30k-v1 \
  --run-id surface-repeat-pilot-v5 --iterations 400
```

Use a fresh run ID for another attempt. The command is billable and uses one
A10G worker with an hour timeout. Results are committed to
`/material_pilots/<scene>/<run-id>` on the existing `gamefield-data` volume.
There is no manual selection, material annotation, or Minecraft world-file input.

## Automatic verification

1. Sample twelve training views; propose disjoint repeated patches using RootSIFT
   and homography RANSAC. Require luminance correlation 0.90 and gradient
   correlation 0.65. Only mappings with at least 15% sampling advantage in both
   directions supply donors.
2. Lift each patch separately using frozen baseline rendered expected depth.
   Fit its local plane with deterministic RANSAC. At least 85% of the sampled
   points must lie within 2.5% of the patch's robust spatial extent. If that
   fails, fit existing COLMAP points projected into a 1.75x local patch window:
   require at least 16 points, 70% plane support, and two-dimensional image
   coverage. Plane provenance is recorded. Reject uncertain coverage and
   line-like support.
3. Intersect both patches' camera rays with their respective planes. Reproject
   these distinct physical point sets into nearby independent training cameras.
   Require in-frame, unmasked samples, baseline opacity above 0.85, depth
   agreement within 5%, at least 128 jointly visible samples, and correlation
   at least 0.80 in at least one distinct pose.
4. Gate dense transfer samples by original masks, baseline opacity, plane-depth
   agreement, and joint visibility in the independent passing camera. Require
   at least 128 surviving samples and 30% coverage, and transfer only these
   supported pixels. Retain the donor's fixed observed colors with a per-channel
   mean brightness adjustment, as in the color-only pilot.

The two patches are **never triangulated as the same physical surface points**.
New appearance verification uses training observations only. Plane estimation
can reuse the existing baseline's COLMAP point cloud, whose original geometry
processing used the registered capture. The refinement does not read validation
or test RGB to select texture correspondences. It evaluates 16 validation views;
the 16 test views remain unused by this experiment.

The v1 and diagnostic-v2 attempts stopped before optimization. Among 204 initial
repeats, 71 had a sampling advantage; all 71 failed the strict expected-depth
plane gate. Their high-opacity support fractions were at least 99.7%. Lowering
the required inlier fraction for diagnosis alone revealed best-plane support of
only 31-58% in 37 patches, with the other patches failing even that check. This
motivated the COLMAP fallback. The visibility tolerance was widened from 2% to
5% to accommodate noisy baseline expected depth; independent observed-image
agreement is still required. These changes used training diagnostics, not
validation quality scores.

The v3 sparse-plane attempt produced eight candidates passing both local plane
fits. Four also passed independent-view appearance verification, but none met
the original whole-patch 70% dense-support requirement. The v4 variant explicitly
intersects dense support with visibility in that independent camera and accepts
partially supported patches at 30% coverage. Unsupported pixels never contribute
to transfer. This is a more selective pixel mask, despite accepting partial
patches. It does not waive the plane or independent-image verification tests.
The v4 L4 worker was stopped during its first CUDA compilation; v5 runs the same
algorithm on the already cached A10G kernel build. No quality evaluation occurred
in the stopped attempts.

## Geometry and controls

Select at most 2,048 existing parents inside verified receiving patches. Require
baseline visibility, proximity to the fitted plane, and a projected radius of at
least 0.8 pixels. Reject oversized splats extending far beyond a local patch.
Each selected parent is replaced by four deterministic children. Children start
on the plane, their two tangent axes are smaller by a factor of sqrt(2), and
their normal thickness is limited to 20% of the smaller parent tangent radius.
Offsets preserve the parent's in-plane covariance moments. Half-parent alpha
approximates preserving integrated opacity; actual compositing is nonlinear.
Measure the split initialization separately to expose its initial image change.

Refinement parameterizes each child by:

- RGB DC coefficient changes; higher-order SH stays fixed.
- Two position coordinates in the fitted plane, bounded to half a child radius
  per coordinate. Normal displacement is exactly prohibited by parameterization.
- Two tangent log-scale changes bounded to +/-log(1.5); fixed normal thickness.
- Rotation about the fitted normal, bounded to +/-15 degrees.
- Logit-opacity change bounded to +/-2.

The optimization combines original masked-image L1, a small normalized geometry
anchor, a color anchor, and (in the sharing arm) donor appearance L1 at 2x render
resolution with weight 0.15. Camera corrections from the source checkpoint are
applied, then frozen. Global densification callbacks are disabled.

| Arm | Allocation / optimized parameters | Donor loss |
| --- | --- | --- |
| Original baseline | Original checkpoint | None |
| Color control | Original selected parents; DC colors only | None |
| Geometry control | Four children per parent; constrained geometry, colors, opacity | None |
| Geometry + sharing | Identical children and initialization to geometry control | 0.15 weight |

All refinement arms get 400 updates with identical training-view ordering and
native/2x render counts. The schedule alternates coverage of all training views
with matched-view updates. The geometry control shares the match-selected
allocation, so its comparison with sharing isolates the additional transfer
objective, not the value of match-guided allocation itself.

## Evaluation and artifacts

Evaluate all 16 validation views with original valid-scene masks. Also evaluate
fixed receiving-region masks projected from baseline planes before any updates,
with frozen-baseline depth and opacity visibility checks. These ROIs are common
to every arm and help avoid hiding local changes in full-frame averages. ROI
pixel counts and per-view scores are included; no texture correspondence is
selected from validation metrics.

Outputs include `baseline.ply`, `color_control.ply`, `geometry_control.ply`,
`geometry_shared.ply`, `surface_report.json`, `surface_matches.json`,
`allocation.json`, donor/receiver patch previews, ROI masks and rendered
comparisons. The final report also records the transfer loss's gradient norm
with respect to in-plane offsets, checking that sharing actually reaches geometry.
All PLYs use the ordinary Gaussian schema; no viewer changes are required.

The source is in `src/gamefield/ns/surface_refine.py`, with projection, robust
plane fitting, splitting and constrained parameters in
`src/gamefield/surface_materials.py`. Focused tests cover projection round trips,
plane/outlier rejection, occlusion, independent-view appearance disagreement,
moment preservation, and exact planar parameter constraints.

## Limits

Rendered depth and COLMAP points are estimates, not ground truth. Their errors
can bias planes and reject useful transfers. A 5% depth tolerance can also admit
nearby occluding surfaces. One independent passing view
provides evidence, not proof of shared material identity. Coplanar texture
variants can still be confused; genuinely nonplanar geometry is excluded.
Splitting changes coverage and opacity even before optimization. Any measured
benefit must therefore be compared against the geometry control, alongside
original and split-initial scores. A result on this one scene would establish
a pilot result, not general game-wide performance or research novelty.

## Measured Minecraft 2 result (v5)

The run accepted four patch mappings, with supported-pixel fractions of 35.9%,
36.6%, 55.4%, and 53.3%. Independent-view luminance correlations were 0.874,
0.973, 0.921, and 0.974. It split 528 parents into 2,112 children, increasing the
model from 251,553 to 253,137 Gaussians. The worker completed in 184.7 seconds.

| Arm | Mean full-frame validation PSNR | Mean receiving-region PSNR |
| --- | ---: | ---: |
| Original baseline | 33.05977 dB | 36.41235 dB |
| Split initialization, before updates | 33.05695 dB | 35.71792 dB |
| Original-parent color control | 33.05991 dB | 36.40344 dB |
| Geometry control, no sharing | 33.05954 dB | 36.19948 dB |
| Geometry + sharing | 33.04383 dB | 33.13093 dB |

Full-frame means cover all 16 validation views. Receiving-region means cover the
14 views containing at least 128 ROI pixels, using identical masks for every arm.
ROI support varies from 249 to 18,354 pixels across these views. The two views
without an ROI are excluded only from the ROI mean, not the full-frame mean.

**The combined method degraded validation quality.** Geometry without sharing
recovered much of the split initialization's local error. Adding donor transfer
reduced its training objective but worsened receiving-region PSNR by 3.07 dB
relative to the matched geometry control. This is not evidence that texture
sharing improves the reconstruction.

The transfer objective's in-plane offset gradient norm was 0.000505. The sharing
arm reached the allowed scale and rotation bounds, and 1,974 of the 2,112 child
centers differ from the geometry control by more than 1e-7 world units. Export
checks found a maximum child-to-plane normal distance of 2.81e-8, confirming that
the parameter constraints held. Both geometry PLYs have 252,060 finite vertices
after opacity filtering and the standard 62 float properties. Every non-child
property is identical between the two geometry exports.

Artifacts are downloaded under
`data/minecraft2-surface-pilot/surface-repeat-pilot-v5/`, including
`receiving-region-comparison.png`, `match-contact.png`, and
`export_validation.json` in addition to the worker outputs. The match preview
shows donor targets beside the receiving observations; it is not a ground-truth
material-identity annotation. The crop comparison uses validation view 3, selected
for the largest ROI among the four saved views; reported metrics use all views.

## Frozen-geometry diagnostic ablation

The combined geometry + sharing arm changes both colors and geometry, so v5
cannot isolate which optimization channel causes the degradation. A final
two-arm diagnostic keeps the exact same split allocation and freezes its
geometry while optimizing only child DC colors, with and without donor loss:

```bash
modal run --detach material_modal.py --mode geometry_ablation \
  --scene minecraft2-auto-hard-angle30-v1 \
  --source-run splatfacto-auto-hard-30k-v1 \
  --run-id surface-color-ablation-v6 \
  --reference-run surface-repeat-pilot-v5 --iterations 400
```

The runner checks the parent allocation, match identities, plane centers and
normals, baseline and split-initial validation PSNR, and ROI pixel counts against
v5 before optimizing. The loss weights, view schedule and iteration count stay
fixed. No validation-driven weight sweep is performed.

The v6 diagnostic passed those checks and completed in 140.3 seconds:

| Split-splat optimization | Full-frame PSNR | Receiving-region PSNR |
| --- | ---: | ---: |
| Fixed geometry, colors, no sharing | 33.05918 dB | 36.10575 dB |
| Fixed geometry, colors + sharing | 33.04793 dB | 33.71515 dB |
| Geometry + colors, no sharing (v5) | 33.05954 dB | 36.19948 dB |
| Geometry + colors + sharing (v5) | 33.04383 dB | 33.13093 dB |

Sharing degrades local quality even with geometry frozen: 2.39 dB relative to its
frozen-geometry control. With geometry enabled, its penalty is 3.07 dB relative
to the geometry control. Additional geometry freedom did not fix this transfer
objective. The experiment does not identify a unique cause among imperfect
registration/material identity, lighting differences, filtering and loss
weighting. Low transfer-training error is not sufficient evidence of a good
reconstruction.

The added scale and rotation degrees of freedom reached their bounds in the
sharing arm. This supports treating unconstrained donor-driven geometry updates
with caution; it does not prove that geometry refinement is generally harmful.
The geometry control slightly outperformed the frozen-geometry control in the
receiving regions, though both remained below the original baseline.

The v6 files are under
`data/minecraft2-surface-ablation/surface-color-ablation-v6/`.
Binary export checks confirm all non-DC properties are bitwise identical between
the two v6 PLYs, which each contain 252,060 finite vertices. The combined metric
summary is `data/minecraft2-surface-pilot/comparison_summary.json`. A labeled
observed/original/control/shared detail crop is `diagnostic-detail.png` in the v5
directory; its adjacent JSON records the automatically selected crop bounds.
That diagnostic selects the largest local output change within a fixed ROI in
validation view 3, and is not an unbiased sample of the full scene.
Both split comparisons have equal Gaussian allocation, initialization, loss
weights, training schedules and validation masks. These are single-seed results
on one capture with four accepted local mappings, not a broad benchmark.
All 66 local tests and lint checks pass. The experiment's GPU apps are stopped.
