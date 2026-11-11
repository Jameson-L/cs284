# Current goal: reconstruction improvement from repeated textures

**Historical donor-transfer experiments stopped at the user's request.** The
user subsequently resumed with a joint shared-template approach, recorded in
`shared-template-goal.md`, under the same cumulative $20 cap. The persistent
goal API still shows the older paused objective because it cannot edit/resume
it. No experimental PLY is accepted as an improvement. The earlier overview is
in `repeated-texture-postmortem.md`; entries below preserve that history.

Develop an automatic repeated-texture prior that improves Minecraft 2 Gaussian
reconstruction, with unchanged masking and ordinary PLY output. No manual asset
labels, UV annotation, or special viewer. The latest instruction caps **new Modal
spending at $20**, superseding the older $200 project budget. The user authorized
autonomous experiments over the next few hours.

## Spending guard

All new GPU experiments use `prior_modal.py`, one A10G with at most eight CPU
cores and 32 GiB RAM, a 30-minute timeout and five-second idle window. A persistent
Modal Dict ledger reserves $1.50 before each job. Completed jobs replace this with
a conservative charge of `$0.000625 * runtime_seconds + $0.15`; interrupted jobs
retain the full reservation. New workers are refused above $17 committed. The
remaining $3 is withheld for image builds, initialization, egress and uncertainty.
This is conservative accounting, not an invoice fetched from Modal billing.

The upper rate exceeds the bounded worker's GPU/CPU/RAM rates on the
[official Modal pricing page](https://modal.com/pricing), checked November 10,
2026. Do not reset the ledger or bypass this runner to launch more experiments.
The named Dict is `gamefield-texture-prior-20usd-20261110-1412`. No GPU experiment
was launched between the new cap instruction and this ledger's first job.

## Evidence and revised method

The earlier RGB-copy prior hurt reconstruction. Its four "donors" were selected
within individual frames, without checking the whole recording. The first new
audit projects both physical patches into all 96 training cameras. None of the
four old donors has the best global sampling resolution. One pair reverses its
apparent resolution advantage by about 2.5x, though its fine-detail agreement is
also weak and needs rejection or better registration.

Coarse brightness correlation can be dominated by repeated geometric edges.
New discovery additionally checks band-pass texture agreement inside the
independently verified support. Smaller patches and broader automatic discovery
seek true texture interiors, not only large object corners. Support masks are
saved and carried into observation confidence.

The intended prior uses donor frequencies that have reliable training evidence
but lack corresponding receiver evidence. Camera-to-chart Jacobians map each
texture frequency to screen frequency. Receiver confidence takes the best
available training observation in each direction, including anisotropic views.
This is distinct from choosing a donor merely because it is close in one frame.
Illumination is modeled by a smooth local gain; observed receiver low frequencies
are preserved. Registration and band agreement must pass before transferring
detail. The original-image term and donor term must use comparable local support.

Projection explicitly accounts for gsplat's half-pixel raster centers, verified
against the [pinned rasterizer implementation](https://github.com/nerfstudio-project/gsplat/blob/v1.4.0/gsplat/cuda/csrc/rasterize_to_pixels_fwd.cu).
This matters when converting OpenCV image-array coordinates to physical rays.

## Evaluation protocol

- Use training RGB to discover textures, estimate confidence and verify mappings.
- Use the existing validation split for method development and control selection.
- Keep the 16 previously unused test views out of model selection. Evaluate them
  only after a promising method and its parameters are fixed.
- Compare against the original checkpoint and an equal-compute, equal-count
  no-sharing control. If splats are added, both arms get the same allocation.
- Define weak receiving regions using training evidence before inspecting
  validation/test errors. Report global and receiving-region metrics, coverage,
  per-view outcomes, and visual crops; do not hide unaffected or harmed views.
- A controlled downsampling experiment can test the mechanism, but it must be
  labeled separately and cannot substitute for improvement on the actual capture.
  A fully trained high-resolution checkpoint cannot count as an honest degraded
  training baseline unless its leaked appearance information is removed.

Confidence-gated frequency injection itself is related to
[ConFi-GS](https://arxiv.org/abs/2605.24964). The candidate graphics contribution
here is an observed, automatically registered **repeated material prior** using
actual other scene instances, followed by baking into ordinary Gaussians. A
novelty claim requires comparison to this and other prior work; a working loss
or a training-error decrease alone does not establish the project goal.

## Experiment log (November 10)

All new artifacts are on `gamefield-data:/texture_prior/<run-id>`. Local audits
and reports are under `data/texture-prior/`. These experiments keep test RGB
untouched. PSNR values below are means of per-view values; small patch supports
must not be confused with meaningful global quality gains.

| Run | Result / implication |
| --- | --- |
| observation-audit-v1 | All four earlier donors lose their apparent resolution advantage when considering the whole training capture. |
| texture-discovery-v2 / observation-audit-v3 | Eight stricter matches; three accepted spectral-prior charts, only 69 active Gaussians. |
| spectral-prior-v4 | Unnormalized spectral loss has almost no effect. |
| spectral-normalized-v5 | 900-step local refinement: original receiving-region PSNR 37.530, no-prior control 37.621, donor prior 38.039. Global PSNR essentially unchanged (33.0598). Coverage is very small. |
| spectral-content-ablation-v6 | Same region: repeat 38.039, **self 38.060**, scrambled 37.955. The apparent gain is not specific to repeated texture. This does not meet the goal. |
| spectral-multitile-v7 | Ten charts / 388 active splats: original region 33.232, control 33.141, repeat at weight 1: 32.722. Larger support exposes harm. Region differs from v6. |
| planar-template-discovery-v8 / planar-template-audit-v9 | Four classical rectangle matches; global resolution audit still required. Most are again portal regions. |
| native-validation-v10 | Failed before image evaluation: older report lacked optional `maximum_tiles`; fixed with backward-compatible default. Failure remains charged in budget. |
| native-validation-v11 | Exact 3024x1898 source validation frames, trained only at 1280x803. Original ROI 38.111, control 37.629, repeat 37.730, self 37.683, scrambled 37.510. Donor helps vs controls slightly but loses to original. Native evaluation is not a success either. |

Native-resolution evaluation was specified before reading native validation
pixels. Sequential decoding and exact stored source-frame indices are checked
by resizing with the original `INTER_AREA` operator and comparing against the
existing validation image (maximum allowed discrepancy 1/255). Masks are nearest
upsampled from the existing pipeline; intrinsics scale independently in x/y to
account for rounded training image height. No native validation RGB enters fitting.

Planar discovery: fit dominant planes from the existing COLMAP cloud, rectify training
observations, and retrieve disjoint, equally sized world-space texture patches.
This seeks wall/floor repeats without requiring several SIFT keypoints per tiny
brick. Baseline depth and two independent training views must verify each match.
The subsequent all-96-view frequency-confidence audit can still reject a donor
that fails to add information. Discovery and prior-content controls remain
separate from any claim of successful reconstruction improvement.


The first planar atlas run (`plane-texture-discovery-v12`) exposed OpenCV's
32767-row remap limit. The sampler now chunks large point arrays, with a
regression check. Corrected run v13 finds 15 repeats; atlas inspection reveals
these are still portal patches. No wall-coverage gain is claimed for v13.
All-96-view audit v14 gives true donor sampling advantages from 1.33x to 2.31x.
A fixed-grid retrieval phase problem was then corrected by template translation
refinement; an arbitrary-period regression case checks this. A per-plane match
quota prevents one repeated object from consuming discovery capacity.

`plane-split-prior-v15` tests 12 accepted charts with identical nine-child
capacity expansion in all five arms (0, 0.2, 1.0 repeated weight, self and phase
scramble). Parent centers/orientations are retained in the mixture moments;
there is no plane snapping. Exact centroid/full-covariance and first-order
opacity-mass invariants are checked locally. Nonlinear alpha compositing is
not exactly preserved, so the split initialization is scored separately and
must recover before this can improve on the untouched baseline.


Further results:

- `plane-split-prior-v15`: same-region original 21.408 dB, split control 21.289,
  repeat weight 1: 21.300, self 21.289, scrambled 21.298. No benefit over original.
- `plane-refined-discovery-v16` computed all atlases but failed serializing a
  NumPy int in a refined coordinate. Explicit Python ints and a JSON regression
  check fix this. `plane-refined-discovery-v17` reuses those cached atlases and
  succeeds: 27 verified pairs on planes 0/2/3/5/7 (8/7/8/3/1).
- `plane-refined-audit-v18`: all 96 training views, 96-square charts to bound
  memory. Some portal advantages exceed 4x; individual brick-wall advantages
  must be read from this global audit rather than discovery-view quality alone.
- `wall-color-prior-v19`: strongest four nonoverlapping training-selected charts.
  Original ROI 25.491, control 25.445, repeat 0.2: 25.441, repeat 1: 25.342,
  self 25.362, scrambled 24.973. No repeated-texture benefit.
- `wall-native-validation-v20`: original ROI 26.380, control 26.151, repeat 0.2:
  26.157, repeat 1: 26.062, self 26.097, scrambled 25.671. Also fails native check.
- `planar-basis-prior-v21`: at most one chart per source plane, local visibility
  additionally bounds normal-space error to 10% chart width (converted correctly
  to ray-depth tolerance for grazing views). Dense planar Gaussian basis shared
  by all arms; original ROI 25.326, control 21.531, repeat 1: 21.555, self 21.540.
  This replacement damages original geometry/coverage and is rejected.
- `fused-wall-prior-v22`: donor confidence previously used all donor
  cameras while its target came from one. Register and Fourier-fuse up to 12
  donor observations, with per-frequency sampling confidence. Fuse receiver
  observations identically for the self control. Borrow only frequencies supported
  by accepted fused donor observations and lacking any reliable receiver view.
  Original ROI 25.326, no-prior color control 25.422, repeat 1: 25.378, self
  25.402. Fusion does not establish a repetition benefit.

Current code also supports bounded tangent refinement of **existing** Gaussians:
exact original initialization; no snapping, no splitting; 2D tangent motion,
fixed orientation/thickness, at most 1.5x tangent scale change and bounded opacity.
Only parents close to an independently fitted receiving plane get geometry
updates. `tangent-texture-prior-v23` tests this: original ROI 25.326, control
25.363, repeat 1: 25.253, self 25.309. No improvement specific to repetition.

New refinements save exact `receiving_charts.npz` so native evaluation does not
rediscover or change the evaluated geometry when discovery code evolves. Legacy
runs rebuild and match the saved pair/tile/side/crop identifiers exactly.

`donor-layout-prior-v24` reuses source Gaussian tangent footprints on the receiving
surface, with a receiving-baseline-only color initialization. Three charts reuse
346/75/126 donor Gaussians; the fourth has only one usable donor Gaussian and is
rejected. The full model has 251866 parameters' Gaussians versus 251553 original.
Low-resolution mean ROI improves from 25.326 to 25.912 with geometry reuse and
no color prior; the extra color prior adds nothing. This average hides roughly
7 dB harm on early wall views and 2–4 dB improvements on some later portal views.
`donor-layout-native-v25` rejects it: original native ROI 27.748 versus 24.283
after reuse. This is **not** a successful reconstruction improvement.

`texture-signal-oracle-v26` failed on OpenCV's float32 homography requirement.
The authoritative budget ledger includes a $0.157842 conservative charge for
that failed worker. Corrected v27
is a diagnostic direct texture reprojection, **not a deliverable renderer or PLY**.
It bypasses Gaussian capacity to test the signal itself: native original ROI
27.748; repeated missing-band injection 27.745; self band 27.747; repeat broader
detail 27.769; self broader detail 27.810. Current repeated donor detail has not
shown a useful advantage even in this diagnostic. No test RGB was read.

## User steering: independent geometry and color gates

The user asks to try geometry and color independently, using either where it is
safe. Geometry construction failure does not invalidate texture identity.
Appearance transfer still requires a reliable mapping to the receiving pixels;
an occlusion/wrong-surface mapping invalidates both routes.

A coupling bug in the donor-layout experiment is now fixed: rejection of a
geometry proposal used to leave that chart without trainable receiver colors.
With `color_fallback=True`, rejected charts retain their exact original geometry
and receive DC-only optimization. Accepted layout charts receive color and
opacity optimization on new Gaussians. Per-row opacity masks keep fallback
opacity, centers, scales and rotations frozen. Tests cover the all-rejected case
and remapping retained color receivers when another chart replaces geometry.

This is a **construction fallback**, not yet automatic selection based on whether
a constructed geometry proposal improves reconstruction. That quality gate must
use receiving training observations and preserve independent validation/test
evaluation. Plane-based discovery also still requires a usable geometric proxy;
a genuinely geometry-free color route would need verified image-space warps.

Latest ledger read: $6.17773 conservative completed worker charges, no live runs,
and $3 still held for overhead. The user's **$20 new-credit cap** remains binding.
The original full-capture goal is unproven; no successful final model is selected.

## Independent quality routing and whole-material investigation

`hybrid-color-control-v28` gives color-only proposals the same 2000 additional
steps as geometry reuse. `confidence-hybrid-v29` scores the untouched baseline,
color-only and reused-layout proposals on receiving **training** pixels. It
requires 2% color / 5% geometry MSE improvement, protects surrounding context,
checks 1x rendering against downsampled 2x rendering, and protects fine-scale
opacity. Decisions are saved before validation RGB is loaded. Assembled models
are rescored to catch interactions at patch borders. This is a training-fit
admissibility heuristic, not independent proof that a proposal generalizes.

The automatic routes were `unchanged, color_only, color_only, color_only`.
All geometry proposals were rejected. Native original ROI PSNR was 27.748;
hybrid data-only refinement 27.677; repeated color prior 27.666; self prior
27.677. Global native original was 32.27133 versus hybrid 32.27003. The routing
avoids most previous geometry damage but **does not improve reconstruction**.

Source construction errors (missing surface offset, inconsistent metric scale,
or nonrigid image-space texture warp) now also fall back to frozen-geometry color
optimization when an independently approved texture mapping exists. Unreliable
texture identity/alignment still invalidates both routes.

Bounded image-space affine registration is implemented separately from 3D
geometry reuse. Donor frequency confidence is transformed by the affine sampling
Jacobian. `affine-texture-oracle-v30` tests this before another splat fit: native
original ROI 27.748, repeated missing-band detail 27.744, receiver-only band
27.747, repeated broader detail 27.777, receiver-only broader detail 27.810.
The current partial-patch donor signal still provides no advantage. No successful
method is claimed; more optimization of those targets is not justified.

Local CPU analysis now reorients cached atlases using independently fitted
orthogonal scene-plane directions and computes masked band-pass autocorrelation.
No new frames, masks, annotations or GPU jobs are needed. Cached results are in
`data/texture-prior/lattice-probe/period-report.json`. On well-resolved regions:

- Atlas 0 has approximately 71.78/71.83 pixel period peaks (correlation .834/.880),
  plus stronger approximately 287-pixel arrangement repeats.
- Atlas 3 has approximately 140.65 and 70.46 pixel peaks (correlation .761/.703).
- Atlas sampling steps are .00162472 and .00165800 scene units per pixel,
  respectively. These are observed periodicities, not manually labeled blocks
  or proof of material identity.

The next signal test should use whole repeating material patterns with multiple
spatially distinct agreeing donors and explicit ambiguity rejection. The existing
32–48-pixel discovery windows may certify a common edge without certifying the
whole authored texture. Whole-pattern predictive improvement must be established
before another series of reconstruction variants. The 16 test images remain
unused; the original full Minecraft 2 improvement goal remains active.

The CPU whole-pattern check now finds two receiving candidates (one each on
atlases 0 and 3), each supported by two spatially distinct donors. A shared
observed scene period of .116709 is inferred from independent atlas-axis peaks;
this is not an externally verified Minecraft block dimension. Missing-detail
donor correlations are .873 and .886, with local-quartile agreement .784 and
.783. Several plausible coarse matches are rejected because their donors
disagree on fine detail. These are discovery results only: the candidates have
not yet passed all-view observation auditing or native validation, and no
reconstruction improvement follows from these correlations alone.

Whole-chart and two-donor consensus options are now wired into the candidate
builder/refiner. The focused periodic, prior, and oracle tests pass (17 tests),
and Ruff passes on the three changed modules. The latest read-only ledger check
reports $6.93935 conservative completed worker charges, no running jobs, and the
unchanged $3 overhead reserve within the $20 cap.

## Whole-pattern observation checks and continuous donor confidence

`whole-material-audit-v32` audits the four donor/receiver pairs against all 96
training views. Portal donor resolution advantages are 1.43x/4.81x; brick donor
advantages are 5.47x/3.60x. However, `whole-material-signal-v33` accepts zero
consensus targets: portal missing-band donor agreement .868 has only .001954
normalized windowed detail standard deviation (below .002), and brick agreement
is .667. No validation or test pixels were read by that signal run. Local bounded
translation/affine corrections do not rescue the brick match (.764 best observed
correlation); this diagnostic is training-only.

`discover_cached_materials` now searches every cached plane automatically, using
all independently supported period hypotheses instead of committing to one
harmonic before verifying materials. Cross-plane matching searches phase crops
and quarter-turns, rejects overlapping physical donors (including alternate
phase crops), requires distributed fine agreement, and rejects ambiguous
alternatives. `cross-material-discovery-v35` examines eight planes, 393 supported
small-period phase crops, nine double-period crops and no quadruple-period
crops. It proposes three distinct receiving charts (the original two plus one
additional brick chart). None of the surviving pairs is cross-plane; this is
search coverage, not evidence of successful transfer between separate walls.

`cross-material-audit-v36` adds a surface-normal depth tolerance of .1 chart
width and saves per-observation normal-depth errors. `cross-material-signal-v37`
still accepts zero at the .85 hard donor-correlation cutoff: the two brick
consensus scores are now .794/.828 with local-quartile agreement .755/.844,
while the weak portal case is unchanged. Again, no validation/test RGB is read.

Before inspecting native validation for these charts, `confidence-weighted-signal-v38`
is specified to admit distributed donor agreement above .75 and replace the
binary whole-band decision with per-frequency cross-power / auto-power
confidence. For two aligned real donor signals, shared detail contributes to
cross-power; independent errors contribute to auto-power. Negative estimated
shared power abstains. A small symmetric frequency neighborhood stabilizes the
estimate, and confidence multiplies the original donor-minus-receiver
observability band. Two physically distinct donors and the .002 detail floor
remain required. Native baseline and receiver-only controls use the same charts
and resulting bands. This is a diagnostic reprojection test; a positive result
would still require a matched ordinary-PLY reconstruction experiment.

`confidence-weighted-signal-v38` finishes with two brick charts. Native mean ROI
PSNR: baseline 33.223319, confidence-weighted repeated band 33.226841,
receiver-only band 33.225517. Pooled ROI MSE: .000497603 / .000497303 /
.000497429, respectively. The repeat advantage over self is only .001324 dB;
this is not a substantial or established useful reconstruction gain and does
not justify claiming success. Broader detail replacement harms both arms:
repeat-full 33.102972, self-full 33.112045. Four of sixteen validation views
contain these charts, totaling 17164 ROI pixels. The other test split remains
unread. No new PLY is selected or claimed to improve the baseline.

Latest ledger after v38: $7.769238 conservative completed worker charges, no
running workers, plus the unchanged $3 overhead reserve under the user's $20
cap. Full local suite: 110 passed (six existing Modal local-execution warnings);
Ruff passes on changed research modules. The goal remains active and unproven.

The evidence so far favors investigating geometry constrained by the coarse
repeated pattern, rather than further sweeps over high-frequency color losses.
On these charts, coarse appearance matches are strong but the trusted added
fine detail is weak. One prospective test is bounded multi-view fitting of a
receiver's planar pose using a repeated template, with a receiver-template
geometry control, followed by projection-preserving adjustment of the original
Gaussian basis. This has **not** been implemented or validated. It must preserve
ordinary PLY output and pass the existing native and untouched-test protocol.

## Metric texture-plane fitting and renderer contribution audit

`texture_geometry.fit_patch_pose` now implements bounded six-DOF rigid patch
fitting using cached training images and calibrated plane-induced image warps.
Metric scale is fixed; per-view photometric gain/offset are eliminated. Interior
support is fixed, translations are bounded to .1 chart width, and rotations to
five degrees. A synthetic multiview test recovers a known plane-depth error.
`plane_warp` preserves each original Gaussian's reference-camera ray and screen
footprint while retaining its offset from the fitted plane; unchanged planes
produce exactly unchanged means. Neither masking nor the viewer changes.

`texture-pose-fit-v39` fits both receiver-only and repeated-template controls
for the three automatically proposed charts. A separate receiving-only
photometric-consistency score compares internally excluded training views to a
prototype estimated from fitting views; donor RGB is absent from this score.
The receiver-template reference image is not among any scored receiving views.
Scores (original / self / repeat) are:

- Pair 0: .007029 / .007291 / .007513: reject both proposed geometry changes.
- Pair 2: .021363 / .008998 / .009061: both pass, self slightly better.
- Pair 4: .017437 / .012263 / .011967: both pass, repeat slightly better.

`texture-pose-warp-v40` bakes the selected changes into standard Gaussian PLYs,
with a smooth chart-boundary weight and no changes to colors/opacity/count.
It adjusts 533 portal-frame and 567 brick-chart Gaussians. Maximum relative
depth changes are about .44%/.52%. This **fails** actual reconstruction:
training portal-chart MSE rises from .000641 to approximately .001998, and native
mean ROI PSNR falls from 22.8411 to self 21.2506 / repeat 21.2422. Native global
32.27133 becomes 32.24444. The image-warp proxy is insufficient to approve a
Gaussian-model edit. These PLYs are experimental failures, not selected outputs.

`primitive-ownership-v41` measures alpha-compositing responsibility with exact
DC derivatives of constant-positive-color renders, including occlusion and
actual projected splat footprints. Four separated training views are used per
surface; this is unrelated to changing the masking pipeline. Among Gaussians
selected by world-space position/scale, counts with at least 80% of rendered
contribution inside the chart in at least two views are:

- Pair 1 brick source: 528 / 646; receiver: 369 / 458.
- Pair 3 portal-frame source: 2200 / 2394; receiver: 417 / 534.
- Pair 4 brick source: 450 / 517; receiver: 426 / 571.

Most selected splats belong to their chart, so mixed ownership alone is **not**
established as the cause of the warp failure. The close portal donor has much
more canonical representation capacity. Native crop inspection shows substantial
texture blur on the end-portal frame relative to the original pixelated video.
Its best donor training-image MSE is .0000431 versus receiver .0001587, although
this comparison alone does not prove transferable information or generalization.

`model-confidence-signal-v42` is the next direct reprojection diagnostic. Its
training-only confidence uses per-frequency receiver image-minus-original-render
power versus the corresponding donor residual after registration/illumination
normalization. It gates source frequencies by the **selected donor image's**
sampling support, removes overall illumination, requires two distinct donors,
and multiplies by their cross-power agreement. This tests representation
underfitting even when observations already contain a frequency; previous
visibility-only confidence could suppress that route. It retains native
baseline and receiver-only controls and does not fit new PLYs or read test RGB.

Final v42 result: native mean ROI PSNR baseline 22.84452, repeated band 22.83257,
receiver-only band 22.83285. Broader replacement also harms quality (repeat
22.67878, receiver-only 22.78773). Reconstruction-error confidence did not
produce a useful predictive improvement.

`target-identity-diagnostic-v43` runs locally on the existing validation frames,
using the saved dataparser transform, original masks and existing evaluation ROI.
The local decoder matches a previously saved native target crop within two
8-bit channel values. Only one portal chart in three views meets the specified
coverage and sampling gates. Its unaligned detail correlation is .493 for both
the receiver-only and donor ensemble templates. Allowing an affine alignment
**fitted to validation RGB for diagnosis only** gives .855 receiver-only versus
.948 donor ensemble. These are not held-out reconstruction results or PLY
improvements. They suggest that useful donor detail exists in this case but
the automatic mapping is insufficient. On the same three views, train-fitted
plane coordinates worsen unaligned donor detail correlation to .228 / .181.

Small camera corrections learned during baseline training are another possible
contributor. Leave-one-out interpolation of training corrections halves the
rotation discrepancy but retains 94% of translation discrepancy. Applying only
train-derived interpolated rotation to the diagnostic raises donor correlation
to .552, still far below the validation-aligned .948. No corrected-camera model
evaluation or success claim follows from this diagnostic.

At stopping: 38 budgeted Modal invocations (including failed workers), $8.434043
conservative completed worker charges since the $20 instruction, $3 overhead
reserve, no running workers. The 16 final test views remain unused. The latest
full suite passed 113 tests with six existing Modal local-execution warnings.

## Resumed joint-template experiment

The resumed experiment and revised objective are recorded in
`shared-template-goal.md`, with full methods, controlled results and artifacts in
`shared-template-results.md`. Unlike the earlier donor-image losses and flattened
layout transfer, it retains and jointly refines a detailed Gaussian template in
the actual renderer. Frozen native test results establish a positive local
donor-reuse result beyond equal-count receiver-only refinement and a phase-shifted
layout control. Continued sharing adds no substantial benefit over independently
refined donor copies. The result is limited to one automatically selected patch;
the earlier negative experiments above remain unchanged historical results.
