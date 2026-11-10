# Repeated-texture reconstruction: final overview

Stopped at the user's request. The goal is paused, not achieved. There is no
validated improved Minecraft 2 PLY to recommend replacing the baseline.

The strongest final diagnosis is a correspondence/geometry bottleneck: donor
detail can be useful in at least one portal-frame case when aligned using
validation pixels, but the automatic training-derived mapping did not put that
detail in the right places in new views. That diagnosis is more specific than
claiming that repeated textures contain no useful information.

**Scope and evaluation.** The main Minecraft 2 source was the completed 30,000-step
baseline with 251,553 Gaussians. Refinements reused the checkpoint, cameras and
masking pipeline. They required no manual texture labels or UV annotations,
world files or special viewer. Actual reconstruction variants exported standard
Gaussian PLYs. Diagnostic texture projections were explicitly separate from
deliverable PLYs.

There were 96 training images, 16 development-validation images, and 16 final
test images. Training resolution was 1280×803; native validation used exact
3024×1898 source frames with frame-index and resize alignment checks. The final
test split was never used because no method passed development validation.
Controls included equal extra refinement, receiver-only targets, phase-scrambled
targets, and identical added Gaussian allocations where applicable. Receiving
regions were defined from training evidence and held fixed across each arm.
Different experiments used different regions: PSNR numbers are comparable within
an experiment, not across the following rows.

**1. Initial automatic matching and direct color sharing.** RootSIFT and
homography RANSAC proposed distinct physical patches in the same training image.
Dense luminance/gradient checks rejected obvious mismatches; Jacobian singular
values selected a better-resolved donor. The color-only objective added donor
appearance supervision to the original image loss and a coefficient anchor,
optimizing Gaussian DC colors at fixed geometry.

The first pilot was on Minecraft 3 before the switch to Minecraft 2. It found 88
image mappings, 13 with an eligible donor. Eight-view validation PSNR was 23.4540
for the original, 23.4511 for extra color optimization, and 23.4502 with sharing.
There was no visible or measured improvement. A later whole-capture audit on
Minecraft 2 showed that all four early donor assignments lost their apparent
resolution advantage when all 96 receiving training observations were considered.
Being closer in one frame was insufficient.

**2. Minecraft 2 surface-constrained splitting and sharing.** Patch samples were
lifted using rendered depth and independently fitted local planes. Noisy expected
depth initially rejected all candidates; a sparse COLMAP plane fallback and
independent-view verification eventually accepted four partially supported
matches. The method split 528 parents into 2,112 children and optimized colors,
tangent positions/scales, in-plane rotation and opacity with bounded geometry.
Both the sharing and no-sharing arms had the same allocation and schedule.

Receiving-region PSNR was 36.4124 for the original, 36.1995 for the geometry
control, and 33.1309 with sharing. Freezing the split geometry still gave 36.1058
without sharing versus 33.7152 with sharing. Thus wrong or inconsistent appearance
targets were a problem even when geometry could not move. Geometry freedom added
further failure modes; it was not the sole cause. Reaching optimization bounds
and reducing transfer loss did not establish reconstruction quality.

**3. Confidence-gated frequency transfer.** The next formulation transferred only
frequencies that the donor could resolve better than any receiving training view.
It accounted for anisotropic sampling using camera-to-chart Jacobians, refined
registration, compensated smooth brightness differences, and preserved receiving
low frequencies. Refinement combined local observed-image MSE, surrounding-context
MSE, the spectral donor term and a coefficient anchor. An initially underweighted
spectral loss was normalized to make it comparable to the image term.

This produced the first apparent success: local PSNR 37.530 original, 37.621
extra-refinement control, 38.039 repeated target. However, an otherwise matched
receiver-only target reached 38.060. The gain could not be credited to repetition.
Expanding coverage to ten charts made the problem clearer: 33.232 original versus
32.722 with sharing. Native validation on an earlier small region also favored
the original: 38.111 original versus 37.730 repeated. Global changes were usually
tiny because accepted regions occupied little of the scene.

**4. Broader automatic discovery and multiview fusion.** Rectangle proposals,
dominant COLMAP planes, rectified atlases and dense template search broadened
discovery beyond sparse keypoint matches. Template-phase refinement and per-plane
quotas eventually found 27 verified pairs across five planes. Bright repeated
edges could still produce excellent coarse correlation without matching fine
texture. Strict checks reduced usable coverage substantially.

On four stronger charts, color sharing gave 25.342 local PSNR versus 25.491
original and 25.445 extra-refinement control. Native results were 26.062 repeated
versus 26.380 original. Registering and frequency-fusing multiple observations of
each physical patch did not resolve this: original 25.326, control 25.422,
repeat 25.378, receiver-only 25.402. These results show that improving training
targets or coverage alone did not establish a repetition-specific benefit.

**5. Alternative Gaussian representations and geometry changes.** Several
variants addressed the possibility that fixed large splats could not represent
transferred detail:

- Nine-child splitting approximately preserved parent moments and opacity mass.
  Nonlinear compositing was not exactly preserved. Original local PSNR was
  21.408, split control 21.289, repeated prior 21.300: the split never earned a
  gain over the original.
- Dense planar replacement grids damaged coverage/geometry: 25.326 original
  versus approximately 21.55 after replacement, with no useful donor advantage.
- Bounded tangent adjustment retained exact original initialization but still
  lost: 25.326 original, 25.363 control, 25.253 repeated.
- Transplanting donor Gaussian tangent footprints initially looked promising:
  low-resolution local PSNR rose from 25.326 to 25.912, without needing the extra
  color prior. But some views were harmed badly, and native PSNR fell from
  27.748 to 24.283. This was a false positive at the evaluation resolution.

These variants establish that the tested basis edits were unsafe or ineffective,
not that every possible geometry prior is harmful. A Gaussian is a translucent,
view-dependent volume primitive; its center, covariance and opacity do not
transfer like a clean mesh texel. Plane proxies, coverage, compositing, occlusion
and neighboring contributions all matter.

**6. Independent color/geometry fallback and quality routing.** A real coupling
bug was fixed: rejecting a geometry construction had previously left that region
without color refinement. Rejected geometry now keeps the original geometry and
can receive DC-only refinement. Construction fallback was then extended with
training-only quality routing, context protection, a render-scale consistency
check and fine-opacity protection.

The resulting routes were unchanged on one chart and color-only on three; all
geometry proposals were rejected. This avoided most geometry damage but did not
improve the original. Native local PSNR was 27.748 original, 27.677 routed
data-only refinement, and 27.666 routed repeated prior. A safer fallback is useful
engineering, but is not itself the requested graphics contribution.

**7. Direct texture-projection diagnostics.** To separate target quality from
Gaussian capacity and optimization, direct donor-detail projections were tested
on top of baseline renders. These were diagnostic renderings, not ordinary-PLY
results. Both translation and bounded affine registration were tried using
training pixels.

For the earlier partial charts, native original PSNR was 27.748. Donor
missing-band injection gave 27.745, while broader donor detail gave 27.769 versus
27.810 for receiver-only detail. Affine registration did not change the conclusion.
Even bypassing Gaussian representation limits did not provide a useful donor
advantage under the available mapping. This was evidence to question the target
and mapping before spending more time tuning a splat loss.

**8. Whole patterns, independent donors and continuous confidence.** Small patches
could certify a common edge while missing a different interior. A new CPU search
inferred material periods from masked autocorrelation, searched phases and
quarter-turns, and required two spatially distinct donors to agree throughout
the missing detail. The inferred physical period was not assumed to be a known
Minecraft block dimension.

The automatic search covered all eight cached planes and 393 small-period phase
crops. It ultimately proposed three receiving charts; none of the retained donor
pairs crossed between planes. Auditing actual observations weakened their
apparent atlas agreement. Hard confidence rejected all three. A continuous
cross-power confidence retained two brick charts but gave only 33.2268 dB versus
33.2233 original and 33.2255 receiver-only. The .0013 dB donor advantage over self
is too small to constitute a useful result. Broader copying hurt both controls.

**9. Metric plane fitting and exact primitive contribution.** A bounded rigid
texture-plane fitter used multiview training photometry and internally excluded
receiving observations. It recovered a known depth error in a synthetic test.
On real data, both self and donor templates improved the plane-consistency proxy
on two charts. Applying the fitted planes to the existing Gaussian model while
preserving a reference-camera projection nevertheless failed: native local PSNR
22.8411 original, 21.2506 self geometry, 21.2422 donor geometry. Actual training
render error also increased. The proxy did not predict a good Gaussian edit.

A subsequent rasterizer-gradient audit measured which splats actually rendered
each material region. Most spatially selected splats genuinely belonged to the
chart, so mixed ownership alone was not established as the cause. It did find
about 2,200 owned splats on the close portal donor versus 417 on its receiver.
That establishes a representation-density difference, not a demonstrated way to
exploit it.

**10. Reconstruction-error confidence and the final alignment diagnosis.**
Observation density and fitted-model quality are different quantities. The last
confidence variant compared per-frequency training image/render residuals on
donor and receiver, allowing transfer where the receiver model underfit detail
that was already observable. Two-donor agreement and sampling support still
gated the transfer. This also failed direct native prediction: 22.8445 original,
22.8326 repeated, 22.8328 receiver-only. Broader transfer was worse.

The final local diagnostic then asked whether the donor was wrong or merely
misaligned. One portal chart in three existing validation views passed the
coverage/resolution gates. Without extra alignment, donor and receiver-template
detail correlation were both about .493. After fitting a bounded affine warp
directly to validation RGB, donor correlation was .948 versus .855 for the
receiver-only template. This suggests useful donor content in that case, with
alignment preventing its automatic use. Those fitted warps use validation
pixels: these numbers are diagnostic evidence, not valid reconstruction gains.

Training-derived plane fits made unaligned agreement worse on the same views.
Small training camera corrections also existed. Rotation interpolation partly
predicted them, but translation interpolation barely did; a rotation-only
diagnostic improved donor correlation to .552 and did not close the alignment
gap. No camera-adjusted reconstruction success is claimed.

**Why the project did not reach its goal.** The evidence supports several
concrete conclusions. Initial donor selection ignored other receiving views;
coarse matching overestimated material identity; useful targets were sparse;
extra optimization explained an early apparent gain; and several geometry/basis
changes altered coverage and compositing enough to hurt native rendering.
Most importantly, the available training-derived mapping did not transfer the
detail reliably into new views, and proxy training improvements did not establish
that the final rendered model improved.

Lighting, texture variants, baseline depth errors and camera errors remain
possible contributors. Their individual causal effects were not isolated. The
experiments do not prove that repeated-texture priors are impossible or that no
useful donor content exists. They do show that none of the tested automatic
methods produced a substantial, controlled, validated reconstruction improvement.

I spent too many reconstruction variants before validating whether the donor
targets predicted held-out detail under the available mapping. Direct-projection
and alignment diagnostics should have come earlier. No final blind-test claim or
research-novelty claim is justified.

**Stopping state and artifacts.** There are no running GPU workers and no
accepted replacement PLY. The final test split remains unused. Since the $20
instruction, the ledger contains 38 Modal invocations, including failed workers,
and $8.434043 in conservative worker charges. A further $3 reserve covers
build/startup/egress uncertainty; this accounting total is $11.434043, below $20.
This is conservative bookkeeping, not a downloaded billing invoice, and excludes
earlier pilots before that instruction. The latest local suite passed 113 tests;
passing software checks does not establish the research hypothesis.

The chronological experiment journal is `docs/repeated-texture-prior.md`.
Earlier pilots are documented in `docs/shared-material-pilot.md` and
`docs/minecraft2-surface-pilot.md`. Reports and diagnostic crops are under
`data/texture-prior/`; Modal artifacts remain on
`gamefield-data:/texture_prior/<run-id>`. Experimental code is left in the
workspace, including unsuccessful PLYs and methods; it is not a recommended
production refinement pipeline. No further experiments are scheduled.
