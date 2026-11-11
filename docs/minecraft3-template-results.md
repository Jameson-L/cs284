# Minecraft 3 shared-template transfer test

Requested after the positive local Minecraft 2 result. Reuse the existing
`minecraft3-auto-hard-angle30-v1/splatfacto-auto-hard-30k-v1` checkpoint, masks,
COLMAP calibration and source video. Do not retrain the baseline or change masks.
The dataset has 45 training, eight validation and eight separate test images.

Keep the Minecraft 2 fitting settings: 2000 iterations, 200-step pose/lighting
warm-up, 50-step parameter ramp, cosine decay to .1, minimum primitive ownership
.95, bounded registration and the same appearance model. Primary method is
`shared_material` (shared geometry/DC with independent higher-order SH).
Compare with stock, independently refined donor copies and equal-count
receiver-only refinement. If feasible, retain the matched-layout/self-color
and shifted-layout controls. Use two fixed observation orders, seeds 46 and 47.
Select the candidate from training-only confidence/ranking, not validation/test
scores. Any final test evaluation must freeze all exports before loading test
images and render the actual standard PLYs. Report local and whole-frame scores.

Scene selection is now recorded in new observation, ownership and experiment
artifacts and propagated to native evaluation. Legacy artifacts without scene
metadata remain Minecraft 2; partial identities and inconsistent scene/checkpoint
or ownership/observation references are rejected.

Discovery is automatic, without texture-pack assets, manual patch selection or
labels. Start with the existing quad matcher, then existing dominant-plane and
feature/plane discovery fallbacks as necessary. Do not relax appearance/geometry
verification solely to obtain a match. A discovery abstention is a limitation of
the current method, not a measured reconstruction-quality result.

The same cumulative $20 Modal instruction remains binding. Starting completed
worker upper charges: $10.67041525, plus unchanged $3 overhead reserve. Use only
`prior_modal.py`, one GPU worker at a time; never reset the existing ledger.

`minecraft3-template-discover-v53`: 45 training views, zero verified quad
instances. Rejections: 73 source-plane failures, 12 incompatible shape/orientation,
two reference-visibility failures and two depth disagreements.

`minecraft3-plane-discover-v54`: three dominant planes, four image/atlas
proposals, zero verified in the required independent views.

`minecraft3-surface-discover-v55`: feature/plane discovery on 24 sampled training
views with 64-pixel patches. 409 image repeats; 315 lack a donor resolution
advantage and all 94 remaining candidates fail the plane/depth stage. No match
reaches independent-view verification. The worker saves diagnostics and raises
its explicit no-verified-repeat error; it does not run Gaussian refinement.

`minecraft3-geometry-diagnostic-v56`: four training views only. Source-patch
planarity is weak or degenerate; the selected patches with a fit have inlier
fractions .45–.58 against the detector's .85 requirement. One early view also
has very small rendered depths over substantial regions. Projected sparse-point
versus rendered-depth ratios have median .46 in that view and .98–1.00 in the
other three, with wide spreads. This is not a uniform scale mismatch. Sparse
points here are not independently visibility-labelled, so these aggregate ratios
are diagnostics, not a ground-truth depth-error measurement. No verification
threshold was relaxed based on these numbers.

`minecraft3-surface128-discover-v57`: one final preparation check with larger
128-pixel patches, to increase sparse 3D support while retaining all geometric
and appearance verification thresholds. Ten image repeats: seven lack a donor
resolution advantage, and the other three fail the plane/depth stage. Zero
verified transfer groups; the saved report is complete and the worker exits
with the explicit no-verified-repeat error.

The depth/planarity report and training-only image/depth previews are under
`data/texture-prior/minecraft3-geometry-diagnostic-v56/`. Saved discovery reports
are under `data/texture-prior/minecraft3-transfer/`.

No held-out test scoring or modified reconstruction has occurred at these stages.
All 124 local tests pass, with six existing Modal execution warnings. Ruff and
`git diff --check` pass. Changes are uncommitted on `texture`.

## Outcome

No improvement was established on Minecraft 3. All four automatic preparation
routes returned zero eligible 3D transfer groups, so the Gaussian-template
optimizer was not run. There is no modified PLY or before/after native PSNR
comparison. The existing checkpoint is unchanged and the held-out test images
remain unused by this experiment. This is a failure to apply/generalize the
current automatic pipeline, not evidence that an already correctly registered
Gaussian-template transfer worsens or cannot improve this scene.

The specific bottleneck is geometric bootstrapping. Similar image patches exist,
but the extractor requires a sufficiently coherent surface and independently
consistent placement before template fitting. The current scene does not supply
an accepted group under those checks. The new renderer-based optimizer has not
had an opportunity to correct that initialization. Relaxing verification or
choosing a patch manually would change the method and was not done.

The other existing Minecraft 3 production run,
`minecraft3-auto-hudrefine-single-v1/splatfacto-auto-hudrefine-30k-v1`, was also
checked read-only. Its manifest is still running and its only saved checkpoint
is step 6000, so it is not a second completed 30k baseline. Its preliminary run
is complete, but was not substituted into this comparison. No other training
run or checkpoint was changed or relaunched.

Final cumulative completed-worker upper charge: $11.65705008, plus the unchanged
$3 overhead reserve, for a conservative $14.65705008 total under the $20 cap.
This Minecraft 3 test used $0.98663483 of worker charges. No guarded experiment
workers remain running. The complete ledger is saved at
`data/texture-prior/minecraft3-transfer/final-budget.json`. This is a guard
estimate, not an account invoice.

Code changes provide explicit scene/checkpoint identity throughout discovery,
audit, ownership, fitting and native/frozen evaluation, retain compatibility with
legacy Minecraft 2 artifacts, and add the training-only geometric diagnostic.
All 124 tests pass (six existing Modal local-execution warnings), Ruff passes
on changed modules/tests and `git diff --check` passes. No commits were created.
