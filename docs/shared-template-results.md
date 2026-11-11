# Shared Gaussian template pilot

The first native-resolution validation result supports automatic donor-template
reuse on one automatically selected Minecraft 2 portal-frame patch. Continued
parameter tying does not reliably outperform independently refined donor copies.
The separate final test confirms the donor-reuse gain. All models and the comparison protocol were frozen before test evaluation.

## What changed

The former donor-image target loss is replaced by a representation of Gaussian
instances. The canonical template keeps the source primitive positions,
covariances, opacity and SH; instance transforms place it at each repeated patch.
Original training photographs supervise the actual splat renderer. Optimization
jointly fits bounded template edits, instance registration and a low-frequency
per-instance appearance field. Higher-order SH can remain instance-specific.
The full scene outside the two extracted primitive sets is frozen bitwise.

The group is chosen from training-only source/receiver reconstruction error and
sampling resolution, with at least .95 ownership in at least two training views.
This selects pair 3 without a hard-coded material ID: 2092 source primitives and
369 receiver primitives. The final scene contains 253276 Gaussians versus stock
251553, an increase of 1723 (0.685%). Both original masking and the viewer stay
unchanged. Export bakes all instance transforms and color adjustments into
ordinary Gaussian PLY fields; no instance-aware runtime is required.

## Matched comparisons

All final variants use 2000 steps, a 200-step pose/lighting warm-up, a 50-step
unfreezing ramp and cosine learning-rate decay to .1 of the base rate. Each seed
uses exactly the same permutation schedule over 91 training crops. Shared and
independent donor-template arms have bitwise-identical initial rendered
parameters and the same exported count. The independent donor control already
uses repetition through initialization, so it tests continued tying, not whether
donor reuse helps at all.

The receiver-only control retains its 369 original primitives and adds 1723
small primitives using its own training residual, baseline depth, fused image
colors and nearest-primitive directional appearance. It receives no donor
primitive parameters. It actually reaches lower receiver training MSE than the
donor variants, but that does not establish native-resolution quality.

The matched-basis/self-color ablation uses donor geometry/opacity but initializes
all receiver-side SH from the receiver. The shifted-basis version moves these
primitives by (.37, .41) chart widths with tangential wrap, retaining normal
displacements, covariances, opacity and count, then initializes its SH from the
receiver at the new locations. The fixed shift tests matched spatial structure
against generic donor primitive statistics. It is a specificity diagnostic,
not a substitute for comparison against more sophisticated densification.

## Development validation

Mean receiver-region PSNR in dB at the exact native video resolution, 3024 by
1898. The patch is visible in 11 of 16 validation views; whole-frame metrics use
all 16. Regions and visibility are fixed from the original checkpoint for every
arm. These are local patch scores, not whole-scene PSNR.

| Method | Seed 46 | Seed 47 |
|---|---:|---:|
| Stock checkpoint | 22.1103 | 22.1103 |
| Receiver-only equal-count | 22.2744 | 22.6770 |
| Shifted donor basis, receiver colors | 23.4832 | 23.6512 |
| Matched donor basis, receiver colors | 25.6268 | 25.7957 |
| Donor copies, independent refinement | 26.0349 | 26.2094 |
| Shared geometry, DC and SH | 25.9678 | 26.0553 |
| Shared geometry/DC; separate higher SH | 26.0649 | 26.1939 |
| Shared DC; separate geometry/higher SH | 26.0217 | 26.1948 |

Both seeds show a large donor-reuse gain beyond the receiver-only count control.
Matched donor geometry with receiver colors also beats its phase-shifted version
by about 2.14 dB in both orders. This supports reuse of the material-specific
Gaussian arrangement; donor colors give another approximately .4 dB. Gaussian
"geometry" here includes radiance footprints and opacity layout. These scores
do not establish improved physical surface accuracy.

## Frozen test protocol

`data/texture-prior/shared-template-frozen-protocol.json` fixes all seven methods
and both seeds before final-test metrics. Primary: shared material with separate
higher-order SH against receiver-only equal-count refinement. Secondary:
independent donor copies, isolating continued sharing. All ablations are reported
regardless of outcome, without selecting a model from test performance. The
seed-46 primary PLY was selected for delivery before test, with SHA-256
`4f8859aa439dac42e9547c95aa0a5e815b3eb60efcf1d39ef434b11eaf4fc180`.

The evaluator verifies every exported PLY against saved evaluated parameters and
records hashes before loading the test dataset. It checks the exact explicit
filenames, disjoint training/validation/test splits, common receiving charts and
frozen background. It renders the PLY itself. No optimizer runs during this
stage. Representative test crops were chosen by largest and median visible
region area, not by reconstruction errors.

## Separate final test

All 14 frozen models passed PLY/saved-parameter equality, finite-field, exact
split and frozen-background checks. The patch is visible in 12 of 16 test views;
the identical baseline-defined region averages .096% of valid frame pixels.
The following local mean PSNR scores are from the actual PLYs, not a diagnostic
texture warp or a different renderer.

| Method | Seed 46 | Seed 47 |
|---|---:|---:|
| Stock checkpoint | 21.8667 | 21.8667 |
| Receiver-only equal-count | 21.9882 | 22.4062 |
| Shifted donor basis, receiver colors | 23.3729 | 23.5798 |
| Matched donor basis, receiver colors | 25.2130 | 25.4564 |
| Donor copies, independent refinement | 25.6111 | 25.8253 |
| Shared geometry, DC and SH | 25.5332 | 25.6390 |
| Shared geometry/DC; separate higher SH | 25.6947 | 25.8687 |
| Shared DC; separate geometry/higher SH | 25.5864 | 25.8030 |

The primary method improves over receiver-only equal-count refinement by 3.7065
and 3.4625 dB for seeds 46 and 47. It wins in every visible test view for both
orders; minimum per-view gains are 2.3486 and 2.0525 dB. Pooled local squared
error falls by 57.0% and 54.8% versus that control. Averaging the two runs gives
21.8667 stock, 22.1972 receiver-only and 25.7817 repeated template.

Matched donor basis with receiver-only colors beats the phase-shifted equivalent
by 1.8401 and 1.8766 dB. Thus correct spatial correspondence matters beyond count
and marginal primitive sizes/opacity. This is evidence for the texture/asset
layout prior, subject to the limitations of this perturbation control.

Continued sharing adds only .0836 and .0434 dB over independent donor copies on
test, following a mixed-sign and approximately zero validation advantage.
This is not evidence of a meaningful additional benefit from tying. Full
geometry/DC/SH sharing is slightly worse than independent copies in both test
orders. The robust result is reuse of a detailed matched Gaussian representation
followed by registration/refinement; the stricter joint-sharing claim remains
unproven.

Whole-frame mean masked PSNR is 32.3638 stock and 32.3987 / 32.3996 for the
primary models. The local gain is visibly substantial, but its whole-scene
impact is small because the selected patch occupies little screen area.

No training, parameter selection or rejection was performed after final-test
evaluation. Representative unresized native crops (largest and median visible
region, test views 14 and 1) are saved as
`data/texture-prior/shared-template-final-v52/native-test-comparison.png`.
The primary seed-46 standard PLY is
`data/texture-prior/shared-template-calibrated-v46/shared_material.ply`.
Its 253276 vertices contain only the standard 62 float properties; every saved
Gaussian parameter is bitwise identical to the evaluated model. Full per-view
metrics, frozen hashes and all-arm summaries are in
`data/texture-prior/shared-template-final-v52/`.

## Implementation and reproducibility

- `src/gamefield/shared_template.py`: differentiable instance parameters,
  independent controls, materialization and quaternion operations.
- `src/gamefield/ns/shared_template.py`: training-only group extraction, crop
  fitting, capacity/layout controls, export and frozen test orchestration.
- `src/gamefield/gaussian_ply.py`: strict standard Gaussian PLY reader.
- `src/gamefield/ns/native_prior_eval.py`: exact native-source evaluation with
  fixed baseline regions and explicit split verification.
- `prior_modal.py`: the existing cumulative $20 guard, unchanged spending rules.

The six frozen validation runs are `shared-template-calibrated-v46`,
`shared-template-capacity-v47`, `shared-template-factor-v48`,
`shared-template-factor-seed47-v49`, `shared-template-phase-v50` and
`shared-template-phase-seed47-v51`. Reports and settings live under
`/data/texture_prior/<run>` in Modal volume `gamefield-data`. They reuse the
training-only `cross-material-audit-v36` observations and
`primitive-ownership-v41` contribution audit. Each ID is single-use in the
persistent ledger. The frozen test run is `shared-template-final-v52`.

This is a feasibility result on one automatically selected repeated patch in
one scene, with parallel initial orientations. It does not establish broad
Minecraft coverage, novelty of joint template sharing, a win over strong modern
densification methods, or a benefit from continued tying over donor-initialized
copies. The stricter joint-sharing claim in the revised goal remains unproven.
No manual annotations, texture-pack lookup, mask changes or custom viewer were
introduced.

## Cost and checks

The cumulative budget ledger, including all earlier experiments after the $20
instruction, ends at $10.67041525 conservative completed-worker charges. With
the unchanged $3 overhead reserve, the conservative total is $13.67041525,
below $20. No workers are running. The resumed phase spent about $2.24 of those
worker charges; the ledger was not reset. This is the guard's estimate, not an
invoice. The complete ledger is saved locally as
`data/texture-prior/shared-template-final-budget.json`.

The local full suite passes 123 tests (six existing Modal local-execution
warnings). Ruff passes on the research modules and tests; `git diff --check`
passes. Tests cover sharing versus independent gradients, separate geometry and
SH, fixed source gauge, materialization/background preservation, receiver-only
initialization, PLY parsing and split separation. Native render/export equality
and frozen-background invariants also ran on the GPU. Changes remain on the
`texture` branch and are uncommitted.
