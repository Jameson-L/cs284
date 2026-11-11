# Joint shared Gaussian template experiment

The user explicitly resumed research on November 10, 2026 and replaced the
previous donor-transfer approach with joint template optimization. The goal API
cannot edit/resume its existing paused objective; this file records the revised
objective without falsely marking the previous research achieved.

Develop and validate an automatic shared Gaussian template across repeated
planar material instances in Minecraft 2. Jointly optimize template appearance
and geometry and each instance's placement, allowing limited low-frequency
appearance variation. Fit the original training photographs rather than treating
donor photographs as target textures. Preserve masking, require no manual labels
or custom viewer, and bake the result into ordinary Gaussian PLYs.

Success requires meaningful native-resolution improvement over the original
checkpoint AND an identically initialized, equal-exported-Gaussian-count,
equal-schedule independent-template control. Fix the method using development
validation before evaluating the 16 untouched final test views. A small initial
group is a feasibility experiment, not a substitute for this validation.

The SAME cumulative $20 Modal limit remains binding. Existing ledger
`gamefield-texture-prior-20usd-20261110-1412` is never reset. At resumption:
$8.434043 conservative worker charges, no running workers, $17 worker cap and
$3 overhead reserve. All GPU jobs must use the guarded `prior_modal.py` runner,
one at a time, with new unique run IDs.

Initial design: choose the strongest source/receiver candidate automatically
from training-only ownership and model-fit evidence; extract high-contribution
primitives; use one canonical template for shared training versus independent
copies for the control; preserve the same background and initialize all arms
identically. Both modes jointly refine bounded template geometry, colors,
opacity, instance registration and a low-frequency instance appearance field.
Only parameter sharing differs. Export duplicates the final transformed
parameters and bakes the appearance adjustment into standard SH coefficients.

First controlled runs: 1000 steps, 150 pose/lighting warm-up, minimum ownership
.95. Seed 46: native receiver PSNR baseline 22.1103, independent 25.6542, shared
26.1489. Seed 47: independent 26.2776, shared 25.8024 against the same baseline.
Both improve the original markedly, but the sign of the shared-versus-independent
gain reverses. Hard sharing is not yet established. The primary seed-46 PLY has
253276 vertices and 62 standard float properties; all six parameter arrays are
bitwise identical to the evaluated model. A second renderer check gives zero
RGB discrepancy between the parameterized and materialized model.

Before final-test access, check two specific issues using validation only:
2000 steps with 200 warm-up and a cosine learning-rate decay to .1 of the base
rate, with a 50-step ramp for newly unfrozen template parameters; repeat seeds
46 and 47. Compare independent templates, fully shared templates, and a
shared-material version that ties geometry/DC/opacity while allowing independent
higher-order SH coefficients for instance-specific directional appearance.
Every arm retains the same initialization, Gaussian count and observation order.
No final-test RGB has been read. This is an optimization and appearance-model
ablation, not a new donor-target loss.

The seed-46 calibrated run (`shared-template-calibrated-v46`) gives native
receiver PSNR 26.0349 independent, 25.9678 fully shared, and 26.0649 shared
material with separate directional appearance, versus the same 22.1103 stock.
The .0300 dB advantage is too small to claim a reliable sharing benefit.

The independent control already receives the donor's Gaussian geometry and
appearance at initialization. Therefore it isolates continued parameter tying,
not the benefit of repetition itself. A second control keeps all 369 original
receiver primitives and adds 1723 thin splats to match the donor-template count.
New positions are stratified samples of the receiver's own training residual;
depth comes from its own baseline, initial DC from its own fused photographs,
and directional appearance from its own nearest primitives. Donor content is
absent; only the capacity budget and shared chart proposal are inherited. Both
controls use identical training crops, order, loss, steps and learning rates.
This stronger control tests whether the large gain over stock actually requires
donor reuse. Its initial rendered parameters necessarily differ, and its own
scale bounds and lighting coordinates are used. The calibrated seed-47 run
includes all four arms. Final test remains untouched pending these controls.

`shared-template-capacity-v47` (calibrated seed 47) gives native receiver PSNR:
stock 22.1103, receiver-only equal-count 22.6770, independent donor template
26.2094, fully shared 26.0553, shared material/separate directional appearance
26.1939. Receiver-only actually has lower final training receiver MSE (.0010255)
than independent donor (.0011106). This is positive evidence for donor reuse
beyond count and training fit, but NOT for continued sharing over independent
donor-initialized copies. Visual inspection of the largest-area and median-area
validation crops confirms sharper matching pixel detail with donor reuse.

`shared-template-factor-v48` repeats the receiver-only control with seed 46,
adds a donor-basis/self-color control (same transferred geometry/opacity, all
receiver-side DC/SH initialized from its own photographs/primitives), and tests
DC-only sharing with independent geometry and higher-order SH. Repeated color
does not by itself imply equal Gaussian covariances: those were fitted to
different camera distributions. This is the last specific sharing assumption
to isolate before freezing a method for final evaluation. The large donor-reuse
gain and the additional benefit of continued sharing remain separate claims.

Seed-46 factor result: receiver-only 22.2744, donor-basis/self-color 25.6268,
DC-only sharing 26.0217. Much of the improvement survives removing donor colors.
This motivates a specificity control before attributing it to matched texture:
shift every receiver-side donor primitive by (.37, .41) chart widths, wrapping
tangential coordinates while retaining its normal displacement, covariance and
opacity; initialize DC/SH from the receiver at the new positions. This preserves
the donor's fine primitive statistics while breaking the matched texture layout.
The same shift is fixed for seeds 46 and 47; bounded registration cannot undo it.

Before any final-test access, freeze all seven arms for both seeds (including
negative ablations). The predeclared primary method is shared material with
independent higher-order SH, compared with receiver-only equal-count refinement;
the secondary independent donor-copy control measures continued sharing. Report
all arms regardless of outcome. Use exact exported PLYs, verify hashes and saved
parameter equality before loading test RGB, verify the explicit disjoint test
filenames, and permit no further fitting or test-based model selection. The
original stricter goal of beating independently optimized donor copies remains
unproven; a donor-reuse result must not be presented as proof of that claim.

Final outcome (`shared-template-final-v52`): all 14 exports were frozen and
evaluated on the separate test split. Mean native receiver PSNR stock 21.8667;
receiver-only equal-count 21.9882 / 22.4062; shared material 25.6947 / 25.8687.
The gain over that control is 3.7065 / 3.4625 dB and positive in every one of
the 12 visible test views for both seeds. Matched donor geometry with receiver
colors gives 25.2130 / 25.4564 versus shifted geometry 23.3729 / 23.5798.
The correct donor arrangement contributes beyond generic fine splat statistics.
Continued sharing over independent donor copies adds only .0836 / .0434 dB on
test after an approximately zero validation effect: the stricter sharing goal
is still unproven. No fitting or model selection followed test evaluation.

The automatic donor-reuse feasibility result is positive on this one selected
patch, with standard PLY export and matched count/layout controls. This is not
broad material/scene validation or proof of improved physical geometry.
See `shared-template-results.md` for all arms, code, limitations and artifacts.
Final cumulative worker upper charges $10.67041525, plus unchanged $3 overhead
reserve, no running workers. The $20 cap was respected without resetting the
ledger. Source code remains uncommitted on `texture`.


Minecraft 3 follow-up: the unchanged core fitting method could not be applied
automatically to its completed 30k baseline. Quad, dominant-plane, 64-pixel
feature/plane and 128-pixel feature/plane discovery all return zero verified
transfer groups. No template fit or held-out scoring ran, and no improvement is
established there. This exposes the current geometric-initialization prerequisite;
it must not be presented as a measured negative quality comparison. See
`minecraft3-template-results.md`. The cumulative budget guard now records
$11.65705008 worker upper charges plus $3 reserve, with no guarded workers running.
