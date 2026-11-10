# Automatic repeated-material pilot

The geometry-aware follow-up on **Minecraft 2** is documented in
[the surface pilot](minecraft2-surface-pilot.md). It adds independent-view checks,
automatic plane fitting, matched local splitting, and constrained geometry updates.

This experiment tests whether shared texture observations can improve a normal
Gaussian scene. It uses no clicks, material labels, hand-authored UV coordinates,
or Minecraft world files. The output is ordinary Gaussian PLY data.

The first implementation deliberately discovers **local repeated patches**, not
a complete material library. It does not assume all copper, stone, or leaf blocks
use the exact same texture variant. A descriptor match is only a proposal.

## CPU discovery

```bash
gamefield prepare --video minecraft3.mov \
  --dataset data/minecraft3-material-probe-v1 \
  --config configs/minecraft-material-discovery.yaml
gamefield discover-materials \
  --dataset data/minecraft3-material-probe-v1 \
  --output data/minecraft3-material-probe-v1/repeats
```

The sample is twelve frames, four seconds apart, at width 1280. Existing automatic
masking runs before discovery. This does not change the mask algorithm.

Discovery uses RootSIFT proposals between **disjoint regions of the same image**.
Thus reobserving the same wall in consecutive frames cannot be counted as finding
a second material instance. Around each proposal, local descriptors form
one-to-one matches; RANSAC estimates a homography. The verifier rejects collapsed
warps, overlapping patches, insufficient spatial support, and ignored pixels.
It then checks dense luminance structure and image gradients at fine and coarse scales.
An affine brightness change is tolerated by normalized correlation.

Outputs:

- `repeat_report.json`: source boxes, target quadrilaterals, homographies,
  correlation scores, proposal counts, and limitations.
- `frame_*-locations.png`: source and destination locations in the original frame.
- `frame_*-pairs.png`: the source beside the rectified destination.

The initial Minecraft 3 sample produced 131 accepted image-space patch mappings
over twelve frames with the default thresholds. These are **not** 131 distinct
materials, 3D regions, or independently annotated correct matches. Multiple pairs
can describe the same texture and nearby frames can rediscover the same regions.
Visual previews contain plausible repeated copper and stone patterns, but matches
are not yet independently verified through 3D geometry and other views.

## GPU refinement pilot

The experimental second stage reuses an existing completed reconstruction:

```bash
modal run --detach material_modal.py \
  --scene minecraft3-auto-hard-angle30-v1 \
  --source-run splatfacto-auto-hard-30k-v1 \
  --run-id automatic-repeat-pilot-v3 --iterations 120
```

This command is billable. The current worker is one A10G with an hour timeout. It does not
rerun COLMAP or the original 30,000 training steps. Source artifacts are read-only;
the pilot writes under `/material_pilots/<scene>/<run-id>` and refuses overwrites.
Use a fresh run ID each time. The completed initial comparison used
`automatic-repeat-pilot-v2`; v1 stopped before refinement because the fallback GPU
could not load the original L4 kernel cache. The runner now isolates kernels by
GPU architecture and compiles for the allocated device.

The script discovers repeats automatically in sampled **training** views from
the checkpoint's dataset. The local twelve-frame exploration is not substituted
for the checkpoint's posed images. Camera pose corrections learned by the source
model are applied when rendering its training views.

For each mapping, compute the local Jacobian's two singular values. A donor is
accepted only when it is better resolved in both surface directions by at least
15%. Cases with mixed anisotropic resolution abstain. The better side supplies
observed color samples; only a constant RGB gain is fitted to preserve the
receiving patch's average brightness. Receiver coordinates also sample a render
at twice the original image resolution, providing appearance supervision beyond
the receiving patch's original pixel count.

The optimization changes only existing Gaussian DC color coefficients. Positions,
covariances, opacity, higher-order SH, and camera poses stay fixed. Densification
callbacks do not run. The objective combines original masked-image L1, donor
appearance transfer, and a small anchor to original coefficients.

Two refinement arms start from identical coefficients and use identical view
ordering, iteration counts, and rendering resolutions:

1. **Control:** original-image L1 plus the coefficient anchor.
2. **Shared:** the control objective plus repeated-patch transfer.

The control also performs the supersampled render so compute is comparable.
Exports are `baseline.ply`, `control.ply`, and `shared.ply`. Metrics and comparison
images cover up to eight validation views, not the final held-out test benchmark.
No special material attributes or runtime shader are exported.

## Initial measured result

The completed Minecraft 3 pilot discovered 88 mappings across eight sampled
training views; 13 had an eligible better-resolved donor. It refined 218,718
Gaussians for 120 steps per arm. Total worker time was 556 seconds, including
the first A10G CUDA extension build.

| Arm | Mean validation masked PSNR | Mean masked SSIM |
| --- | ---: | ---: |
| Original checkpoint | 23.45404 dB | 0.54803 |
| Extra color refinement, no sharing | 23.45113 dB | 0.54741 |
| Extra color refinement with sharing | 23.45018 dB | 0.54739 |

These means cover eight validation views. **There is no measured improvement.**
The sharing objective decreased more than in the control, but this did not
translate into better validation metrics. Inspected comparison renders do not
show a substantial sharpening benefit. This establishes a working automatic
matching and refinement path, not a successful reconstruction contribution.
Limited footprints, imperfect correspondences, sparse donor coverage, and
optimization settings remain possible explanations; this experiment does not
isolate their causes.

Downloaded outputs are under
`data/minecraft-material-pilot-v2/automatic-repeat-pilot-v2/`: `baseline.ply`,
`control.ply`, `shared.ply`, `pilot_report.json`, and comparison renders. The
adjacent `donor-pairs.png` previews the 13 eligible patch mappings. Each PLY is
about 51.4 MiB and uses the standard Gaussian property schema.
The exports contain 217,445 vertices after the standard low-opacity/invalid-point
filter. Binary checks confirm that geometry, opacity, and higher-order SH are
identical between all three exports; only DC color coefficients differ.

## Code locations

| File | Role |
| --- | --- |
| `src/gamefield/materials.py` | Automatic proposals, homography verification, QA reports |
| `src/gamefield/material_losses.py` | Donor resolution selection and differentiable transfer loss |
| `src/gamefield/ns/material_refine.py` | Load checkpoint, run matched refinement arms, evaluate and export PLYs |
| `material_modal.py` | Bounded Modal GPU entry point for an existing reconstruction |
| `tests/test_materials.py` | Projective repeats, brightness variation, masks, noise and degenerate warps |
| `tests/test_material_losses.py` | Donor direction, receiver gradients, anisotropic abstention and ignored pixels |

## What this pilot can establish

It can establish that automatic local texture reuse is discoverable in existing
gameplay, and whether color-only transfer improves a fixed Gaussian scene beyond
ordinary extra optimization. Better validation PSNR alone is not sufficient: also
inspect matched regions, edges, ghosting, and unseen viewpoints.

It cannot yet establish automatic recovery of reusable material identities,
albedo-lighting decomposition, a global periodic UV atlas, or game-wide material
editing. Those are later steps. Learned atlas reconstruction is unnecessary for
this initial hypothesis test.

The fixed Gaussian footprints impose an important ceiling. A large primitive
cannot encode a high-resolution texture simply by changing its single color.
If patch registration succeeds but fine detail remains blurred, the next
experiment is targeted planar resampling or splitting, with an equal-count
no-sharing control. It must not be credited as texture-sharing improvement merely
because it adds more Gaussians.

Additional failure cases include texture variants, mirrored UVs, decals,
normal-map-dependent shading, foliage transparency, and low-resolution repeated
patterns with ambiguous phase. Current matching does not support arbitrary
curved surfaces or prove asset identity. A production automatic system should
verify mappings across independent views and preserve the baseline in uncertain
regions. The verification stage is currently empirical, not a guarantee.

## Research distinction

[Splat and Replace](https://arxiv.org/abs/2506.06462) shares geometry across repeated
object instances and asks the user to identify their grouping.
[Texture-GS](https://arxiv.org/abs/2403.10050) reconstructs editable texture mappings
using a specialized texture-aware renderer. The candidate project direction is
automatic **local material appearance reuse** followed by baking into ordinary
Gaussians. Neither texture editing nor exploiting repetitions is new by itself.

The initial feasibility gate is automatic matching precision and demonstrable
benefit over the no-sharing control. If that holds, the next gates are independent
view verification, grouping compatible maps into shared charts, and an explicit
texture library enabling offline retexturing followed by ordinary PLY export.

## Four-week scope

The Minecraft-specific hypothesis is that repeated, planar block textures provide
observations at different sampling densities. A close observation of one instance
can constrain another instance that was only seen from farther away. The visible
target is sharper block-surface detail when moving close to the reconstruction.
The experiment must first show that the baseline actually loses such detail.

- **Week 1:** run automatic matching on existing captures; measure correspondence
  precision and compare the color-only pilot against its no-sharing control.
- **Week 2:** verify candidate mappings in independent posed views using rendered
  depth and visibility. Reject maps whose reprojections or appearance disagree.
- **Week 3:** if existing footprints prevent improvement, allocate smaller splats
  to verified receiving regions. Compare against a no-sharing arm with identical
  Gaussian count and allocation, and against ordinary extra training.
- **Week 4:** evaluate independent camera views and close-up trajectories from
  multiple Minecraft rooms; export standard PLYs and document failure cases.

Keep the existing baseline checkpoint and COLMAP reconstruction. Use short pilots
before longer runs, one GPU worker at a time, and log costs against the $200 cap.
The current one-hour timeout is per invocation, not a global spending guard.
If correspondence verification fails or matched controls show no visible benefit,
this hypothesis has not earned a larger experiment. Global material recovery and
retexturing are extensions, not requirements of this four-week scope.
