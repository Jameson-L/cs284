# Optional repeated-texture refinement

This optional post-training stage reuses a detailed Gaussian representation at a
verified repeated patch. It fits the original training images through the splat
renderer, then exports ordinary Gaussian PLYs. It is disabled by default and
requires no material labels, texture-pack assets, clicks or special viewer.

## Enable and run

Add this block to your existing capture YAML:

```yaml
texture:
  enabled: true
  method: independent_template
```

Local and Modal full workflows then run
`prepare → reconstruct → train → texture → export → render`.
For an existing completed run, training need not be repeated:

```bash
gamefield texture --run-dir runs/my-scene \
  --config configs/texture-donor-copy.yaml
gamefield export --run-dir runs/my-scene
gamefield render --run-dir runs/my-scene

modal run --detach modal_app.py --action texture --scene my-scene \
  --run-id my-stock-run --config configs/texture-donor-copy.yaml
```

The Modal action is billable. Presets contain only texture settings; add their
texture block to your capture YAML for a full workflow, preserving your capture's
other settings. `gamefield train` alone continues to perform just training.

## Supported regimes

Every regime below improved the selected Minecraft 2 patch over stock. Canonical
sharing still allows per-instance bounded registration and smooth lighting.

| `texture.method` | Behavior | Preset under `configs/` |
|---|---|---|
| `independent_template` | Full donor template initializes independently refined copies. Default and simplest successful regime. | `texture-donor-copy.yaml` |
| `shared_material` | Share canonical geometry/opacity and DC; independently refine higher-order SH. | `texture-shared-material.yaml` |
| `shared_template` | Share canonical geometry/opacity, DC and higher-order SH. | `texture-shared-template.yaml` |
| `shared_color` | Share canonical DC; independently refine geometry/opacity and higher-order SH. Initialization still uses donor geometry. | `texture-shared-color.yaml` |
| `donor_basis_self_color` | Initialize geometry/opacity from the donor, but receiver-side DC/SH from its own observations/primitives; refine independently. | `texture-donor-layout.yaml` |

`shared_color` does not mean the old failed donor-RGB loss on unchanged receiver
splats. It also starts with the donor's detailed basis. Receiver-only and shifted
layout controls remain research tools. Failed spectral and pixel-target losses
are not feature presets.

To fit several successful regimes with one preparation pass:

```yaml
texture:
  enabled: true
  method: shared_material
  compare_methods: [independent_template, donor_basis_self_color]
```

`method` explicitly selects the active output. Comparisons get separate PLYs;
no winner is chosen from held-out scores. Runtime scales with the number of fits.

## Outputs

Default output: `RUN/texture/METHOD/`. It contains the original `baseline.ply`,
each requested `METHOD.ply`, the active `splat.ply`, `report.json`, preparation
and ownership evidence, and a derived inference checkpoint/configuration.
`RUN/texture.json` points to the completed active result.

The original checkpoint, dataset, masks, camera poses and run manifest are kept.
`export` copies the active PLY to the usual `RUN/export/splat.ply`. Rendering and
evaluation use the derived inference configuration, so they reflect the selected
method. The inference checkpoint has no resumable optimizer state, because the
Gaussian count can change. The PLY contains only standard Gaussian fields.

Use local or Modal `export`, `render` or `evaluate` with `--baseline` for the original
checkpoint. Outputs are kept separately as `export-baseline/`,
`flythrough-baseline.mp4`, and `metrics-baseline.json`/`evaluation-baseline/`.

Existing texture output directories are never overwritten. Use a fresh directory
with `gamefield texture ... --output runs/my-scene/texture/another-attempt`.
Only completed results are activated; a failed run leaves partial diagnostics
without activating its model.

## Automatic preparation

The completed run manifest supplies the exact dataset, checkpoint and training
step. This includes refined datasets when they were used for training. The
public path has no scene-name or historical experiment-ID requirements.

The successful experiment used **whole-period material discovery**. It builds
training-only plane atlases, aligns their axes using independently supported
scene-plane directions, estimates repeated periods, and searches material phases
with agreement from two spatially distinct donors. This avoids matching only a
small common edge. Observation auditing and primitive ownership follow discovery.

The default is `discovery: periodic`, matching the successful preparation.
The smaller-patch fallbacks have less quality evidence and are opt-in through
`auto` or a specific route.
`discovery: auto` tries this periodic route first, then quad, dominant-plane patch,
and feature/plane routes if no eligible group can be fit. A specific route can
also be selected. The current validated scope is **one strongest eligible
source/receiver pair per stage**, not replacement of all materials in a scene.

With `on_no_match: skip`, absence of a reliable group is reported and the exact
baseline parameters are exported. `on_no_match: error` stops the workflow instead.
Unexpected dataset/model errors, nonfinite fits and export/reload discrepancies
always fail the stage. A skip is not a measured failed reconstruction comparison.

## Configuration knobs

`configs/texture-all-settings.yaml` lists every exposed knob and default. Defaults
preserve the calibrated fitting settings and the 32-view atlas preparation used
in the successful experiment.

| Settings | Defaults and units |
|---|---|
| `discovery` | `periodic`; also `auto`, `quads`, `planes`, `features`. |
| `discovery_frames`, `maximum_matches`, `patch_size`, `chart_size` | `48`, `32`, `64`, `96`: sampled training views, proposed records, feature-patch pixels, observation-chart pixels. |
| `atlas_frames`, `maximum_planes`, `atlas_size` | `32`, `8`, `896`: atlas sampling views, dominant planes, longest atlas dimension. |
| `period_phase_steps`, `period_tolerance` | `4`, `.03`: phase samples per axis and relative period-agreement tolerance. Periods are inferred, not supplied as a Minecraft block size. |
| `minimum_correlation` | `.88` for quad proposals; other independent-view and whole-chart checks also apply. |
| `ownership_views`, `minimum_ownership`, `minimum_seen_views` | `4`, `.95`, `2`: contribution measurements, fraction inside the patch, independent observations. |
| `minimum_primitives`, `maximum_template_gaussians` | `32`, `4096`; insufficient/oversized templates are rejected, not silently truncated. |
| `local_depth_tolerance`, `maximum_gaussian_size`, `minimum_opacity` | `.1` patch widths, `.3` patch widths, `.03` opacity. |
| `maximum_instance_rotation` | `15` degrees; larger rotations require SH rotation, which is not implemented. |
| `iterations`, `warmup`, `seed` | `2000`, `200`, `46`; warm-up initially fits registration/lighting. |
| `decay`, `final_lr_factor`, `unfreeze_ramp` | `true`, `.1`, `50`: cosine LR decay and template-unfreezing ramp. |
| `color_lr`, `harmonic_lr`, `geometry_lr`, `opacity_lr`, `pose_lr`, `lighting_lr` | `.002`, `.0002`, `.003`, `.003`, `.01`, `.005`. |
| `pose_translation_limit`, `pose_rotation_limit` | `.1` patch widths, `5` degrees. |
| `tangent_offset_limit`, `normal_offset_limit` | `.5`, `.1` source Gaussian radii. |
| `scale_limit`, `rotation_limit`, `opacity_limit` | `1.5` scale multiplier, `15` degrees, `4` opacity-logit units. |
| `light_gain_limit`, `light_bias_limit` | `.3` log gain, `.1` RGB bias, in smooth per-instance fields. |
| `geometry_regularization`, `color_regularization`, `lighting_regularization` | `.0001`, `.00001`, `.0001`. |

## Findings

The controlled Minecraft 2 benchmark used exact 3024×1898 source frames, fixed
baseline-defined regions, equal-count controls, two training orders and a
separate test split. The patch was visible in 12 test views. Mean local test PSNR:

| Method | PSNR (dB) |
|---|---:|
| Stock | 21.87 |
| Receiver-only equal-count control | 22.20 |
| Shifted donor layout, receiver colors | 23.48 |
| Correct donor layout, receiver colors | 25.33 |
| Independent donor copies | 25.72 |
| Shared material, separate higher SH | 25.78 |
| Full template sharing | 25.59 |
| Shared DC, separate geometry/higher SH | 25.69 |

The robust gain is from reusing the matched detailed Gaussian representation.
Continued sharing added only about .06 dB over independent donor copies on test
and approximately zero on development validation. Tying itself has no established
substantial additional benefit. Gaussian layout includes opacity and radiance
footprints; physical surface accuracy was not measured.

The region averaged .096% of valid frame pixels. The predeclared shared-material
result improved local PSNR by 3.92 dB over stock, but whole-frame PSNR only by
about .035 dB. The scene gained 1723 Gaussians (.685%). This is a visible local
feasibility result on one patch, not broad game/scene validation or a claim that
joint template sharing is novel.

Minecraft 3 produced no accepted groups in the tested quad/plane/feature routes,
so no fitted-model PSNR comparison was obtained there. Capture quality, SfM,
Gaussian geometry and plane-extraction assumptions remain possible causes.

Full evidence, controls and negative experiments:
[shared-template-results.md](shared-template-results.md),
[minecraft3-template-results.md](minecraft3-template-results.md),
[repeated-texture-postmortem.md](repeated-texture-postmortem.md).
The original early color-only pilot is historical, not the current feature.

## Validation and execution

Before activation, the stage verifies PLY parameter equality, frozen background,
standard checkpoint reload and agreement of training-camera renders. It never
uses held-out pixels for matching, fitting or automatic method selection.
Explicit `gamefield evaluate` retains the existing Nerfstudio evaluation command.
Native-resolution scientific evaluation remains the separate benchmark protocol.

Integration checks used fresh automatic preparation from the completed Minecraft 2
run, without historical match files or manually selected patches:

- `texture-pipeline-integration-v58`: all five feature regimes completed 2000
  fitting steps. PLY baking and standard-loader checkpoint reload both had zero
  maximum RGB discrepancy. Export and render/evaluation routing used the selected
  result. This checked functionality; it did not measure held-out quality.
- `texture-pipeline-periodic-v59`: a 96-view atlas preparation selected a different,
  already well-reconstructed patch (447 donor Gaussians). Native validation local
  PSNR decreased from 34.604 dB to 34.115 / 34.033 / 34.023 dB for independent
  copies / shared material / donor layout with receiver colors, respectively.
  Whole-frame changes were approximately -.008 / -.008 / -.005 dB. Thus automatic
  acceptance does not guarantee improvement, and adding atlas views is not
  automatically beneficial. These are validation scores for a different region,
  not replacements for the original test benchmark above.
- `texture-pipeline-recipe-v60`: the default 32-view atlas preparation recovered
  the original material periods and three receiver candidates, then selected the
  same portal-frame region automatically. It used 2098 donor / 365 receiver
  Gaussians and exported 253286 (small boundary/count differences from the
  original experiment). Native validation local PSNR improved from 22.112 dB
  stock to 26.020 dB with independent copies and 26.061 dB with shared material;
  whole-frame PSNR was 32.271 / 32.301 / 32.303 dB respectively. Both 2000-step
  fits had zero bake-render discrepancy, and the active standard-loader reload
  also had zero discrepancy. The source checkpoint hash was unchanged. This is
  a validation reproduction, not a second final-test evaluation.

The default 32-view atlas setting comes from the original successful preparation's
recorded configuration. Observation auditing and fitting still use all training
views. No held-out score chooses an active method or overrides a user's settings.

Local verification: 151 tests passed, Ruff passed, every texture preset loaded,
and the complete-settings preset matched the configuration defaults. Saved GPU
reports are under `data/texture-prior/texture-pipeline-{integration-v58,periodic-v59,recipe-v60}/`
locally and `/texture_prior/` on the Modal volume. At completion, the unchanged
cumulative session ledger recorded $13.3184 of conservative worker charges plus
the $3 overhead allowance ($16.3184 total against the $20 cap), with no live
workers. This is a budget upper estimate, not an invoice.

`prior_modal.py` retains the historical cumulative credit guard. Its
`pipeline_texture` action checks the public implementation on isolated source
references. Normal `modal_app.py` actions remain billable pipeline actions.
Enabling YAML or importing modules does not launch compute.
