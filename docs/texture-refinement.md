# Texture refinement

The optional texture stage runs after Splatfacto and exports an ordinary Gaussian-splat PLY. It is intended for scene regions that contain repeated material, such as tiled surfaces, repeated props, or modular architecture.

Enable it in a config:

```yaml
texture:
  enabled: true
  method: shared_material
```

Run it independently when a completed training run already exists:

```bash
gamefield texture --run-dir runs/my-run --config configs/default.yaml
```

The public pipeline passes the completed run directory into the texture stage; it does not select a scene or experiment by name.

## Methods

| Method | Effect |
| --- | --- |
| `independent_template` | Fits each matched region separately. |
| `shared_material` | Shares material parameters between matched regions. |
| `shared_template` | Shares Gaussian template geometry and appearance. |
| `shared_color` | Shares color while retaining independent geometry. |
| `donor_basis_self_color` | Reuses a donor basis with receiver-specific color. |

`texture.compare_methods` can request multiple methods in one stage. Discovery can use periodic patterns, quadrilaterals, planes, or feature matches through `texture.discovery`.

## Controls

The main controls are `minimum_correlation`, `minimum_ownership`, `minimum_seen_views`, `minimum_primitives`, `iterations`, and the method-specific learning rates. Start with the defaults and inspect the generated report before selecting an output.

The stage is conservative: it requires repeated, visible, geometrically compatible support. It is not a substitute for valid COLMAP poses or sufficient coverage.
