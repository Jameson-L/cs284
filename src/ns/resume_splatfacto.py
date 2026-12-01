"""Resume Splatfacto with restored Adam state and optional frozen Gaussian rows."""

import argparse
import sys

import torch
from nerfstudio.engine.trainer import Trainer
from nerfstudio.scripts.train import entrypoint

load_checkpoint = Trainer._load_checkpoint


def rebind_loaded_splatfacto_parameters(trainer):
    load_checkpoint(trainer)
    live_groups = trainer.pipeline.get_param_groups()
    rebound = []
    for name, live in live_groups.items():
        optimizer = trainer.optimizers.optimizers[name]
        if len(optimizer.param_groups) != 1:
            raise ValueError(f"Expected one optimizer group for {name}")
        group = optimizer.param_groups[0]
        old = group["params"]
        if len(old) != len(live):
            raise ValueError(f"Parameter count changed for {name}")
        if all(before is after for before, after in zip(old, live)):
            continue
        for before, after in zip(old, live):
            if before is after:
                continue
            if before not in optimizer.state:
                raise ValueError(f"Missing restored optimizer slots for {name}")
            slots = optimizer.state.pop(before)
            if any(slots[key].shape != after.shape for key in ("exp_avg", "exp_avg_sq")):
                raise ValueError(f"Restored optimizer slots disagree with {name} shape")
            optimizer.state[after] = slots
        group["params"] = list(live)
        rebound.append(name)
    required = {"means", "scales", "quats", "features_dc", "features_rest", "opacities"}
    if not required.issubset(rebound):
        raise ValueError(f"Splatfacto resume did not rebind the expected parameters: {rebound}")
    print(
        f"Rebound restored Adam state to live Splatfacto parameters: {sorted(rebound)}", flush=True
    )


def freeze_outside_rows(trainer, editable):
    model = trainer.pipeline.model
    # A fixed row mask requires a fixed topology throughout refinement.
    model.strategy.refine_stop_iter = min(model.strategy.refine_stop_iter, trainer._start_step)
    means = model.gauss_params["means"]
    frozen = torch.ones(len(means), dtype=torch.bool, device=means.device)
    frozen[editable.to(means.device)] = False
    for name, parameter in model.gauss_params.items():
        optimizer = trainer.optimizers.optimizers[name]
        if not isinstance(optimizer, torch.optim.Adam) or optimizer.param_groups[0]["weight_decay"]:
            raise ValueError(f"Expected Adam without weight decay for {name}")
        mask = frozen.reshape((-1,) + (1,) * (parameter.ndim - 1))
        slots = optimizer.state[parameter]
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in slots:
                slots[key].masked_fill_(mask, 0)
        parameter.register_hook(lambda grad, mask=mask: grad.masked_fill(mask, 0))
    print(f"Frozen {int(frozen.sum())} splats during refinement, {len(editable)} editable", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--editable-gaussians")
    parser.add_argument("--donor-guidance")
    options, args = parser.parse_known_args()
    sys.argv[1:] = args

    def load_and_prepare(trainer):
        rebind_loaded_splatfacto_parameters(trainer)
        if options.editable_gaussians is not None:
            editable = torch.load(options.editable_gaussians, map_location="cpu", weights_only=True)
            freeze_outside_rows(trainer, editable)
            if options.donor_guidance is not None:
                from gamesplat.ns.donor_guidance import add_donor_guidance

                specification = torch.load(options.donor_guidance, map_location="cpu", weights_only=True)
                add_donor_guidance(trainer.pipeline.model, specification, editable)

    Trainer._load_checkpoint = load_and_prepare
    entrypoint()
