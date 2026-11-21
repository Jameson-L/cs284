"""Nerfstudio entry point that rebinds Adam after loading resized splats."""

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


if __name__ == "__main__":
    Trainer._load_checkpoint = rebind_loaded_splatfacto_parameters
    entrypoint()
