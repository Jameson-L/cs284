"""Continue Splatfacto from a checkpoint with its original optimizer state."""

import sys

import numpy as np
import torch
import yaml

from gamesplat.config import Config, TrainConfig
from gamesplat.gaussian_ply import write_gaussian_ply
from gamesplat.io import run
from gamesplat.pipeline import training_command
from gamesplat.texture import file_sha256


def gaussian_prefix(pipeline):
    (prefix,) = (key[: -len("means")] for key in pipeline if key.endswith("gauss_params.means"))
    return prefix


def gaussian_values(pipeline):
    prefix = gaussian_prefix(pipeline)
    return {key[len(prefix):]: tensor.numpy() for key, tensor in pipeline.items() if key.startswith(prefix)}


def set_render_checkpoint(config_path, checkpoint, step):
    """Point the generated Nerfstudio config at the finished checkpoint."""
    config = yaml.unsafe_load(config_path.read_text())
    config.load_dir = checkpoint.parent
    config.load_step = step
    pending = config_path.with_suffix(".tmp")
    pending.write_text(yaml.dump(config))
    pending.replace(config_path)


def seed_checkpoint(state, additions):
    """Append Gaussian seeds and zero their Adam moments, preserving the parent rows."""
    pipeline = state["pipeline"]
    prefix = gaussian_prefix(pipeline)
    for field, added in additions.items():
        key = prefix + field
        existing = pipeline[key]
        added = torch.as_tensor(added, dtype=existing.dtype, device=existing.device)
        (slot,) = state["optimizers"][field]["state"].values()
        for moment in ("exp_avg", "exp_avg_sq"):
            if slot[moment].shape != existing.shape:
                raise ValueError(f"Checkpoint optimizer moment has the wrong shape for {field}")
            slot[moment] = torch.cat((slot[moment], torch.zeros_like(added)))
        pipeline[key] = torch.cat((existing, added))


def continue_splatfacto(
    dataset, manifest, source, output, steps, additions=None, *, editable_rows=None,
    initial_base_color=None, donor_guidance=None,
):
    """Return the final checkpoint, config and full, unfiltered Gaussian PLY."""
    source = source.resolve()
    source_hash = file_sha256(source)
    input_path = source
    start_step = int(source.stem.removeprefix("step-"))
    if donor_guidance is not None and editable_rows is None:
        raise ValueError("Donor guidance requires an editable Gaussian mask")
    if additions is not None and initial_base_color is not None:
        raise ValueError("Choose either donor seeds or receiver base-color initialization")
    if initial_base_color is not None:
        color_rows, colors = initial_base_color
        if editable_rows is not None and not torch.isin(color_rows, editable_rows).all():
            raise ValueError("Color initialization rows must be within the editable receiver mask")
    if additions is not None or initial_base_color is not None:
        state = torch.load(source, map_location="cpu", weights_only=False)
        if additions is not None:
            seed_checkpoint(state, additions)
        else:
            pipeline = state["pipeline"]
            base = pipeline[gaussian_prefix(pipeline) + "features_dc"]
            colors = colors.to(base)
            if colors.shape != base[color_rows].shape or not torch.isfinite(colors).all():
                raise ValueError("Invalid receiver base-color initialization")
            base[color_rows] = colors
        directory = output / "seed_checkpoint"
        directory.mkdir(parents=True)
        input_path = directory / source.name
        torch.save(state, input_path)
        del state
    effective_source_hash = source_hash if input_path == source else file_sha256(input_path)

    train_settings = manifest.get("configuration", {}).get("train", {})
    train = TrainConfig(iterations=steps, seed=train_settings.get("seed", TrainConfig.seed))
    cfg = Config(train=train.validate())
    args = training_command(dataset, output, cfg)[1:]
    command = [
        sys.executable,
        "-m",
        "gamesplat.ns.resume_splatfacto",
        *args,
        "--load-dir",
        str(input_path.parent),
        "--load-step",
        str(start_step),
        "--load-scheduler",
        "True",
    ]
    if editable_rows is not None:
        editable_path = output / "editable_rows.pt"
        output.mkdir(parents=True, exist_ok=True)
        torch.save(editable_rows, editable_path)
        command.extend(("--editable-gaussians", str(editable_path)))
    if donor_guidance is not None:
        guidance_path = output / "donor_guidance.pt"
        torch.save(donor_guidance, guidance_path)
        command.extend(("--donor-guidance", str(guidance_path)))
    run(command, output / "train.log")

    (config,) = (output / "outputs").rglob("config.yml")
    final_step = start_step + steps
    checkpoint = config.parent / "nerfstudio_models" / f"step-{final_step:09d}.ckpt"
    original = torch.load(input_path, map_location="cpu", weights_only=False)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    prefix = gaussian_prefix(saved["pipeline"])
    if saved["step"] != final_step or not saved["optimizers"] or not saved["schedulers"]:
        raise ValueError("Continuation failed to save the final optimizer and scheduler state")
    values = gaussian_values(saved["pipeline"])
    if editable_rows is None and any(
        np.array_equal(values[field], original["pipeline"][prefix + field].numpy())
        for field in ("means", "features_dc")
    ):
        raise ValueError("Continuation did not update the restored Gaussian parameters")

    result = {}
    if editable_rows is not None:
        initial = original["pipeline"]
        final = saved["pipeline"]
        frozen = torch.ones(len(initial[prefix + "means"]), dtype=torch.bool)
        frozen[editable_rows] = False
        for field in values:
            key = prefix + field
            if initial[key].shape != final[key].shape or not torch.equal(
                initial[key][frozen].contiguous().view(torch.uint8),
                final[key][frozen].contiguous().view(torch.uint8),
            ):
                raise ValueError(f"Frozen Gaussian rows changed in {field}")
        result.update(editable_gaussians=len(editable_rows), frozen_gaussians=int(frozen.sum()))
        editable_path.unlink()

    ply = output / "splat.ply"
    write_gaussian_ply(ply, values)
    set_render_checkpoint(config, checkpoint, final_step)
    if donor_guidance is not None:
        guidance_path.unlink()
    if input_path != source:
        input_path.unlink()
        input_path.parent.rmdir()
    return {
        **result,
        "source_checkpoint_sha256": source_hash,
        "effective_checkpoint_sha256": effective_source_hash,
        "additional_steps": steps,
        "final_step": final_step,
        "checkpoint_path": str(checkpoint),
        "config_path": str(config),
        "ply_path": str(ply),
        "ply_sha256": file_sha256(ply),
    }
