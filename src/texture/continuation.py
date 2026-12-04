"""Continue Splatfacto from a checkpoint with its original optimizer state."""

import sys

import torch
import yaml

from ..baseline import training_command, training_config
from ..checkpoint import gaussian_prefix, gaussian_values, load_checkpoint, set_render_checkpoint
from ..config import TrainConfig
from ..io import file_sha256, run_logged
from ..ply import write_gaussian_ply


def append_donor_gaussians(state, additions):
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
    dataset, source, output, steps, *, source_hash, seed, editable_rows,
    additions=None, initial_base_color=None, guidance=None,
):
    """Return the final checkpoint, config and full, unfiltered Gaussian PLY."""
    input_path = source
    start_step = int(source.stem.removeprefix("step-"))
    if additions is not None and initial_base_color is not None:
        raise ValueError("Choose either donor seeds or receiver base-color initialization")
    if initial_base_color is not None:
        color_rows, colors = initial_base_color
        if not torch.isin(color_rows, editable_rows).all():
            raise ValueError("Color initialization rows must be within the editable receiver mask")
    if additions is not None or initial_base_color is not None:
        state = load_checkpoint(source)
        if additions is not None:
            append_donor_gaussians(state, additions)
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

    # Refinement renders the way the baseline was trained.
    source_config = yaml.unsafe_load((source.parent.parent / "config.yml").read_text())
    train = TrainConfig(iterations=steps, seed=seed, rasterize_mode=source_config.pipeline.model.rasterize_mode)
    args = training_command(dataset, output, train.validate())[1:]
    command = [
        sys.executable,
        "-m",
        "gamesplat.texture.resume",
        *args,
        "--load-dir",
        str(input_path.parent),
        "--load-step",
        str(start_step),
        "--load-scheduler",
        "True",
    ]
    editable_path = output / "editable_rows.pt"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(editable_rows, editable_path)
    command.extend(("--editable-gaussians", str(editable_path)))
    if guidance is not None:
        guidance_path = output / "transfer_guidance.pt"
        torch.save(guidance, guidance_path)
        command.extend(("--transfer-guidance", str(guidance_path)))
    run_logged(command, output / "train.log")

    config = training_config(output)
    final_step = start_step + steps
    checkpoint = config.parent / "nerfstudio_models" / f"step-{final_step:09d}.ckpt"
    original = load_checkpoint(input_path)
    saved = load_checkpoint(checkpoint)
    prefix = gaussian_prefix(saved["pipeline"])
    if saved["step"] != final_step or not saved["optimizers"] or not saved["schedulers"]:
        raise ValueError("Continuation failed to save the final optimizer and scheduler state")
    values = gaussian_values(saved["pipeline"])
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
    editable_path.unlink()

    ply = output / "splat.ply"
    write_gaussian_ply(ply, values)
    set_render_checkpoint(config, checkpoint, final_step)
    if guidance is not None:
        guidance_path.unlink()
    if input_path != source:
        input_path.unlink()
        input_path.parent.rmdir()
    return {
        "editable_gaussians": len(editable_rows),
        "frozen_gaussians": int(frozen.sum()),
        "source_checkpoint_sha256": source_hash,
        "effective_checkpoint_sha256": effective_source_hash,
        "additional_steps": steps,
        "final_step": final_step,
        "checkpoint_path": str(checkpoint),
        "config_path": str(config),
        "ply_path": str(ply),
        "ply_sha256": file_sha256(ply),
    }
