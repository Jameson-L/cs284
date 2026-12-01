"""Read Splatfacto checkpoint metadata and Gaussian parameters."""

from pathlib import Path

import yaml


def latest_checkpoint(config_path: Path) -> Path:
    checkpoints = config_path.parent / "nerfstudio_models"
    source = max((path for path in checkpoints.glob("step-*.ckpt") if path.is_file()), default=None)
    if source is None:
        raise FileNotFoundError(f"No Splatfacto checkpoint in {checkpoints}")
    return source


def load_checkpoint(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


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
