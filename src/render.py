"""Export Gaussian PLYs and render flythroughs."""

import sys
from pathlib import Path

from .checkpoint import gaussian_values, load_checkpoint
from .io import run_logged
from .ply import write_gaussian_ply


def export_baseline(source: Path, ply: Path):
    checkpoint = load_checkpoint(source)
    ply.parent.mkdir()
    write_gaussian_ply(ply, gaussian_values(checkpoint["pipeline"]))


def render_flythrough(config_path: Path, output: Path) -> dict[str, str]:
    """Report a flythrough artifact or its rendering error."""
    video = output / "flythrough.mp4"
    log = output / "render.log"
    command = ["ns-render", "interpolate", "--pose-source", "train", "--interpolation-steps", "8",
               "--load-config", str(config_path), "--output-path", str(video)]
    try:
        run_logged(command, log)
        if not video.is_file():
            raise FileNotFoundError(f"Flythrough renderer did not write {video}")
    except (OSError, RuntimeError) as error:
        print(f"Flythrough failed for {output}. See {log}", file=sys.stderr, flush=True)
        return {"flythrough_error": f"{type(error).__name__}: {error}"}
    return {"flythrough_path": str(video)}
