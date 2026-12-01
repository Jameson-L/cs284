"""Command line interface for Gaussian texture refinement."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .pipeline import run_workflow
from .texture import run_texture


def main():
    parser = argparse.ArgumentParser(
        description="GameSplat: refine repeated textures in a calibrated COLMAP dataset"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("run", help="Train, render, and optionally compare texture methods")
    command.add_argument("--dataset", type=Path, required=True, help="Calibrated Nerfstudio or COLMAP dataset")
    command.add_argument("--run-dir", type=Path, required=True)
    command.add_argument("--config", type=Path)
    texture = sub.add_parser("texture", help="Compare texture methods on a completed baseline")
    texture.add_argument("--run-dir", type=Path, required=True)
    texture.add_argument("--config", type=Path, required=True)
    texture.add_argument("--output", type=Path, help="Fresh output directory for the comparison")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        if args.command == "run":
            result = run_workflow(args.dataset, args.run_dir, cfg)
        else:
            result = run_texture(args.run_dir, cfg.texture, args.output)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
