"""Run baseline training and optional texture refinement."""

import argparse
import json
from pathlib import Path

from gamesplat.config import load_config
from gamesplat.pipeline import run_workflow, workflow_name


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        dataset = args.dataset.resolve()
        run_dir = Path("runs") / workflow_name(dataset.name, cfg)
        result = run_workflow(dataset, run_dir, cfg)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
