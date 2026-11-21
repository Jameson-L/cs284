"""Command line interface for Gaussian texture refinement."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .pipeline import produce_artifact, run_workflow, train
from .texture import run_texture


def main():
    parser = argparse.ArgumentParser(
        description="GameSplat: refine repeated textures in a calibrated COLMAP dataset"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "run"):
        command = sub.add_parser(name)
        command.add_argument("--dataset", type=Path, required=True,
                             help="Nerfstudio/COLMAP export containing transforms.json")
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--config", type=Path)
    texture = sub.add_parser("texture", help="Run repeated-texture refinement for a completed baseline")
    texture.add_argument("--run-dir", type=Path, required=True)
    texture.add_argument("--config", type=Path, required=True)
    texture.add_argument("--output", type=Path, help="Fresh output directory; defaults to RUN/texture/METHOD")
    texture.add_argument("--evidence-from", type=Path, help="Reuse a completed atlas-method audit")
    texture_test = sub.add_parser("texture-test", help="Score texture output on the declared test split")
    texture_test.add_argument("--run-dir", type=Path, required=True)
    for name in ("evaluate", "render", "export"):
        command = sub.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--baseline", action="store_true", help="Use the unrefined baseline")
        if name == "render":
            command.add_argument("--camera-path", type=Path)
    args = parser.parse_args()
    cfg = load_config(getattr(args, "config", None))
    try:
        if args.command == "train":
            result = train(args.dataset, args.run_dir, cfg)
        elif args.command == "run":
            result = run_workflow(args.dataset, args.run_dir, cfg)
        elif args.command == "texture":
            result = run_texture(args.run_dir, cfg, args.output, evidence_from=args.evidence_from)
        elif args.command == "texture-test":
            from .ns.texture_validation import evaluate_texture_validation

            report = evaluate_texture_validation(args.run_dir, split="test")
            result = {"views": len(report["filenames"]), "summary": report["summary"]}
        else:
            result = produce_artifact(args.command, args.run_dir, getattr(args, "camera_path", None),
                                      baseline=args.baseline)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
