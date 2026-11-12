import argparse
import json
from pathlib import Path

from .colmap import reconstruct
from .config import load_config
from .editor import make_editor
from .frames import extract_frames
from .masks import build_masks, save_mask_policy
from .materials import RepeatConfig, write_repeat_report
from .pipeline import prepare, produce_artifact, run_texture, run_workflow, train


def main():
    parser = argparse.ArgumentParser(description="GameSplat: gameplay video to Gaussian splats")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "extract", "mask", "reconstruct", "train"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--dataset", type=Path, required=True)
        cmd.add_argument("--config", type=Path)
        if name in {"prepare", "extract"}:
            cmd.add_argument("--video", type=Path, required=True)
        if name in {"prepare", "mask"}:
            cmd.add_argument("--manual", type=Path)
        if name == "train":
            cmd.add_argument("--run-dir", type=Path, required=True)
    for name in ("evaluate", "render", "export"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--baseline", action="store_true", help="Use the original checkpoint instead of an active texture result")
        if name == "render":
            cmd.add_argument("--camera-path", type=Path)
    editor = sub.add_parser("mask-editor")
    editor.add_argument("--image", type=Path, required=True)
    editor.add_argument("--output", type=Path, default=Path("mask-editor.html"))
    workflow = sub.add_parser("run", help="Prepare, reconstruct, train, export, and render")
    workflow.add_argument("--video", type=Path, required=True)
    workflow.add_argument("--dataset", type=Path, required=True)
    workflow.add_argument("--run-dir", type=Path, required=True)
    workflow.add_argument("--config", type=Path)
    workflow.add_argument("--manual", type=Path)
    workflow.add_argument("--camera-path", type=Path)
    repeats = sub.add_parser("discover-materials", help="Find automatic repeated texture patches")
    repeats.add_argument("--dataset", type=Path, required=True)
    repeats.add_argument("--output", type=Path, required=True)
    repeats.add_argument("--patch-size", type=int, default=80)
    repeats.add_argument("--max-pairs", type=int, default=12)
    repeats.add_argument("--max-proposals", type=int, default=700)
    texture = sub.add_parser("texture", help="Refine repeated textures in an existing completed run")
    texture.add_argument("--run-dir", type=Path, required=True)
    texture.add_argument("--config", type=Path, required=True)
    texture.add_argument("--output", type=Path, help="Fresh output directory; defaults to RUN/texture/METHOD")
    args = parser.parse_args()
    cfg = load_config(getattr(args, "config", None))
    try:
        if args.command == "prepare":
            result = prepare(args.video, args.dataset, cfg, args.manual)
        elif args.command == "extract":
            result = extract_frames(args.video, args.dataset, cfg.extract)
            result = {key: value for key, value in result.items() if key != "frames"}
        elif args.command == "mask":
            result = build_masks(args.dataset, cfg.mask, args.manual, cfg.train.disagreement_refinement)
            save_mask_policy(args.dataset, "initial", report=result)
        elif args.command == "reconstruct":
            result = reconstruct(args.dataset, cfg)
        elif args.command == "train":
            result = train(args.dataset, args.run_dir, cfg)
        elif args.command == "run":
            result = run_workflow(args.video, args.dataset, args.run_dir, cfg, args.manual,
                                  args.camera_path)
        elif args.command == "texture":
            result = run_texture(args.run_dir, cfg, args.output)
        elif args.command == "mask-editor":
            make_editor(args.image, args.output)
            result = {"editor": str(args.output.resolve())}
        elif args.command == "discover-materials":
            result = write_repeat_report(args.dataset, args.output, RepeatConfig(
                patch_size=args.patch_size, max_pairs=args.max_pairs,
                max_proposals=args.max_proposals,
            ))
        else:
            result = produce_artifact(
                args.command, args.run_dir, getattr(args, "camera_path", None), baseline=args.baseline
            )
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
