"""Reusable pipeline stages; Modal is only an execution adapter."""

import hashlib
import importlib.metadata
import json
import re
import shutil
import sys
import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from .config import Config
from .frames import extract_frames
from .io import run, write_json
from .masks import build_masks, save_mask_policy, save_refined_mask_policy
from .texture import active_texture, run_texture


def safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("Names must use 1-80 letters/digits/_/-, starting with a letter or digit")
    return name


def execute_workflow(
    stages: list[tuple[str, Callable]], save: Callable, completed_stages: list[str] | None = None
) -> dict:
    """Run ordered stages, optionally resuming from a verified completed prefix."""
    names = [name for name, _ in stages]
    completed = list(completed_stages or [])
    if completed != names[:len(completed)]:
        raise ValueError("Workflow resume state is not an ordered prefix of its stages")
    manifest = {"status": "running", "current_stage": None, "completed_stages": completed}
    save(manifest)
    for name, action in stages[len(completed):]:
        manifest["current_stage"] = name
        save(manifest)
        try:
            action()
        except Exception as exc:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            save(manifest)
            raise
        manifest["completed_stages"].append(name)
        save(manifest)
    manifest.update(status="complete", current_stage=None)
    save(manifest)
    return manifest


def run_workflow(
    video: Path,
    dataset: Path,
    run_dir: Path,
    cfg: Config,
    manual: Path | None = None,
    camera_path: Path | None = None,
) -> dict:
    """Run the full workflow locally; each step must finish before the next starts."""
    from .colmap import reconstruct

    cfg.validate()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    for path in (manual, camera_path):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
    dataset_path, output_path = dataset.resolve(), run_dir.resolve()
    if dataset_path == output_path or dataset_path in output_path.parents or output_path in dataset_path.parents:
        raise ValueError("Dataset and run directory must be separate, non-nested paths")
    manifest_path = run_dir.with_name(run_dir.name + "-workflow.json")
    for path in (dataset, run_dir, manifest_path):
        if path.exists():
            raise FileExistsError(f"Workflow output already exists: {path}")
    if cfg.train.disagreement_refinement and run_dir.with_name(run_dir.name + "-preliminary").exists():
        raise FileExistsError("Preliminary run already exists; use a new run directory")
    stages = [
        ("prepare", lambda: prepare(video, dataset, cfg, manual)),
        ("reconstruct", lambda: reconstruct(dataset, cfg)),
    ]
    if cfg.train.disagreement_refinement:
        from .colmap import reconstruct_refined

        preliminary_dir = run_dir.with_name(run_dir.name + "-preliminary")
        stages.extend(
            [
                ("hud_refine", lambda: refine_hud(dataset, preliminary_dir, cfg)),
                ("reconstruct_refined", lambda: reconstruct_refined(dataset, cfg)),
            ]
        )
    stages.append(("train", lambda: train(dataset, run_dir, cfg)))
    if cfg.texture.enabled:
        stages.append(("texture", lambda: run_texture(run_dir, cfg)))
    stages.extend(
        [
            ("export", lambda: produce_artifact("export", run_dir)),
            ("render", lambda: produce_artifact("render", run_dir, camera_path)),
        ]
    )
    result = execute_workflow(stages, lambda state: write_json(manifest_path, state))
    return {**result, "manifest": str(manifest_path.resolve()), "run_dir": str(run_dir.resolve())}


def prepare(
    video: Path,
    dataset: Path,
    cfg: Config,
    manual: Path | None = None,
):
    if (dataset / "images").exists():
        # Modal may restart a preempted CPU container after frame extraction but
        # before masking finishes.  That directory is neither a usable dataset
        # nor a valid reconstruction, so it is safe to rebuild from the source.
        incomplete = not (dataset / "mask_report.json").is_file() and not any(
            (dataset / marker).exists() for marker in ("transforms.json", "colmap")
        )
        if not incomplete:
            raise FileExistsError(
                "Dataset already contains prepared or reconstructed data; use mask to revise masks, "
                "or a new dataset"
            )
        shutil.rmtree(dataset)
    dataset.mkdir(parents=True, exist_ok=True)
    write_json(dataset / "preparation_config.json", cfg.to_dict())
    if cfg.sfm.max_pose_rotation_deg is not None:
        # The optional coarse-to-fine SfM pass needs the original stream to
        # re-extract only its selected temporal segment at a denser rate.
        suffix = video.suffix.lower() or ".video"
        shutil.copy2(video, dataset / f"source_video{suffix}")
    extract_frames(video, dataset, cfg.extract)
    report = build_masks(dataset, cfg.mask, manual, cfg.train.disagreement_refinement)
    save_mask_policy(dataset, "initial", report=report)
    return report


def training_command(dataset: Path, run_dir: Path, cfg: Config) -> list[str]:
    t = cfg.train
    cel = t.method == "game-splat"
    command = [
        "ns-train",
        t.method,
        "--data",
        str(dataset.resolve()),
        "--output-dir",
        str(run_dir.resolve() / "outputs"),
        "--experiment-name",
        "gamefield",
        "--timestamp",
        "run",
        "--max-num-iterations",
        str(t.iterations),
        "--machine.seed",
        str(t.seed),
        "--vis",
        "tensorboard",
        "--viewer.quit-on-train-completion",
        "True",
    ]
    if t.method != "splatfacto":
        command += [
            "--pipeline.model.edge-weight",
            str(t.edge_weight if cel else 0),
            "--pipeline.model.flat-weight",
            str(t.flat_weight if cel else 0),
            "--pipeline.model.edge-boost",
            str(t.edge_boost if cel else 0),
            "--pipeline.model.flat-threshold",
            str(t.flat_threshold),
            "--pipeline.model.sh-degree",
            str(t.sh_degree),
        ]
    command += [
        "--pipeline.model.camera-optimizer.mode",
        "SO3xR3" if t.refine_poses else "off",
    ]
    if t.keep_checkpoints:
        command += ["--save-only-latest-checkpoint", "False", "--steps-per-save", "2000"]
    return command


def refine_hud(dataset: Path, preliminary_dir: Path, cfg: Config) -> dict:
    """Use a preliminary splat to refine candidates, but do not train the final model yet."""
    if not cfg.train.disagreement_refinement:
        raise ValueError("HUD refinement is disabled")
    report_path = dataset / "mask_report.json"
    if not report_path.is_file() or not json.loads(report_path.read_text()).get("candidate_refinement"):
        raise ValueError("Prepare a new dataset with disagreement_refinement enabled before SfM")
    if not (dataset / "candidates.png").is_file():
        raise ValueError("Missing candidate mask; prepare a new dataset before SfM")
    if preliminary_dir.exists():
        raise FileExistsError(f"Preliminary run already exists: {preliminary_dir}")
    preliminary_cfg = deepcopy(cfg)
    preliminary_cfg.train.disagreement_refinement = False
    preliminary_cfg.train.iterations = cfg.train.preliminary_iterations
    # Evaluation rendering does not apply the training camera optimizer.
    preliminary_cfg.train.refine_poses = False
    preliminary_cfg.train.keep_checkpoints = True
    preliminary = _train_once(dataset, preliminary_dir, preliminary_cfg)
    refined_dataset = preliminary_dir / "refined_dataset"
    run(
        [sys.executable, "-m", "gamefield.ns.refine", str(dataset.resolve()),
         str(refined_dataset.resolve()), preliminary["config_path"],
         str(cfg.train.disagreement_threshold), str(cfg.train.disagreement_frame_fraction),
         str(cfg.mask.max_mask_fraction), str(cfg.train.disagreement_checkpoints),
         str(cfg.train.disagreement_min_frames), str(cfg.train.disagreement_closing_pixels)],
        preliminary_dir / "refinement.log",
    )
    policy = save_refined_mask_policy(dataset, "hud_refined", refined_dataset)
    result = {
        "status": "mask_refined",
        "preliminary_run": str(preliminary_dir.resolve()),
        "refinement_report": str((refined_dataset / "disagreement_report.json").resolve()),
        "mask_policy": policy["name"],
    }
    write_json(dataset / "hud_refinement.json", result)
    return result


def train(dataset: Path, run_dir: Path, cfg: Config) -> dict:
    if cfg.train.disagreement_refinement:
        marker = dataset / "hud_refinement.json"
        if not marker.is_file() or json.loads(marker.read_text()).get("status") != "sfm_rebuilt":
            raise ValueError(
                "HUD refinement requires preliminary training followed by refined COLMAP before final training"
            )
    return _train_once(dataset, run_dir, cfg)


def _train_once(dataset: Path, run_dir: Path, cfg: Config) -> dict:
    transforms = dataset / "transforms.json"
    if not transforms.is_file():
        raise ValueError("Reconstruct the dataset before training")
    if run_dir.exists():
        raise FileExistsError("Run already exists; use a new --run-id to preserve checkpoints")
    run_dir.mkdir(parents=True)
    command = training_command(dataset, run_dir, cfg)
    versions = {}
    for name in ("gamefield", "nerfstudio", "gsplat", "torch", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    manifest = {
        "configuration": cfg.to_dict(),
        "command": command,
        "versions": versions,
        "transforms_sha256": hashlib.sha256(transforms.read_bytes()).hexdigest(),
        "dataset": str(dataset.resolve()),
        "status": "running",
    }
    write_json(run_dir / "run.json", manifest)
    start = time.perf_counter()
    try:
        run(command, run_dir / "train.log")
    except Exception:
        manifest.update(status="failed", elapsed_seconds=time.perf_counter() - start)
        write_json(run_dir / "run.json", manifest)
        raise
    configs = list((run_dir / "outputs").rglob("config.yml"))
    if len(configs) != 1:
        raise RuntimeError(f"Expected one trained Nerfstudio config, found {len(configs)}")
    manifest.update(
        status="complete", config_path=str(configs[0].resolve()), elapsed_seconds=time.perf_counter() - start
    )
    write_json(run_dir / "run.json", manifest)
    return manifest


def artifact_command(action: str, run_dir: Path, camera_path: Path | None = None, *, baseline=False) -> list[str]:
    manifest = json.loads((run_dir / "run.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Training has not completed; inspect train.log")
    config = manifest["config_path"]
    if not baseline:
        texture = active_texture(run_dir)
        if texture is not None:
            config = texture["config_path"]
        elif manifest.get("configuration", {}).get("texture", {}).get("enabled", False):
            raise ValueError("Texture stage is enabled but missing; run gamefield texture before exporting/rendering")
    if action == "evaluate":
        return [
            "ns-eval",
            "--load-config",
            config,
            "--output-path",
            str(run_dir / ("metrics-baseline.json" if baseline else "metrics.json")),
            "--render-output-path",
            str(run_dir / ("evaluation-baseline" if baseline else "evaluation")),
        ]
    if action == "export":
        return [
            "ns-export",
            "gaussian-splat",
            "--load-config",
            config,
            "--output-dir",
            str(run_dir / ("export-baseline" if baseline else "export")),
        ]
    if action == "render":
        if camera_path:
            return [
                "ns-render",
                "camera-path",
                "--load-config",
                config,
                "--camera-path-filename",
                str(camera_path),
                "--output-path",
                str(run_dir / ("flythrough-baseline.mp4" if baseline else "flythrough.mp4")),
            ]
        return [
            "ns-render",
            "interpolate",
            "--load-config",
            config,
            "--pose-source",
            "train",
            "--interpolation-steps",
            "8",
            "--output-path",
            str(run_dir / ("flythrough-baseline.mp4" if baseline else "flythrough.mp4")),
        ]
    raise ValueError(f"Unknown artifact action: {action}")


def produce_artifact(action: str, run_dir: Path, camera_path: Path | None = None, *, baseline=False):
    command = artifact_command(action, run_dir, camera_path, baseline=baseline)
    texture = None if baseline else active_texture(run_dir)
    if action == "export" and texture is not None:
        target = run_dir/"export"/"splat.ply"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(texture["ply_path"], target)
        return {"action": action, "run_dir": str(run_dir), "ply_path": str(target),
                "texture_status": texture["status"], "texture_method": texture["method"]}
    run(command, run_dir / f"{action}.log")
    return {"action": action, "run_dir": str(run_dir)}
