"""Baseline Gaussian fitting and the repeated-texture refinement workflow."""

import hashlib
import importlib.metadata
import json
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from .colmap_dataset import prepare_colmap_dataset
from .config import Config
from .io import run, write_json
from .texture import active_texture, run_texture


def safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("Names must use 1-80 letters/digits/_/-, starting with a letter or digit")
    return name


def execute_workflow(stages: list[tuple[str, Callable]], save: Callable,
                     completed_stages: list[str] | None = None) -> dict:
    """Run ordered stages, optionally resuming a verified completed prefix."""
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


def _require_colmap_dataset(dataset: Path) -> Path:
    dataset = Path(dataset).resolve()
    transforms = dataset / "transforms.json"
    if transforms.is_file():
        try:
            frames = json.loads(transforms.read_text()).get("frames", [])
        except json.JSONDecodeError as error:
            raise ValueError("Dataset transforms.json is invalid JSON") from error
        if not frames:
            raise ValueError("Dataset transforms.json contains no calibrated frames")
        return dataset
    sparse = dataset / "sparse" / "0"
    if not ((dataset / "images").is_dir() and (sparse / "cameras.txt").is_file()
            and (sparse / "images.txt").is_file()):
        raise ValueError("Dataset must contain transforms.json or native COLMAP text files in images/ and sparse/0")
    return dataset


def dataset_sha256(dataset: Path) -> str:
    """Hash the calibration files that define the fixed training cameras."""
    dataset = _require_colmap_dataset(dataset)
    paths = [dataset / "transforms.json"] if (dataset / "transforms.json").is_file() else sorted(
        path for path in (dataset / "sparse" / "0").iterdir()
        if path.name.startswith(("cameras.", "images.", "points3D."))
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_workflow(dataset: Path, run_dir: Path, cfg: Config) -> dict:
    """Train a fixed-pose baseline, then run the required texture contribution."""
    cfg.validate()
    dataset, run_dir = _require_colmap_dataset(dataset), Path(run_dir).resolve()
    if dataset == run_dir or dataset in run_dir.parents or run_dir in dataset.parents:
        raise ValueError("Dataset and run directory must be separate, non-nested paths")
    manifest_path = run_dir.with_name(run_dir.name + "-workflow.json")
    completed = []
    retry_skipped_texture = False
    if run_dir.exists():
        run_manifest = run_dir / "run.json"
        if not run_manifest.is_file() or json.loads(run_manifest.read_text()).get("status") != "complete":
            raise FileExistsError("Workflow output already exists; use a new run directory")
        texture = active_texture(run_dir)
        if texture is not None and texture["status"] == "complete":
            raise FileExistsError("Texture refinement has already completed for this run")
        retry_skipped_texture = texture is not None
        completed = ["train"]
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("status") == "complete" and not retry_skipped_texture:
            raise FileExistsError("Workflow output already exists; use a new run directory")
        if not retry_skipped_texture:
            completed = previous.get("completed_stages", completed)

    def texture_stage():
        output = run_dir / "texture" / cfg.texture.method
        if output.exists():
            suffix = 1
            while output.with_name(f"{output.name}-{suffix}").exists():
                suffix += 1
            output = output.with_name(f"{output.name}-{suffix}")
        return run_texture(run_dir, cfg, output)

    stages = [("train", lambda: train(dataset, run_dir, cfg)), ("texture", lambda: run_texture(run_dir, cfg))]
    if completed:
        stages[-1] = ("texture", texture_stage)
    result = execute_workflow(stages, lambda state: write_json(manifest_path, state), completed)
    return {**result, "manifest": str(manifest_path), "run_dir": str(run_dir)}


def training_command(dataset: Path, run_dir: Path, cfg: Config) -> list[str]:
    """Splatfacto command with the supplied COLMAP poses held fixed."""
    t = cfg.train
    command = [
        "ns-train", "splatfacto", "--data", str(Path(dataset).resolve()),
        "--output-dir", str(Path(run_dir).resolve() / "outputs"),
        "--experiment-name", "gamesplat", "--timestamp", "run",
        "--max-num-iterations", str(t.iterations), "--machine.seed", str(t.seed),
        "--vis", "tensorboard", "--viewer.quit-on-train-completion", "True",
        "--pipeline.model.camera-optimizer.mode", "off",
    ]
    if t.keep_checkpoints:
        command += ["--save-only-latest-checkpoint", "False", "--steps-per-save", "2000"]
    return command


def train(dataset: Path, run_dir: Path, cfg: Config) -> dict:
    cfg.validate()
    dataset, run_dir = _require_colmap_dataset(dataset), Path(run_dir).resolve()
    prepare_colmap_dataset(dataset)
    if run_dir.exists():
        raise FileExistsError("Run already exists; use a new run directory")
    run_dir.mkdir(parents=True)
    command = training_command(dataset, run_dir, cfg)
    versions = {}
    for name in ("gamesplat", "nerfstudio", "gsplat", "torch", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    manifest = {"configuration": cfg.to_dict(), "command": command, "versions": versions,
                "dataset_sha256": dataset_sha256(dataset),
                "dataset": str(dataset), "status": "running"}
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
    manifest.update(status="complete", config_path=str(configs[0].resolve()),
                    elapsed_seconds=time.perf_counter() - start)
    write_json(run_dir / "run.json", manifest)
    return manifest


def artifact_command(action: str, run_dir: Path, camera_path: Path | None = None, *, baseline=False) -> list[str]:
    """Render, evaluate, or export the baseline or active texture result."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Baseline training has not completed; inspect train.log")
    texture = None if baseline else active_texture(run_dir)
    if not baseline and texture is None:
        raise ValueError("Texture refinement has not completed; run gamesplat texture first")
    config = manifest["config_path"] if texture is None else texture["config_path"]
    suffix = "baseline" if baseline else "texture"
    if action == "evaluate":
        return ["ns-eval", "--load-config", config, "--output-path", str(run_dir / f"metrics-{suffix}.json"),
                "--render-output-path", str(run_dir / f"evaluation-{suffix}")]
    if action == "export":
        return ["ns-export", "gaussian-splat", "--load-config", config,
                "--output-dir", str(run_dir / f"export-{suffix}")]
    if action == "render":
        if camera_path:
            return ["ns-render", "camera-path", "--load-config", config,
                    "--camera-path-filename", str(camera_path),
                    "--output-path", str(run_dir / f"flythrough-{suffix}.mp4")]
        return ["ns-render", "interpolate", "--load-config", config, "--pose-source", "train",
                "--interpolation-steps", "8", "--output-path", str(run_dir / f"flythrough-{suffix}.mp4")]
    raise ValueError(f"Unknown artifact action: {action}")


def produce_artifact(action: str, run_dir: Path, camera_path: Path | None = None, *, baseline=False) -> dict:
    command = artifact_command(action, run_dir, camera_path, baseline=baseline)
    texture = None if baseline else active_texture(run_dir)
    if action == "export" and texture is not None:
        target = Path(run_dir) / "export-texture" / "splat.ply"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(texture["ply_path"], target)
        return {"action": action, "run_dir": str(run_dir), "ply_path": str(target),
                "texture_status": texture["status"], "texture_method": texture["method"]}
    run(command, Path(run_dir) / f"{action}.log")
    return {"action": action, "run_dir": str(run_dir)}
