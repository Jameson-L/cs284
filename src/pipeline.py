"""Baseline Gaussian fitting and the repeated-texture refinement workflow."""

import hashlib
import importlib.metadata
import json
import re
import sys
import time
from pathlib import Path

from .colmap_dataset import prepare_colmap_dataset
from .config import Config
from .io import run, write_json


def safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("Names must use 1-80 letters/digits/_/-, starting with a letter or digit")
    return name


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


def workflow_name(dataset_name: str, cfg: Config) -> str:
    """Name a run from its dataset and effective training and refinement settings."""
    name = f"{dataset_name}-{cfg.train.seed}-{cfg.train.iterations}"
    texture = cfg.texture
    if texture is None or not texture.methods:
        return f"{name}-baseline"
    methods = "-".join(texture.methods)
    guidance = float(texture.guidance_weight) or 0.0
    return f"{name}-{methods}-{texture.seed}-{texture.iterations}-{guidance}"


def run_workflow(dataset: Path, run_dir: Path, cfg: Config) -> dict:
    """Train and render the baseline, then fit and compare configured texture methods."""
    cfg.validate()
    dataset, run_dir = _require_colmap_dataset(dataset), Path(run_dir).resolve()
    if dataset == run_dir or dataset in run_dir.parents or run_dir in dataset.parents:
        raise ValueError("Dataset and run directory must be separate, non-nested paths")
    manifest_path = run_dir.with_name(run_dir.name + "-workflow.json")
    if run_dir.exists() or manifest_path.exists():
        raise FileExistsError(f"Workflow already exists at {run_dir}")
    state = {"status": "running", "current_stage": "train"}
    write_json(manifest_path, state, exclusive=True)
    try:
        manifest = train(dataset, run_dir, cfg)
        state["current_stage"] = "baseline_artifacts"
        write_json(manifest_path, state)
        config_path = Path(manifest["config_path"])
        ply = run_dir / "baseline" / "splat.ply"
        source = latest_checkpoint(config_path)
        _export_baseline(source, ply)
        state["baseline"] = {"ply_path": str(ply), "checkpoint_path": str(source),
                             **render_flythrough(config_path, ply.parent)}
        if cfg.texture is not None and cfg.texture.methods:
            from .texture import run_texture

            state["current_stage"] = "texture"
            write_json(manifest_path, state)
            comparison = run_texture(run_dir, cfg.texture)
            state["texture"] = {"status": comparison["status"], "report_path": comparison["report_path"]}
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(manifest_path, state)
        raise
    state.update(status="complete", current_stage=None)
    write_json(manifest_path, state)
    return {**state, "manifest": str(manifest_path), "run_dir": str(run_dir)}


def training_command(dataset: Path, run_dir: Path, cfg: Config) -> list[str]:
    """Splatfacto command with the supplied COLMAP poses held fixed."""
    t = cfg.train
    return [
        "ns-train", "splatfacto", "--data", str(Path(dataset).resolve()),
        "--output-dir", str(Path(run_dir).resolve() / "outputs"),
        "--experiment-name", "gamesplat", "--timestamp", "run",
        "--max-num-iterations", str(t.iterations), "--machine.seed", str(t.seed),
        "--pipeline.datamanager.train-cameras-sampling-seed", str(t.seed),
        "--vis", "tensorboard", "--viewer.quit-on-train-completion", "True",
        "--pipeline.model.camera-optimizer.mode", "off",
    ]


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


def latest_checkpoint(config_path: Path) -> Path:
    checkpoints = config_path.parent / "nerfstudio_models"
    source = max((path for path in checkpoints.glob("step-*.ckpt") if path.is_file()), default=None)
    if source is None:
        raise FileNotFoundError(f"No Splatfacto checkpoint in {checkpoints}")
    return source


def _export_baseline(source: Path, ply: Path):
    import torch

    from .gaussian_ply import write_gaussian_ply
    from .ns.continuation import gaussian_values

    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    ply.parent.mkdir()
    write_gaussian_ply(ply, gaussian_values(checkpoint["pipeline"]))


def render_flythrough(config_path: Path, output: Path) -> dict[str, str]:
    """Report a flythrough artifact or its rendering error."""
    video = output / "flythrough.mp4"
    log = output / "render.log"
    command = ["ns-render", "interpolate", "--pose-source", "train", "--interpolation-steps", "8",
               "--load-config", str(config_path), "--output-path", str(video)]
    try:
        run(command, log)
        if not video.is_file():
            raise FileNotFoundError(f"Flythrough renderer did not write {video}")
    except (OSError, RuntimeError) as error:
        print(f"Flythrough failed for {output}. See {log}", file=sys.stderr, flush=True)
        return {"flythrough_error": f"{type(error).__name__}: {error}"}
    return {"flythrough_path": str(video)}
