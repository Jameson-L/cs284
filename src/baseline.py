"""Train a baseline Splatfacto reconstruction from calibrated images."""

import importlib.metadata
import sys
import time
from pathlib import Path

from .colmap import calibration_sha256, prepare_colmap_dataset
from .config import Config, TrainConfig
from .io import run_logged, write_json

EXPERIMENT = "gamesplat"
METHOD = "splatfacto"
TIMESTAMP = "run"


def training_command(dataset: Path, run_dir: Path, train: TrainConfig) -> list[str]:
    return [
        "ns-train", METHOD, "--data", str(dataset),
        "--output-dir", str(run_dir / "outputs"),
        "--experiment-name", EXPERIMENT, "--timestamp", TIMESTAMP,
        "--max-num-iterations", str(train.iterations), "--machine.seed", str(train.seed),
        "--pipeline.datamanager.train-cameras-sampling-seed", str(train.seed),
        "--vis", "tensorboard", "--viewer.quit-on-train-completion", "True",
        "--pipeline.model.camera-optimizer.mode", "off",
        "--pipeline.model.rasterize-mode", train.rasterize_mode,
    ]


def training_config(run_dir: Path) -> Path:
    path = run_dir / "outputs" / EXPERIMENT / METHOD / TIMESTAMP / "config.yml"
    if not path.is_file():
        raise FileNotFoundError(f"Training did not write its Nerfstudio config at {path}")
    return path


def train(dataset: Path, run_dir: Path, cfg: Config) -> dict:
    run_dir.mkdir(parents=True)
    prepare_colmap_dataset(dataset)
    command = training_command(dataset, run_dir, cfg.train)
    if cfg.train.surface_init:
        command = [sys.executable, "-m", "gamesplat.surface_init", *command[1:]]
    versions = {}
    for name in ("gamesplat", "nerfstudio", "gsplat", "torch", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    manifest = {"configuration": cfg.to_dict(), "command": command, "versions": versions,
                "dataset_sha256": calibration_sha256(dataset),
                "dataset": str(dataset), "status": "running"}
    write_json(run_dir / "run.json", manifest)
    start = time.perf_counter()
    try:
        run_logged(command, run_dir / "train.log")
        config_path = training_config(run_dir)
    except Exception:
        manifest.update(status="failed", elapsed_seconds=time.perf_counter() - start)
        write_json(run_dir / "run.json", manifest)
        raise
    manifest.update(status="complete", config_path=str(config_path),
                    elapsed_seconds=time.perf_counter() - start)
    write_json(run_dir / "run.json", manifest)
    return manifest
