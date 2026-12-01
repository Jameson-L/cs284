"""Train a baseline Splatfacto reconstruction from calibrated images."""

import importlib.metadata
import time
from pathlib import Path

from .colmap import dataset_sha256, prepare_colmap_dataset, require_dataset
from .config import Config
from .io import run, write_json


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
    dataset, run_dir = require_dataset(dataset), Path(run_dir).resolve()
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
