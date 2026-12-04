"""Coordinate a baseline reconstruction and optional texture refinement."""

from pathlib import Path

from .baseline import train
from .checkpoint import latest_checkpoint
from .colmap import require_dataset
from .config import Config
from .io import write_json
from .render import export_baseline, render_flythrough


def workflow_name(dataset_name: str, cfg: Config) -> str:
    """Name a run from its dataset and effective training and refinement settings."""
    name = f"{dataset_name}-{cfg.train.seed}-{cfg.train.iterations}"
    if cfg.train.surface_init:
        name += "-surface"
    if cfg.train.rasterize_mode == "antialiased":
        name += "-aa"
    texture = cfg.texture
    if texture is None or not texture.methods:
        return f"{name}-baseline"
    methods = "-".join(texture.methods)
    guidance = float(texture.guidance_weight) or 0.0
    return f"{name}-{methods}-{texture.seed}-{texture.iterations}-{guidance}"


def run_workflow(dataset: Path, run_dir: Path, cfg: Config) -> dict:
    """Train and render the baseline, then fit and compare configured texture methods."""
    cfg.validate()
    dataset, run_dir = require_dataset(dataset), Path(run_dir).resolve()
    if dataset == run_dir or dataset in run_dir.parents or run_dir in dataset.parents:
        raise ValueError("Dataset and run directory must be separate, non-nested paths")
    manifest_path = run_dir.with_name(run_dir.name + "-workflow.json")
    if run_dir.exists():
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
        export_baseline(source, ply)
        state["baseline"] = {"ply_path": str(ply), "checkpoint_path": str(source),
                             **render_flythrough(config_path, ply.parent)}
        if cfg.texture is not None and cfg.texture.methods:
            from .texture.workflow import run_texture

            state["current_stage"] = "texture"
            write_json(manifest_path, state)
            comparison = run_texture(run_dir, dataset, config_path, source,
                                     manifest["dataset_sha256"], cfg.texture)
            state["texture"] = {"status": comparison["status"], "report_path": comparison["report_path"]}
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(manifest_path, state)
        raise
    state.update(status="complete", current_stage=None)
    write_json(manifest_path, state)
    return {**state, "manifest": str(manifest_path), "run_dir": str(run_dir)}
