"""Texture-stage orchestration with lazy GPU imports."""

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from .io import write_json


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_manifest_path(run_dir, value):
    """Read run-relative paths and older manifests written relative to the cwd."""
    path = Path(value)
    candidates = [path] if path.is_absolute() else [Path(run_dir)/path, path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Source run path does not exist: {value}")


def run_texture(run_dir, cfg):
    """Compare the configured texture methods on one completed baseline."""
    from .pipeline import latest_checkpoint, render_flythrough

    if cfg is None or not cfg.methods:
        raise ValueError("Select at least one method in texture.methods")
    cfg.validate()
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Baseline run directory does not exist: {run_dir}")
    manifest_path = run_dir/"run.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Texture refinement requires a completed source reconstruction")
    if not manifest.get("dataset") or not manifest.get("config_path"):
        raise ValueError("The baseline run manifest must record the dataset and Nerfstudio config paths")
    dataset = resolve_manifest_path(run_dir, manifest["dataset"])
    transforms = dataset / "transforms.json"
    if not transforms.is_file():
        raise FileNotFoundError(f"Texture refinement requires dataset calibration at {transforms}")
    source_config = resolve_manifest_path(run_dir, manifest["config_path"])
    if not source_config.is_file():
        raise FileNotFoundError(f"Nerfstudio config file does not exist: {source_config}")
    source = latest_checkpoint(source_config)

    output = run_dir / "texture"
    report_path = output / "report.json"
    outputs = [output / arm for method in cfg.methods for arm in (method, f"{method}_control")]
    outputs.extend((report_path, output / "validation.json", output / "test.json"))
    conflicts = [str(path) for path in outputs if path.exists() or path.is_symlink()]
    if conflicts:
        raise FileExistsError(f"Texture output already exists: {', '.join(conflicts)}")
    output.mkdir(exist_ok=True)
    report = {"status": "running", "configuration": asdict(cfg),
              "source_run_dir": str(run_dir), "source_manifest_sha256": file_sha256(manifest_path),
              "output": str(output), "report_path": str(report_path)}
    write_json(report_path, report, exclusive=True)
    start = time.monotonic()
    try:
        from .ns.rgb_repeat import refine_rgb_texture

        fit_report, regions = refine_rgb_texture(run_dir, manifest, output, cfg, dataset=dataset, source=source)
        report.update(fit_report)
        complete = {method: fit for method, fit in report["methods"].items() if fit["status"] == "complete"}
        if complete:
            from .ns.texture_validation import score_texture

            report["scores"] = score_texture(run_dir, output, complete, report["controls"], regions)
        for method, fit in complete.items():
            fit.update(render_flythrough(Path(fit["config_path"]), output / method))
        if report["source_manifest_sha256"] != file_sha256(manifest_path):
            raise RuntimeError("Source run changed during texture refinement")
        report.update(status="complete" if complete else "skipped", elapsed_seconds=time.monotonic()-start)
        write_json(report_path, report)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      elapsed_seconds=time.monotonic()-start)
        write_json(report_path, report)
        raise
    return report
