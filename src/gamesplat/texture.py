"""Public texture-stage orchestration; importing this module needs no GPU stack."""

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


def run_texture(run_dir, cfg, output=None):
    """Compare the configured texture methods on one completed baseline."""
    if cfg is None or not cfg.methods:
        raise ValueError("Select at least one method in texture.methods")
    cfg.validate()
    run_dir = Path(run_dir).resolve()
    manifest_path = run_dir/"run.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Texture refinement requires a completed source reconstruction")
    output = Path(output).resolve() if output is not None else run_dir / "texture" / "-".join(cfg.methods)
    output.mkdir(parents=True, exist_ok=False)
    report_path = output/"report.json"
    report = {"status": "running", "configuration": asdict(cfg),
              "source_run_dir": str(run_dir), "source_manifest_sha256": file_sha256(manifest_path),
              "output": str(output), "report_path": str(report_path)}
    write_json(report_path, report)
    start = time.monotonic()
    try:
        from .ns.rgb_repeat import refine_rgb_texture
        from .pipeline import render_flythrough

        fit_report, regions = refine_rgb_texture(run_dir, manifest, output, cfg)
        report.update(fit_report)
        complete = {method: fit for method, fit in report["methods"].items() if fit["status"] == "complete"}
        for method, fit in complete.items():
            fit["flythrough_path"] = str(render_flythrough(Path(fit["config_path"]), output / method))
        if complete:
            from .ns.texture_validation import score_texture

            arms = {**complete, **report["controls"]}
            report["scores"] = score_texture(run_dir, output, arms, regions)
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
