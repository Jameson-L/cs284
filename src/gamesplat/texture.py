"""Public texture-stage orchestration; importing this module needs no GPU stack."""

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from .io import write_json


class NoTextureCandidates(ValueError):
    """Expected abstention when training evidence cannot support a transfer."""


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


def active_texture(run_dir):
    """Return an explicitly activated derived artifact, bound to its source run."""
    run_dir = Path(run_dir)
    pointer = run_dir/"texture.json"
    if not pointer.exists():
        return None
    report = json.loads(Path(json.loads(pointer.read_text())["report_path"]).read_text())
    if report["status"] not in {"complete", "skipped"}:
        raise ValueError("Texture refinement has not completed")
    if report["source_manifest_sha256"] != file_sha256(run_dir/"run.json"):
        raise ValueError("Active texture artifact belongs to a different source checkpoint/run manifest")
    if not Path(report["ply_path"]).is_file():
        raise FileNotFoundError("Active texture PLY is missing")
    return report


def run_texture(run_dir, cfg, output=None, *, evidence_from=None):
    """Refine one completed Gaussian run and activate its selected method."""
    cfg.validate()
    run_dir = Path(run_dir).resolve()
    manifest_path = run_dir/"run.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Texture refinement requires a completed source reconstruction")
    output = Path(output).resolve() if output is not None else run_dir/"texture"/cfg.texture.method
    output.mkdir(parents=True, exist_ok=False)
    report_path = output/"report.json"
    report = {"status": "running", "method": cfg.texture.method, "configuration": asdict(cfg.texture),
              "source_run_dir": str(run_dir), "source_manifest_sha256": file_sha256(manifest_path),
              "output": str(output), "report_path": str(report_path)}
    write_json(report_path, report)
    start = time.monotonic()
    try:
        from .ns.texture_refine import refine_texture

        kwargs = {"evidence_from": Path(evidence_from)} if evidence_from is not None else {}
        report.update(refine_texture(run_dir, output, cfg.texture, **kwargs))
        if report["status"] == "complete":
            from .ns.texture_validation import evaluate_texture_validation

            report["validation"] = evaluate_texture_validation(run_dir, report, persist=False)
            report["validation_views_evaluated"] = True
        if report["source_manifest_sha256"] != file_sha256(manifest_path):
            raise RuntimeError("Source run changed during texture refinement")
        report["elapsed_seconds"] = time.monotonic()-start
        write_json(report_path, report)
        write_json(run_dir/"texture.json", {"report_path": str(report_path)})
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      elapsed_seconds=time.monotonic()-start)
        write_json(report_path, report)
        raise
    return report
