"""Discover repeats, fit texture methods, and score one baseline."""

import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from ..checkpoint import gaussian_prefix, latest_checkpoint, load_checkpoint
from ..colmap import dataset_sha256
from ..io import file_sha256, resolve_manifest_path, write_json
from ..ply import write_gaussian_ply
from ..render import render_flythrough
from .continuation import continue_splatfacto
from .discover import discover_rgb_repeats
from .fit import fit_rgb_repeats
from .scene import TextureScene


def run_texture(run_dir, cfg):
    """Compare the configured texture methods on one completed baseline."""
    if cfg is None or not cfg.methods:
        raise ValueError("Select at least one method in texture.methods")
    cfg.validate()
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Baseline run directory does not exist: {run_dir}")
    manifest_path = run_dir / "run.json"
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
        fit_report, regions = _fit_methods(run_dir, manifest, output, cfg, dataset=dataset, source=source)
        report.update(fit_report)
        complete = {method: fit for method, fit in report["methods"].items() if fit["status"] == "complete"}
        if complete:
            from .score import score_texture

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


def _fit_methods(run_dir, manifest, output, cfg, *, dataset, source):
    cv2.setNumThreads(1)
    dataset_hash = dataset_sha256(dataset)
    if "dataset_sha256" in manifest and dataset_hash != manifest["dataset_sha256"]:
        raise ValueError("The calibrated dataset changed after training")
    source_hash = file_sha256(source)

    data = TextureScene(run_dir=run_dir)
    if data.checkpoint_path.resolve() != source:
        raise ValueError("The reconstruction checkpoint differs from the latest checkpoint")
    tracks, candidates = discover_rgb_repeats(data, seed=cfg.seed)
    if candidates:
        names = [path.name for path in data.manager.train_dataset.image_filenames]
        if names != tracks["training_names"].tolist():
            raise ValueError("Repeat discovery cameras differ from the training cameras")
        for index in np.linspace(0, len(names) - 1, 8).astype(int):
            intrinsics, pose = data.calibration(int(index))
            expected_intrinsics = tracks["intrinsics"][index][[0, 1, 0, 1], [0, 1, 2, 2]]
            if not np.allclose(
                pose, tracks["poses"][index] * [1, -1, -1, 1], atol=2e-5
            ) or not np.allclose(intrinsics, expected_intrinsics, atol=2e-5):
                raise ValueError("Repeat discovery and Splatfacto use different camera calibration")

    methods = {}
    controls = {}
    regions = {}
    report = {
        "dataset": str(dataset),
        "dataset_sha256": dataset_hash,
        "source_step": data.step,
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": source_hash,
        "discovered_repeats": len(candidates),
        "methods": methods,
        "controls": controls,
    }
    pending = {}
    count = len(data.model.gauss_params["means"])
    for method in cfg.methods:
        fitted, selection, fit, control = fit_rgb_repeats(data, tracks, candidates, method, cfg)
        method_report = methods[method] = {"repeat_fit": fit}
        if fitted is None:
            reason = ("No verified 3D repeat supported union fitting" if method == "union"
                      else "No repeat transfer improved reserved training views")
            method_report.update(status="skipped", reason=fit.get("skip_reason", reason))
            continue
        method_output = output / method
        method_output.mkdir()
        method_regions = regions[method] = {method: _scoring_regions(tracks, selection)}
        control_name = f"{method}_control"
        method_report.update(status="complete", control=control_name)
        if method in ("color", "donor"):
            pending[method] = _transfer_parameters(fitted, selection, method, count)
            method_report["added_splats"] = len(fitted["means"]) - count
        else:
            for side in ("receiver", "donor"):
                method_regions[f"union_{side}"] = _scoring_regions(
                    tracks, [patch for patch in selection if patch["side"] == side],
                )
            ply = method_output / "splat.ply"
            values = {key: value.cpu().numpy() for key, value in fitted.items()}
            write_gaussian_ply(ply, values)
            config, checkpoint = _write_inference_checkpoint(data, values, method_output)
            method_report.update(ply_path=str(ply), config_path=str(config),
                                 checkpoint_path=str(checkpoint), ply_sha256=file_sha256(ply),
                                 gaussian_count_delta=len(fitted["means"]) - count)
            control_values, control_details = control
            control_ply = output / control_name / "splat.ply"
            control_ply.parent.mkdir()
            write_gaussian_ply(control_ply, {key: value.cpu().numpy() for key, value in control_values.items()})
            controls[control_name] = {
                **control_details, "ply_path": str(control_ply), "ply_sha256": file_sha256(control_ply),
            }
            del control_values
        del fitted, selection, control
    del data
    torch.cuda.empty_cache()

    for method, transfer in pending.items():
        steps = cfg.iterations
        control_name = methods[method]["control"]
        receiver_rows = transfer["receiver_rows"]
        controls[control_name] = continue_splatfacto(
            dataset, source, output / control_name, steps, seed=cfg.seed, editable_rows=receiver_rows,
        )
        editable_rows = receiver_rows
        if method == "donor":
            editable_rows = torch.cat((receiver_rows, transfer["guide"]["rows"]))
        guidance = {**transfer["guide"], "weight": cfg.guidance_weight} if cfg.guidance_weight else None
        methods[method].update(continue_splatfacto(
            dataset, source, output / method, steps, seed=cfg.seed, editable_rows=editable_rows,
            donor_guidance=guidance, **transfer["initialization"],
        ))
    if file_sha256(source) != source_hash:
        raise RuntimeError("The source checkpoint changed during repeat refinement")
    return report, regions


def _transfer_parameters(fitted, selection, method, count):
    """Extract CPU initialization and guidance targets for an independently screened transfer."""
    rows = torch.from_numpy(np.unique(np.concatenate([patch["owned_receiver_ids"] for patch in selection])))
    if method == "color":
        base = fitted["features_dc"]
        initialization = {"initial_base_color": (rows, base[rows.to(base.device)].detach().cpu())}
        guidance = {"rows": rows, "base_color_only": True}
    else:
        initialization = {"additions": {key: value[count:].detach().cpu() for key, value in fitted.items()}}
        radii = np.concatenate([np.full(len(patch["owned_donor_ids"]), patch["radius"], dtype=np.float32)
                                for patch in selection])
        guidance = {"rows": torch.arange(count, len(fitted["means"])), "position_scale": torch.from_numpy(radii)}
    return {"receiver_rows": rows, "initialization": initialization, "guide": guidance}


def _scoring_regions(tracks, selection):
    worlds = [item["world"] for item in selection]
    cameras = [
        tracks["poses"][[batch["index"] for batch in (*item["train"], *item["reserved"])]]
        * [1, -1, -1, 1]
        for item in selection
    ]
    scene_span = np.linalg.norm(np.ptp(tracks["poses"][:, :, 3], axis=0))
    return worlds, cameras, scene_span


def _write_inference_checkpoint(data, values, output):
    """Save a derived inference model in the pinned Nerfstudio directory layout."""
    config = copy.deepcopy(data.config)
    config.output_dir = (output/"inference").resolve()
    config.experiment_name, config.timestamp = "gamesplat", "run"
    config.relative_model_dir = Path("nerfstudio_models")
    config.load_step = data.step
    config.pipeline.datamanager.data = data.dataset_path.resolve()
    config.pipeline.datamanager.dataparser.data = data.dataset_path.resolve()
    config.data = data.dataset_path.resolve()
    directory = config.get_checkpoint_dir()
    directory.mkdir(parents=True)
    checkpoint = load_checkpoint(data.checkpoint_path)
    state = checkpoint["pipeline"].copy()
    prefix = gaussian_prefix(state)
    for key, value in values.items():
        if prefix+key not in state:
            raise ValueError(f"Source checkpoint lacks Gaussian parameter {key}")
        state[prefix+key] = torch.as_tensor(value).cpu()
    path = directory/f"step-{data.step:09d}.ckpt"
    # Export weights only for the standard renderer and evaluator.
    torch.save({"step": data.step, "pipeline": state, "optimizers": {}, "scalers": {}}, path)
    config_path = directory.parent/"config.yml"
    config_path.write_text(yaml.dump(config))
    return config_path, path
