"""Discover repeats, fit texture methods, and score one baseline."""

import copy
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from ..baseline import EXPERIMENT, TIMESTAMP
from ..checkpoint import gaussian_prefix, load_checkpoint
from ..colmap import calibration_sha256, declared_splits, image_path
from ..io import file_sha256, write_json
from ..ply import write_gaussian_ply
from ..render import render_flythrough
from .continuation import continue_splatfacto
from .discover import discover_rgb_repeats
from .fit import fit_rgb_repeats, rank_repeats
from .scene import TextureScene, camera_calibration
from .score import score_texture


def run_texture(run_dir, dataset, source_config, source, calibration_hash, cfg):
    """Compare the configured texture methods on one completed baseline."""
    output = run_dir / "texture"
    report_path = output / "report.json"
    output.mkdir()
    report = {"status": "running", "configuration": asdict(cfg),
              "source_run_dir": str(run_dir), "source_manifest_sha256": file_sha256(run_dir / "run.json"),
              "output": str(output), "report_path": str(report_path)}
    write_json(report_path, report)
    start = time.monotonic()
    try:
        if calibration_sha256(dataset) != calibration_hash:
            raise ValueError("The calibrated dataset changed after training")
        splits = declared_splits(dataset)
        source_hash = file_sha256(source)
        fit_report, regions, transfers = _fit_methods(
            dataset, source_config, source, splits, output, cfg,
        )
        if transfers:
            torch.cuda.empty_cache()
            _continue_transfers(dataset, source, source_hash, output, cfg, fit_report, transfers)
        report.update(fit_report, dataset_sha256=calibration_hash, source_checkpoint_sha256=source_hash)
        complete = {method: fit for method, fit in report["methods"].items() if fit["status"] == "complete"}
        if complete:
            report["scores"] = score_texture(
                dataset, source_config, splits, output, complete, report["controls"], regions,
            )
        for name, fit in {**complete, **report["controls"]}.items():
            fit.update(render_flythrough(Path(fit["config_path"]), output / name))
        if file_sha256(source) != source_hash:
            raise RuntimeError("The source checkpoint changed during texture refinement")
        report.update(status="complete" if complete else "skipped", elapsed_seconds=time.monotonic()-start)
        write_json(report_path, report)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      elapsed_seconds=time.monotonic()-start)
        write_json(report_path, report)
        raise
    return report


def _check_discovery_cameras(data, tracks):
    names = [image_path(data.dataset_path, path) for path in data.manager.train_dataset.image_filenames]
    if names != tracks["training_names"].tolist():
        raise ValueError("Repeat discovery cameras differ from the training cameras")
    for index in np.linspace(0, len(names) - 1, 8).astype(int):
        intrinsics, pose = camera_calibration(data.camera(int(index)))
        expected_intrinsics = tracks["intrinsics"][index][[0, 1, 0, 1], [0, 1, 2, 2]]
        if not np.allclose(
            pose, tracks["poses"][index] * [1, -1, -1, 1], atol=2e-5
        ) or not np.allclose(intrinsics, expected_intrinsics, atol=2e-5):
            raise ValueError("Repeat discovery and Splatfacto use different camera calibration")


def _fit_methods(dataset, source_config, source, splits, output, cfg):
    cv2.setNumThreads(1)
    data = TextureScene(dataset, source_config)
    if data.checkpoint_path.resolve() != source:
        raise ValueError("The reconstruction checkpoint differs from the latest checkpoint")
    methods = {}
    controls = {}
    regions = {}
    report = {
        "dataset": str(dataset),
        "source_step": data.step,
        "source_checkpoint": str(source),
        "methods": methods,
        "controls": controls,
    }
    transfers = {}
    count = len(data.model.gauss_params["means"])
    pending = cfg.methods
    for reserve_shift in (0, 1):
        tracks, candidates = discover_rgb_repeats(data, splits, seed=cfg.seed, reserve_shift=reserve_shift)
        if candidates:
            _check_discovery_cameras(data, tracks)
        count_key = "fallback_discovered_repeats" if reserve_shift else "discovered_repeats"
        report[count_key] = len(candidates)
        ownership, ranked, coverage = rank_repeats(data, tracks, candidates)
        skipped = []
        for method in pending:
            fitted, selection, fit, control = fit_rgb_repeats(ownership, ranked, coverage, method, cfg)
            method_report = methods[method] = {"repeat_fit": fit}
            if reserve_shift:
                method_report["reserve_shift"] = reserve_shift
            if fitted is None:
                reason = ("No verified 3D repeat supported union fitting" if method == "union"
                          else "No repeat transfer improved reserved training views")
                method_report.update(status="skipped", reason=fit.get("skip_reason", reason))
                skipped.append(method)
                continue
            method_output = output / method
            method_output.mkdir()
            method_regions = regions[method] = {method: _scoring_regions(tracks, selection)}
            control_name = f"{method}_control"
            method_report.update(status="complete", control=control_name)
            if method in ("color", "donor"):
                transfers[method] = _transfer_parameters(fitted, selection, method, count)
                method_report["added_splats"] = len(fitted["means"]) - count
            else:
                for side in ("receiver", "donor"):
                    method_regions[f"union_{side}"] = _scoring_regions(
                        tracks, [patch for patch in selection if patch["side"] == side],
                    )
                method_report.update(_export_union_model(data, fitted, method_output),
                                     gaussian_count_delta=len(fitted["means"]) - count)
                control_values, control_details = control
                control_output = output / control_name
                control_output.mkdir()
                controls[control_name] = {**control_details, **_export_union_model(data, control_values, control_output)}
                del control_values
            del fitted, selection, control
        if not skipped:
            break
        pending = skipped
    return report, regions, transfers


def _continue_transfers(dataset, source, source_hash, output, cfg, report, transfers):
    methods, controls = report["methods"], report["controls"]
    for method, transfer in transfers.items():
        control_name = methods[method]["control"]
        receiver_rows = transfer["receiver_rows"]
        controls[control_name] = continue_splatfacto(
            dataset, source, output / control_name, cfg.iterations, source_hash=source_hash,
            seed=cfg.seed, editable_rows=receiver_rows,
        )
        editable_rows = receiver_rows
        if method == "donor":
            editable_rows = torch.cat((receiver_rows, transfer["guide"]["rows"]))
        guidance = {**transfer["guide"], "weight": cfg.guidance_weight} if cfg.guidance_weight else None
        methods[method].update(continue_splatfacto(
            dataset, source, output / method, cfg.iterations, source_hash=source_hash,
            seed=cfg.seed, editable_rows=editable_rows, guidance=guidance, **transfer["initialization"],
        ))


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


def _export_union_model(data, parameters, output):
    values = {key: value.cpu() for key, value in parameters.items()}
    ply = output / "splat.ply"
    write_gaussian_ply(ply, {key: value.numpy() for key, value in values.items()})
    config = copy.deepcopy(data.config)
    config.output_dir = (output/"inference").resolve()
    config.experiment_name, config.timestamp = EXPERIMENT, TIMESTAMP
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
        state[prefix+key] = value
    path = directory/f"step-{data.step:09d}.ckpt"
    torch.save({"step": data.step, "pipeline": state, "optimizers": {}, "scalers": {}}, path)
    config_path = directory.parent/"config.yml"
    config_path.write_text(yaml.dump(config))
    return {"ply_path": str(ply), "ply_sha256": file_sha256(ply),
            "config_path": str(config_path), "checkpoint_path": str(path)}
