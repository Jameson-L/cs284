"""Refine Gaussian splats using verified dense repeat matches."""

import copy
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from gamesplat.gaussian_ply import write_gaussian_ply
from gamesplat.ns.continuation import continue_splatfacto, gaussian_prefix
from gamesplat.ns.dense_repeat_discovery import discover_dense_repeats
from gamesplat.ns.rgb_repeat_fit import fit_rgb_repeats, rank_by_residual
from gamesplat.ns.texture_scene import TextureScene
from gamesplat.pipeline import dataset_sha256, latest_checkpoint
from gamesplat.texture import file_sha256, resolve_manifest_path


FIT_PAIR_BUDGET = 90
RESIDUAL_PAIR_POOL = 512


def refine_rgb_texture(run_dir, manifest, output, cfg):
    cv2.setNumThreads(1)
    dataset = resolve_manifest_path(run_dir, manifest["dataset"])
    source_config = resolve_manifest_path(run_dir, manifest["config_path"])
    source = latest_checkpoint(source_config)
    dataset_hash = dataset_sha256(dataset)
    if "dataset_sha256" in manifest and dataset_hash != manifest["dataset_sha256"]:
        raise ValueError("The calibrated dataset changed after training")
    source_hash = file_sha256(source)

    data = TextureScene(run_dir=run_dir)
    if data.checkpoint_path.resolve() != source:
        raise ValueError("The reconstruction checkpoint differs from the latest checkpoint")
    residual_ranking = cfg.repeat_ranking == "residual"
    candidate_limit = RESIDUAL_PAIR_POOL if residual_ranking else FIT_PAIR_BUDGET
    tracks, candidates, discovery = discover_dense_repeats(data, candidate_limit, cfg.seed)
    verified_count = len(candidates)
    if residual_ranking and verified_count > FIT_PAIR_BUDGET:
        candidates = rank_by_residual(data, tracks, candidates, FIT_PAIR_BUDGET)
    print(f"Dense repeat matching verified {verified_count} pairs and retained {len(candidates)}", flush=True)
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
        "discovered_repeats": verified_count,
        "match_discovery": {**discovery, "ranking": cfg.repeat_ranking, "pairs_for_fitting": len(candidates)},
        "methods": methods,
        "controls": controls,
    }
    pending = {}
    count = len(data.model.gauss_params["means"])
    for method in cfg.methods:
        fitted, selection, fit, control = fit_rgb_repeats(data, tracks, candidates, method, cfg)
        method_report = methods[method] = {"repeat_fit": fit}
        if fitted is None:
            reason = ("No verified repeat supported union fitting" if method == "union"
                      else "No repeat transfer improved reserved training views")
            method_report.update(status="skipped", reason=discovery.get("reason") or fit.get("skip_reason", reason))
            continue
        method_output = output / method
        method_output.mkdir()
        regions[method] = _scoring_regions(tracks, selection)
        control_name = "control" if len(cfg.methods) == 1 else f"{method}_control"
        method_report.update(status="complete", control=control_name)
        if method in ("color", "donor"):
            pending[method] = _transfer_parameters(fitted, selection, method, count, cfg.freeze)
            method_report["added_splats"] = len(fitted["means"]) - count
        else:
            regions["union_receiver"] = _scoring_regions(tracks, selection[:1])
            regions["union_donor"] = _scoring_regions(tracks, selection[1:])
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
        steps = cfg.refinement_iterations
        control_name = methods[method]["control"]
        receiver_rows = transfer["receiver_rows"] if cfg.freeze else None
        controls[control_name] = continue_splatfacto(
            dataset, manifest, source, output / control_name, steps, editable_rows=receiver_rows,
        )
        editable_rows = receiver_rows
        if receiver_rows is not None and method == "donor":
            editable_rows = torch.cat((receiver_rows, transfer["guide"]["rows"]))
        guidance = {**transfer["guide"], "weight": cfg.guidance_weight} if cfg.guidance_weight else None
        methods[method].update(continue_splatfacto(
            dataset, manifest, source, output / method, steps, editable_rows=editable_rows,
            donor_guidance=guidance, **transfer["initialization"],
        ))
    if file_sha256(source) != source_hash:
        raise RuntimeError("The source checkpoint changed during repeat refinement")
    return report, regions


def _transfer_parameters(fitted, selection, method, count, freeze):
    """Extract CPU initialization and guidance targets for an independently screened transfer."""
    rows = None
    if method == "color" or freeze:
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
    checkpoint = torch.load(data.checkpoint_path, map_location="cpu", weights_only=False)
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
