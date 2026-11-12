"""Dataset-independent repeated-texture stage for completed Gaussian runs."""

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

from gamesplat.gaussian_ply import read_gaussian_ply
from gamesplat.io import write_json
from gamesplat.ns.material_refine import export_ply
from gamesplat.ns.shared_template import run_shared_template
from gamesplat.ns.texture_prior import PriorScene, audit_observations
from gamesplat.texture import NoTextureCandidates, file_sha256
from gamesplat.texture_prior import build_prior_candidates


def write_inference_checkpoint(data, values, output):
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
    prefixes = [k[:-len("means")] for k in state if k.endswith("gauss_params.means")]
    if len(prefixes) != 1:
        raise ValueError("Source checkpoint does not contain one supported Gaussian parameter set")
    prefix = prefixes[0]
    for key, value in values.items():
        if prefix+key not in state:
            raise ValueError(f"Source checkpoint lacks Gaussian parameter {key}")
        state[prefix+key] = torch.as_tensor(value).cpu()
    path = directory/f"step-{data.step:09d}.ckpt"
    # Optimizer state refers to the original primitive count and cannot resume
    # this derived model. It is deliberately an inference checkpoint.
    torch.save({"step": data.step, "pipeline": state, "optimizers": {}, "scalers": {}}, path)
    config_path = directory.parent/"config.yml"
    config_path.write_text(yaml.dump(config))
    return config_path, path


def verify_inference_export(data, config_path, values):
    """Use the standard loader, without a custom renderer or config callback."""
    from nerfstudio.utils.eval_utils import eval_setup

    # These are training cameras; no held-out pixels or metrics are inspected.
    indices = (0, len(data.train)-1)
    with torch.no_grad():
        expected = [data.model.get_outputs(data.camera(i))["rgb"].clone() for i in indices]
    _, pipeline, _, _ = eval_setup(config_path, test_mode="val")
    model = pipeline.model
    model.eval()
    model.step = data.step+1
    for key, value in values.items():
        if not torch.equal(model.gauss_params[key].detach().cpu(), torch.as_tensor(value)):
            raise ValueError("Reloaded inference checkpoint differs from the exported PLY")
    with torch.no_grad():
        error = max(float((model.get_outputs(data.camera(i))["rgb"]-rgb).abs().max())
                    for i, rgb in zip(indices, expected))
    if error > 1e-5:
        raise ValueError(f"Standard-loader inference render differs from PLY parameters: {error}")
    return error


def _discover(strategy, data, output, cfg):
    if strategy == "periodic":
        from gamesplat.ns.plane_prior import discover_planar_repeats
        from gamesplat.periodic_textures import discover_cached_materials

        cache = output.parent/"atlases"
        discover_planar_repeats(cache, data=data, frames=cfg.atlas_frames,
                                maximum_planes=cfg.maximum_planes, atlas_size=cfg.atlas_size,
                                build_atlases_only=True)
        return discover_cached_materials(cache, output, phase_steps=cfg.period_phase_steps,
                                        period_tolerance=cfg.period_tolerance,
                                        maximum_receivers=max(1, cfg.maximum_matches//2))
    if strategy == "quads":
        from gamesplat.ns.quad_prior import discover_quad_instances

        return discover_quad_instances(output, data=data, frames=cfg.discovery_frames,
                                       maximum_records=cfg.maximum_matches,
                                       minimum_correlation=cfg.minimum_correlation)
    if strategy == "planes":
        from gamesplat.ns.plane_prior import discover_planar_repeats

        return discover_planar_repeats(output, data=data, frames=cfg.atlas_frames,
                                      maximum_records=cfg.maximum_matches, maximum_planes=cfg.maximum_planes,
                                      atlas_size=cfg.atlas_size)
    from gamesplat.ns.surface_refine import run_surface_pilot

    return run_surface_pilot(data.config_path, data.dataset_path, output, data=data,
                             discovery_only=True, discovery_frames=cfg.discovery_frames,
                             patch_size=cfg.patch_size, maximum_pairs=min(cfg.maximum_matches, 24),
                             minimum_detail_correlation=.65)


def refine_texture(run_dir, output, cfg):
    """Prepare automatic evidence once and fit the explicitly selected regimes."""
    data = PriorScene(run_dir=run_dir)
    original = {key: value.detach().clone() for key, value in data.model.gauss_params.items()}
    checkpoint_hash = file_sha256(data.checkpoint_path)
    baseline = output/"baseline.ply"
    export_ply(data.model, baseline, filter_opacity=False)
    baseline_values = read_gaussian_ply(baseline)
    if any(not np.array_equal(baseline_values[k], v.cpu().numpy()) for k, v in original.items()):
        raise ValueError("Baseline PLY export changed the source Gaussian representation")
    provenance = {"dataset": str(data.dataset_path.resolve()), "source_config": str(data.config_path),
                  "source_checkpoint": str(data.checkpoint_path), "source_checkpoint_sha256": checkpoint_hash,
                  "source_step": data.step, "baseline_ply": str(baseline),
                  "transforms_sha256": file_sha256(data.dataset_path/"transforms.json"),
                  "scope": "one strongest eligible repeated-patch pair; training images only",
                  "test_views_evaluated": False}
    strategies = ("periodic", "quads", "planes", "features") if cfg.discovery == "auto" else (cfg.discovery,)
    attempts = []
    for strategy in strategies:
        # Ownership audits and every fit start from the unchanged source model.
        data.model.gauss_params = torch.nn.ParameterDict(
            {k: torch.nn.Parameter(v.clone(), requires_grad=False) for k, v in original.items()})
        root = output/strategy
        try:
            result = _discover(strategy, data, root/"discovery", cfg)
        except NoTextureCandidates as exc:
            attempts.append({"strategy": strategy, "verified_matches": 0, "reason": str(exc)})
            continue
        records = json.loads((root/"discovery"/"surface_matches.json").read_text())["verified"]
        attempt = {"strategy": strategy, "discovery": result, "verified_matches": len(records)}
        attempts.append(attempt)
        if not records:
            attempt["reason"] = "no geometrically verified image matches"
            continue
        audit_path, ownership_path = root/"observations", root/"ownership"
        audit_observations(audit_path, data=data, size=cfg.chart_size,
                           reference_path=root/"discovery", local_depth_tolerance=cfg.local_depth_tolerance)
        with np.load(audit_path/"observations.npz") as observations:
            candidates, _ = build_prior_candidates(observations, whole_chart=True, fuse_views=True)
        if not candidates:
            attempt["reason"] = "no whole-chart matches with a global donor sampling advantage"
            continue
        audit_primitive_kwargs = {"audit": "observations", "audit_path": audit_path,
                                  "data": data, "maximum_views": cfg.ownership_views}
        from gamesplat.ns.texture_ownership import audit_primitive_ownership

        audit_primitive_ownership(ownership_path, **audit_primitive_kwargs)
        methods = [cfg.method, *cfg.compare_methods]
        try:
            fitted = run_shared_template(root/"fit", audit="observations", data=data,
                        audit_path=audit_path, ownership_path=ownership_path, native=False,
                        methods=methods, settings=cfg)
        except NoTextureCandidates as exc:
            attempt["reason"] = str(exc)
            continue
        for method in methods:
            shutil.copyfile(root/"fit"/f"{method}.ply", output/f"{method}.ply")
        shutil.copyfile(output/f"{cfg.method}.ply", output/"splat.ply")
        values = read_gaussian_ply(output/"splat.ply")
        data.model.gauss_params = torch.nn.ParameterDict({
            k: torch.nn.Parameter(torch.as_tensor(v, device=data.device), requires_grad=False)
            for k, v in values.items()})
        config_path, checkpoint_path = write_inference_checkpoint(data, values, output)
        reload_error = verify_inference_export(data, config_path, values)
        if file_sha256(data.checkpoint_path) != checkpoint_hash:
            raise RuntimeError("Source checkpoint changed during refinement")
        write_json(output/"preparation.json", {**provenance, "attempts": attempts})
        return {**provenance, "status": "complete", "ply_path": str(output/"splat.ply"),
                "config_path": str(config_path), "checkpoint_path": str(checkpoint_path),
                "ply_sha256": file_sha256(output/"splat.ply"), "reload_max_rgb_error": reload_error,
                "methods": methods, "fits": fitted["results"], "fit_path": str(root/"fit"), "attempts": attempts}
    reason = "; ".join(f"{a['strategy']}: {a['reason']}" for a in attempts)
    if cfg.on_no_match == "error":
        raise NoTextureCandidates(reason)
    shutil.copyfile(baseline, output/"splat.ply")
    return {**provenance, "status": "skipped", "reason": reason, "attempts": attempts,
            "ply_path": str(output/"splat.ply"), "config_path": str(data.config_path),
            "ply_sha256": file_sha256(output/"splat.ply"), "baseline_unchanged": True}
