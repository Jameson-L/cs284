"""Dataset-independent repeated-texture stage for completed Gaussian runs."""

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

from gamesplat.color_transfer import rank_color_donors
from gamesplat.config import REPEAT_METHODS
from gamesplat.gaussian_ply import export_gaussian_ply, read_gaussian_ply
from gamesplat.io import write_json
from gamesplat.ns.shared_template import run_shared_template
from gamesplat.ns.texture_prior import PriorScene, audit_observations
from gamesplat.pipeline import dataset_sha256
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


def discover_repeated_material(data, output, cfg):
    """Build rectified dominant-plane atlases and certify periodic repetitions."""
    from gamesplat.ns.plane_prior import discover_planar_repeats
    from gamesplat.periodic_textures import discover_cached_materials

    atlas_root = output.parent / "atlases"
    discover_planar_repeats(
        atlas_root, data=data, frames=cfg.atlas_frames, maximum_planes=cfg.maximum_planes,
        atlas_size=cfg.atlas_size, build_atlases_only=True, record_render=cfg.proposal_priority != "similarity",
    )
    return discover_cached_materials(
        atlas_root, output, phase_steps=cfg.period_phase_steps, period_tolerance=cfg.period_tolerance,
        maximum_proposals=cfg.maximum_matches,
        proposal_neighbors=cfg.proposal_neighbors, maximum_rotation=cfg.maximum_instance_rotation,
        proposal_priority=cfg.proposal_priority,
    )


def refine_texture(run_dir, output, cfg, *, evidence_from=None):
    """Prepare automatic evidence once and fit the explicitly selected regimes."""
    if cfg.method in REPEAT_METHODS:
        if evidence_from is not None:
            raise ValueError("3D repeat methods discover evidence from the current training images")
        from gamesplat.ns.rgb_repeat import refine_rgb_texture

        return refine_rgb_texture(run_dir, output, cfg)
    data = PriorScene(run_dir=run_dir)
    original = {key: value.detach().clone() for key, value in data.model.gauss_params.items()}
    checkpoint_hash = file_sha256(data.checkpoint_path)
    baseline = output/"baseline.ply"
    export_gaussian_ply(data.model, baseline, filter_opacity=False)
    baseline_values = read_gaussian_ply(baseline)
    if any(not np.array_equal(baseline_values[k], v.cpu().numpy()) for k, v in original.items()):
        raise ValueError("Baseline PLY export changed the source Gaussian representation")
    provenance = {"dataset": str(data.dataset_path.resolve()), "source_config": str(data.config_path),
                  "source_checkpoint": str(data.checkpoint_path), "source_checkpoint_sha256": checkpoint_hash,
                  "source_step": data.step, "baseline_ply": str(baseline),
                  "dataset_sha256": dataset_sha256(data.dataset_path),
                  "scope": "one strongest eligible repeated-patch pair; training images only",
                  "test_views_evaluated": False}
    data.model.gauss_params = torch.nn.ParameterDict(
        {key: torch.nn.Parameter(value.clone(), requires_grad=False) for key, value in original.items()}
    )
    root = output / "periodic"
    evidence_root = root
    reuse_ownership = False
    if evidence_from is None:
        attempt = {"discovery": discover_repeated_material(data, root / "discovery", cfg)}
    else:
        previous = json.loads((evidence_from / "report.json").read_text())
        if (previous["status"] != "complete"
                or previous["source_checkpoint_sha256"] != checkpoint_hash
                or previous["dataset_sha256"] != provenance["dataset_sha256"]):
            raise ValueError("Saved texture evidence requires the same checkpoint and dataset")
        root.mkdir()
        cached_run = Path(previous.get("attempt", {}).get("evidence_from", str(evidence_from)))
        if cfg.layout_fit_screen and (cached_run / "ownership" / "ownership.npz").is_file():
            if previous["configuration"].get("local_depth_tolerance") != cfg.local_depth_tolerance:
                raise ValueError("Saved layout evidence uses a different depth tolerance")
            evidence_root = cached_run
            reuse_ownership = True
            attempt = {"evidence_from": str(cached_run)}
        else:
            settings = ("maximum_matches", "proposal_neighbors", "atlas_frames", "maximum_planes", "atlas_size",
                        "period_phase_steps", "period_tolerance", "chart_size", "local_depth_tolerance",
                        "maximum_instance_rotation", "proposal_priority")
            if any(previous["configuration"].get(key) != getattr(cfg, key) for key in settings):
                raise ValueError("Saved texture evidence uses different discovery settings")
            evidence_root = cached_run / "periodic"
            attempt = {"discovery": previous["attempt"]["discovery"], "evidence_from": str(cached_run)}
    records = ([] if reuse_ownership else
               json.loads((evidence_root / "discovery" / "surface_matches.json").read_text())["verified"])
    if not reuse_ownership:
        attempt["verified_matches"] = len(records)
    if records or reuse_ownership:
        audit_path = evidence_root / "observations"
        ownership_path = (evidence_root if reuse_ownership else root) / "ownership"
        if evidence_from is None:
            observations = audit_observations(
                audit_path, data=data, size=cfg.chart_size, reference_path=root / "discovery",
                local_depth_tolerance=cfg.local_depth_tolerance, return_observations=True,
            )
        else:
            with np.load(audit_path / "observations.npz") as archive:
                observations = {key: archive[key] for key in ("images", "renders", "visible", "world",
                                                               "intrinsics", "poses", "base_support")}
        color_delta = cfg.method == "donor_projected_delta"
        candidates, diagnostics = build_prior_candidates(
            observations, whole_chart=True, fuse_views=not color_delta,
            confidence_mode="model_error" if color_delta else "visibility",
            detail_donor_ratio=cfg.detail_donor_ratio,
        )
        priority = None
        if color_delta:
            candidates, priority = rank_color_donors(observations, candidates)
        elif reuse_ownership:
            # Previously audited charts may have been registered using one
            # reference view when the multiview texture fit was unavailable.
            alternative, _ = build_prior_candidates(
                observations, whole_chart=True, confidence_mode="model_error",
                detail_donor_ratio=cfg.detail_donor_ratio,
            )
            candidates = [*alternative, *candidates]
        write_json(root / "candidates.json", diagnostics)
        print(f"Full-view audit accepted {len(candidates)} directed material candidates", flush=True)
        if candidates:
            from gamesplat.ns.texture_ownership import audit_primitive_ownership

            if not reuse_ownership:
                owned = audit_primitive_ownership(
                    ownership_path, audit="observations", audit_path=audit_path,
                    data=data, maximum_views=cfg.ownership_views,
                    detail_donor_ratio=cfg.detail_donor_ratio,
                    observations=observations, candidates=candidates,
                    maximum_candidates=cfg.ownership_candidates,
                    maximum_rotation=cfg.maximum_instance_rotation,
                    evidence_priority=priority,
                )
                attempt["ownership_candidates"] = len(owned["charts"])
            methods = [cfg.method, *cfg.compare_methods]
            try:
                fitted = run_shared_template(
                    root / "fit", data, audit_path, ownership_path, cfg, observations, candidates,
                )
            except NoTextureCandidates as exc:
                attempt["reason"] = str(exc)
            else:
                for method in methods:
                    shutil.copyfile(root / "fit" / f"{method}.ply", output / f"{method}.ply")
                shutil.copyfile(output / f"{cfg.method}.ply", output / "splat.ply")
                values = read_gaussian_ply(output / "splat.ply")
                data.model.gauss_params = torch.nn.ParameterDict({
                    key: torch.nn.Parameter(torch.as_tensor(value, device=data.device), requires_grad=False)
                    for key, value in values.items()
                })
                config_path, checkpoint_path = write_inference_checkpoint(data, values, output)
                reload_error = verify_inference_export(data, config_path, values)
                if file_sha256(data.checkpoint_path) != checkpoint_hash:
                    raise RuntimeError("Source checkpoint changed during refinement")
                write_json(output / "preparation.json", {**provenance, "attempt": attempt})
                return {**provenance, "status": "complete", "ply_path": str(output / "splat.ply"),
                        "config_path": str(config_path), "checkpoint_path": str(checkpoint_path),
                        "ply_sha256": file_sha256(output / "splat.ply"), "reload_max_rgb_error": reload_error,
                        "methods": methods, "fits": fitted["results"], "fit_path": str(root / "fit"),
                        "attempt": attempt}

        else:
            attempt["reason"] = "no whole-chart matches with a global donor sampling advantage"
    else:
        attempt["reason"] = "no geometrically verified image matches"
    reason = attempt["reason"]
    if cfg.on_no_match == "error":
        raise NoTextureCandidates(reason)
    shutil.copyfile(baseline, output/"splat.ply")
    return {**provenance, "status": "skipped", "reason": reason, "attempt": attempt,
            "ply_path": str(output/"splat.ply"), "config_path": str(data.config_path),
            "ply_sha256": file_sha256(output/"splat.ply"), "baseline_unchanged": True}
