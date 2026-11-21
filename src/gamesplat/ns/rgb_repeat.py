"""Run automatic 3D repeat transfer as a texture refinement method."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.gaussian_ply import export_gaussian_ply, read_gaussian_ply, write_gaussian_ply
from gamesplat.ns.continuation import continue_splatfacto
from gamesplat.ns.rgb_repeat_discovery import discover_rgb_repeats
from gamesplat.ns.rgb_repeat_fit import fit_rgb_repeats
from gamesplat.ns.texture_prior import PriorScene
from gamesplat.pipeline import dataset_sha256
from gamesplat.texture import NoTextureCandidates, file_sha256, resolve_manifest_path


def refine_rgb_texture(run_dir, output, cfg):
    from gamesplat.ns.texture_refine import verify_inference_export, write_inference_checkpoint

    cv2.setNumThreads(1)
    manifest = json.loads((run_dir / "run.json").read_text())
    dataset = resolve_manifest_path(run_dir, manifest["dataset"])
    source_config = resolve_manifest_path(run_dir, manifest["config_path"])
    checkpoints = source_config.parent / "nerfstudio_models"
    source = max(checkpoints.glob("step-*.ckpt"), default=None)
    if source is None:
        raise FileNotFoundError(f"No trainable Splatfacto checkpoint in {checkpoints}")
    dataset_hash = dataset_sha256(dataset)
    if "dataset_sha256" in manifest and dataset_hash != manifest["dataset_sha256"]:
        raise ValueError("The calibrated dataset changed after training")
    source_hash = file_sha256(source)
    fit_path = output / "repeats"
    fit_path.mkdir()
    seeded = cfg.method == "donor_initialization"
    parent = source
    parent_run = None
    if seeded and cfg.repeat_warmup_steps:
        parent_run = continue_splatfacto(
            dataset, manifest, source, output / "warmup", cfg.repeat_warmup_steps
        )
        parent = Path(parent_run["checkpoint_path"])
    plain = None
    if not seeded:
        plain = continue_splatfacto(
            dataset,
            manifest,
            parent,
            output / "ordinary_continuation",
            cfg.repeat_continuation_steps,
        )

    data = PriorScene(run_dir=run_dir)
    if file_sha256(data.checkpoint_path) != source_hash:
        raise ValueError("The reconstruction checkpoint changed during repeat refinement")
    source_step = data.step
    baseline = output / "baseline.ply"
    export_gaussian_ply(data.model, baseline, filter_opacity=False)
    starting_ply = Path(parent_run["ply_path"]) if parent_run is not None else baseline

    def load(path):
        return {
            key: torch.as_tensor(value, device=data.device)
            for key, value in read_gaussian_ply(path).items()
        }

    tracks, candidates = discover_rgb_repeats(data, cfg.repeat_maximum_frames)
    fit = {"coverage": [], "trials": [], "candidates": []}
    edited = None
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
        if parent_run is not None:
            data.model.gauss_params = torch.nn.ParameterDict(
                {
                    key: torch.nn.Parameter(value, requires_grad=False)
                    for key, value in load(starting_ply).items()
                }
            )
            data.model.step = parent_run["final_step"] + 1
        control = load(plain["ply_path"]) if plain is not None else None
        edited, selection, fit = fit_rgb_repeats(
            data, tracks, candidates, cfg.method, cfg.seed, continued=control
        )
        del control

    ply = output / "splat.ply"
    report = {
        "baseline_ply": str(baseline),
        "dataset": str(dataset),
        "dataset_sha256": dataset_hash,
        "source_step": source_step,
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": source_hash,
        "fit_path": str(fit_path),
        "repeat_fit": fit,
        "discovered_repeats": len(candidates),
        "ply_path": str(ply),
    }
    if edited is None:
        reason = "No repeat transfer improved reserved training views"
        if cfg.on_no_match == "error":
            raise NoTextureCandidates(reason)
        shutil.copyfile(baseline, ply)
        return {
            **report,
            "status": "skipped",
            "reason": reason,
            "config_path": str(source_config),
            "ply_sha256": file_sha256(ply),
            "baseline_unchanged": True,
        }

    worlds = [item["world"] for item in selection]
    cameras = [
        tracks["poses"][[batch["index"] for batch in (*item["train"], *item["reserved"])]]
        * [1, -1, -1, 1]
        for item in selection
    ]
    np.savez_compressed(
        fit_path / "receiving_landmarks.npz",
        world=np.concatenate(worlds),
        world_offsets=np.cumsum([len(world) for world in worlds])[:-1],
        cameras=np.concatenate(cameras),
        camera_offsets=np.cumsum([len(rows) for rows in cameras])[:-1],
        scene_span=np.linalg.norm(np.ptp(tracks["poses"][:, :, 3], axis=0)),
    )
    count = len(data.model.gauss_params["means"])
    report.update(
        added_splats=len(edited["means"]) - count,
        methods=[cfg.method],
        validation_baseline_ply=str(starting_ply),
    )
    if seeded:
        additions = {field: value[count:].detach().cpu() for field, value in edited.items()}
        del edited, selection, data
        torch.cuda.empty_cache()
        plain = continue_splatfacto(
            dataset,
            manifest,
            parent,
            output / "ordinary_continuation",
            cfg.repeat_continuation_steps,
        )
        transfer = continue_splatfacto(
            dataset,
            manifest,
            parent,
            output / "donor_continuation",
            cfg.repeat_continuation_steps,
            additions=additions,
        )
        shutil.copyfile(transfer["ply_path"], ply)
        config_path, checkpoint = transfer["config_path"], transfer["checkpoint_path"]
        report.update(warmup=parent_run, donor_continuation=transfer)
    else:
        values = {field: value.cpu().numpy() for field, value in edited.items()}
        write_gaussian_ply(ply, values)
        values = read_gaussian_ply(ply)
        data.model.gauss_params = torch.nn.ParameterDict(
            {
                key: torch.nn.Parameter(
                    torch.as_tensor(value, device=data.device), requires_grad=False
                )
                for key, value in values.items()
            }
        )
        config_path, checkpoint = write_inference_checkpoint(data, values, output)
        report["reload_max_rgb_error"] = verify_inference_export(data, config_path, values)
    if file_sha256(source) != source_hash:
        raise RuntimeError("The source checkpoint changed during repeat refinement")
    return {
        **report,
        "status": "complete",
        "config_path": str(config_path),
        "checkpoint_path": str(checkpoint),
        "ply_sha256": file_sha256(ply),
        "ordinary_continuation": plain,
    }
