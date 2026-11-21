"""Observation-quality audit and confidence-weighted repeated-texture priors."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

from gamesplat.io import save_image, write_json
from gamesplat.texture import resolve_manifest_path
from gamesplat.texture_prior import (
    build_prior_candidates,
    pixel_intersect,
    pixel_project,
    pixel_visible,
    plane_depth_allowance,
    sample_at,
)

def artifact_scene(report):
    if not isinstance(report.get("scene"), str) or not isinstance(report.get("source_run"), str):
        raise ValueError("Artifact requires scene and source_run")
    return report["scene"], report["source_run"]


class PriorScene:
    def __init__(self, scene=None, source_run=None, evaluation_split="val", *, run_dir=None):
        from nerfstudio.utils.eval_utils import eval_setup

        if evaluation_split not in ("val", "test"):
            raise ValueError("Evaluation split must be validation or final test")
        explicit = run_dir is not None
        if explicit:
            run_dir = Path(run_dir).resolve()
        else:
            if not isinstance(scene, str) or not isinstance(source_run, str):
                raise ValueError("PriorScene requires run_dir or both scene and source_run")
            run_dir = Path("/data")/"runs"/scene/source_run
        manifest = json.loads((run_dir/"run.json").read_text())
        if manifest["status"] != "complete":
            raise ValueError("Source reconstruction is incomplete")
        if explicit and not manifest.get("dataset"):
            raise ValueError("The completed source run manifest must record its dataset path")
        config_path = resolve_manifest_path(run_dir, manifest["config_path"])
        if "dataset" not in manifest:
            raise ValueError("The completed source run manifest must record its dataset path")
        dataset = resolve_manifest_path(run_dir, manifest["dataset"])
        if explicit:
            scene, source_run = dataset.name, run_dir.name

        def update(config):
            config.pipeline.datamanager.data = dataset
            config.pipeline.datamanager.dataparser.data = dataset
            # eval_setup derives load_dir from get_checkpoint_dir after this callback.
            config.relative_model_dir = (config_path.parent/"nerfstudio_models").resolve()
            return config

        config, pipeline, checkpoint_path, step = eval_setup(
            config_path, test_mode=evaluation_split, update_config_callback=update)
        self.pipeline, self.manager, self.model = pipeline, pipeline.datamanager, pipeline.model
        self.model.eval()
        self.model.step = step+1
        self.train = self.manager.cached_train
        self.device = self.model.device
        self.scene = scene
        self.source_run = source_run
        self.run_dir, self.dataset_path = run_dir, dataset
        self.config, self.checkpoint_path, self.step = config, checkpoint_path, step
        self.evaluation_split = evaluation_split
        self.config_path = config_path
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def camera(self, index, split="train", scale=1):
        dataset = self.manager.train_dataset if split == "train" else self.manager.eval_dataset
        camera = dataset.cameras[index:index+1].to(self.device)
        if split == "train" and self.model.camera_optimizer.config.mode != "off":
            camera.metadata = {"cam_idx": int(index)}
            camera.camera_to_worlds = self.model.camera_optimizer.apply_to_camera(camera).detach()
        if scale != 1:
            camera.rescale_output_resolution(scale)
        return camera

    def calibration(self, index, split="train"):
        camera = self.camera(index, split)
        k = np.array([float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy)])
        return k, camera.camera_to_worlds[0].detach().cpu().numpy()

    def batch(self, index, split="train"):
        cached = self.train if split == "train" else self.manager.cached_eval
        batch = cached[index]
        image = batch["image"].to(self.device)
        image = image.float()/255 if image.dtype == torch.uint8 else image.float()
        if image.ndim != 3 or image.shape[-1] < 3:
            raise ValueError("Texture refinement requires RGB or RGBA training images")
        image = image[..., :3]
        valid = batch.get("mask")
        valid = torch.ones_like(image[..., :1]) if valid is None else valid.to(self.device).float()
        if valid.ndim == 2:
            valid = valid[..., None]
        return image, valid


def canonical_world(scene, record, size):
    """Interpolate the donor and receiver quadrilaterals into texture charts."""
    if "world_quads" not in record:
        raise ValueError("Periodic-material discovery must provide world quadrilaterals")
    u = np.linspace(0, 1, size, dtype=np.float32)
    y, x = np.meshgrid(u, u, indexing="ij")
    weights = np.stack([(1-x)*(1-y), x*(1-y), x*y, (1-x)*y], -1)
    return np.asarray([np.einsum("hwi,ij->hwj", weights, np.asarray(c, np.float32))
                       for c in record["world_quads"]])


def sampling_scale(xy):
    """Smallest local screen-space singular value per canonical chart sample."""
    dx = xy[1:-1, 2:]-xy[1:-1, :-2]
    dy = xy[2:, 1:-1]-xy[:-2, 1:-1]
    matrices = np.stack([dx/2, dy/2], -1)
    return np.linalg.svd(matrices, compute_uv=False)[..., -1]


def audit_observations(output, scene=None, source_run=None, reference=None, size=128,
                       reference_path=None, local_depth_tolerance=None, data=None, *, return_observations=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    data = data if data is not None else PriorScene(scene, source_run)
    scene, source_run = data.scene, data.source_run
    if reference_path is None and reference is None:
        raise ValueError("audit_observations requires reference_path or reference")
    reference_dir = Path(reference_path) if reference_path else Path("/data/material_pilots")/scene/reference
    records = json.loads((reference_dir/"surface_matches.json").read_text())["verified"]
    world = np.asarray([canonical_world(data, record, size) for record in records])
    n, p = len(data.train), len(records)
    images = np.zeros((n, p, 2, size, size, 3), np.float32)
    renders = np.zeros_like(images)
    valid_samples = np.zeros((n, p, 2, size, size), bool)
    scales = np.zeros((n, p, 2), np.float32)
    coverage = np.zeros_like(scales)
    normal_errors = np.zeros((n, p, 2, size, size), np.float32)
    planes, extents = [], []
    for pair in world:
        local_planes, local_extents = [], []
        for grid in pair:
            normal = np.cross(grid[1, 0]-grid[0, 0], grid[0, 1]-grid[0, 0])
            normal /= np.linalg.norm(normal)
            local_planes.append({"normal": normal, "center": grid.mean((0, 1))})
            local_extents.append(max(np.linalg.norm(grid[0, -1]-grid[0, 0]),
                                     np.linalg.norm(grid[-1, 0]-grid[0, 0])))
        planes.append(local_planes); extents.append(local_extents)
    base_support = np.ones((p, size, size), bool)
    for pair, record in enumerate(records):
        if record.get("support_file"):
            mask = cv2.imread(str(reference_dir/record["support_file"]), 0)
            if mask is None:
                raise ValueError("Missing independently verified support mask")
            base_support[pair] = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0
    intrinsics, poses = [], []
    for index in range(n):
        image, valid = data.batch(index)
        k, pose = data.calibration(index)
        with torch.no_grad():
            rendered = data.model.get_outputs(data.camera(index))
        view = {"depth": rendered["depth"][..., 0].cpu().numpy(),
                "alpha": rendered["accumulation"][..., 0].cpu().numpy(),
                "valid": valid[..., 0].cpu().numpy()}
        original, predicted = image.cpu().numpy(), rendered["rgb"].cpu().numpy()
        for pair in range(p):
            for side in range(2):
                plane = planes[pair][side]
                absolute = None if local_depth_tolerance is None else local_depth_tolerance*extents[pair][side]
                xy, visible = pixel_visible(world[pair, side], k, pose, view["depth"],
                                             view["alpha"], view["valid"], 0.05,
                                             absolute_tolerance=absolute, plane=plane)
                _, z = pixel_project(world[pair, side], k, pose)
                factor = abs((plane["center"]-pose[:3, 3])@plane["normal"])/np.maximum(abs(z), 1e-8)
                normal_errors[index, pair, side] = (sample_at(view["depth"], xy)-z)*factor
                visible &= base_support[pair]
                if visible.any():
                    images[index, pair, side] = sample_at(original, xy)
                    renders[index, pair, side] = sample_at(predicted, xy)
                valid_samples[index, pair, side] = visible
                coverage[index, pair, side] = visible.sum()/max(base_support[pair].sum(), 1)
                s = sampling_scale(xy)
                support = visible[1:-1, 1:-1]
                if support.sum() >= 128:
                    scales[index, pair, side] = float(np.quantile(s[support], 0.25))
        intrinsics.append(k); poses.append(pose)
        if index % 12 == 0:
            print(f"Observation audit {index}/{n}", flush=True)
    rows = []
    for pair, record in enumerate(records):
        row = {"pair": pair, "reference_train_index": record["train_index"], "sides": []}
        best = []
        for side, label in enumerate(("donor", "receiver")):
            score = np.where(coverage[:, pair, side] >= .5, scales[:, pair, side], 0)
            order = np.argsort(score)[::-1]
            best.append(float(score[order[0]]))
            row["sides"].append({"side": label, "best_view": int(order[0]),
                                 "best_pixels_per_chart_sample": best[-1],
                                 "top_views": order[:6].tolist(),
                                 "visible_views": int((coverage[:, pair, side] >= .5).sum())})
            for j, index in enumerate(order[:3]):
                save_image(output/f"pair-{pair:02d}-{label}-{j}.png",
                           cv2.cvtColor((images[index, pair, side]*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        row["global_donor_resolution_advantage"] = best[0]/max(best[1], 1e-8)
        rows.append(row)
    observations = dict(images=images, renders=renders, visible=valid_samples, scales=scales,
                        coverage=coverage, world=world, base_support=base_support, normal_errors=normal_errors,
                        intrinsics=np.asarray(intrinsics), poses=np.asarray(poses))
    # NPZ members are ordinary NPY arrays. Level 1 keeps sparse arrays compact
    # while shortening the CPU-only part of the audit on the GPU worker.
    with ZipFile(output/"observations.npz", "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in observations.items():
            with archive.open(f"{key}.npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, value, allow_pickle=False)
    write_json(output/"audit.json", {"scene": scene, "source_run": source_run,
               "reference": str(reference_dir), "training_views": n, "chart_size": size, "pairs": rows,
               "local_depth_tolerance": local_depth_tolerance,
               "protocol": "Training images only; validation/test RGB not read by audit."})
    if return_observations:
        return observations
    return {"output": str(output), "training_views": n, "pairs": rows}


def crop_camera(data, index, world, scale=1.0, padding=8, split="train"):
    camera = data.camera(index, split)
    k, pose = data.calibration(index, split)
    xy, z = pixel_project(world, k, pose)
    if (z <= 0).any():
        return None
    width, height = int(camera.width), int(camera.height)
    lo = np.floor(xy.reshape(-1, 2).min(0)-padding).astype(int).clip(0, [width-1, height-1])
    hi = np.ceil(xy.reshape(-1, 2).max(0)+padding+1).astype(int).clip(1, [width, height])
    x0, y0 = lo.tolist(); x1, y1 = hi.tolist()
    if x1-x0 < 2 or y1-y0 < 2:
        return None
    camera.fx = camera.fx*scale; camera.fy = camera.fy*scale
    camera.cx = (camera.cx-x0)*scale; camera.cy = (camera.cy-y0)*scale
    camera.width = torch.full_like(camera.width, max(2, round((x1-x0)*scale)))
    camera.height = torch.full_like(camera.height, max(2, round((y1-y0)*scale)))
    new_k = np.array([float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy)])
    projected, _ = pixel_project(world, new_k, pose)
    grid = (projected+.5)/np.array([int(camera.width), int(camera.height)])*2-1
    return camera, torch.as_tensor(grid, device=data.device, dtype=torch.float32)[None], (x0, y0, x1, y1)
