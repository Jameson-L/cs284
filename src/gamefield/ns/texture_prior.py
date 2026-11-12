"""Observation-quality audit and confidence-weighted repeated-texture priors."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamefield.io import save_image, write_json
from gamefield.metrics import image_metrics, masked_mean
from gamefield.material_losses import transfer_samples
from gamefield.ns.material_refine import export_ply
from gamefield.surface_materials import SurfaceParameters
from gamefield.texture import resolve_manifest_path
from gamefield.texture_prior import (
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
        valid = batch.get("mask")
        valid = torch.ones_like(image[..., :1]) if valid is None else valid.to(self.device).float()
        if valid.ndim == 2:
            valid = valid[..., None]
        return image, valid


def canonical_world(scene, record, size):
    """A shared chart from the image homography; two distinct physical patches."""
    if "world_quads" in record:
        from gamefield.ns.quad_prior import world_grid

        return np.asarray([world_grid(np.asarray(c), size) for c in record["world_quads"]])
    index = record["train_index"]
    image, valid = scene.batch(index)
    sample = transfer_samples(image, [record["pair"]], valid)[0]
    x, y, width, _ = record["pair"]["source_box"]
    yy, xx = np.meshgrid(np.linspace(y, y+width-1, size),
                         np.linspace(x, x+width-1, size), indexing="ij")
    source = np.stack([xx, yy], -1).astype(np.float32)
    mapped = cv2.perspectiveTransform(source.reshape(1, -1, 2),
                                     np.asarray(record["pair"]["homography"])).reshape(size, size, 2)
    pixels = (mapped, source) if sample["reverse"] else (source, mapped)
    k, pose = scene.calibration(index)
    planes = [{key: np.asarray(value) if key in ("center", "normal") else value
               for key, value in plane.items()} for plane in record["planes"]]
    world = [pixel_intersect(xy, k, pose, plane)[0] for xy, plane in zip(pixels, planes)]
    return np.asarray(world, np.float32)


def sampling_scale(xy):
    """Smallest local screen-space singular value per canonical chart sample."""
    dx = xy[1:-1, 2:]-xy[1:-1, :-2]
    dy = xy[2:, 1:-1]-xy[:-2, 1:-1]
    matrices = np.stack([dx/2, dy/2], -1)
    return np.linalg.svd(matrices, compute_uv=False)[..., -1]


def audit_observations(output, scene=None, source_run=None, reference=None, size=128,
                       reference_path=None, local_depth_tolerance=None, data=None):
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
    np.savez_compressed(output/"observations.npz", images=images, renders=renders,
                        visible=valid_samples, scales=scales, coverage=coverage, world=world,
                        base_support=base_support,
                        normal_errors=normal_errors,
                        intrinsics=np.asarray(intrinsics), poses=np.asarray(poses))
    write_json(output/"audit.json", {"scene": scene, "source_run": source_run,
               "reference": str(reference_dir), "training_views": n, "chart_size": size, "pairs": rows,
               "local_depth_tolerance": local_depth_tolerance,
               "protocol": "Training images only; validation/test RGB not read by audit."})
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


def sample_render(image, grid):
    return torch.nn.functional.grid_sample(image.permute(2, 0, 1)[None], grid,
                                           align_corners=False, mode="bilinear")[0].permute(1, 2, 0)


def refine_prior(output, audit, run_dir, iterations=600,
                 weights=(0.0, 0.1, 0.5, 2.0), maximum_gaussians=4096,
                 normalize_spectrum=False, target_modes=None, detrend=False, maximum_tiles=1,
                 split_children=False, alpha_lr=.002, plane_basis=False, maximum_charts=None,
                 maximum_per_plane=None, local_depth_tolerance=None, fuse_views=False,
                 tangent_geometry=False, donor_layout=False, color_fallback=True,
                 alignment_mode="translation", whole_chart=False, require_donor_consensus=False,
                 minimum_donor_correlation=.85, weight_donor_coherence=False,
                 confidence_mode="visibility"):
    """Matched color refinement with locally balanced data and spectral prior."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= iterations <= 2000 or len(weights) > 6 or 0.0 not in weights:
        raise ValueError("Bounded experiment requires a no-sharing control")
    output.mkdir(parents=True)
    modes = ["repeat"]*len(weights) if target_modes is None else list(target_modes)
    if len(modes) != len(weights) or any(m not in ("repeat", "self", "scrambled") for m in modes):
        raise ValueError("Invalid prior-content ablation modes")
    observations = np.load(Path("/data/texture_prior")/audit/"observations.npz")
    candidates, diagnostics = build_prior_candidates(observations, maximum_tiles=maximum_tiles,
                        fuse_views=fuse_views, alignment_mode=alignment_mode, whole_chart=whole_chart,
                        require_donor_consensus=require_donor_consensus,
                        minimum_donor_correlation=minimum_donor_correlation,
                        weight_donor_coherence=weight_donor_coherence, confidence_mode=confidence_mode)
    audit_manifest = json.loads((Path("/data/texture_prior")/audit/"audit.json").read_text())
    records = json.loads((Path(audit_manifest["reference"])/"surface_matches.json").read_text())["verified"]
    for c in candidates:
        c["metadata"]["source_plane"] = records[c["metadata"]["pair"]].get("proposal", {}).get("plane")
    if maximum_charts is not None:
        # Training-defined quality ordering; avoid overlapping surface charts.
        ranked = sorted(candidates, key=lambda c: c["metadata"]["band_fraction"]*c["metadata"]["detail_std"], reverse=True)
        candidates = []
        for c in ranked:
            group = c["metadata"]["source_plane"]
            if (maximum_per_plane is not None and group is not None
                    and sum(d["metadata"]["source_plane"] == group for d in candidates) >= maximum_per_plane):
                continue
            world = c["world"]
            center = world.mean((0, 1))
            radius = np.linalg.norm(world-center, axis=-1).max()
            if any(np.linalg.norm(center-d["world"].mean((0, 1))) < .9*(radius+np.linalg.norm(d["world"]-d["world"].mean((0, 1)), axis=-1).max())
                   for d in candidates):
                continue
            candidates.append(c)
            if len(candidates) >= maximum_charts:
                break
    write_json(output/"candidates.json", diagnostics)
    if not candidates:
        raise ValueError("No globally weak, reliably registered texture candidates")
    data = PriorScene(run_dir=run_dir)
    model, device = data.model, data.device
    original = {k: v.detach().clone() for k, v in model.gauss_params.items()}
    means = original["means"].cpu().numpy()
    scales = original["scales"].exp().max(-1).values.cpu().numpy()
    alpha = original["opacities"].sigmoid().flatten().cpu().numpy()
    active_ids = set()
    parent_basis, parent_distance, parent_chart = {}, {}, {}
    native_batches, virtual_batches, plane_charts = [], [], []
    for j, candidate in enumerate(candidates):
        world = candidate["world"]
        normal = np.cross(world[1, 0]-world[0, 0], world[0, 1]-world[0, 0])
        normal /= np.linalg.norm(normal)
        candidate["plane"] = {"center": world.mean((0, 1)), "normal": normal}
        extent = max(np.linalg.norm(world[0, -1]-world[0, 0]), np.linalg.norm(world[-1, 0]-world[0, 0]))
        absolute_tolerance = extent*local_depth_tolerance if local_depth_tolerance is not None else None
        candidate["absolute_depth_tolerance"] = absolute_tolerance
        best = candidate["metadata"]["receiver_view"]
        if plane_basis:
            # Visibility and initial appearance come from the untouched baseline
            # and training camera only; donor content never initializes an arm.
            coordinate = np.linspace(-.08, 1.08, 72, dtype=np.float32)
            vv, uu = np.meshgrid(coordinate, coordinate, indexing="ij")
            grid_world = (world[0, 0]+uu[..., None]*(world[0, -1]-world[0, 0])
                          + vv[..., None]*(world[-1, 0]-world[0, 0]))
            _, valid_best = data.batch(best)
            k_best, pose_best = data.calibration(best)
            with torch.no_grad():
                base = model.get_outputs(data.camera(best))
            xy_best, visible_best = pixel_visible(grid_world, k_best, pose_best,
                        base["depth"][..., 0].cpu().numpy(), base["accumulation"][..., 0].cpu().numpy(),
                        valid_best[..., 0].cpu().numpy(), .03, absolute_tolerance, candidate["plane"])
            plane_charts.append({"grid": grid_world,
                                 "rgb": sample_at(base["rgb"].cpu().numpy(), xy_best),
                                 "support": visible_best})
        camera_info = crop_camera(data, best, world, padding=3)
        if camera_info is None:
            raise ValueError("Invalid receiving chart camera")
        _, _, bounds = camera_info
        size = max(bounds[2]-bounds[0], bounds[3]-bounds[1])
        virtual = crop_camera(data, best, world, scale=max(1., 96/max(size-6, 2)), padding=3)
        raw_target = candidate["target"]
        smooth = cv2.GaussianBlur(raw_target, (0, 0), 6)
        noise = np.random.default_rng(42+j).normal(size=raw_target.shape[:2])
        noise_spectrum = np.fft.fft2(noise)
        phase = noise_spectrum/np.maximum(np.abs(noise_spectrum), 1e-10)
        scrambled = smooth+np.fft.ifft2(np.fft.fft2(raw_target-smooth, axes=(0, 1))*phase[..., None],
                                         axes=(0, 1)).real
        target = {"repeat": torch.as_tensor(raw_target, device=device),
                  "self": torch.as_tensor(candidate["receiver"], device=device),
                  "scrambled": torch.as_tensor(scrambled, device=device, dtype=torch.float32)}
        band = torch.as_tensor(candidate["band"], device=device)
        window = torch.as_tensor(np.outer(np.hanning(64), np.hanning(64)), device=device,
                                 dtype=torch.float32)[..., None]
        window *= torch.as_tensor(candidate["canonical_support"], device=device)[..., None]
        virtual_batches.append((virtual[0], virtual[1], target, band, window))
        save_image(output/f"prior-{j:02d}.png",
                   cv2.cvtColor((candidate["target"].clip(0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        k, pose = data.calibration(best)
        xy, z = pixel_project(means, k, pose)
        lo = pixel_project(world, k, pose)[0].reshape(-1, 2).min(0)
        hi = pixel_project(world, k, pose)[0].reshape(-1, 2).max(0)
        radius = scales*k[0]/np.maximum(z, 1e-8)
        world_z = pixel_project(world, k, pose)[1]
        keep = ((z > .9*world_z.min()) & (z < 1.1*world_z.max()) & (alpha > .03)
                & (xy[:, 0] > lo[0]-2*radius) & (xy[:, 0] < hi[0]+2*radius)
                & (xy[:, 1] > lo[1]-2*radius) & (xy[:, 1] < hi[1]+2*radius)
                & (radius < .5*max(hi-lo)+4))
        ids = np.flatnonzero(keep).tolist()
        candidate["receiver_gaussians"] = ids
        active_ids.update(ids)
        u = world[0, -1]-world[0, 0]; u /= np.linalg.norm(u)
        basis = np.stack([u, np.cross(normal, u)], -1)
        for identifier in ids:
            distance = abs((means[identifier]-candidate["plane"]["center"])@normal)/extent
            if distance < parent_distance.get(identifier, float("inf")):
                parent_distance[identifier] = distance
                parent_basis[identifier] = basis
                parent_chart[identifier] = j
        for index in candidate["views"]:
            crop = crop_camera(data, index, world)
            if crop is None:
                continue
            camera, _, (x0, y0, x1, y1) = crop
            image, valid = data.batch(index)
            image, valid = image[y0:y1, x0:x1], valid[y0:y1, x0:x1]
            roi = np.zeros((y1-y0, x1-x0), np.uint8)
            k_i, pose_i = data.calibration(index)
            points, _ = pixel_project(world, k_i, pose_i)
            contour = cv2.convexHull(points.reshape(-1, 2).astype(np.float32))
            cv2.fillConvexPoly(roi, np.round(contour-[x0, y0]).astype(np.int32), 1)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            _, expected_z = pixel_intersect(np.stack([xx, yy], -1), k_i, pose_i, candidate["plane"])
            with torch.no_grad():
                rendered = model.get_outputs(camera)
            depth = rendered["depth"][..., 0].cpu().numpy()
            accumulation = rendered["accumulation"][..., 0].cpu().numpy()
            allowed = .05*expected_z
            if absolute_tolerance is not None:
                allowed = np.minimum(allowed, plane_depth_allowance(expected_z, pose_i, candidate["plane"], absolute_tolerance))
            roi &= ((expected_z > 0) & (np.abs(depth-expected_z) < allowed)
                    & (accumulation > .85)).astype(np.uint8)
            roi = torch.as_tensor(roi[..., None], device=device).float()*valid
            if float(roi.sum()) >= 16:
                native_batches.append((index, j, image, valid, roi, (x0, y0, x1, y1)))
    selected = sorted(active_ids)[:maximum_gaussians]
    if not selected or not native_batches:
        raise ValueError("No receiving Gaussian basis or reliable observations")
    active = torch.as_tensor(selected, device=device)
    dummy = torch.zeros(len(active), 3, 2, device=device)
    geometry_mask = None
    if tangent_geometry:
        if split_children or plane_basis or donor_layout:
            raise ValueError("Tangent refinement retains the original Gaussian basis")
        geometry_mask = torch.as_tensor([parent_distance[i] < .1 for i in selected], device=device)
        dummy = torch.as_tensor(np.asarray([parent_basis[i] for i in selected]), device=device, dtype=torch.float32)
        dummy = dummy*geometry_mask[:, None, None]
    print(f"Spectral prior: {len(candidates)} charts, {len(selected)} Gaussians, "
          f"{len(native_batches)} observed chart views", flush=True)
    np.savez_compressed(output/"receiving_charts.npz", world=np.asarray([c["world"] for c in candidates]))

    # Frozen masks from training-defined chart support and the untouched baseline.
    eval_rois = []
    for index in range(len(data.manager.eval_dataset)):
        image, valid = data.batch(index, "val")
        k, pose = data.calibration(index, "val")
        with torch.no_grad():
            baseline = model.get_outputs(data.camera(index, "val"))
        depth = baseline["depth"][..., 0].cpu().numpy()
        accumulation = baseline["accumulation"][..., 0].cpu().numpy()
        mask = np.zeros(image.shape[:2], np.uint8)
        yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]].astype(np.float32)
        for candidate in candidates:
            xy, visible = pixel_visible(candidate["world"], k, pose, depth, accumulation,
                                         valid[..., 0].cpu().numpy(),
                                         absolute_tolerance=candidate["absolute_depth_tolerance"], plane=candidate["plane"])
            if visible.mean() < .3:
                continue
            local = np.zeros_like(mask)
            hull = cv2.convexHull(xy[visible].astype(np.float32))
            cv2.fillConvexPoly(local, np.round(hull).astype(np.int32), 1)
            _, z = pixel_intersect(np.stack([xx, yy], -1), k, pose, candidate["plane"])
            allowed = .05*z
            if candidate["absolute_depth_tolerance"] is not None:
                allowed = np.minimum(allowed, plane_depth_allowance(z, pose, candidate["plane"], candidate["absolute_depth_tolerance"]))
            local &= ((z > 0) & (np.abs(depth-z) < allowed) & (accumulation > .85)).astype(np.uint8)
            mask |= local
        roi = torch.as_tensor(mask[..., None], device=device).float()*valid
        eval_rois.append(roi)
        save_image(output/f"roi-{index:03d}.png", mask*255)

    def evaluate(label):
        rows = []
        with torch.no_grad():
            for index, roi in enumerate(eval_rois):
                image, valid = data.batch(index, "val")
                rgb = model.get_outputs(data.camera(index, "val"))["rgb"]
                row = {k: float(v) for k, v in image_metrics(rgb, image, valid).items()}
                row.update(index=index, roi_pixels=int(roi.sum()))
                if row["roi_pixels"] >= 32:
                    row["roi_mse"] = float(masked_mean((rgb-image).square(), roi))
                    row["roi_psnr"] = float(-10*torch.log10(torch.tensor(row["roi_mse"]).clamp_min(1e-10)))
                rows.append(row)
                if index < 4 or row["roi_pixels"] >= 32:
                    save_image(output/f"{label}-{index:03d}.png",
                               cv2.cvtColor((rgb.clamp(0, 1).cpu().numpy()*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        return rows

    baseline_metrics = evaluate("baseline")
    export_ply(model, output/"baseline.ply")
    working = original
    split_metrics = None
    layout_rows = None
    opacity_mask = None
    if donor_layout:
        if split_children or plane_basis or tangent_geometry:
            raise ValueError("Choose a single Gaussian basis construction")
        from gamefield.ns.donor_layout import build_donor_layout

        original_selected = set(selected)
        fallback_ids = [sorted(original_selected.intersection(c["receiver_gaussians"])) for c in candidates]
        working, active, selected, layout_rows = build_donor_layout(data, original, candidates,
                                   color_fallback=color_fallback, receiver_ids=fallback_ids)
        opacity_mask = active >= len(original["means"])-len(selected)
        dummy = torch.zeros(len(active), 3, 2, device=device)
        model.gauss_params = SurfaceParameters(working, active, dummy, geometry=False).to(device)
        split_metrics = evaluate("layout_initial")
    if split_children:
        from gamefield.texture_splats import split_texture_basis

        working, active = split_texture_basis(original, selected)
        dummy = torch.zeros(len(active), 3, 2, device=device)
        model.gauss_params = SurfaceParameters(working, active, dummy, geometry=False).to(device)
        split_metrics = evaluate("split_initial")
    if plane_basis:
        if split_children:
            raise ValueError("Choose only one matched basis construction")
        from gamefield.texture_splats import planar_texture_basis

        working, active, selected = planar_texture_basis(original, plane_charts)
        dummy = torch.zeros(len(active), 3, 2, device=device)
        model.gauss_params = SurfaceParameters(working, active, dummy, geometry=False).to(device)
        split_metrics = evaluate("plane_initial")
    rng = np.random.default_rng(42)
    schedule = []
    while len(schedule) < iterations:
        schedule.extend(rng.permutation(len(native_batches)).tolist())
    schedule = schedule[:iterations]
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    polynomial = np.stack([np.ones_like(x), x, y, x*x, y*y, x*y], -1).reshape(-1, 6)
    low_basis = torch.as_tensor(np.linalg.qr(polynomial)[0], device=device, dtype=torch.float32)
    results = {}
    for weight, mode in zip(weights, modes):
        label = (mode+"_" if target_modes is not None else "")+"weight_"+str(weight).replace(".", "p")
        if tangent_geometry:
            from gamefield.texture_splats import TangentTextureParameters

            parameters = TangentTextureParameters(working, active, dummy, geometry_mask).to(device)
        elif donor_layout and color_fallback:
            from gamefield.texture_splats import HybridTextureParameters

            parameters = HybridTextureParameters(working, active, opacity_mask).to(device)
        else:
            parameters = SurfaceParameters(working, active, dummy, geometry=False).to(device)
        model.gauss_params = parameters
        optimized = [{"params": [parameters.colors], "lr": .002}]
        if split_children or plane_basis or tangent_geometry or donor_layout:
            parameters.alpha.requires_grad_(True)
            optimized.append({"params": [parameters.alpha], "lr": float(alpha_lr)})
        if tangent_geometry:
            optimized.append({"params": [parameters.offset, parameters.log_size], "lr": .002})
        optimizer = torch.optim.Adam(optimized)
        trace = []
        for step, batch_id in enumerate(schedule):
            index, chart, image, valid, roi, bounds = native_batches[batch_id]
            x0, y0, x1, y1 = bounds
            optimizer.zero_grad(set_to_none=True)
            camera = data.camera(index)
            camera.cx = camera.cx-x0; camera.cy = camera.cy-y0
            camera.width = torch.full_like(camera.width, x1-x0)
            camera.height = torch.full_like(camera.height, y1-y0)
            rgb = model.get_outputs(camera)["rgb"]
            photo = masked_mean((rgb-image).square(), roi)
            context = masked_mean((rgb-image).square(), valid)
            virtual_camera, grid, targets, band, window = virtual_batches[chart]
            predicted = sample_render(model.get_outputs(virtual_camera)["rgb"], grid)
            difference = predicted-targets[mode]
            if detrend:
                flat = difference.reshape(-1, 3)
                difference = (flat-low_basis@(low_basis.T@flat)).reshape_as(difference)
            spectrum = torch.fft.fft2(difference*window, dim=(0, 1), norm="ortho")
            prior = (spectrum.abs().square()*band[..., None]).mean()
            if normalize_spectrum:
                # Per supported frequency, with unit white-noise variance after
                # tapering. This is comparable to per-observed-pixel data MSE.
                prior = prior/(band.mean()*window.square().mean()).clamp_min(1e-6)
            loss = photo+.1*context+float(weight)*prior+.001*parameters.colors.square().mean()
            if split_children or plane_basis or donor_layout:
                loss = loss+.00001*parameters.alpha.square().mean()
            if tangent_geometry:
                loss = loss+.001*parameters.regularization()
            loss.backward(); optimizer.step()
            if tangent_geometry:
                parameters.constrain()
            if step % 100 == 0 or step == iterations-1:
                row = {"step": step, "image_mse": float(photo.detach()),
                       "prior_mse": float(prior.detach())}
                trace.append(row); print(f"{label}: {row}", flush=True)
        metrics = evaluate(label)
        export_ply(model, output/f"{label}.ply")
        np.save(output/f"{label}-dc.npy", model.features_dc.detach().cpu().numpy())
        if split_children or plane_basis or tangent_geometry or donor_layout:
            np.savez_compressed(output/f"{label}-parameters.npz",
                                **{k: v.detach().cpu().numpy() for k, v in model.gauss_params.items()})
        results[label] = {"weight": float(weight), "target_mode": mode, "metrics": metrics, "trace": trace}
    report = {"audit": audit, "iterations": iterations, "weights": list(weights),
              "normalize_spectrum": normalize_spectrum,
              "target_modes": modes, "detrend": detrend,
              "maximum_tiles": maximum_tiles,
              "split_children": split_children, "split_initial_metrics": split_metrics,
              "alpha_lr": alpha_lr,
              "plane_basis": plane_basis, "maximum_charts": maximum_charts,
              "maximum_per_plane": maximum_per_plane, "local_depth_tolerance": local_depth_tolerance,
              "candidate_options": {"fuse_views": fuse_views, "alignment_mode": alignment_mode,
                                    "whole_chart": whole_chart, "require_donor_consensus": require_donor_consensus,
                                    "minimum_donor_correlation": minimum_donor_correlation,
                                    "weight_donor_coherence": weight_donor_coherence,
                                    "confidence_mode": confidence_mode},
              "tangent_geometry": tangent_geometry,
              "donor_layout": donor_layout, "layout_transfer": layout_rows,
              "color_fallback": color_fallback if donor_layout else None,
              "fallback_color_gaussians": int((~opacity_mask).sum()) if opacity_mask is not None else None,
              "geometry_active_gaussians": int(geometry_mask.sum()) if geometry_mask is not None else None,
              "parent_charts": [parent_chart[i] for i in selected] if tangent_geometry else None,
              "selected_gaussians": selected, "gaussian_count": int(model.num_points),
              "candidates": [c["metadata"] for c in candidates],
              "native_chart_views": len(native_batches), "training_schedule": schedule,
              "baseline_metrics": baseline_metrics, "results": results,
              "test_views_read": False, "geometry": "matched repeated donor layout; receiver-only initial color" if donor_layout else ("bounded tangent refinement of original Gaussians" if tangent_geometry else ("fixed matched planar basis" if plane_basis else ("fixed matched nine-child basis" if split_children else "fixed original checkpoint; no splitting"))),
              "loss": "local MSE + .1 context MSE + weighted unresolved spectral error + .001 DC anchor"}
    write_json(output/"prior_report.json", report)
    summary = {}
    for name, rows in [("baseline", baseline_metrics)]+[(k, v["metrics"]) for k, v in results.items()]:
        roi = [r["roi_psnr"] for r in rows if "roi_psnr" in r]
        summary[name] = {"psnr": float(np.mean([r["masked_psnr"] for r in rows])),
                         "roi_psnr": float(np.mean(roi)) if roi else None}
    return {"output": str(output), "summary": summary}
