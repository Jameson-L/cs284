"""Automatic plane-constrained repeated-texture pilot on an existing checkpoint."""

import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from gamefield.io import save_image, write_json
from gamefield.metrics import image_metrics, masked_mean
from gamefield.material_losses import repeat_transfer_loss, transfer_samples
from gamefield.materials import RepeatConfig, discover_repeats
from gamefield.ns.material_refine import export_ply
from gamefield.surface_materials import (
    SurfaceParameters,
    fit_plane,
    independent_repeat_check,
    intersect_plane,
    project,
    remap,
    sparse_patch_plane,
    split_on_planes,
    unproject,
    visible_samples,
)


def run_surface_pilot(config_path, dataset, output, iterations=400, discovery_frames=12,
                      maximum_parents=2048, repeat_weight=0.15, arms=None, reference=None,
                      discovery_only=False, patch_size=64, maximum_pairs=24,
                      minimum_detail_correlation=0.0, data=None):
    from nerfstudio.utils.eval_utils import eval_setup

    config_path, dataset, output = map(Path, (config_path, dataset, output))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite experiment: {output}")
    if not 1 <= iterations <= 1000 or not 1 <= maximum_parents <= 4096:
        raise ValueError("Invalid bounded pilot configuration")
    output.mkdir(parents=True)
    started = time.monotonic()
    reference = Path(reference) if reference is not None else None

    def update(config):
        config.pipeline.datamanager.data = dataset
        config.pipeline.datamanager.dataparser.data = dataset
        config.load_dir = config_path.parent / "nerfstudio_models"
        return config

    if data is None:
        _, pipeline, _, _ = eval_setup(config_path, test_mode="val", update_config_callback=update)
    else:
        pipeline = data.pipeline
    manager, model = pipeline.datamanager, pipeline.model
    model.eval()
    model.step = 30000
    cached_train = manager.cached_train
    cached_eval = [] if discovery_only else manager.cached_eval
    device = model.device
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    original = {k: v.detach().clone() for k, v in model.gauss_params.items()}
    seed_cloud = manager.train_dataparser_outputs.metadata.get("points3D_xyz")
    sparse_cloud = (seed_cloud.detach().cpu().numpy() if seed_cloud is not None
                    else np.empty((0, 3), np.float32))
    print(f"Existing sparse geometry: {len(sparse_cloud)} COLMAP points", flush=True)
    depth_tolerance = 0.05  # Expected-depth noise; independently checked RGB is still required.

    def camera_at(index, train=True, scale=1):
        cameras = manager.train_dataset.cameras if train else manager.eval_dataset.cameras
        camera = cameras[index:index+1].to(device)
        if train and model.camera_optimizer.config.mode != "off":
            camera.metadata = {"cam_idx": int(index)}
            camera.camera_to_worlds = model.camera_optimizer.apply_to_camera(camera).detach()
        if scale != 1:
            camera.rescale_output_resolution(scale)
        return camera

    def batch_at(index, train=True):
        batch = (cached_train if train else cached_eval)[index]
        image = batch["image"].to(device)
        image = image.float()/255 if image.dtype == torch.uint8 else image.float()
        valid = batch.get("mask")
        valid = torch.ones_like(image[..., :1]) if valid is None else valid.to(device).float()
        if valid.ndim == 2:
            valid = valid[..., None]
        return image, valid

    def calibration(index, train=True):
        camera = camera_at(index, train)
        intrinsics = np.array([float(camera.fx), float(camera.fy),
                               float(camera.cx), float(camera.cy)])
        return intrinsics, camera.camera_to_worlds[0].detach().cpu().numpy()

    views = {}

    def baseline_view(index, train=True):
        key = (train, index)
        if key not in views:
            image, valid = batch_at(index, train)
            with torch.no_grad():
                rendered = model.get_outputs(camera_at(index, train))
            k, pose = calibration(index, train)
            views[key] = {"image": image.cpu().numpy(), "valid": valid[..., 0].cpu().numpy(),
                          "depth": rendered["depth"][..., 0].cpu().numpy(),
                          "alpha": rendered["accumulation"][..., 0].cpu().numpy(),
                          "intrinsics": k, "pose": pose}
        return views[key]

    cfg = RepeatConfig(patch_size=patch_size, max_pairs=maximum_pairs, max_proposals=1200,
                       min_correlation=0.9, min_gradient_correlation=0.65)
    discovery, verified, transfers = [], [], {}
    rejected = Counter()
    sample_indices = np.unique(np.linspace(0, len(cached_train)-1,
                                          min(discovery_frames, len(cached_train))).astype(int))
    for index in sample_indices:
        index = int(index)
        image, valid = batch_at(index)
        bgr = cv2.cvtColor((image.cpu().numpy()*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        pairs, stats = discover_repeats(bgr, (valid[..., 0].cpu().numpy()*255).astype(np.uint8), cfg)
        row = {"train_index": index, "statistics": stats, "accepted": [],
               "plane_failures": [], "transfer_failures": []}
        view = baseline_view(index) if pairs else None
        for pair_number, pair in enumerate(pairs):
            samples = transfer_samples(image, [pair], valid)
            if not samples:
                rejected["no_resolution_advantage"] += 1
                continue
            sample = samples[0]
            h, w = image.shape[:2]
            full_pixels = [(sample[key][0].cpu().numpy()+1)*np.array([w, h])/2-0.5
                           for key in ("donor_grid", "grid")]
            # A 24x24 grid suffices for robust plane/independent-view checks.
            stride = max(1, full_pixels[0].shape[0]//24)
            pixels = [p[::stride, ::stride].astype(np.float32) for p in full_pixels]
            planes, world_points = [], []
            for side, xy in enumerate(pixels):
                depth = remap(view["depth"], xy)
                opacity = remap(view["alpha"], xy)
                mask_support = remap(view["valid"], xy)
                good = ((depth > 0) & (opacity > 0.9) & (mask_support > 0.999))
                points = unproject(xy, depth, view["intrinsics"], view["pose"])
                plane = fit_plane(points[good]) if good.mean() >= 0.9 else None
                if plane is not None:
                    plane["source"] = "baseline_expected_depth"
                elif good.mean() >= 0.9:
                    plane = sparse_patch_plane(sparse_cloud, xy, view)
                if plane is None:
                    relaxed = fit_plane(points[good], minimum_fraction=0.3)
                    row["plane_failures"].append({
                        "pair_index": pair_number, "side": side, "pair": pair,
                        "good_fraction": float(good.mean()),
                        "alpha_quantiles": np.quantile(opacity, [.1, .5, .9]).tolist(),
                        "mask_fraction": float((mask_support > .999).mean()),
                        "relaxed_plane": relaxed,
                    })
                    break
                lifted, z = intersect_plane(xy, view["intrinsics"], view["pose"], plane)
                if not np.isfinite(lifted).all() or (z <= 0).any():
                    break
                planes.append(plane)
                world_points.append(lifted)
            if len(planes) != 2:
                rejected["nonplanar_or_uncertain_depth"] += 1
                continue
            checks = []
            # Independent observations only; no validation/test images select matches.
            neighbors = [index+d for d in (-1, 1, -2, 2, -4, 4)
                         if 0 <= index+d < len(cached_train)]
            for other in neighbors:
                independent = baseline_view(other)
                # Distinct pose; a duplicate frame is insufficient verification.
                movement = np.linalg.norm(independent["pose"][:3, 3]-view["pose"][:3, 3])
                rotation = np.linalg.norm(independent["pose"][:3, :3]-view["pose"][:3, :3])
                if movement < 0.01*planes[1]["extent"] and rotation < 0.005:
                    continue
                correlation, support = independent_repeat_check(*world_points, independent,
                                                                 depth_tolerance=depth_tolerance)
                checks.append({"train_index": other, "correlation": correlation,
                               "support_fraction": float(support.mean())})
                if correlation is not None and correlation >= 0.8:
                    break
            passing = [c for c in checks if c["correlation"] is not None
                       and c["correlation"] >= 0.8]
            if not passing:
                rejected["independent_view_disagreement_or_occlusion"] += 1
                continue
            # Keep the independently visible subset, rather than assuming the
            # entire repeated patch lies on one unobstructed physical surface.
            independent = baseline_view(passing[0]["train_index"])
            for xy, plane in zip(full_pixels, planes):
                dense_world, _ = intersect_plane(xy, view["intrinsics"], view["pose"], plane)
                _, visible = visible_samples(dense_world, independent["intrinsics"],
                                             independent["pose"], independent["depth"],
                                             independent["alpha"], independent["valid"], depth_tolerance)
                sample["support"] *= torch.as_tensor(visible[..., None], device=device)
            # Baseline depth agreement gates each remaining dense sample.
            for xy, plane in zip(full_pixels, planes):
                _, plane_depth = intersect_plane(xy, view["intrinsics"], view["pose"], plane)
                good = ((np.abs(remap(view["depth"], xy)-plane_depth)
                         < depth_tolerance*plane_depth) & (plane_depth > 0)
                        & (remap(view["alpha"], xy) > 0.9))
                sample["support"] *= torch.as_tensor(good[..., None], device=device)
            support_fraction = float(sample["support"].mean())
            if support_fraction < 0.3 or int(sample["support"].sum()) < 128:
                rejected["insufficient_dense_plane_support"] += 1
                row["transfer_failures"].append({"pair_index": pair_number,
                                                "support_fraction": support_fraction,
                                                "planes": planes, "checks": checks})
                continue
            if minimum_detail_correlation:
                from gamefield.texture_prior import detail_correlation

                observed = remap(view["image"], full_pixels[1])
                detail = detail_correlation(sample["expected"].cpu().numpy(), observed,
                                            sample["support"][..., 0].cpu().numpy() > 0)
                if detail < minimum_detail_correlation:
                    rejected["texture_detail_disagreement"] += 1
                    continue
            else:
                detail = None
            identifier = len(verified)
            record = {"id": identifier, "train_index": index, "pair_index": pair_number,
                      "pair": pair, "planes": planes, "checks": checks,
                      "transfer_support_fraction": support_fraction,
                      "detail_correlation": detail,
                      "receiver_world": world_points[1], "receiver_pixels": pixels[1],
                      "verification_indices": [c["train_index"] for c in passing]}
            verified.append(record)
            record["support_file"] = f"support-{identifier:03d}.png"
            save_image(output/record["support_file"],
                       (sample["support"][..., 0].cpu().numpy()*255).astype(np.uint8))
            transfers.setdefault(index, []).append(sample)
            row["accepted"].append(identifier)
            donor_preview = sample["expected"].detach().cpu().numpy()
            receiver_preview = remap(view["image"], full_pixels[1])
            preview = np.concatenate([donor_preview, receiver_preview], axis=1)
            save_image(output/f"match-{identifier:03d}.png",
                       cv2.cvtColor((preview.clip(0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        discovery.append(row)
        print(f"Surface discovery {index}: {len(pairs)} repeats, {len(row['accepted'])} "
              f"plane + independent-view verified; rejected={dict(rejected)}", flush=True)
    # JSON conversion also makes these checks reviewable if all candidates abstain.
    def serial(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {k: serial(v) for k, v in value.items()}
        if isinstance(value, list):
            return [serial(v) for v in value]
        return value

    write_json(output/"surface_matches.json", serial({"configuration": asdict(cfg),
               "discovery": discovery, "verified": verified, "rejections": dict(rejected)}))
    if discovery_only:
        return {"output": str(output), "verified_patches": len(verified),
                "rejections": dict(rejected), "elapsed_seconds": time.monotonic()-started}
    if not verified:
        raise ValueError("No planar, independently verified repeats with a resolution advantage")

    # Select parent splats by footprint, plane proximity and frozen-baseline visibility.
    means = original["means"].cpu().numpy()
    radii = original["scales"].exp().max(-1).values.cpu().numpy()
    alpha = original["opacities"].sigmoid().flatten().cpu().numpy()
    candidates = {}
    for record in verified:
        index, plane = record["train_index"], record["planes"][1]
        view = baseline_view(index)
        xy, z = project(means, view["intrinsics"], view["pose"])
        contour = cv2.convexHull(record["receiver_pixels"].reshape(-1, 2))
        region = np.zeros(view["depth"].shape, np.uint8)
        cv2.fillConvexPoly(region, contour.astype(np.int32), 1)
        h, w = region.shape
        integer = np.round(xy).astype(np.int64).clip([-1, -1], [w, h])
        inside = (z > 0) & (integer[:, 0] >= 0) & (integer[:, 0] < w)
        inside &= (integer[:, 1] >= 0) & (integer[:, 1] < h)
        ids = np.flatnonzero(inside)
        ids = ids[region[integer[ids, 1], integer[ids, 0]] > 0]
        distance = np.abs((means[ids]-plane["center"]) @ plane["normal"])
        projected_radius = radii[ids] * view["intrinsics"][0]/z[ids]
        depth_error = np.abs(view["depth"][integer[ids, 1], integer[ids, 0]]-z[ids])
        keep = ((distance < 2*plane["tolerance"]) & (projected_radius >= 0.8)
                & (depth_error < depth_tolerance*z[ids]) & (alpha[ids] > 0.05)
                & (radii[ids] < 0.3*plane["extent"]))
        for parent, score in zip(ids[keep], projected_radius[keep]):
            if parent not in candidates or score > candidates[parent][0]:
                candidates[int(parent)] = (float(score), record["id"])
    selected = sorted(candidates, key=lambda i: (-candidates[i][0], i))[:maximum_parents]
    if not selected:
        raise ValueError("Verified patches have no eligible coarse surface Gaussians")
    parent_planes = [verified[candidates[i][1]]["planes"][1] for i in selected]
    split, active, bases = split_on_planes(original, selected, parent_planes)
    selection = {"selected_parents": selected, "parent_match_ids": [candidates[i][1] for i in selected],
                 "original_gaussians": len(means), "split_gaussians": len(split["means"]),
                 "new_children": len(active), "net_added_gaussians": len(active)-len(selected)}
    if reference is not None:
        old_allocation = json.loads((reference/"allocation.json").read_text())
        if selection != old_allocation:
            raise ValueError("Ablation allocation differs from the reference experiment")
        old_matches = json.loads((reference/"surface_matches.json").read_text())["verified"]
        if len(old_matches) != len(verified):
            raise ValueError("Ablation match count differs from reference")
        for before, after in zip(old_matches, verified):
            if before["train_index"] != after["train_index"] or before["pair_index"] != after["pair_index"]:
                raise ValueError("Ablation match identity differs from reference")
            for a, b in zip(before["planes"], after["planes"]):
                for key in ("center", "normal"):
                    np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-12)
    write_json(output/"allocation.json", selection)
    print(f"Split {len(selected)} parents into {len(active)} children; "
          f"total {len(split['means'])} Gaussians", flush=True)

    # Fixed validation ROIs, derived BEFORE refinement and common to every arm.
    eval_indices = list(range(len(cached_eval)))
    roi_masks = {}
    for index in eval_indices:
        view = baseline_view(index, False)
        roi = np.zeros(view["depth"].shape, np.uint8)
        for record in verified:
            points = record["receiver_world"]
            xy, visible = visible_samples(points, view["intrinsics"], view["pose"],
                                          view["depth"], view["alpha"], view["valid"], depth_tolerance)
            if visible.sum() < 32:
                continue
            contour = cv2.convexHull(xy[visible].reshape(-1, 2).astype(np.float32))
            local = np.zeros_like(roi)
            cv2.fillConvexPoly(local, contour.astype(np.int32), 1)
            yy, xx = np.mgrid[:roi.shape[0], :roi.shape[1]].astype(np.float32)
            _, z = intersect_plane(np.stack([xx, yy], -1), view["intrinsics"],
                                    view["pose"], record["planes"][1])
            local &= ((z > 0) & (np.abs(z-view["depth"]) < depth_tolerance*z)
                      & (view["alpha"] > 0.85) & (view["valid"] > 0.999)).astype(np.uint8)
            roi |= local
        roi_masks[index] = torch.as_tensor(roi[..., None], device=device).float()
        save_image(output/f"roi-{index:03d}.png", roi*255)

    def evaluate(label):
        metrics, renders = [], {}
        with torch.no_grad():
            for index in eval_indices:
                target, valid = batch_at(index, False)
                rgb = model.get_outputs(camera_at(index, False))["rgb"]
                row = {k: float(v) for k, v in image_metrics(rgb, target, valid).items()}
                row["eval_index"] = index
                roi = roi_masks[index]*valid
                row["roi_pixels"] = int(roi.sum())
                if row["roi_pixels"] >= 128:
                    row["roi_psnr"] = float(-10*torch.log10(
                        masked_mean((rgb-target).square(), roi).clamp_min(1e-10)))
                    row["roi_l1"] = float(masked_mean((rgb-target).abs(), roi))
                metrics.append(row)
                if index < 4:
                    renders[index] = rgb.cpu()
                    save_image(output/f"{label}-{index:03d}.png",
                               cv2.cvtColor((rgb.clamp(0, 1).cpu().numpy()*255).astype(np.uint8),
                                            cv2.COLOR_RGB2BGR))
        return metrics, renders

    baseline_metrics, baseline_renders = evaluate("baseline")
    export_ply(model, output/"baseline.ply")
    model.gauss_params = SurfaceParameters(split, active, bases).to(device)
    split_metrics, _ = evaluate("split_initial")
    if reference is not None:
        old_report = json.loads((reference/"surface_report.json").read_text())
        if iterations != old_report["iterations_per_arm"] or repeat_weight != old_report["repeat_weight"]:
            raise ValueError("Ablation optimizer schedule/weight differs from reference")
        for key, rows in (("baseline_metrics", baseline_metrics), ("split_initial_metrics", split_metrics)):
            for before, after in zip(old_report[key], rows):
                np.testing.assert_allclose(before["masked_psnr"], after["masked_psnr"], rtol=0, atol=1e-5)
                if before["roi_pixels"] != after["roi_pixels"]:
                    raise ValueError("Ablation ROI differs from reference")

    # All arms see all training cameras, plus the same matched-view updates.
    schedule = []
    matched_indices = sorted(transfers)
    rng = np.random.default_rng(42)
    while len(schedule) < iterations:
        for index in rng.permutation(len(cached_train)):
            schedule.extend([int(index), matched_indices[len(schedule)//2 % len(matched_indices)]])
    schedule = schedule[:iterations]
    results = {}
    for label in arms or ("color_control", "geometry_control", "geometry_shared"):
        geometry = label.startswith("geometry_")
        weight = repeat_weight if label.endswith("_shared") else 0.0
        if label != "color_control":
            parameters = SurfaceParameters(split, active, bases, geometry=geometry).to(device)
        else:
            parent_ids = torch.as_tensor(selected, device=device)
            dummy = torch.zeros(len(selected), 3, 2, device=device)
            parameters = SurfaceParameters(original, parent_ids, dummy, geometry=False).to(device)
        model.gauss_params = parameters
        optimizer = torch.optim.Adam([
            {"params": [parameters.colors], "lr": 0.002},
            {"params": [parameters.offset, parameters.size, parameters.angle, parameters.alpha],
             "lr": 0.003},
        ])
        trace, transfer_geometry_gradient = [], 0.0
        for step, index in enumerate(schedule):
            image, valid = batch_at(index)
            optimizer.zero_grad(set_to_none=True)
            native = model.get_outputs(camera_at(index))["rgb"]
            photometric = masked_mean((native-image).abs(), valid)
            enlarged = model.get_outputs(camera_at(index, scale=2))["rgb"]
            repetition = repeat_transfer_loss(enlarged, transfers.get(index, []))
            if geometry and weight and transfers.get(index) and not transfer_geometry_gradient:
                gradient = torch.autograd.grad(repetition, parameters.offset, retain_graph=True)[0]
                transfer_geometry_gradient = float(gradient.norm().detach())
            anchor = parameters.regularization() if geometry else photometric*0
            loss = photometric + weight*repetition + 0.002*anchor + 0.001*parameters.colors.square().mean()
            loss.backward()
            optimizer.step()
            parameters.constrain()
            if step % 40 == 0 or step == iterations-1:
                row = {"step": step, "train_index": index,
                       "image_l1": float(photometric.detach()),
                       "repeat_l1": float(repetition.detach()),
                       "geometry_anchor": float(anchor.detach())}
                trace.append(row)
                print(f"{label}: {row}", flush=True)
        metrics, renders = evaluate(label)
        export_ply(model, output/f"{label}.ply")
        for index, before in baseline_renders.items():
            comparison = torch.cat([before, renders[index]], dim=1).clamp(0, 1).numpy()
            save_image(output/f"{label}-comparison-{index:03d}.png",
                       cv2.cvtColor((comparison*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        results[label] = {"metrics": metrics, "trace": trace,
                          "gaussian_count": int(model.num_points),
                          "transfer_offset_gradient_norm": transfer_geometry_gradient,
                          "maximum_offset_in_radii": float(parameters.offset.detach().abs().max()),
                          "maximum_log_scale_change": float(parameters.size.detach().abs().max()),
                          "maximum_angle_radians": float(parameters.angle.detach().abs().max()),
                          "maximum_logit_opacity_change": float(parameters.alpha.detach().abs().max())}
    report = {"source_config": str(config_path), "dataset": str(dataset),
              "gpu": torch.cuda.get_device_name(), "iterations_per_arm": iterations,
              "ablation_reference": str(reference) if reference else None,
              "repeat_weight": repeat_weight, "discovery_configuration": asdict(cfg),
              "sparse_point_count": len(sparse_cloud), "depth_tolerance": depth_tolerance,
              "discovery_frames": len(sample_indices), "verified_patch_count": len(verified),
              "rejections": dict(rejected), "allocation": selection,
              "training_schedule": schedule, "baseline_metrics": baseline_metrics,
              "split_initial_metrics": split_metrics, "results": results,
              "elapsed_seconds": time.monotonic()-started,
              "constraints": "local planar motion; bounded in-plane scale/rotation and opacity; frozen cameras",
              "evaluation": "all validation views; no test views used; fixed baseline-derived receiving ROIs",
              "limitations": ["Planes and occlusion checks rely on imperfect baseline rendered depth.",
                              "One independent training view suffices; asset identity is not proven.",
                              "No block grid, shared atlas, or metric depth ground truth is recovered.",
                              "The geometry control uses exactly the same match-selected allocation."]}
    write_json(output/"surface_report.json", report)
    summary = {}
    for label, rows in [("baseline", baseline_metrics), ("split_initial", split_metrics)]+[
            (label, result["metrics"]) for label, result in results.items()]:
        summary[label] = {"psnr": float(np.mean([m["masked_psnr"] for m in rows])),
                          "roi_psnr": float(np.mean([m["roi_psnr"] for m in rows if "roi_psnr" in m]))
                          if any("roi_psnr" in m for m in rows) else None}
    return {"output": str(output), "metrics": summary, "verified_patches": len(verified),
            "split_parents": len(selected), "elapsed_seconds": report["elapsed_seconds"]}
