"""Held-out texture validation with a baseline-defined receiving-region ROI."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.gaussian_ply import read_gaussian_ply
from gamesplat.io import write_json
from gamesplat.ns.texture_prior import PriorScene
from gamesplat.texture import active_texture
from gamesplat.texture_prior import pixel_intersect, pixel_project, pixel_visible, plane_depth_allowance


def _masked_mse(prediction, target, mask):
    weights = mask.expand_as(prediction)
    return float(((prediction-target).square()*weights).sum()/weights.sum().clamp_min(1))


def _receiver_roi(worlds, intrinsics, pose, depth, alpha, valid, tolerance):
    height, width = valid.shape
    roi = np.zeros((height, width), np.uint8)
    for world in worlds:
        normal = np.cross(world[1, 0]-world[0, 0], world[0, 1]-world[0, 0])
        normal /= np.linalg.norm(normal)
        plane = {"center": world.mean((0, 1)), "normal": normal}
        extent = min(np.linalg.norm(world[0, -1]-world[0, 0]),
                     np.linalg.norm(world[-1, 0]-world[0, 0]))
        xy, visible = pixel_visible(world, intrinsics, pose, depth, alpha, valid,
                                    absolute_tolerance=tolerance*extent, plane=plane)
        if visible.mean() < .3:
            continue
        local = np.zeros_like(roi)
        cv2.fillConvexPoly(local, np.round(cv2.convexHull(xy[visible].astype(np.float32))).astype(np.int32), 1)
        yy, xx = np.nonzero(local)
        _, z = pixel_intersect(np.stack([xx, yy], -1), intrinsics, pose, plane)
        allowed = np.minimum(.05*z, plane_depth_allowance(z, pose, plane, tolerance*extent))
        local[yy, xx] &= ((z > 0) & (np.abs(depth[yy, xx]-z) < allowed) & (alpha[yy, xx] > .85)).astype(np.uint8)
        roi |= local
    return roi


def _landmark_roi(worlds, camera_sets, scene_span, intrinsics, pose, valid):
    """Project training-derived receiving landmarks into the held-out camera."""
    height, width = valid.shape
    roi = np.zeros((height, width), np.uint8)
    for world, cameras in zip(worlds, camera_sets):
        if not (np.linalg.norm(cameras[:, :, 3]-pose[:, 3], axis=1) <= .14*scene_span).any():
            continue
        pixels, depth = pixel_project(world, intrinsics, pose)
        inside = (depth > 0) & ((pixels >= 0) & (pixels < [width-1, height-1])).all(-1)
        if inside.sum() < 6:
            continue
        hull = cv2.convexHull(pixels[inside].astype(np.float32))
        if 48 <= cv2.contourArea(hull) <= .17*valid.size:
            cv2.fillConvexPoly(roi, np.round(hull).astype(np.int32), 1)
    return cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))


def evaluate_texture_validation(run_dir, report=None, *, persist=True, split="val"):
    """Score every arm on one held-out split using the same fixed receiving region."""
    run_dir = Path(run_dir)
    report = active_texture(run_dir) if report is None else report
    if report is None or report["status"] != "complete":
        raise ValueError("Held-out scoring requires a completed texture fit")
    output = Path(report["output"])
    fit = Path(report["fit_path"])
    landmarks = fit / "receiving_landmarks.npz"
    if landmarks.is_file():
        with np.load(landmarks) as archive:
            worlds = np.split(archive["world"], archive["world_offsets"])
            cameras = np.split(archive["cameras"], archive["camera_offsets"])
            scene_span = float(archive["scene_span"])

        def region(intrinsics, pose, baseline, valid):
            return _landmark_roi(worlds, cameras, scene_span, intrinsics, pose, valid)
    else:
        with np.load(fit / "receiving_charts.npz") as archive:
            worlds = archive["world"]
        tolerance = float(report["configuration"]["local_depth_tolerance"])

        def region(intrinsics, pose, baseline, valid):
            return _receiver_roi(
                worlds, intrinsics, pose, baseline["depth"][..., 0].cpu().numpy(),
                baseline["accumulation"][..., 0].cpu().numpy(), valid, tolerance,
            )
    data = PriorScene(run_dir=Path(report["source_run_dir"]), evaluation_split=split)
    filenames = [path.name for path in data.manager.eval_dataset.image_filenames]
    manifest = json.loads((data.dataset_path/"transforms.json").read_text())
    declared = {name: {Path(path).name for path in manifest.get(name+"_filenames", [])}
                for name in ("train", "val", "test")}
    expected = declared[split]
    if ((expected and (set(filenames) != expected or len(filenames) != len(expected)))
            or set(filenames).intersection(declared["train"])):
        raise ValueError("Scoring cameras disagree with the held-out split")
    if split == "test" and (not all(declared.values()) or declared["test"].intersection(declared["val"])):
        raise ValueError("Final scoring requires a distinct, explicitly declared test split")
    original = {key: value.detach().clone() for key, value in data.model.gauss_params.items()}
    def parameters(path):
        saved = read_gaussian_ply(path)
        return {key: torch.as_tensor(saved[key], device=data.device) for key in original}

    arms = {"baseline": parameters(report["validation_baseline_ply"])
            if report.get("validation_baseline_ply") else original}
    if report.get("ordinary_continuation"):
        arms["ordinary_continuation"] = parameters(report["ordinary_continuation"]["ply_path"])
    for method in report["methods"]:
        path = report["ply_path"] if method == report.get("method") else output/f"{method}.ply"
        arms[method] = parameters(path)

    def load(values):
        data.model.gauss_params = torch.nn.ParameterDict({
            key: torch.nn.Parameter(value, requires_grad=False) for key, value in values.items()
        })

    rows = {label: [] for label in arms}
    for index in range(len(data.manager.eval_dataset)):
        target, valid = data.batch(index, split)
        intrinsics, pose = data.calibration(index, split)
        camera = data.camera(index, split)
        load(arms["baseline"])
        with torch.no_grad():
            baseline = data.model.get_outputs(camera)
        valid_np = valid[..., 0].detach().cpu().numpy()
        roi = region(intrinsics, pose, baseline, valid_np)
        fixed_roi = torch.as_tensor(roi[..., None], device=data.device, dtype=target.dtype)*valid
        for label, values in arms.items():
            load(values)
            with torch.no_grad():
                prediction = baseline["rgb"] if label == "baseline" else data.model.get_outputs(camera)["rgb"]
            mse = _masked_mse(prediction, target, valid)
            row = {"index": index, "mse": mse, "psnr": -10*np.log10(max(mse, 1e-10)),
                   "roi_pixels": int(fixed_roi.sum()), "roi_fraction": float(fixed_roi.sum()/valid.sum())}
            if row["roi_pixels"] >= 32:
                roi_mse = _masked_mse(prediction, target, fixed_roi)
                row.update(roi_mse=roi_mse, roi_psnr=-10*np.log10(max(roi_mse, 1e-10)))
            rows[label].append(row)
        print(f"{split} view {index + 1}/{len(data.manager.eval_dataset)}: {int(fixed_roi.sum())} ROI pixels", flush=True)

    summary = {}
    for label, values in rows.items():
        local = [row for row in values if "roi_psnr" in row]
        summary[label] = {
            "psnr": float(np.mean([row["psnr"] for row in values])),
            "roi_views": len(local),
            "roi_psnr": float(np.mean([row["roi_psnr"] for row in local])) if local else None,
            "roi_pooled_mse": float(np.average([row["roi_mse"] for row in local],
                                                weights=[row["roi_pixels"] for row in local])) if local else None,
        }
    result = {"split": split, "summary": summary, "metrics": rows, "filenames": filenames,
              "protocol": "One receiving-region mask derived from training evidence is shared by all arms."}
    label = "validation" if split == "val" else "test"
    write_json(output/f"{label}.json", result)
    if persist:
        report[label] = result
        report[f"{label}_views_evaluated"] = True
        write_json(output/"report.json", report)
    return result
