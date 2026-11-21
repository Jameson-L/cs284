"""Held-out texture validation with a receiving region defined by training landmarks."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.gaussian_ply import read_gaussian_ply
from gamesplat.io import write_json
from gamesplat.ns.texture_scene import TextureScene
from gamesplat.projection import pixel_project
from gamesplat.texture import resolve_manifest_path


def _masked_mse(prediction, target, mask):
    weights = mask.expand_as(prediction)
    return float(((prediction-target).square()*weights).sum()/weights.sum().clamp_min(1))


def _landmark_roi(worlds, camera_sets, scene_span, intrinsics, pose, shape):
    """Project training-derived receiving landmarks into the held-out camera."""
    height, width = shape
    roi = np.zeros(shape, np.uint8)
    for world, cameras in zip(worlds, camera_sets):
        if not (np.linalg.norm(cameras[:, :, 3]-pose[:, 3], axis=1) <= .14*scene_span).any():
            continue
        pixels, depth = pixel_project(world, intrinsics, pose)
        inside = (depth > 0) & ((pixels >= 0) & (pixels < [width-1, height-1])).all(-1)
        if inside.sum() < 6:
            continue
        hull = cv2.convexHull(pixels[inside].astype(np.float32))
        if 48 <= cv2.contourArea(hull) <= .17 * roi.size:
            cv2.fillConvexPoly(roi, np.round(hull).astype(np.int32), 1)
    return cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))


def score_texture(run_dir, output, methods, control, regions):
    """Score every completed method and the shared control on held-out views."""
    manifest = json.loads((run_dir / "run.json").read_text())
    dataset = resolve_manifest_path(run_dir, manifest["dataset"])
    calibration = json.loads((dataset / "transforms.json").read_text())
    declared = {name: {Path(path).name for path in calibration.get(name + "_filenames", [])}
                for name in ("train", "val", "test")}
    arms = {**methods, "control": control}
    scores = {"validation": _score_split(run_dir, output, arms, regions, declared, "val")}
    train, val, test = (declared[name] for name in ("train", "val", "test"))
    if train and val and test and not (test & (train | val)):
        scores["test"] = _score_split(run_dir, output, arms, regions, declared, "test")
    else:
        scores["test"] = {"status": "skipped", "reason": "A separate, explicitly declared test split is required"}
    return scores


def _score_split(run_dir, output, arms, regions, declared, split):
    data = TextureScene(run_dir=run_dir, evaluation_split=split)
    filenames = [path.name for path in data.manager.eval_dataset.image_filenames]
    expected = declared[split]
    if (not filenames or (expected and (set(filenames) != expected or len(filenames) != len(expected)))
            or set(filenames).intersection(declared["train"])):
        raise ValueError("Scoring cameras disagree with the held-out split")

    # Move one fitted scene onto the GPU at a time.
    rows = {}
    for arm, fit in arms.items():
        values = read_gaussian_ply(fit["ply_path"])
        data.model.gauss_params = torch.nn.ParameterDict({
            key: torch.nn.Parameter(torch.as_tensor(value, device=data.device), requires_grad=False)
            for key, value in values.items()
        })
        rows[arm] = _score_views(data, split, filenames, regions)
        print(f"Scored {arm} on {len(filenames)} {split} views", flush=True)

    summary = {arm: _summarize(records) for arm, records in rows.items()}
    per_region = {
        method: {arm: _summarize_region([row["regions"][method] for row in records])
                 for arm, records in rows.items()}
        for method in regions
    }
    result = {"split": split, "summary": summary, "regions": per_region, "metrics": rows,
              "filenames": filenames, "protocol": "All arms share the union of receiving regions. "
              "Each method's receiving region is also scored for every arm."}
    path = output / ("validation.json" if split == "val" else "test.json")
    write_json(path, result)
    return {"path": str(path)}


def _score_views(data, split, filenames, regions):
    records = []
    for index in range(len(filenames)):
        target, valid = data.batch(index, split)
        intrinsics, pose = data.calibration(index, split)
        camera = data.camera(index, split)
        with torch.no_grad():
            prediction = data.model.get_outputs(camera)["rgb"]
        shape = valid.shape[:2]
        masks = {
            method: _landmark_roi(worlds, cameras, span, intrinsics, pose, shape)
            for method, (worlds, cameras, span) in regions.items()
        }
        common = np.bitwise_or.reduce(list(masks.values()), axis=0)
        mse = _masked_mse(prediction, target, valid)
        records.append({"index": index, "mse": mse, "psnr": -10 * np.log10(max(mse, 1e-10)),
                        **_score_region(prediction, target, valid, common),
                        "regions": {method: _score_region(prediction, target, valid, mask)
                                    for method, mask in masks.items()}})
    return records


def _score_region(prediction, target, valid, roi):
    mask = torch.as_tensor(roi[..., None], device=target.device, dtype=target.dtype) * valid
    pixels = int(mask.sum())
    result = {"roi_pixels": pixels}
    if pixels >= 32:
        mse = _masked_mse(prediction, target, mask)
        result.update(roi_mse=mse, roi_psnr=-10 * np.log10(max(mse, 1e-10)))
    return result


def _summarize(records):
    return {"psnr": float(np.mean([row["psnr"] for row in records])), **_summarize_region(records)}


def _summarize_region(records):
    visible = [row for row in records if "roi_psnr" in row]
    return {
        "roi_views": len(visible),
        "roi_psnr": float(np.mean([row["roi_psnr"] for row in visible])) if visible else None,
        "roi_pooled_mse": float(np.average([row["roi_mse"] for row in visible],
                                           weights=[row["roi_pixels"] for row in visible])) if visible else None,
    }
