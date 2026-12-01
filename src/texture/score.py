"""Held-out texture validation with regions defined by training landmarks."""

import cv2
import numpy as np
import torch

from ..colmap import image_path
from ..io import write_json
from ..ply import read_gaussian_ply
from .scene import TextureScene, camera_calibration, pixel_project


def _masked_mse(prediction, target, mask):
    weights = mask.expand_as(prediction)
    return float(((prediction-target).square()*weights).sum()/weights.sum().clamp_min(1))


def _psnr(mse):
    return -10 * np.log10(max(mse, 1e-10))


def _landmark_roi(worlds, camera_sets, scene_span, intrinsics, pose, shape):
    """Project training landmarks into the held-out camera."""
    height, width = shape
    roi = np.zeros(shape, np.uint8)
    for world, cameras in zip(worlds, camera_sets, strict=True):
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


def score_texture(dataset, config_path, splits, output, methods, controls, regions):
    """Score the fitted methods and their controls on held-out views."""
    comparisons = []
    for method, fit in methods.items():
        control = fit["control"]
        comparisons.append((((method, fit), (control, controls[control])), regions[method]))
    scores = {"validation": _score_split(dataset, config_path, output, comparisons, splits, "val")}
    train, val, test = (splits.get(name, set()) for name in ("train", "val", "test"))
    if train and val and test and not (test & (train | val)):
        scores["test"] = _score_split(dataset, config_path, output, comparisons, splits, "test")
    else:
        scores["test"] = {"status": "skipped", "reason": "A separate, explicitly declared test split is required"}
    return scores


def _score_split(dataset, config_path, output, comparisons, splits, split):
    data = TextureScene(dataset, config_path, evaluation_split=split)
    image_files = data.manager.eval_dataset.image_filenames
    paths = {image_path(dataset, path) for path in image_files}
    expected = splits.get(split)
    if (not paths or (expected and (paths != expected or len(image_files) != len(expected)))
            or not paths.isdisjoint(splits.get("train", ()))):
        raise ValueError("Scoring cameras disagree with the held-out split")

    rows, summary, per_region = {}, {}, {}
    for arms, regions in comparisons:
        packed_masks = {}
        for index, (arm, fit) in enumerate(arms):
            values = read_gaussian_ply(fit["ply_path"])
            data.model.gauss_params = torch.nn.ParameterDict({
                key: torch.nn.Parameter(torch.as_tensor(value, device=data.device), requires_grad=False)
                for key, value in values.items()
            })
            records = rows[arm] = _score_views(
                data, split, len(image_files), regions, packed_masks, reuse_masks=index == 1,
            )
            frame_psnr = [row["psnr"] for row in records if row["psnr"] is not None]
            summary[arm] = {"psnr": float(np.mean(frame_psnr)) if frame_psnr else None}
            for region in regions:
                per_region.setdefault(region, {})[arm] = _summarize_region([row["regions"][region] for row in records])
            print(f"Scored {arm} on {len(image_files)} {split} views", flush=True)

    result = {"split": split, "summary": summary, "regions": per_region, "metrics": rows,
              "filenames": [path.name for path in image_files],
              "protocol": "Each method and its matched control share the selected-patch masks."}
    path = output / ("validation.json" if split == "val" else "test.json")
    write_json(path, result)
    return {"path": str(path)}


def _score_views(data, split, view_count, regions, packed_masks, *, reuse_masks):
    records = []
    for index in range(view_count):
        target, valid = data.batch(index, split)
        camera = data.camera(index, split)
        if not reuse_masks:
            intrinsics, pose = camera_calibration(camera)
        with torch.no_grad():
            prediction = data.model.get_outputs(camera)["rgb"]
        shape = valid.shape[:2]
        mse = _masked_mse(prediction, target, valid) if valid.any() else None
        region_scores = {}
        for region, (worlds, cameras, span) in regions.items():
            key = index, region
            if reuse_masks:
                roi = np.unpackbits(packed_masks.pop(key), count=shape.numel()).reshape(shape)
            else:
                roi = _landmark_roi(worlds, cameras, span, intrinsics, pose, shape)
                packed_masks[key] = np.packbits(roi)
            region_scores[region] = _score_region(prediction, target, valid, roi)
        records.append({
            "index": index,
            "mse": mse,
            "psnr": _psnr(mse) if mse is not None else None,
            "regions": region_scores,
        })
    return records


def _score_region(prediction, target, valid, roi):
    mask = torch.as_tensor(roi[..., None], device=target.device, dtype=target.dtype) * valid
    pixels = int(mask.sum())
    result = {"roi_pixels": pixels}
    if pixels >= 32:
        mse = _masked_mse(prediction, target, mask)
        result.update(roi_mse=mse, roi_psnr=_psnr(mse))
    return result


def _summarize_region(records):
    visible = [row for row in records if "roi_psnr" in row]
    return {
        "roi_views": len(visible),
        "roi_psnr": float(np.mean([row["roi_psnr"] for row in visible])) if visible else None,
        "roi_pooled_mse": float(np.average([row["roi_mse"] for row in visible],
                                           weights=[row["roi_pixels"] for row in visible])) if visible else None,
    }
