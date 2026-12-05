"""Transfer owned Gaussian primitives between verified 3D repeat instances."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .scene import camera_calibration, crop_camera, pixel_project
from .transform import rotate_harmonics, transform_centers, transform_gaussians

TRANSFER_STRENGTHS = (0.0625, 0.125, 0.25, 0.5, 1.0)


def _visibility_batch(data, i, world):
    camera = data.camera(i)
    pixels, depth = pixel_project(world, *camera_calibration(camera))
    if (depth <= 0).any():
        return None
    bounds = crop_camera(camera, pixels, padding=24)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    image, valid = data.batch(i)
    image = image[y0:y1, x0:x1].clone()
    valid = valid[y0:y1, x0:x1].clone()
    hull = cv2.convexHull(np.asarray(pixels - [x0, y0], np.float32))
    whole = data.manager.train_dataset.cameras
    if not 48 <= cv2.contourArea(hull) <= 0.17 * int(whole.height[i] * whole.width[i]):
        return None
    roi = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(roi, np.round(hull).astype(np.int32), 1)
    roi = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    dtype = data.model.gauss_params["means"].dtype
    roi = valid * torch.as_tensor(roi[..., None], device=data.device, dtype=dtype)
    if int(roi.sum()) < 48:
        return None
    return {
        "index": i,
        "camera": camera,
        "image": image,
        "valid": valid,
        "roi": roi,
        "bounds": [x0, y0, x1, y1],
    }


def _distinct_stations(batches, camera_stations, count=5):
    selected, stations = [], set()
    for batch in sorted(batches, key=lambda item: -int(item["roi"].sum())):
        sid = int(camera_stations[batch["index"]])
        if sid in stations:
            continue
        stations.add(sid)
        selected.append(batch)
        if len(selected) >= count:
            break
    return selected


def _crop_rows(data, indices, world):
    return [row for i in indices if (row := _visibility_batch(data, i, world)) is not None]


def reserved_repeat_crops(data, candidate, world, camera_stations):
    """Pick reserved receiver crops from distinct camera positions."""
    frames = sorted({row["frame"] for row in candidate["reserved_verification"]["views"]})
    return _distinct_stations(_crop_rows(data, frames, world), camera_stations, count=9)


def score_repeat_crops(data, values, batches):
    old = data.model.gauss_params
    data.model.gauss_params = torch.nn.ParameterDict({
        key: torch.nn.Parameter(value, requires_grad=False) for key, value in values.items()
    })
    crops = []
    try:
        with torch.no_grad():
            for b in batches:
                result = data.model.get_outputs(b["camera"])["rgb"]
                pixels = int(b["roi"].sum())
                mse = float(((result - b["image"]).square() * b["roi"]).sum()) / (3 * pixels)
                crops.append({"mse": mse, "pixels": pixels})
    finally:
        data.model.gauss_params = old
    return crops


def _fit_union_pairs(data, original, pairs, cfg):
    """Fit disjoint repeat pairs with one model and one matched full-image schedule."""
    from .union import fit_union

    print(f"Fitting union for {len(pairs)} disjoint 3D repeats", flush=True)
    fitted, details, control, control_details = fit_union(data, original, pairs, cfg)
    for values, report in ((fitted, details), (control, control_details)):
        reserved = report["reserved_receivers"] = []
        for pair in pairs:
            crops = score_repeat_crops(data, values, pair["receiver"]["reserved"])
            original_crops = pair["stock"]
            before, after, wins = _compare_crops(crops, original_crops, floor_result=False)
            reserved.append({
                "candidate_index": pair["candidate"]["candidate_index"],
                "error_reduction": float(1 - after / before),
                "views_improved": wins,
                "views": len(crops),
            })
    return fitted, details, (control, control_details)


@dataclass
class _RankedRepeat:
    priority: float
    candidate: dict
    donor_ids: np.ndarray
    donor_world: np.ndarray
    receiver_world: np.ndarray
    donor_crops: list[dict]
    receiver_crops: list[dict]
    reserved_crops: list[dict]
    original_scores: list[dict]


class _SplatOwnership:
    """Find nearby splats that contribute mainly inside a patch."""

    def __init__(self, data, stations):
        self.data = data
        self.stations = stations
        self.original = {key: value.detach() for key, value in data.model.gauss_params.items()}
        self.positions = self.original["means"].cpu().numpy()
        self.radii = self.original["scales"].exp().amax(1).cpu().numpy()
        self.alpha = self.original["opacities"].sigmoid().flatten().cpu().numpy()

    def find(self, world, crops, *, minimum=1):
        from scipy.spatial import cKDTree

        center = world.mean(0)
        radius = float(np.linalg.norm(world - center, axis=1).max())
        within = np.flatnonzero(
            (np.linalg.norm(self.positions - center, axis=1) < 1.25 * radius)
            & (self.radii < 0.28 * radius)
            & (self.alpha > 0.015)
        )
        distances = cKDTree(world).query(self.positions[within])[0]
        candidate_ids = within[distances < 0.32 * radius]
        if len(candidate_ids) < minimum:
            return candidate_ids[:0]

        values = {**self.original, "features_rest": torch.zeros_like(self.original["features_rest"])}
        basis = torch.nn.ParameterDict({
            key: torch.nn.Parameter(value, requires_grad=False) for key, value in values.items()
        })
        dc = torch.nn.Parameter(torch.zeros_like(self.original["features_dc"]))
        basis["features_dc"] = dc
        local = np.zeros(len(candidate_ids), np.float32)
        total = np.zeros_like(local)
        seen = np.zeros(len(candidate_ids), int)
        previous = self.data.model.gauss_params
        try:
            self.data.model.gauss_params = basis
            for row in _distinct_stations(crops, self.stations):
                x0, y0, x1, y1 = row["bounds"]
                rgb = self.data.model.get_outputs(self.data.camera(row["index"]))["rgb"]
                valid = self.data.batch(row["index"])[1]
                in_region = (
                    torch.autograd.grad(
                        (rgb[y0:y1, x0:x1] * row["roi"]).sum(), dc, retain_graph=True
                    )[0][candidate_ids]
                    .mean(-1)
                    .detach()
                    .cpu()
                    .numpy()
                )
                all_region = (
                    torch.autograd.grad((rgb * valid).sum(), dc)[0][candidate_ids]
                    .mean(-1)
                    .detach()
                    .cpu()
                    .numpy()
                )
                local += in_region.clip(0)
                total += all_region.clip(0)
                seen += in_region > 1e-4
        finally:
            self.data.model.gauss_params = previous
        ratio = local / np.maximum(total, 1e-8)
        keep = (ratio >= 0.72) & (seen >= 2)
        indices = np.flatnonzero(keep)
        if len(indices) > 2500:
            indices = indices[np.argsort(-local[indices], kind="stable")[:2500]]
        return candidate_ids[indices]


def _pooled_mse(crops, *, floor=1e-12):
    error = np.average([row["mse"] for row in crops], weights=[row["pixels"] for row in crops])
    return max(float(error), floor)


def _compare_crops(crops, reference, *, floor_result=True):
    wins = sum(a["mse"] < b["mse"] for a, b in zip(crops, reference, strict=True))
    return _pooled_mse(reference), _pooled_mse(crops, floor=1e-12 if floor_result else 0), wins


def _rank_repeats(ownership, tracks, candidates):
    data = ownership.data
    stations = ownership.stations

    def row_views(ids, *, minimum=4):
        counts = np.zeros(len(tracks["training_names"]), int)
        for index in ids:
            start, end = tracks["offsets"][index : index + 2]
            counts[tracks["views"][start:end]] += 1
        return np.flatnonzero(counts >= minimum).tolist()

    coverage, viable = [], []
    for candidate in candidates:
        index = candidate["candidate_index"]
        donor = tracks["means"][candidate["source_ids"]]
        receiver = tracks["means"][candidate["receiver_ids"]]
        reserved_crops = reserved_repeat_crops(data, candidate, receiver, stations)
        receiver_crops = _crop_rows(data, row_views(candidate["receiver_ids"]), receiver)
        donor_crops = _crop_rows(data, row_views(candidate["source_ids"]), donor)
        if (
            len(receiver_crops) < 3
            or len({int(stations[row["index"]]) for row in receiver_crops}) < 2
            or len(reserved_crops) < 2
            or len(donor_crops) < 3
        ):
            coverage.append(
                {
                    "id": index,
                    "reason": "Insufficient usable donor, receiver, or reserved camera crops",
                }
            )
            continue
        donor_ids = ownership.find(donor, donor_crops, minimum=24)
        if len(donor_ids) < 24:
            coverage.append(
                {
                    "id": index,
                    "reason": "Too few consistently owned donor splats",
                    "donors": len(donor_ids),
                }
            )
            continue

        original_scores = score_repeat_crops(data, ownership.original, reserved_crops)
        original_mse = _pooled_mse(original_scores)
        priority = (
            original_mse
            * np.log2(min(5, candidate["donor_sampling_ratio"]))
            * min(2.0, np.sqrt(len(reserved_crops) * len(receiver_crops)) / 4)
        )
        viable.append(_RankedRepeat(
            priority=priority,
            candidate=candidate,
            donor_ids=donor_ids,
            donor_world=donor,
            receiver_world=receiver,
            donor_crops=donor_crops,
            receiver_crops=receiver_crops,
            reserved_crops=reserved_crops,
            original_scores=original_scores,
        ))
        coverage.append(
            {
                "id": index,
                "stock_mse": original_mse,
                "donors": len(donor_ids),
                "receiver_fit_crops": len(receiver_crops),
                "receiver_reserved_crops": len(reserved_crops),
            }
        )
        print(
            f"Candidate {index}: {len(donor_ids)} owned donor splats, {len(receiver_crops)} fit crops, "
            f"{len(reserved_crops)} reserved positions, stock MSE {original_mse:.6g}",
            flush=True,
        )
    return sorted(viable, key=lambda repeat: -repeat.priority), coverage


def _fit_union_repeats(ownership, ranked, coverage, cfg):
    trials, pairs, occupied = [], [], []
    owned = np.zeros(len(ownership.positions), dtype=bool)
    for repeat in ranked:
        index = repeat.candidate["candidate_index"]
        bounds = [
            (world.mean(0), np.linalg.norm(world - world.mean(0), axis=1).max())
            for world in (repeat.donor_world, repeat.receiver_world)
        ]
        if any(np.linalg.norm(center - previous) < 1.4 * (radius + size)
               for center, radius in bounds for previous, size in occupied):
            trials.append({"candidate_index": index, "reason": "Overlaps a higher-ranked pair's region"})
            continue
        donor_ids = repeat.donor_ids
        receiver_ids = ownership.find(repeat.receiver_world, repeat.receiver_crops, minimum=24)
        if (len(receiver_ids) < 24 or np.intersect1d(donor_ids, receiver_ids).size
                or owned[donor_ids].any() or owned[receiver_ids].any()):
            trials.append({
                "candidate_index": index,
                "reason": "Each side needs sufficiently supported and exclusively owned splats",
                "receiver_splats": len(receiver_ids),
            })
            continue
        occupied.extend(bounds)
        owned[donor_ids] = owned[receiver_ids] = True
        pairs.append({
            "candidate": repeat.candidate,
            "donor_ids": donor_ids,
            "receiver_ids": receiver_ids,
            "stock": repeat.original_scores,
            "receiver": {"world": repeat.receiver_world, "train": repeat.receiver_crops,
                         "reserved": repeat.reserved_crops, "side": "receiver"},
            "donor": {"world": repeat.donor_world, "train": repeat.donor_crops, "reserved": [], "side": "donor"},
        })
    selection = [pair[side] for pair in pairs for side in ("receiver", "donor")]
    report = {
        "coverage": coverage, "trials": trials, "candidates": [pair["candidate"] for pair in pairs],
        "donor_splats": sum(len(pair["donor_ids"]) for pair in pairs),
        "receiver_splats": sum(len(pair["receiver_ids"]) for pair in pairs),
    }
    if not pairs:
        return None, selection, report, None
    fitted, details, control = _fit_union_pairs(ownership.data, ownership.original, pairs, cfg)
    return fitted, selection, {**report, "fit": details}, control


def _fit_transfer_repeats(ownership, ranked, coverage, method):
    from scipy.spatial import cKDTree

    data, original, positions = ownership.data, ownership.original, ownership.positions
    color_only = method == "color"

    def measure(fitted, reserved_crops, original_crops):
        crops = score_repeat_crops(data, fitted, reserved_crops)
        before, after, wins = _compare_crops(crops, original_crops)
        return 1 - after / before, wins

    trials, accepted = [], []
    for repeat in ranked:
        candidate = repeat.candidate
        reserved_crops = repeat.reserved_crops
        donor = {key: value[repeat.donor_ids].clone() for key, value in original.items()}
        rotation = np.asarray(candidate["rotation"])
        translation = np.asarray(candidate["translation"])
        scale = candidate["scale"]
        alternatives = []
        if color_only:
            receiver_ids = ownership.find(repeat.receiver_world, repeat.receiver_crops)
            if not len(receiver_ids):
                trials.append({"candidate_index": candidate["candidate_index"],
                               "reason": "No owned receiver splats for the base-color edit"})
                continue
            receiver_ids = np.sort(receiver_ids)
            centers = transform_centers(donor["means"], rotation, translation, scale)
            _, nearest = cKDTree(centers.cpu().numpy()).query(positions[receiver_ids])
            # Keep the original SH projection's rounding for strength screening.
            donor_base = rotate_harmonics(donor, rotation)[0].cpu()[nearest]
            base = original["features_dc"]
            receiver_rows = torch.from_numpy(receiver_ids).to(base.device)
            receiver_base = base[receiver_rows].cpu()
            copied = base.clone()
            color_scene = {**original, "features_dc": copied}
            for strength in TRANSFER_STRENGTHS:
                copied[receiver_rows] = receiver_base.lerp(donor_base, strength).to(base)
                alternatives.append((*measure(color_scene, reserved_crops, repeat.original_scores), strength))
        else:
            additions = transform_gaussians(donor, rotation, translation, scale)
            alpha = additions["opacities"].sigmoid()
            fitted = {key: torch.cat((value, additions[key])) for key, value in original.items()}
            for strength in TRANSFER_STRENGTHS:
                fitted["opacities"][len(positions):] = (alpha * strength).clamp(1e-6, 1 - 1e-6).logit()
                alternatives.append((*measure(fitted, reserved_crops, repeat.original_scores), strength))

        eligible = [row for row in alternatives if row[1] > len(reserved_crops) / 2]
        reduction, wins, weight = max(eligible, key=lambda row: row[0]) if eligible else alternatives[0]
        strength_key = "blend" if color_only else "alpha_multiplier"
        trials.append(
            {
                "candidate_index": candidate["candidate_index"],
                "error_reduction": reduction,
                "views_improved": wins,
                "views": len(reserved_crops),
                ("base_color_blend" if color_only else "transfer_weight"): weight,
                "alternatives": [
                    {strength_key: strength, "error_reduction": gain, "views_improved": count}
                    for gain, count, strength in alternatives
                ],
            }
        )
        if reduction <= 0.005 or wins <= len(reserved_crops) / 2:
            continue
        if color_only:
            edit_fields = {"owned_receiver_ids": receiver_ids, "receiver_rows": receiver_rows,
                           "color_edit": receiver_base.lerp(donor_base, weight).to(base)}
        else:
            additions["opacities"] = (alpha * weight).clamp(1e-6, 1 - 1e-6).logit()
            edit_fields = {"additions": additions}
        accepted.append(
            {
                "score": reduction,
                "candidate": candidate,
                "train": repeat.receiver_crops,
                "reserved": reserved_crops,
                "world": repeat.receiver_world,
                "comparison": repeat.original_scores,
                "owned_donor_ids": repeat.donor_ids,
                **edit_fields,
            }
        )

    fitted, selected, combined_trials = _select_transfers(data, original, accepted, color_only)
    report = {
        "coverage": coverage,
        "trials": trials,
        "combined_trials": combined_trials,
        "candidates": [edit["candidate"] for edit in selected],
    }
    if not selected:
        return None, [], report, None
    if not color_only:
        for edit in selected:
            edit["owned_receiver_ids"] = ownership.find(edit["world"], edit["train"])
        if not any(len(edit["owned_receiver_ids"]) for edit in selected):
            report["skip_reason"] = "No original receiver splats qualified for the matched frozen control"
            return None, [], report, None
    return fitted, selected, report, None


def _compose_transfer(original, edits, color_only):
    if color_only:
        base = original["features_dc"].clone()
        for edit in edits:
            base[edit["receiver_rows"]] = edit["color_edit"]
        return {**original, "features_dc": base}
    return {
        key: torch.cat((value, *(edit["additions"][key] for edit in edits)))
        for key, value in original.items()
    }


def _select_transfers(data, original, accepted, color_only):
    selected = []
    for edit in sorted(accepted, key=lambda item: -item["score"]):
        world = edit["world"]
        center = world.mean(0)
        radius = np.linalg.norm(world - center, axis=1).max()
        if any(
            np.linalg.norm(center - other["center"]) < 1.4 * (radius + other["radius"])
            for other in selected
        ):
            continue
        selected.append({**edit, "center": center, "radius": radius})

    fitted = None
    combined_trials = {}
    while selected:
        fitted = _compose_transfer(original, selected, color_only)
        retained = []
        for edit in selected:
            combined = score_repeat_crops(data, fitted, edit["reserved"])
            original_crops = edit["comparison"]
            before, after, wins = _compare_crops(combined, original_crops)
            passes = bool(after < 0.995 * before and wins > len(original_crops) / 2)
            index = edit["candidate"]["candidate_index"]
            combined_trials[index] = {
                "candidate_index": index,
                "error_reduction": 1 - after / before,
                "views_improved": wins,
                "views": len(original_crops),
                "passed": passes,
            }
            if passes:
                retained.append(edit)
        if len(retained) == len(selected):
            break
        # Removing an edit can change the rendered score of a surviving patch.
        selected = retained
    return fitted, selected, list(combined_trials.values())


def rank_repeats(data, tracks, candidates):
    if not candidates:
        return None, [], []
    ownership = _SplatOwnership(data, tracks["camera_stations"])
    return ownership, *_rank_repeats(ownership, tracks, candidates)


def fit_rgb_repeats(ownership, ranked, coverage, method, cfg):
    if ownership is None:
        report = {"coverage": coverage, "trials": [], "candidates": []}
        if method == "union":
            report.update(donor_splats=0, receiver_splats=0)
        else:
            report["combined_trials"] = []
        return None, [], report, None
    if method == "union":
        return _fit_union_repeats(ownership, ranked, coverage, cfg)
    return _fit_transfer_repeats(ownership, ranked, coverage, method)
