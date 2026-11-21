"""Transfer owned Gaussian primitives between verified 3D repeat instances."""

import cv2
import numpy as np
import torch

from gamesplat.ns.gaussian_transform import transform_gaussians
from gamesplat.ns.texture_scene import crop_camera
from gamesplat.projection import pixel_project


def fit_rgb_repeats(data, tracks, candidates, method, cfg):
    """Score transfers on reserved training positions and combine disjoint edits."""
    from scipy.spatial import cKDTree

    donor_method = method == "donor"
    old = data.model.gauss_params
    original = {key: value.detach() for key, value in old.items()}
    positions = original["means"].cpu().numpy()
    radii = original["scales"].exp().amax(1).cpu().numpy()
    original_alpha = original["opacities"].sigmoid().flatten().cpu().numpy()

    def make_state(values):
        return torch.nn.ParameterDict(
            {key: torch.nn.Parameter(value, requires_grad=False) for key, value in values.items()}
        )

    def tensor(x):
        return torch.as_tensor(x, device=data.device, dtype=original["means"].dtype)

    def visibility_batch(i, world):
        crop = crop_camera(data, i, world, padding=24)
        if crop is None:
            return None
        camera, (x0, y0, x1, y1) = crop
        image, valid = data.batch(i)
        image = image[y0:y1, x0:x1].clone()
        valid = valid[y0:y1, x0:x1].clone()
        k, pose = data.calibration(i)
        pixels, _ = pixel_project(world, k, pose)
        hull = cv2.convexHull(np.asarray(pixels - [x0, y0], np.float32))
        whole = data.manager.train_dataset.cameras
        if not 48 <= cv2.contourArea(hull) <= 0.17 * int(whole.height[i] * whole.width[i]):
            return None
        roi = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(roi, np.round(hull).astype(np.int32), 1)
        roi = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        roi = valid * tensor(roi[..., None])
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

    def row_views(ids, *, minimum=4):
        counts = np.zeros(len(tracks["training_names"]), int)
        for index in ids:
            start, end = tracks["offsets"][index : index + 2]
            counts[tracks["views"][start:end]] += 1
        return np.flatnonzero(counts >= minimum).tolist()

    def qualify_rows(batches, count=5):
        selected, stations = [], set()
        for batch in sorted(batches, key=lambda item: -int(item["roi"].sum())):
            sid = int(tracks["camera_stations"][batch["index"]])
            if sid in stations:
                continue
            stations.add(sid)
            selected.append(batch)
            if len(selected) >= count:
                break
        return selected

    def owned_primitives(candidate_ids, batches):
        basis = make_state(
            {**original, "features_rest": torch.zeros_like(original["features_rest"])}
        )
        dc = torch.nn.Parameter(torch.zeros_like(original["features_dc"]))
        basis["features_dc"] = dc
        local = np.zeros(len(candidate_ids), np.float32)
        total = np.zeros_like(local)
        seen = np.zeros(len(candidate_ids), int)
        try:
            data.model.gauss_params = basis
            for row in qualify_rows(batches):
                x0, y0, x1, y1 = row["bounds"]
                rgb = data.model.get_outputs(data.camera(row["index"]))["rgb"]
                valid = data.batch(row["index"])[1]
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
            data.model.gauss_params = old
        ratio = local / np.maximum(total, 1e-8)
        keep = (ratio >= 0.72) & (seen >= 2)
        indices = np.flatnonzero(keep)
        if len(indices) > 2500:
            indices = indices[np.argsort(-local[indices], kind="stable")[:2500]]
        return candidate_ids[indices]

    def spatial_primitives(world):
        radius = float(np.linalg.norm(world - world.mean(0), axis=1).max())
        within = np.flatnonzero(
            (np.linalg.norm(positions - world.mean(0), axis=1) < 1.25 * radius)
            & (radii < 0.28 * radius)
            & (original_alpha > 0.015)
        )
        distances = cKDTree(world).query(positions[within])[0]
        return within[distances < 0.32 * radius]

    def make_additions(ids, candidate):
        values = {key: value[ids].clone() for key, value in original.items()}
        return transform_gaussians(
            values, np.asarray(candidate["rotation"]), np.asarray(candidate["translation"]), candidate["scale"],
        )

    def get_batch_rows(indices, world):
        return [row for i in indices if (row := visibility_batch(i, world)) is not None]

    def errors(values, batches):
        data.model.gauss_params = make_state(values)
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

    def pooled(crops):
        error = np.average([row["mse"] for row in crops], weights=[row["pixels"] for row in crops])
        return max(float(error), 1e-12)

    coverage = []
    viable = []
    for candidate in candidates if donor_method else candidates[:45]:
        name_id = candidate["candidate_index"]
        donor = tracks["means"][candidate["source_ids"]]
        receiver = tracks["means"][candidate["receiver_ids"]]
        test_views = sorted({row["frame"] for row in candidate["reserved_verification"]["views"]})
        test = qualify_rows(get_batch_rows(test_views, receiver), count=9)
        train = get_batch_rows(row_views(candidate["receiver_ids"]), receiver)
        source = get_batch_rows(row_views(candidate["source_ids"]), donor)
        if (
            len(train) < 3
            or len({int(tracks["camera_stations"][r["index"]]) for r in train}) < 2
            or len(test) < 2
            or len(source) < 3
        ):
            coverage.append(
                {
                    "id": name_id,
                    "reason": "Insufficient usable donor, receiver, or reserved camera crops",
                }
            )
            continue
        within = spatial_primitives(donor)
        ids = owned_primitives(within, source) if len(within) >= 24 else ()
        if len(ids) < 24:
            coverage.append(
                {
                    "id": name_id,
                    "reason": "Too few consistently owned donor splats",
                    "donors": len(ids),
                }
            )
            continue
        stock = errors(original, test)
        priority = (
            pooled(stock)
            * np.log2(min(5, candidate["donor_sampling_ratio"]))
            * min(2.0, np.sqrt(len(test) * len(train)) / 4)
        )
        viable.append((priority, candidate, ids, train, test, receiver, stock, source))
        coverage.append(
            {
                "id": name_id,
                "stock_mse": pooled(stock),
                "donors": len(ids),
                "receiver_fit_crops": len(train),
                "receiver_reserved_crops": len(test),
            }
        )
        print(
            f"Candidate {name_id}: {len(ids)} owned donor splats, {len(train)} fit crops, "
            f"{len(test)} reserved positions, stock MSE {pooled(stock):.6g}",
            flush=True,
        )

    def measure(fitted, reserved, comparison, weight):
        crops = errors(fitted, reserved)
        wins = sum(a["mse"] < b["mse"] for a, b in zip(crops, comparison))
        return 1 - pooled(crops) / pooled(comparison), wins, weight

    ranked = sorted(viable, key=lambda row: -row[0])
    trials = []
    if not donor_method:
        from gamesplat.ns.repeat_template import fit_union

        for _, candidate, ids, train, reserved, receiver, comparison, source in ranked:
            within = spatial_primitives(receiver)
            receiver_ids = owned_primitives(within, train) if len(within) >= 24 else ()
            if len(receiver_ids) < 24 or np.intersect1d(ids, receiver_ids).size:
                trials.append({
                    "candidate_index": candidate["candidate_index"],
                    "reason": "Receiver splats must be sufficiently supported and disjoint from the donor",
                    "receiver_splats": len(receiver_ids),
                })
                continue
            print(f"Fitting union for verified 3D repeat {candidate['candidate_index']}", flush=True)
            fitted, details, control, control_details = fit_union(
                data, original, ids, receiver_ids, candidate, [*source, *train], cfg,
                donor_crops=len(source),
            )
            reduction, wins, _ = measure(fitted, reserved, comparison, 1.0)
            details.update(
                reserved_error_reduction=reduction, reserved_views_improved=wins, reserved_views=len(reserved),
            )
            selection = [
                {"world": receiver, "train": train, "reserved": reserved},
                {"world": tracks["means"][candidate["source_ids"]], "train": source, "reserved": []},
            ]
            return fitted, selection, {
                "coverage": coverage, "trials": trials, "candidates": [candidate],
                "donor_splats": len(ids), "receiver_splats": len(receiver_ids), "fit": details,
            }, (control, control_details)
        return None, [], {"coverage": coverage, "trials": trials, "candidates": []}, None

    accepted = []
    for _, candidate, ids, train, reserved, receiver, comparison, _ in ranked:
        additions = make_additions(ids, candidate)
        additions["opacities"] = (
            (additions["opacities"].sigmoid() * 0.35).clamp(1e-6, 1 - 1e-6).logit()
        )
        fitted = {key: torch.cat((value, additions[key])) for key, value in original.items()}
        alpha = fitted["opacities"][len(positions) :].sigmoid()
        alternatives = [measure(fitted, reserved, comparison, 1.0)]
        for weight in (0.25, 0.5, 0.75):
            fitted["opacities"][len(positions) :] = (
                (alpha * weight).clamp(1e-6, 1 - 1e-6).logit()
            )
            alternatives.append(measure(fitted, reserved, comparison, weight))
        eligible = [row for row in alternatives if row[1] > len(reserved) / 2]
        result = max(eligible, key=lambda row: row[0]) if eligible else alternatives[0]
        fitted["opacities"][len(positions) :] = (
            (alpha * result[2]).clamp(1e-6, 1 - 1e-6).logit()
        )
        reduction, wins, weight = result
        trials.append(
            {
                "candidate_index": candidate["candidate_index"],
                "error_reduction": reduction,
                "views_improved": wins,
                "views": len(reserved),
                "transfer_weight": weight,
            }
        )
        if reduction <= 0.005 or wins <= len(reserved) / 2:
            continue
        accepted.append(
            {
                "score": reduction,
                "candidate": candidate,
                "train": train,
                "reserved": reserved,
                "world": receiver,
                "comparison": comparison,
                "additions": {
                    key: value[len(positions) :].detach().clone() for key, value in fitted.items()
                },
            }
        )

    def combine(edits):
        return {
            key: torch.cat((value, *(edit["additions"][key] for edit in edits)))
            for key, value in original.items()
        }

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

    fitted = combine(selected) if selected else None
    retained = []
    for edit in selected:
        combined = errors(fitted, edit["reserved"])
        original_crops = edit["comparison"]
        if (
            pooled(combined) < 0.995 * pooled(original_crops)
            and sum(a["mse"] < b["mse"] for a, b in zip(combined, original_crops)) > len(original_crops) / 2
        ):
            retained.append(edit)
    report = {
        "coverage": coverage,
        "trials": trials,
        "candidates": [edit["candidate"] for edit in retained],
    }
    if not retained:
        return None, [], report, None
    if cfg.freeze:
        for edit in retained:
            within = spatial_primitives(edit["world"])
            edit["owned_receiver_ids"] = owned_primitives(within, edit["train"]) if len(within) else within
        if not any(len(edit["owned_receiver_ids"]) for edit in retained):
            report["skip_reason"] = "No original receiver splats qualified for the matched frozen control"
            return None, [], report, None
    return combine(retained), retained, report, None
