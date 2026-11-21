"""Transfer owned Gaussian primitives between verified 3D repeat instances."""

import cv2
import numpy as np
import torch

from gamesplat.ns.layout_residual import fit_layout_residual
from gamesplat.ns.projected_texture import ReceiverColors
from gamesplat.ns.texture_prior import crop_camera
from gamesplat.shared_template import quaternion_product, rotation_quaternion
from gamesplat.texture_prior import pixel_project


def fit_rgb_repeats(data, tracks, candidates, method, seed, continued=None):
    """Score transfers on reserved training positions and combine disjoint edits."""
    from gsplat.cuda._wrapper import spherical_harmonics
    from scipy.spatial import cKDTree

    seed_only = method == "donor_initialization"
    donor_photos = method == "donor_photo_overlay"
    replace = method == "donor_replacement"
    old = data.model.gauss_params
    original = {key: value.detach() for key, value in old.items()}
    positions = original["means"].cpu().numpy()
    radii = original["scales"].exp().amax(1).cpu().numpy()
    alpha = original["opacities"].sigmoid().flatten().cpu().numpy()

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
        camera, _, (x0, y0, x1, y1) = crop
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

    def fit_replacement(additions, batch_rows, ids, radius, steps):
        class BlendedRepeat(ReceiverColors):
            def __init__(self):
                self.base_count = len(original["means"])
                self.receiver_ids = torch.as_tensor(ids, device=data.device)
                extra = torch.arange(len(additions["means"]), device=data.device) + self.base_count
                merged = {
                    key: torch.cat((value, additions[key])) for key, value in original.items()
                }
                super().__init__(merged, extra)
                self.imported_alpha = torch.nn.Parameter(
                    (additions["opacities"].detach() - 2.2).clamp(-5.0, -0.5).clone()
                )
                self.hide = torch.nn.Parameter(original["opacities"].new_full((len(ids), 1), -4.0))
                self.position = torch.nn.Parameter(original["means"].new_zeros((1, 3)))

            def __getitem__(self, name):
                values = self.original[name]
                if name == "opacities":
                    amount = 3.4 * (
                        self.hide.sigmoid() - self.hide.new_tensor(-4.0).sigmoid()
                    ).clamp_min(0)
                    baseline = values[: self.base_count].index_add(0, self.receiver_ids, -amount)
                    return torch.cat((baseline, self.imported_alpha))
                if name == "means":
                    return torch.cat(
                        (
                            values[: self.base_count],
                            values[self.base_count :] + 0.035 * radius * self.position.tanh(),
                        )
                    )
                return super().__getitem__(name)

        layer = BlendedRepeat()
        rates = [0.007, 0.032, 0.02, 0.015]
        optimizer = torch.optim.Adam(
            [
                {"params": [layer.delta], "lr": rates[0]},
                {"params": [layer.imported_alpha], "lr": rates[1]},
                {"params": [layer.hide], "lr": rates[2]},
                {"params": [layer.position], "lr": rates[3]},
            ]
        )
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            references = [data.model.get_outputs(row["camera"])["rgb"] for row in batch_rows]
        data.model.gauss_params = layer
        try:
            for step in range(steps):
                if step % len(batch_rows) == 0:
                    order = rng.permutation(len(batch_rows))
                i = order[step % len(batch_rows)]
                row = batch_rows[i]
                optimizer.zero_grad(set_to_none=True)
                image = data.model.get_outputs(row["camera"])["rgb"]
                weight = row["roi"]
                area = 3 * weight.sum()
                error = ((image - row["image"]).square() * weight).sum() / area
                spill = ((image - references[i]).square() * (row["valid"] - weight)).sum() / area
                regularization = (
                    0.002 * layer.delta.square().mean() + 0.0003 * layer.position.square().mean()
                )
                if len(ids):
                    regularization += 0.00015 * layer.hide.sigmoid().mean()
                (error + 0.7 * spill + regularization).backward()
                optimizer.step()
                with torch.no_grad():
                    layer.imported_alpha.clamp_(-9.0, 0.6)
                    layer.delta.clamp_(-0.24, 0.24)
                    layer.hide.clamp_(-9.0, 3.0)
                for group, rate in zip(optimizer.param_groups, rates):
                    group["lr"] = rate * (1 - 0.9 * (step + 1) / steps)
            return layer.materialize()
        finally:
            data.model.gauss_params = old

    def spatial_primitives(world):
        radius = float(np.linalg.norm(world - world.mean(0), axis=1).max())
        within = np.flatnonzero(
            (np.linalg.norm(positions - world.mean(0), axis=1) < 1.25 * radius)
            & (radii < 0.28 * radius)
            & (alpha > 0.015)
        )
        distances = cKDTree(world).query(positions[within])[0]
        return within[distances < 0.32 * radius]

    def rotate_harmonics(values, rotation):
        coeff = torch.cat((values["features_dc"][:, None], values["features_rest"]), dim=1)
        count = coeff.shape[1]
        degree = round(np.sqrt(count)) - 1
        angles = np.arange(4 * count, dtype=np.float32)
        x = (2 * angles + 1) / len(angles) - 1
        radial = np.sqrt(1 - x * x)
        directions = tensor(
            np.stack(
                (radial * np.cos(angles * 2.399963), radial * np.sin(angles * 2.399963), x), axis=1
            )
        )
        translated = directions @ tensor(rotation)

        def design(rays):
            columns = []
            for first in range(0, count, 3):
                identity = tensor(np.eye(count, dtype=np.float32)[:, first : first + 3])
                if identity.shape[1] < 3:
                    identity = torch.nn.functional.pad(identity, (0, 3 - identity.shape[1]))
                basis = identity[None].expand(len(rays), -1, -1).contiguous()
                columns.append(spherical_harmonics(degree, rays.contiguous(), basis))
            return torch.cat(columns, dim=1)[:, :count]

        base = design(directions)
        target = design(translated)
        change = (torch.linalg.pinv(base) @ target).detach()
        if (base @ change - target).abs().max() > 1.0e-4:
            raise ValueError("Rotation failed the directional appearance check")
        rotated = change @ coeff
        return rotated[:, 0], rotated[:, 1:]

    def learn_source_colors(ids, rows, steps):
        basis = ReceiverColors(original, ids)
        moments = torch.optim.Adam([basis.delta], lr=0.004)
        ordering = np.random.default_rng(seed)
        render_rows = []
        with torch.no_grad():
            for row in qualify_rows(rows, count=6):
                rgb = data.model.get_outputs(row["camera"])["rgb"]
                render_rows.append((row, rgb))
        data.model.gauss_params = basis
        try:
            for step in range(steps):
                if step % len(render_rows) == 0:
                    order = ordering.permutation(len(render_rows))
                row, base = render_rows[order[step % len(render_rows)]]
                moments.zero_grad(set_to_none=True)
                rgb = data.model.get_outputs(row["camera"])["rgb"]
                weight = row["roi"]
                area = 3 * weight.sum()
                photo = ((rgb - row["image"]).square() * weight).sum() / area
                spill = ((rgb - base).square() * (row["valid"] - weight)).sum() / area
                loss = photo + 0.65 * spill + 0.003 * basis.delta.square().mean()
                loss.backward()
                moments.step()
                with torch.no_grad():
                    basis.delta.clamp_(-0.14, 0.14)
                moments.param_groups[0]["lr"] = 0.004 * (1 - 0.85 * (step + 1) / steps)
            return basis["features_dc"][ids].detach().clone()
        finally:
            data.model.gauss_params = old

    def make_additions(ids, candidate, learned_color=None):
        values = {key: value[ids].clone() for key, value in original.items()}
        if learned_color is not None:
            values["features_dc"] = learned_color
        rotation = np.array(candidate["rotation"])
        translation = np.array(candidate["translation"])
        scale = candidate["scale"]
        values["means"] = scale * (values["means"] @ tensor(rotation).T) + tensor(translation)
        values["scales"] += np.log(scale)
        rotation_vector = cv2.Rodrigues(rotation)[0].ravel()
        values["quats"] = quaternion_product(
            rotation_quaternion(tensor(rotation_vector)), values["quats"]
        )
        values["features_dc"], values["features_rest"] = rotate_harmonics(values, rotation)
        return values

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
                    crops.append({"camera_index": b["index"], "mse": mse, "pixels": pixels})
        finally:
            data.model.gauss_params = old
        return crops

    def pooled(crops):
        error = np.average([row["mse"] for row in crops], weights=[row["pixels"] for row in crops])
        return max(float(error), 1e-12)

    coverage = []
    viable = []
    for candidate in candidates if seed_only else candidates[:45]:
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
        best_control = stock
        if continued is not None:
            control = errors(continued, test)
            best_control = [{**a, "mse": min(a["mse"], b["mse"])} for a, b in zip(stock, control)]
        priority = (
            pooled(best_control)
            * np.log2(min(5, candidate["donor_sampling_ratio"]))
            * min(2.0, np.sqrt(len(test) * len(train)) / 4)
        )
        viable.append((priority, candidate, ids, train, test, receiver, best_control, source))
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

    accepted = []
    trials = []
    for item in sorted(viable, key=lambda row: -row[0])[: None if seed_only else 12]:
        _, candidate, ids, train, reserved, receiver, comparison, source = item
        edited = np.empty(0, dtype=np.int64)
        learned = learn_source_colors(ids, source, 80) if donor_photos else None
        additions = make_additions(ids, candidate, learned)
        if replace:
            eligible = spatial_primitives(receiver)
            if len(eligible):
                edited = owned_primitives(eligible, train)
            radius = float(np.linalg.norm(receiver - receiver.mean(0), axis=1).max())
            fitted = fit_replacement(additions, train, edited, radius, 160)
        elif seed_only:
            additions["opacities"] = (
                (additions["opacities"].sigmoid() * 0.35).clamp(1e-6, 1 - 1e-6).logit()
            )
            fitted = {key: torch.cat((value, additions[key])) for key, value in original.items()}
        else:
            fitted, _ = fit_layout_residual(
                data, original, additions, train, 80 if donor_photos else 160, seed
            )

        result = measure(fitted, reserved, comparison, 1.0)
        if seed_only:
            alpha = fitted["opacities"][len(positions) :].sigmoid()
            alternatives = [result]
            for weight in (0.25, 0.5, 0.75):
                fitted["opacities"][len(positions) :] = (
                    (alpha * weight).clamp(1e-6, 1 - 1e-6).logit()
                )
                alternatives.append(measure(fitted, reserved, comparison, weight))
            eligible = [row for row in alternatives if row[1] > len(reserved) / 2]
            result = max(eligible, key=lambda row: row[0]) if eligible else result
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
        if reduction <= (0.005 if seed_only else 0.01) or wins <= len(reserved) / 2:
            continue
        accepted.append(
            {
                "score": reduction,
                "candidate": candidate,
                "train": train,
                "reserved": reserved,
                "world": receiver,
                "comparison": comparison,
                "edited": edited,
                "opacity": fitted["opacities"][edited].detach().clone(),
                "additions": {
                    key: value[len(positions) :].detach().clone() for key, value in fitted.items()
                },
            }
        )

    def combine(edits):
        merged = {
            key: torch.cat((value, *(edit["additions"][key] for edit in edits)))
            for key, value in original.items()
        }
        for edit in edits:
            merged["opacities"][edit["edited"]] = edit["opacity"]
        return merged

    selected = []
    for edit in sorted(accepted, key=lambda item: -item["score"]):
        world = edit["world"]
        center = world.mean(0)
        radius = np.linalg.norm(world - center, axis=1).max()
        if any(
            np.linalg.norm(center - other["center"]) < 1.4 * (radius + other["radius"])
            or np.intersect1d(edit["edited"], other["edited"]).size
            for other in selected
        ):
            continue
        selected.append({**edit, "center": center, "radius": radius})

    fitted = combine(selected) if selected else None
    retained = []
    for edit in selected:
        combined = errors(fitted, edit["reserved"])
        control = edit["comparison"]
        if (
            pooled(combined) < (0.995 if seed_only else 0.99) * pooled(control)
            and sum(a["mse"] < b["mse"] for a, b in zip(combined, control)) > len(control) / 2
        ):
            retained.append(edit)
    report = {
        "coverage": coverage,
        "trials": trials,
        "candidates": [edit["candidate"] for edit in retained],
    }
    if not retained:
        return None, [], report
    return combine(retained), retained, report
