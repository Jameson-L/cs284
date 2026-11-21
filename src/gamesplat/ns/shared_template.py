"""Joint repeated-patch fitting with a matched independent-template control."""

import json

import cv2
import numpy as np
import torch

from gamesplat.config import UNION_ABLATIONS, UNION_METHODS
from gamesplat.gaussian_ply import export_gaussian_ply
from gamesplat.io import write_json
from gamesplat.ns.donor_layout import patch_frame, transfer_layout
from gamesplat.ns.texture_prior import artifact_scene, crop_camera
from gamesplat.shared_template import (
    SH_C0, InstancedGaussianParameters, canonical_gaussians, rotation_quaternion,
)
from gamesplat.texture import NoTextureCandidates
from gamesplat.texture_prior import (
    model_error_confidence,
    pixel_intersect,
    pixel_project,
    pixel_visible,
    plane_depth_allowance,
    sample_at,
)


def eligible_template_groups(data, original, ownership_root, cfg, candidates):
    """Select a source and receiver using saved training evidence."""
    report = json.loads((ownership_root/"ownership_report.json").read_text())
    ownership = np.load(ownership_root/"ownership.npz")
    minimum_ownership = cfg.minimum_ownership
    by_pair = {(c["metadata"]["pair"], c["metadata"]["receiving_side"]): c for c in candidates}
    ranked = []
    for row in report["charts"]:
        score = row.get("priority")
        if score is None:
            donor_error, receiver_error = row["source_receiver_mse"]
            metadata = row["metadata"]
            score = max(receiver_error-donor_error, 0)*np.sqrt(metadata["donor_resolution"]/metadata["receiver_resolution"])
        ranked.append((score, row))
    ranked.sort(key=lambda item: -item[0])
    means = original["means"].detach().cpu().numpy()
    radii = original["scales"].detach().exp().max(-1).values.cpu().numpy()
    alpha = original["opacities"].detach().sigmoid().flatten().cpu().numpy()

    for score, row in ranked:
        if score <= 0:
            continue
        pair = row["pair"]
        key = pair, row["metadata"].get("receiving_side", 1)
        if key not in by_pair:
            continue
        candidate = by_pair[key]
        worlds = [candidate["donor_world"], candidate["world"]]
        indices, uv_values = [], []
        frames, extents, offsets = [], [], []
        for side, name in enumerate(("donor", "receiver")):
            world = worlds[side]
            origin, u, v, normal, frame = patch_frame(world)
            extent = min(np.linalg.norm(u), np.linalg.norm(v))
            uv = (means-origin)@np.linalg.pinv(np.stack([u, v], -1)).T
            ratio, seen = ownership[f"pair_{pair}_{name}_ratio"], ownership[f"pair_{pair}_{name}_seen"]
            spatial = ((uv > 0).all(-1) & (uv < 1).all(-1)
                       & (abs((means-world.mean((0, 1)))@normal) < cfg.local_depth_tolerance*extent)
                       & (radii < cfg.maximum_gaussian_size*extent) & (alpha > cfg.minimum_opacity))
            ids = np.flatnonzero(spatial & (ratio >= minimum_ownership) & (seen >= cfg.minimum_seen_views))
            indices.append(ids); uv_values.append(uv[ids]); frames.append(frame); extents.append(extent)
            index = candidate["metadata"][name+"_view"]
            _, valid = data.batch(index)
            k, pose = data.calibration(index)
            with torch.no_grad():
                baseline = data.model.get_outputs(data.camera(index))
            xy, z = pixel_project(world, k, pose)
            _, visible = pixel_visible(world, k, pose, baseline["depth"][..., 0].cpu().numpy(),
                         baseline["accumulation"][..., 0].cpu().numpy(), valid[..., 0].cpu().numpy())
            if visible.sum() < 128:
                break
            actual = pose[:3, 3]+(world-pose[:3, 3])*(sample_at(baseline["depth"][..., 0].cpu().numpy(), xy)
                                                    /np.maximum(z, 1e-8))[..., None]
            offsets.append(float(np.median(((actual-origin)@normal)[visible])))
        if (len(offsets) != 2 or min(map(len, indices)) < cfg.minimum_primitives
                or len(indices[0]) > cfg.maximum_template_gaussians):
            continue
        if np.intersect1d(*indices).size:
            continue
        try:
            _, rotation, scale = transfer_layout(means[indices[0]], worlds[0], worlds[1],
                                candidate["metadata"]["alignment"], offsets[0], offsets[1])
        except ValueError:
            continue  # A nonmetric match is not a reusable Gaussian instance.
        # Prototype shares world-frame SH and therefore starts with parallel,
        # similarly oriented material instances. Large rotations need SH rotation.
        rotation_angle = np.rad2deg(np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1)))
        if rotation_angle > cfg.maximum_instance_rotation:
            continue
        mapped, _, _ = transfer_layout(means[indices[0]], worlds[0], worlds[1],
                            candidate["metadata"]["alignment"], offsets[0], offsets[1])
        translation = np.mean(mapped-means[indices[0]]@rotation.T*scale, axis=0)
        remove = np.unique(np.concatenate(indices))
        retained = np.setdiff1d(np.arange(len(means)), remove)
        source_center = worlds[0].mean((0, 1))
        centers = np.asarray([source_center, source_center@rotation.T*scale+translation])
        gains = np.asarray([np.ones(3), np.clip(candidate["receiver"].mean((0, 1))
                              /np.maximum(candidate["donor"].mean((0, 1)), .03), .4, 2.5)])
        metadata = {"pair": pair, "priority": float(score), "source_receiver_mse": row["source_receiver_mse"],
                    "candidate": candidate["metadata"], "source_indices": indices[0].tolist(),
                    "receiver_indices": indices[1].tolist(), "minimum_ownership": minimum_ownership,
                    "source_count": len(indices[0]), "receiver_count": len(indices[1]),
                    "normal_offsets": offsets, "initial_gain": gains.tolist(),
                    "initial_rotation_angle": float(rotation_angle),
                    "original_gaussians": len(means), "exported_gaussians": len(retained)+2*len(indices[0])}
        options = {"retained": torch.as_tensor(retained, device=data.device),
                   "source": torch.as_tensor(indices[0], device=data.device),
                   "rotations": np.asarray([np.eye(3), rotation]),
                   "translations": np.asarray([np.zeros(3), translation]), "scales": [1., scale],
                   "centers": centers, "frames": frames, "extents": extents,
                   "uv": uv_values[0], "gains": gains}
        yield candidate, worlds, options, metadata


def receiver_only_initialization(data, original, observations, candidate, worlds, group, *, additions_count=None):
    """Spend the same receiver budget using only its own training evidence.

    Keep the original receiver primitives and place additional thin splats where
    its training residual is high. No donor primitive parameter is consulted.
    The donor count determines only the matched capacity budget.
    """
    receiver_ids = torch.as_tensor(group["receiver_indices"], device=data.device)
    count = group["source_count"]-len(receiver_ids) if additions_count is None else additions_count
    if count <= 0:
        raise ValueError("Receiver-only capacity control requires a larger source budget")
    pair = group["pair"]
    side = candidate["metadata"]["receiving_side"]
    seen = observations["visible"][:, pair, side].astype(np.float64)
    residual = ((observations["images"][:, pair, side]-observations["renders"][:, pair, side])**2).mean(-1)
    error = (residual*seen).sum(0)/np.maximum(seen.sum(0), 1)
    support = observations["base_support"][pair] & (seen.sum(0) >= 2)
    weight = (error+.1*float(error[support].mean())+1e-8)*support
    cdf = np.cumsum(weight.ravel()); cdf /= cdf[-1]
    # Stratified deterministic sampling leaves training-order seeds comparable.
    cells = np.searchsorted(cdf, (np.arange(count)+.5)/count)
    yy, xx = np.divmod(cells, error.shape[1])
    jitter = np.mod(np.arange(count)[:, None]*np.array([.61803398875, .41421356237]), 1)-.5
    uv = (np.c_[xx, yy]+jitter)/np.array([error.shape[1]-1, error.shape[0]-1])
    uv = uv.clip(.001, .999)
    origin, u, v, _, frame = patch_frame(worlds[1])
    points = origin+uv[:, :1]*u+uv[:, 1:]*v
    index = candidate["metadata"]["receiver_view"]
    k, pose = data.calibration(index)
    with torch.no_grad():
        baseline = data.model.get_outputs(data.camera(index))
    xy, z = pixel_project(points, k, pose)
    depth = sample_at(baseline["depth"][..., 0].cpu().numpy(), xy)
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("Receiver-only initialization has invalid baseline depth")
    points = pose[:3, 3]+(points-pose[:3, 3])*(depth/np.maximum(z, 1e-8))[:, None]
    tensor = lambda a: torch.as_tensor(a, device=data.device, dtype=original["means"].dtype)
    points = tensor(points)
    nearest = torch.cdist(points, original["means"][receiver_ids]).argmin(-1)
    children = {name: value[receiver_ids[nearest]].clone() for name, value in original.items()}
    children["means"] = points
    sigma = .65*min(np.linalg.norm(u), np.linalg.norm(v))/np.sqrt(count)
    children["scales"][:] = tensor([sigma, sigma, .1*sigma]).log()
    q = rotation_quaternion(tensor(cv2.Rodrigues(frame)[0].ravel()))
    children["quats"][:] = q
    children["opacities"][:] = -2.
    rgb = sample_at(candidate["receiver"], uv*(candidate["receiver"].shape[0]-1))
    children["features_dc"] = (tensor(rgb)-.5)/SH_C0
    parameters = {name: torch.cat([value[receiver_ids], children[name]], 0) for name, value in original.items()}
    original_uv = ((original["means"][receiver_ids].cpu().numpy()-origin)
                   @np.linalg.pinv(np.stack([u, v], -1)).T)
    return parameters, np.concatenate([original_uv, uv])


def receiver_appearance_on_donor_basis(data, original, options, candidate, world, group, phase_shift=None):
    """Place the donor's spatial basis with receiver-side appearance terms."""
    params = InstancedGaussianParameters(original, **options, shared=False).to(data.device)
    start = len(options["retained"])+group["source_count"]
    values = {name: value[start:].clone() for name, value in params.materialize().items()}
    origin, u, v, _, _ = patch_frame(world)
    uv = (values["means"].cpu().numpy()-origin)@np.linalg.pinv(np.stack([u, v], -1)).T
    if phase_shift is not None:
        shifted = np.mod(uv+np.asarray(phase_shift), 1.)
        movement = (shifted-uv)[:, :1]*u+(shifted-uv)[:, 1:]*v
        values["means"] += torch.as_tensor(movement, device=data.device, dtype=values["means"].dtype)
        uv = shifted
    rgb = sample_at(candidate["receiver"], uv*(candidate["receiver"].shape[0]-1))
    values["features_dc"] = torch.as_tensor((rgb-.5)/SH_C0, device=data.device,
                                            dtype=original["means"].dtype)
    receiver_ids = torch.as_tensor(group["receiver_indices"], device=data.device)
    nearest = torch.cdist(values["means"], original["means"][receiver_ids]).argmin(-1)
    values["features_rest"] = original["features_rest"][receiver_ids[nearest]].clone()
    return values, uv


def union_initialization(original, options, world, group, *, donor_only=False):
    """Pool both instances in donor coordinates or split donor splats at equal count."""
    donor_ids = options["source"]
    receiver_count = group["receiver_count"]
    if donor_only:
        order = original["opacities"][donor_ids].flatten().argsort(descending=True, stable=True)
        additional = torch.arange(receiver_count, device=donor_ids.device) % len(order)
        ids = torch.cat((torch.arange(len(order), device=donor_ids.device), order[additional]))
        template = {name: value[donor_ids[ids]] for name, value in original.items()}
        duplicates = torch.bincount(ids, minlength=len(order))[ids, None]
        # Split peak opacity among the colocated copies.
        log_transmittance = -torch.nn.functional.softplus(template["opacities"]) / duplicates
        split = (-torch.expm1(log_transmittance)).clamp(1e-7, 1 - 1e-7).logit()
        template["opacities"] = torch.where(duplicates > 1, split, template["opacities"])
    else:
        means = original["means"]
        receiver_ids = torch.as_tensor(group["receiver_indices"], device=means.device)
        receiver = {name: value[receiver_ids] for name, value in original.items()}
        rotation = options["rotations"][1]
        quaternion = rotation_quaternion(means.new_tensor(cv2.Rodrigues(rotation)[0].ravel()))
        canonical_receiver = canonical_gaussians(
            receiver, means.new_tensor(rotation), means.new_tensor(options["translations"][1]),
            means.new_tensor(options["scales"][1]), quaternion,
            means.new_tensor(options["gains"][1]),
        )
        template = {
            name: torch.cat((value[donor_ids], canonical_receiver[name]))
            for name, value in original.items()
        }
    origin, u, v, _, _ = patch_frame(world)
    uv = (template["means"].cpu().numpy() - origin) @ np.linalg.pinv(np.stack((u, v)))
    return template, {**options, "uv": uv}


def residual_frequency_bands(observations, candidate):
    """Use the best training view of each patch to identify reconstruction errors."""
    m = candidate["metadata"]
    n = candidate["target"].shape[0]
    receiver = m["receiver_view"], m["pair"], m["receiving_side"]
    donor = m["donor_view"], m["pair"], m["donor_side"]
    resize = lambda chart: cv2.resize(chart, (n, n), interpolation=cv2.INTER_AREA)
    shift = np.asarray(m["alignment"], dtype=np.float32)
    donor_color = resize(observations["images"][donor])
    donor_error = resize(observations["images"][donor]-observations["renders"][donor])
    donor_error = cv2.warpAffine(donor_error, shift, (n, n),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    donor_color = cv2.warpAffine(donor_color, shift, (n, n),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    receiver_color = resize(observations["images"][receiver])
    gain = cv2.GaussianBlur(receiver_color, (0, 0), 6)/np.maximum(cv2.GaussianBlur(donor_color, (0, 0), 6), .03)
    support = candidate["canonical_support"] & (resize(observations["visible"][receiver].astype(np.float32)) > .99)
    donor_mask = resize(observations["visible"][donor].astype(np.float32))
    support &= cv2.warpAffine(donor_mask, shift, (n, n),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > .99
    error_band = model_error_confidence(receiver_color-resize(observations["renders"][receiver]),
                                        donor_error*gain.clip(.4, 2.5), candidate["donor_confidence"], support)
    # The sampling band already covers frequencies missing from the view.
    error_band *= 1-candidate["band"]
    return {"sampling": candidate["band"], "reconstruction": error_band}


def template_training_crops(data, observations, candidate, worlds, group, local_depth_tolerance,
                            *, minimum_chart_coverage=.7):
    batches = []
    sides = [candidate["metadata"]["donor_side"], candidate["metadata"]["receiving_side"]]
    for instance, (world, side) in enumerate(zip(worlds, sides)):
        pair = group["pair"]
        normal = patch_frame(world)[3]
        plane = {"center": world.mean((0, 1)), "normal": normal}
        extent = min(np.linalg.norm(world[0, -1]-world[0, 0]), np.linalg.norm(world[-1, 0]-world[0, 0]))
        for index in range(len(data.train)):
            if observations["visible"][index, pair, side].mean() < minimum_chart_coverage:
                continue
            crop = crop_camera(data, index, world, padding=24)
            if crop is None:
                continue
            camera, chart_grid, bounds = crop
            x0, y0, x1, y1 = bounds
            image, valid = data.batch(index)
            image, valid = image[y0:y1, x0:x1].clone(), valid[y0:y1, x0:x1].clone()
            k, pose = data.calibration(index)
            xy, _ = pixel_project(world, k, pose)
            roi = np.zeros((y1-y0, x1-x0), np.uint8)
            cv2.fillConvexPoly(roi, np.round(cv2.convexHull(xy.reshape(-1, 2).astype(np.float32))
                                           -[x0, y0]).astype(np.int32), 1)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            _, z = pixel_intersect(np.stack([xx, yy], -1), k, pose, plane)
            with torch.no_grad():
                baseline = data.model.get_outputs(camera)
            allowed = np.minimum(.05*z, plane_depth_allowance(z, pose, plane, local_depth_tolerance*extent))
            roi &= ((z > 0) & (abs(baseline["depth"][..., 0].cpu().numpy()-z) < allowed)
                    & (baseline["accumulation"][..., 0].cpu().numpy() > .85)).astype(np.uint8)
            roi = torch.as_tensor(roi[..., None], device=data.device)*valid
            if int(roi.sum()) < 32:
                continue
            batches.append({"index": index, "instance": instance, "camera": camera,
                            "image": image, "valid": valid, "roi": roi, "chart_grid": chart_grid,
                            "bounds": bounds, "baseline_rgb": baseline["rgb"]})
    if not all(any(b["instance"] == i for b in batches) for i in range(2)):
        raise NoTextureCandidates("Both instances require training observations")
    return batches


def run_shared_template(output, data, audit_path, ownership_path, cfg, observations, candidates):
    """Fit configured texture methods using the selected training observations."""
    output.mkdir(parents=True)
    iterations, warmup, seed = cfg.iterations, cfg.warmup, cfg.seed
    methods = [cfg.method, *cfg.compare_methods]
    union_requested = set(methods).intersection(UNION_ABLATIONS)
    scene, source_run = artifact_scene(json.loads((audit_path/"audit.json").read_text()))
    ownership_report = json.loads((ownership_path/"ownership_report.json").read_text())
    if artifact_scene(ownership_report) != (scene, source_run) or ownership_report["audit"] != audit_path.name:
        raise ValueError("Ownership audit belongs to a different scene, checkpoint or observation audit")
    if (data.scene, data.source_run) != (scene, source_run):
        raise ValueError("Observation audit belongs to a different scene or checkpoint")
    model = data.model
    original = {k: v.detach().clone() for k, v in model.gauss_params.items()}
    selections = eligible_template_groups(data, original, ownership_path, cfg, candidates)
    chosen = None
    scores = []
    projected_methods = {"donor_projected_fit", "receiver_color_fit", "donor_projected_delta"}
    layout_methods = {"donor_layout_residual", "shifted_layout_residual", "receiver_layout_residual"}
    use_projected = bool(projected_methods.intersection(methods))
    use_delta = "donor_projected_delta" in methods
    if use_projected:
        from gamesplat.ns.projected_texture import bake_color_delta, color_fit, screen_projected_colors
    if cfg.layout_fit_screen:
        from gamesplat.ns.layout_residual import compare_layouts

    best_score = float("-inf")
    for candidate, worlds, options, group in selections:
        if union_requested and group["source_count"] + group["receiver_count"] > cfg.maximum_template_gaussians:
            continue
        try:
            batches = template_training_crops(
                data, observations, candidate, worlds, group, cfg.local_depth_tolerance,
                minimum_chart_coverage=.5 if cfg.layout_fit_screen else .7,
            )
        except NoTextureCandidates:
            continue
        if cfg.layout_fit_screen:
            n = group["source_count"]
            receiver_batches = [batch for batch in batches if batch["instance"] == 1]
            if n < 1.6*group["receiver_count"] or len(receiver_batches) < 10:
                continue
            donor, _ = receiver_appearance_on_donor_basis(data, original, options, candidate, worlds[1], group)
            receiver, _ = receiver_only_initialization(
                data, original, observations, candidate, worlds, group, additions_count=n,
            )
            gain, mean_db = compare_layouts(
                data, original, donor, {key: value[-n:] for key, value in receiver.items()},
                receiver_batches, seed,
            )
            scores.append({"pair": group["pair"], "pooled_gain": gain, "mean_gain_db": mean_db})
            if gain > 0 and mean_db > 0 and gain > best_score:
                best_score = gain
                chosen = (candidate, worlds, options, group, batches, None)
            continue
        if not use_projected:
            chosen = (candidate, worlds, options, group, batches, None)
            break
        bands = residual_frequency_bands(observations, candidate)
        fit = screen_projected_colors(data, original, candidate, group, observations, batches, bands, seed,
                                      delta=use_delta)
        if fit is None:
            continue
        metrics = fit[2]
        score = (metrics["delta_roi_baseline_cross_view_mse"]-metrics["delta_roi_cross_view_mse"]
                 if use_delta else min(metrics["baseline_cross_view_mse"], metrics["control_cross_view_mse"])
                 - metrics["donor_cross_view_mse"])
        scores.append({"pair": group["pair"], **metrics})
        if score > best_score:
            best_score = score
            chosen = (candidate, worlds, options, group, batches, fit)
    if chosen is None:
        raise NoTextureCandidates("No training-verified repeated group supports the selected fit")
    candidate, worlds, options, group, batches, projected_fit = chosen
    if use_projected or cfg.layout_fit_screen:
        write_json(output/"fit_selection.json", scores)
    if use_delta:
        scores = projected_fit[2]
        if scores["delta_roi_cross_view_mse"] >= scores["delta_roi_baseline_cross_view_mse"]:
            raise NoTextureCandidates("Donor color correction did not improve withheld training views")
    write_json(output/"group.json", group)
    np.savez_compressed(output/"receiving_charts.npz", world=np.asarray([worlds[1]]))
    print(f"Template group: {group['source_count']} donor and {group['receiver_count']} receiver splats, "
          f"{len(batches)} training crops", flush=True)

    rng = np.random.default_rng(seed)
    schedule = []
    while len(schedule) < iterations:
        schedule.extend(rng.permutation(len(batches)).tolist())
    schedule = schedule[:iterations]
    results, initial_values = {}, {}
    initializations = {}
    if union_requested.intersection(UNION_METHODS):
        initializations["union"] = union_initialization(original, options, worlds[0], group)
    if "matched_donor_template" in union_requested:
        initializations["matched_donor"] = union_initialization(
            original, options, worlds[0], group, donor_only=True,
        )
    projected_bakes = {}
    for label in methods:
        if label in projected_methods | layout_methods:
            if label in layout_methods:
                from gamesplat.ns.layout_residual import fit_layout_residual

                if label == "receiver_layout_residual":
                    count = group["source_count"]
                    receiver, _ = receiver_only_initialization(data, original, observations, candidate, worlds,
                                                               group, additions_count=count)
                    addition = {key: value[-count:] for key, value in receiver.items()}
                else:
                    phase = [.37, .41] if label == "shifted_layout_residual" else None
                    addition, _ = receiver_appearance_on_donor_basis(data, original, options, candidate, worlds[1],
                                                                    group, phase_shift=phase)
                receiver_batches = [batch for batch in batches if batch["instance"] == 1]
                baked, metrics = fit_layout_residual(data, original, addition, receiver_batches, iterations, seed)
            else:
                target, strength, metrics = projected_fit
                receiver_batches = [batch for batch in batches if batch["instance"] == 1]
                weights = (0., strength) if label == "donor_projected_delta" else (
                    strength if label == "donor_projected_fit" else 0.,
                )
                for weight in weights:
                    if weight not in projected_bakes:
                        projected_bakes[weight] = color_fit(
                            data, original, group["receiver_indices"], receiver_batches,
                            target, weight, iterations, seed,
                        )
                if label == "donor_projected_delta":
                    baked = bake_color_delta(original, projected_bakes[strength], projected_bakes[0.],
                                             metrics["delta_gain"])
                    changed = baked["features_dc"].ne(original["features_dc"]).any(-1)
                    metrics = {**metrics, "applied_donor_strength": strength,
                               "edited_primitives": int(changed.sum())}
                else:
                    baked = projected_bakes[weights[0]]
                    metrics = {**metrics, "applied_donor_strength": weights[0]}
            model.gauss_params = torch.nn.ParameterDict({
                name: torch.nn.Parameter(value, requires_grad=False) for name, value in baked.items()
            })
            export_gaussian_ply(model, output/f"{label}.ply", filter_opacity=False)
            results[label] = {**metrics, "exported_gaussians": len(baked["means"]),
                              "background_unchanged": True, "geometry_unchanged": not metrics.get("added_splats", 0)}
            model.gauss_params = torch.nn.ParameterDict({
                name: torch.nn.Parameter(value, requires_grad=False) for name, value in original.items()
            })
            continue
        initialization = "donor"
        if label in UNION_METHODS:
            initialization = "union"
        elif label == "matched_donor_template":
            initialization = "matched_donor"
        template, instance_options = initializations.get(initialization, (None, options))
        shared = label not in {"independent_template", "independent_union"}
        independent_harmonics = label in {
            "shared_material", "shared_color", "shared_union", "matched_donor_template",
        }
        params = InstancedGaussianParameters(original, **instance_options, shared=shared,
                         canonical_template=template,
                         independent_harmonics=independent_harmonics,
                         independent_geometry=label == "shared_color",
                         translation_limit=cfg.pose_translation_limit, angle_limit=cfg.pose_rotation_limit,
                         tangent_offset_limit=cfg.tangent_offset_limit, normal_offset_limit=cfg.normal_offset_limit,
                         scale_limit=cfg.scale_limit, rotation_limit=cfg.rotation_limit, opacity_limit=cfg.opacity_limit,
                         light_gain_limit=cfg.light_gain_limit, light_bias_limit=cfg.light_bias_limit,
                         geometry_regularization=cfg.geometry_regularization,
                         color_regularization=cfg.color_regularization,
                         lighting_regularization=cfg.lighting_regularization).to(data.device)
        model.gauss_params = params
        retained_count = len(options["retained"])
        if initialization not in initial_values:
            initial_values[initialization] = {
                key: value[retained_count:].detach().clone() for key, value in params.items()
            }
        else:
            for key, value in params.items():
                if not torch.equal(initial_values[initialization][key], value[retained_count:]):
                    raise ValueError("Shared and independent arms must start with identical rendered parameters")
        optimizer = torch.optim.Adam([
            {"params": [params.colors], "lr": 0., "target_lr": cfg.color_lr},
            {"params": [params.harmonics], "lr": 0., "target_lr": cfg.harmonic_lr},
            {"params": [params.offset, params.log_size, params.orientation], "lr": 0., "target_lr": cfg.geometry_lr},
            {"params": [params.alpha], "lr": 0., "target_lr": cfg.opacity_lr},
            {"params": [params.pose_translation, params.pose_rotation], "lr": cfg.pose_lr},
            {"params": [params.light_gain, params.light_bias], "lr": cfg.lighting_lr},
        ], eps=1e-10)
        for opt in optimizer.param_groups:
            opt["base_lr"] = opt.get("target_lr", opt["lr"])
        for step, batch_id in enumerate(schedule):
            for opt in optimizer.param_groups:
                if "target_lr" in opt and step < warmup:
                    opt["lr"] = 0.
                elif cfg.decay:
                    progress = max(0., (step-warmup)/max(iterations-warmup-1, 1))
                    factor = cfg.final_lr_factor+(1-cfg.final_lr_factor)*.5*(1+np.cos(np.pi*progress))
                    ramp = min(1., (step-warmup+1)/max(cfg.unfreeze_ramp, 1)) if "target_lr" in opt else 1.
                    opt["lr"] = opt["base_lr"]*factor*ramp
                else:
                    opt["lr"] = opt["base_lr"]
            batch = batches[batch_id]
            optimizer.zero_grad(set_to_none=True)
            rgb = model.get_outputs(batch["camera"])["rgb"]
            error = (rgb-batch["image"]).square()*batch["valid"]
            # A common pixel normalization preserves the evidence advantage of
            # close, well-resolved source observations over small weak crops.
            photo = error.sum()/(3*4096)
            loss = photo+params.regularization()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite joint-template objective")
            loss.backward()
            if step % 100 == 0 or step == iterations-1:
                row = {"step": step, "instance": batch["instance"], "photo": float(photo.detach()),
                       "color_gradient": float(params.colors.grad.norm()),
                       "pose_gradient": float(params.pose_translation.grad.norm()),
                       "pose_translation": params.pose_translation.detach().tanh().cpu().tolist()}
                print(f"{label}: {row}", flush=True)
            optimizer.step()
        baked = params.materialize()
        for key in original:
            if not torch.equal(baked[key][:retained_count], original[key][options["retained"]]):
                raise ValueError("Joint template changed frozen background parameters")
        # Verify the parameterized model and a plain standard-parameter model
        # render identically before exporting any PLY.
        with torch.no_grad():
            before = [model.get_outputs(batches[i]["camera"])["rgb"].detach().clone()
                      for i in (0, len(batches)-1)]
        model.gauss_params = torch.nn.ParameterDict({k: torch.nn.Parameter(v, requires_grad=False) for k, v in baked.items()})
        with torch.no_grad():
            bake_error = max(float((model.get_outputs(batches[i]["camera"])["rgb"]-image).abs().max())
                             for i, image in zip((0, len(batches)-1), before))
        if bake_error > 1e-6:
            raise ValueError("Materialized parameters differ from the shared-template renderer")
        export_gaussian_ply(model, output/f"{label}.ply", filter_opacity=False)
        results[label] = {"bake_max_rgb_error": bake_error, "exported_gaussians": len(baked["means"]),
                          "background_unchanged": True,
                          "template_initialization": initialization, "splats_per_instance": params.count,
                          "shared_geometry": shared and label != "shared_color", "shared_dc": shared,
                          "shared_higher_order_sh": shared and not independent_harmonics,
                          "instance_rotations": params._pose()[0].detach().cpu().tolist(),
                          "instance_translations": params._pose()[1].detach().cpu().tolist()}
        write_json(output/f"{label}-training.json", results[label])
    write_json(output/"prior_report.json", {
        "scene": scene, "source_run": source_run,
        "source_run_dir": str(data.run_dir), "dataset": str(data.dataset_path),
        "group": group, "iterations": iterations, "warmup": warmup, "seed": seed,
        "results": results, "local_depth_tolerance": cfg.local_depth_tolerance,
        "candidates": [candidate["metadata"]], "training_crops": len(batches),
        "protocol": ("Fitted on original training photographs and reprojected training-view texture guides. "
                     "Matched color fits use the same basis and schedule. Exports use standard PLY parameters."
                     if use_projected else
                     "Aligned, phase-shifted, and receiver-only overlays use the same primitive count and schedule. "
                     "Training photographs supervise their opacity and color. Exports use standard PLY parameters."
                     if layout_methods.intersection(methods) else
                     "Shared and independent copies of each template use the same initialization and schedule. "
                     "Fits use training photographs. Exports use standard PLY parameters.")})
    return {"output": str(output), "results": results}
