"""Joint repeated-patch fitting with a matched independent-template control."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.config import TEXTURE_METHODS, TextureConfig
from gamesplat.gaussian_ply import export_gaussian_ply
from gamesplat.io import write_json
from gamesplat.ns.donor_layout import patch_frame, transfer_layout
from gamesplat.ns.texture_prior import PriorScene, artifact_scene, crop_camera
from gamesplat.shared_template import SH_C0, InstancedGaussianParameters, rotation_quaternion
from gamesplat.texture import NoTextureCandidates
from gamesplat.texture_prior import (
    build_prior_candidates,
    model_error_confidence,
    pixel_intersect,
    pixel_project,
    pixel_visible,
    plane_depth_allowance,
    sample_at,
)


def eligible_template_groups(data, original, observations, ownership_root, minimum_ownership=.95,
                             settings=None, candidates=None):
    """Select a source and receiver using exclusively saved training evidence."""
    ownership_root = Path(ownership_root)
    report = json.loads((ownership_root/"ownership_report.json").read_text())
    ownership = np.load(ownership_root/"ownership.npz")
    cfg = settings or TextureConfig()
    if candidates is None:
        candidates, _ = build_prior_candidates(
            observations, whole_chart=True, fuse_views=True,
            equal_resolution_consensus=cfg.equal_resolution_consensus,
            detail_donor_ratio=cfg.detail_donor_ratio,
        )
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


def receiver_appearance_on_donor_basis(data, original, options, candidate, world, group, phase_shift=None,
                                       *, retain_dc=False):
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
    if not retain_dc:
        rgb = sample_at(candidate["receiver"], uv*(candidate["receiver"].shape[0]-1))
        values["features_dc"] = torch.as_tensor((rgb-.5)/SH_C0, device=data.device,
                                                dtype=original["means"].dtype)
    receiver_ids = torch.as_tensor(group["receiver_indices"], device=data.device)
    nearest = torch.cdist(values["means"], original["means"][receiver_ids]).argmin(-1)
    values["features_rest"] = original["features_rest"][receiver_ids[nearest]].clone()
    return values, uv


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


def fit_donor_detail_residual(data, original, observations, candidate, group, batches, *, bands=None):
    """Calibrate a frequency-gated donor color correction on the existing splats."""
    model = data.model
    metadata = candidate["metadata"]
    location = metadata["receiver_view"], metadata["pair"], metadata["receiving_side"]
    n = candidate["target"].shape[0]
    reference = cv2.resize(observations["renders"][location], (n, n), interpolation=cv2.INTER_AREA)
    support = candidate["canonical_support"]
    # Extend the receiver render with the aligned donor outside verified support
    # so missing data cannot create a step edge in the Fourier residual.
    difference = (candidate["target"]-reference)*support[..., None]
    window = np.outer(np.hanning(n), np.hanning(n))
    spectrum = np.fft.fft2(difference*window[..., None], axes=(0, 1))
    ids = torch.as_tensor(group["receiver_indices"], device=data.device)
    origin, u, v, _, _ = patch_frame(candidate["world"])
    uv = (original["means"][ids].cpu().numpy()-origin)@np.linalg.pinv(np.stack([u, v], -1)).T
    u_weight, v_weight = np.clip(uv, 0., 1.).T
    basis = np.stack([(1-u_weight)*(1-v_weight), u_weight*(1-v_weight),
                      (1-u_weight)*v_weight, u_weight*v_weight])
    basis = torch.as_tensor(basis, device=data.device, dtype=original["features_dc"].dtype)[..., None]
    bands = {"sampling": candidate["band"]} if bands is None else bands
    changes = []
    for band in bands.values():
        detail = np.fft.ifft2(spectrum*band[..., None], axes=(0, 1)).real.astype(np.float32)
        detail *= window[..., None]
        correction = sample_at(detail, uv*(n-1)).clip(-.03, .03)/SH_C0
        changes.append(basis*basis.new_tensor(correction))
    changes = torch.cat(changes)

    def parameters(delta):
        dc = original["features_dc"].clone()
        dc[ids] += delta
        return {**original, "features_dc": dc}

    def load(values):
        model.gauss_params = torch.nn.ParameterDict({
            name: torch.nn.Parameter(value, requires_grad=False) for name, value in values.items()
        })

    # With geometry and opacity fixed, compositing is linear in DC up to
    # clipping. Measure each low-dimensional spatial basis response directly.
    units = [parameters(delta) for delta in changes]
    original_parameters = model.gauss_params
    receiver_batches = [batch for batch in batches if batch["instance"] == 1]
    grams, projections, counts = [], [], []
    with torch.no_grad():
        for batch in receiver_batches:
            load(original)
            baseline = model.get_outputs(batch["camera"])["rgb"]
            responses = []
            for unit in units:
                load(unit)
                response = model.get_outputs(batch["camera"])["rgb"]-baseline
                responses.append(response*batch["valid"].sqrt())
            response = torch.stack(responses).flatten(1, 2).permute(2, 0, 1)
            error = ((batch["image"]-baseline)*batch["valid"].sqrt()).reshape(-1, 3).T
            grams.append((response@response.transpose(-1, -2)).cpu().numpy())
            projections.append((response@error[..., None])[..., 0].cpu().numpy())
            counts.append(float(batch["valid"].sum()))
    model.gauss_params = original_parameters
    grams, projections = np.stack(grams), np.stack(projections)

    def solve(gram, rhs):
        gain = np.zeros_like(rhs)
        diagonal = np.diagonal(gram, axis1=-2, axis2=-1)
        regularization = .05*diagonal.mean(axis=-1) + 1e-12
        for _ in range(40):
            for i in range(gain.shape[-1]):
                gradient = rhs[:, i]-(gram[:, i]*gain).sum(-1)
                gain[:, i] = np.clip((gradient+diagonal[:, i]*gain[:, i]) /
                                     (diagonal[:, i]+regularization), 0., 1.)
        return gain

    cross_view_gain = 0.
    if len(grams) >= 4:
        for fold in (np.arange(len(grams)) % 2 == 0, np.arange(len(grams)) % 2 == 1):
            gain = solve(grams[~fold].sum(0), projections[~fold].sum(0))
            cross_view_gain += (2*np.sum(projections[fold]*gain)
                                - np.einsum("ci,vcij,cj->", gain, grams[fold], gain))
    cross_view_gain /= 3*max(sum(counts), 1.)
    gain = solve(grams.sum(0), projections.sum(0)) if cross_view_gain > 0 else np.zeros_like(projections[0])
    delta = (changes*changes.new_tensor(gain.T)[:, None, :]).sum(0)
    evidence_gains = dict(zip(bands, gain.T.reshape(-1, 4, 3).tolist()))
    return parameters(delta), {"channel_gain_by_evidence": evidence_gains, "training_crops": len(receiver_batches),
                               "training_cross_view_mse_reduction": float(cross_view_gain)}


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


def run_shared_template(output, audit=None, ownership=None,
                        iterations=1000, warmup=150, native=True, minimum_ownership=.95, seed=46,
                        decay=False, appearance_ablation=False, receiver_only_control=False,
                        control_only=False, donor_geometry_control=False, color_only_sharing=False,
                        phase_shift_control=False, *, data=None, audit_path=None, ownership_path=None,
                        methods=None, settings=None, observations=None, candidates=None):
    cfg = settings or TextureConfig()
    if settings is not None:
        cfg.validate()
        iterations, warmup, seed = cfg.iterations, cfg.warmup, cfg.seed
        decay, minimum_ownership = cfg.decay, cfg.minimum_ownership
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not 200 <= iterations <= 3000 or not 0 <= warmup < iterations:
        raise ValueError("Bounded matched-template experiment requires 200–3000 iterations")
    output.mkdir(parents=True)
    if audit_path is None and audit is None:
        raise ValueError("run_shared_template requires audit_path or audit")
    if ownership_path is None and ownership is None:
        raise ValueError("run_shared_template requires ownership_path or ownership")
    audit_root = Path(audit_path) if audit_path is not None else Path("/data/texture_prior")/audit
    ownership_root = Path(ownership_path) if ownership_path is not None else Path("/data/texture_prior")/ownership
    if observations is None:
        with np.load(audit_root/"observations.npz") as archive:
            observations = {key: archive[key] for key in ("images", "renders", "visible", "world",
                                                           "intrinsics", "poses", "base_support")}
    scene, source_run = artifact_scene(json.loads((audit_root/"audit.json").read_text()))
    ownership_report = json.loads((ownership_root/"ownership_report.json").read_text())
    if artifact_scene(ownership_report) != (scene, source_run) or ownership_report["audit"] != audit:
        raise ValueError("Ownership audit belongs to a different scene, checkpoint or observation audit")
    data = data if data is not None else PriorScene(scene, source_run)
    if (data.scene, data.source_run) != (scene, source_run):
        raise ValueError("Observation audit belongs to a different scene or checkpoint")
    model = data.model
    original = {k: v.detach().clone() for k, v in model.gauss_params.items()}
    selections = eligible_template_groups(data, original, observations, ownership_root,
                                          minimum_ownership, cfg, candidates)
    chosen = None
    residual_scores = []
    use_residual = methods is not None and "donor_detail_residual" in methods
    projected_methods = {"donor_projected_fit", "receiver_color_fit", "donor_projected_delta"}
    native_methods = {"donor_native_fit", "receiver_native_fit"}
    layout_methods = {"donor_layout_residual", "shifted_layout_residual", "receiver_layout_residual",
                      "donor_material_residual"}
    use_projected = bool(projected_methods.intersection(methods or ()))
    use_delta = methods is not None and "donor_projected_delta" in methods
    use_native = bool(native_methods.intersection(methods or ()))
    if use_projected:
        from gamesplat.ns.projected_texture import bake_color_delta, color_fit, screen_projected_colors
    if use_native:
        from gamesplat.ns.native_texels import screen_native_texels
        from gamesplat.ns.projected_texture import fit_native_guides, screen_native_guides, surface_bake_basis

    best_score = float("-inf")
    native_basis = None
    for candidate, worlds, options, group in selections:
        try:
            batches = template_training_crops(data, observations, candidate, worlds, group, cfg.local_depth_tolerance)
        except NoTextureCandidates:
            continue
        if not (use_residual or use_projected or use_native):
            chosen = (candidate, worlds, options, group, batches, None)
            break
        if use_native:
            if cfg.native_texture_model == "native_texels":
                fit = screen_native_texels(observations, candidate, batches)
            else:
                fit = screen_native_guides(observations, candidate, batches, cfg.native_texture_model)
            if fit is None:
                continue
            metrics = fit[1]
            basis = None
            if cfg.native_bake_basis == "surface":
                basis = surface_bake_basis(original, worlds[1], group["receiver_indices"],
                                           fit[0]["receiver"], observations["poses"])
                if basis is None:
                    continue
            score = metrics["shared"]["error_reduction"]-max(
                metrics["receiver"]["error_reduction"], metrics["raw_receiver_error_reduction"],
            )
        elif use_projected:
            bands = residual_frequency_bands(observations, candidate)
            fit = screen_projected_colors(data, original, candidate, group, observations, batches, bands, seed,
                                          delta=use_delta)
            if fit is None:
                continue
            metrics = fit[2]
            if use_delta:
                score = metrics["delta_roi_baseline_cross_view_mse"]-metrics["delta_roi_cross_view_mse"]
            else:
                score = (min(metrics["baseline_cross_view_mse"], metrics["control_cross_view_mse"])
                         - metrics["donor_cross_view_mse"])
        else:
            bands = residual_frequency_bands(observations, candidate)
            fit = fit_donor_detail_residual(data, original, observations, candidate, group, batches, bands=bands)
            metrics = fit[1]
            score = metrics["training_cross_view_mse_reduction"]
        residual_scores.append({"pair": group["pair"], **metrics})
        if score > best_score:
            best_score = score
            chosen = (candidate, worlds, options, group, batches, fit)
            if use_native:
                native_basis = basis
    if chosen is None:
        raise NoTextureCandidates("No training-verified repeated group has a reliable common template")
    candidate, worlds, options, group, batches, selected_fit = chosen
    if use_projected or use_residual or use_native:
        name = ("native_candidates.json" if use_native else
                "projected_candidates.json" if use_projected else "residual_candidates.json")
        write_json(output/name, residual_scores)
    projected_fit = selected_fit
    if use_native and use_projected:
        bands = residual_frequency_bands(observations, candidate)
        projected_fit = screen_projected_colors(data, original, candidate, group, observations, batches, bands, seed,
                                                delta=use_delta)
        if projected_fit is None:
            raise NoTextureCandidates("Selected native chart does not support a projected fit")
    if use_delta:
        scores = projected_fit[2]
        if scores["delta_roi_cross_view_mse"] >= scores["delta_roi_baseline_cross_view_mse"]:
            raise NoTextureCandidates("Donor color correction did not improve withheld training views")
    write_json(output/"group.json", group)
    np.savez_compressed(output/"receiving_charts.npz", world=np.asarray([worlds[1]]))
    print(f"Shared template group: {group['source_count']} canonical splats, "
          f"{len(batches)} observed crops, {group['exported_gaussians']} exported splats", flush=True)

    rng = np.random.default_rng(seed)
    schedule = []
    while len(schedule) < iterations:
        schedule.extend(rng.permutation(len(batches)).tolist())
    schedule = schedule[:iterations]
    results, initial_values = {}, None
    own_initialization = (receiver_only_initialization(data, original, observations, candidate, worlds, group)
                          if receiver_only_control or (methods and "receiver_only_template" in methods) else None)
    geometry_initialization = (receiver_appearance_on_donor_basis(data, original, options, candidate, worlds[1], group)
                               if donor_geometry_control or (methods and "donor_basis_self_color" in methods) else None)
    shifted_initialization = (receiver_appearance_on_donor_basis(data, original, options, candidate, worlds[1], group,
                                                               phase_shift=[.37, .41])
                              if phase_shift_control or (methods and "phase_shifted_basis_self_color" in methods)
                              else None)
    modes = [("independent_template", False, False), ("shared_template", True, False)]
    if appearance_ablation:
        modes.append(("shared_material", True, True))
    if color_only_sharing:
        modes.append(("shared_color", True, True))
    if receiver_only_control:
        modes.append(("receiver_only_template", False, False))
    if donor_geometry_control:
        modes.append(("donor_basis_self_color", False, False))
    if phase_shift_control:
        modes.append(("phase_shifted_basis_self_color", False, False))
    if control_only:
        if not (receiver_only_control or donor_geometry_control or color_only_sharing or phase_shift_control):
            raise ValueError("Control-only run requires an explicit control")
        modes = [m for m in modes if m[0] in ("receiver_only_template", "donor_basis_self_color", "shared_color",
                                             "phase_shifted_basis_self_color")]
    if methods is not None:
        supported = {*TEXTURE_METHODS, "receiver_only_template", "phase_shifted_basis_self_color"}
        if not methods or len(set(methods)) != len(methods) or any(m not in supported for m in methods):
            raise ValueError("Specify distinct supported texture methods")
        modes = [(m, m in {"shared_template", "shared_material", "shared_color"},
                  m in {"shared_material", "shared_color"}) for m in methods]
    projected_bakes = {}
    for label, shared, independent_harmonics in modes:
        if label == "donor_detail_residual" or label in projected_methods | native_methods | layout_methods:
            if label == "donor_detail_residual":
                if use_projected or use_native:
                    bands = residual_frequency_bands(observations, candidate)
                    baked, metrics = fit_donor_detail_residual(
                        data, original, observations, candidate, group, batches, bands=bands,
                    )
                else:
                    baked, metrics = selected_fit
            elif label in native_methods:
                guides, metrics = selected_fit
                mode = "shared" if label == "donor_native_fit" else "receiver"
                weights = metrics[mode]["weights"]
                baked, bake_stats = fit_native_guides(data, original, group["receiver_indices"],
                                                     guides[mode], weights, iterations, seed, basis=native_basis)
                metrics = {**metrics, **bake_stats, "applied_weights": weights}
            elif label in layout_methods:
                from gamesplat.ns.layout_residual import fit_layout_residual

                if label == "receiver_layout_residual":
                    count = group["source_count"]
                    receiver, _ = receiver_only_initialization(data, original, observations, candidate, worlds,
                                                               group, additions_count=count)
                    addition = {key: value[-count:] for key, value in receiver.items()}
                else:
                    phase = [.37, .41] if label == "shifted_layout_residual" else None
                    addition, _ = receiver_appearance_on_donor_basis(data, original, options, candidate, worlds[1],
                                                                    group, phase_shift=phase,
                                                                    retain_dc=label == "donor_material_residual")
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
        params = InstancedGaussianParameters(original, **options, shared=shared,
                         independent_harmonics=independent_harmonics,
                         independent_geometry=label == "shared_color",
                         translation_limit=cfg.pose_translation_limit, angle_limit=cfg.pose_rotation_limit,
                         tangent_offset_limit=cfg.tangent_offset_limit, normal_offset_limit=cfg.normal_offset_limit,
                         scale_limit=cfg.scale_limit, rotation_limit=cfg.rotation_limit, opacity_limit=cfg.opacity_limit,
                         light_gain_limit=cfg.light_gain_limit, light_bias_limit=cfg.light_bias_limit,
                         geometry_regularization=cfg.geometry_regularization,
                         color_regularization=cfg.color_regularization,
                         lighting_regularization=cfg.lighting_regularization).to(data.device)
        if label == "receiver_only_template":
            params.set_independent_instance(1, *own_initialization)
        elif label == "donor_basis_self_color":
            params.set_independent_instance(1, *geometry_initialization)
        elif label == "phase_shifted_basis_self_color":
            params.set_independent_instance(1, *shifted_initialization)
        model.gauss_params = params
        materialized = params.materialize()
        if label in ("receiver_only_template", "donor_basis_self_color", "phase_shifted_basis_self_color"):
            pass
        elif initial_values is None:
            initial_values = materialized
        else:
            for key in original:
                if not torch.equal(initial_values[key], materialized[key]):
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
                elif decay:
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
        retained_count = len(options["retained"])
        for key in original:
            if not torch.equal(baked[key][:retained_count], original[key][options["retained"]]):
                raise ValueError("Joint template changed frozen background parameters")
        torch.save({name: p.detach().cpu() for name, p in params.named_parameters()},
                   output/f"{label}-trainables.pt")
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
        np.savez_compressed(output/f"{label}-parameters.npz", **{k: v.cpu().numpy() for k, v in baked.items()})
        results[label] = {"bake_max_rgb_error": bake_error, "exported_gaussians": len(baked["means"]),
                          "background_unchanged": True,
                          "shared_geometry": shared and label != "shared_color", "shared_dc": shared,
                          "shared_higher_order_sh": shared and not independent_harmonics,
                          "instance_rotations": params._pose()[0].detach().cpu().tolist(),
                          "instance_translations": params._pose()[1].detach().cpu().tolist()}
        write_json(output/f"{label}-training.json", results[label])
    write_json(output/"prior_report.json", {
        "scene": scene, "source_run": source_run,
        "source_run_dir": str(data.run_dir), "dataset": str(data.dataset_path),
        "audit": audit, "group": group, "iterations": iterations, "warmup": warmup,
        "seed": seed,
        "decay": decay, "appearance_ablation": appearance_ablation,
        "receiver_only_control": receiver_only_control, "control_only": control_only,
        "donor_geometry_control": donor_geometry_control,
        "color_only_sharing": color_only_sharing,
        "phase_shift_control": phase_shift_control,
        "results": results, "local_depth_tolerance": cfg.local_depth_tolerance,
        "candidates": [candidate["metadata"]], "training_crops": len(batches),
        "protocol": ("Fitted on original training photographs and reprojected training-view texture guides. "
                     "Matched color fits use the same basis and schedule. Exports use standard PLY parameters."
                     if use_native or use_projected or use_residual else
                     "Aligned, phase-shifted, and receiver-only overlays use the same primitive count and schedule. "
                     "Training photographs supervise their opacity and color. Exports use standard PLY parameters."
                     if layout_methods.intersection(methods or ()) else
                     "Joint shared and independent templates use identical initialization, count and schedule. "
                     "Receiver-only and donor-basis/self-color controls change initialization at matched count. "
                     "Fits use training photographs. Exports use standard PLY parameters.")})
    return {"output": str(output), "results": results}
