"""Joint repeated-patch fitting with a matched independent-template control."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.config import TEXTURE_METHODS, TextureConfig
from gamesplat.io import write_json
from gamesplat.ns.donor_layout import patch_frame, transfer_layout
from gamesplat.ns.material_refine import export_ply
from gamesplat.ns.texture_prior import PriorScene, artifact_scene, crop_camera
from gamesplat.shared_template import SH_C0, InstancedGaussianParameters, rotation_quaternion
from gamesplat.texture import NoTextureCandidates
from gamesplat.texture_prior import (
    build_prior_candidates,
    pixel_intersect,
    pixel_project,
    pixel_visible,
    plane_depth_allowance,
    sample_at,
)


def select_template_group(data, original, observations, ownership_root, minimum_ownership=.95, settings=None):
    """Select a source and receiver using exclusively saved training evidence."""
    ownership_root = Path(ownership_root)
    report = json.loads((ownership_root/"ownership_report.json").read_text())
    ownership = np.load(ownership_root/"ownership.npz")
    cfg = settings or TextureConfig()
    candidates, _ = build_prior_candidates(observations, whole_chart=True, fuse_views=True)
    by_pair = {c["metadata"]["pair"]: c for c in candidates if c["metadata"]["receiving_side"] == 1}
    ranked = []
    for row in report["charts"]:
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
        if pair not in by_pair:
            continue
        candidate = by_pair[pair]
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
        return candidate, worlds, options, metadata
    raise NoTextureCandidates("No training-verified repeated group has a reliable common template")


def receiver_only_initialization(data, original, observations, candidate, worlds, group):
    """Spend the same receiver budget using only its own training evidence.

    Keep the original receiver primitives and place additional thin splats where
    its training residual is high. No donor primitive parameter is consulted.
    The donor count determines only the matched capacity budget.
    """
    receiver_ids = torch.as_tensor(group["receiver_indices"], device=data.device)
    count = group["source_count"]-len(receiver_ids)
    if count <= 0:
        raise ValueError("Receiver-only capacity control requires a larger source budget")
    pair = group["pair"]
    seen = observations["visible"][:, pair, 1].astype(np.float64)
    residual = ((observations["images"][:, pair, 1]-observations["renders"][:, pair, 1])**2).mean(-1)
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
    """Retain the donor's spatial basis, replacing all its receiver-side SH."""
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


def run_shared_template(output, audit=None, ownership=None,
                        iterations=1000, warmup=150, native=True, minimum_ownership=.95, seed=46,
                        decay=False, appearance_ablation=False, receiver_only_control=False,
                        control_only=False, donor_geometry_control=False, color_only_sharing=False,
                        phase_shift_control=False, *, data=None, audit_path=None, ownership_path=None,
                        methods=None, settings=None):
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
    observations = np.load(audit_root/"observations.npz")
    scene, source_run = artifact_scene(json.loads((audit_root/"audit.json").read_text()))
    ownership_report = json.loads((ownership_root/"ownership_report.json").read_text())
    if artifact_scene(ownership_report) != (scene, source_run) or ownership_report["audit"] != audit:
        raise ValueError("Ownership audit belongs to a different scene, checkpoint or observation audit")
    data = data if data is not None else PriorScene(scene, source_run)
    if (data.scene, data.source_run) != (scene, source_run):
        raise ValueError("Observation audit belongs to a different scene or checkpoint")
    model = data.model
    original = {k: v.detach().clone() for k, v in model.gauss_params.items()}
    candidate, worlds, options, group = select_template_group(data, original, observations,
                                   ownership_root, minimum_ownership, cfg)
    write_json(output/"group.json", group)
    np.savez_compressed(output/"receiving_charts.npz", world=np.asarray([worlds[1]]))
    batches = []
    for instance, world in enumerate(worlds):
        pair = group["pair"]
        normal = patch_frame(world)[3]
        plane = {"center": world.mean((0, 1)), "normal": normal}
        extent = min(np.linalg.norm(world[0, -1]-world[0, 0]), np.linalg.norm(world[-1, 0]-world[0, 0]))
        for index in range(len(data.train)):
            if observations["visible"][index, pair, instance].mean() < .7:
                continue
            crop = crop_camera(data, index, world, padding=24)
            if crop is None:
                continue
            camera, _, bounds = crop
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
                baseline = model.get_outputs(camera)
            allowed = np.minimum(.05*z, plane_depth_allowance(z, pose, plane, cfg.local_depth_tolerance*extent))
            roi &= ((z > 0) & (abs(baseline["depth"][..., 0].cpu().numpy()-z) < allowed)
                    & (baseline["accumulation"][..., 0].cpu().numpy() > .85)).astype(np.uint8)
            roi = torch.as_tensor(roi[..., None], device=data.device)*valid
            if int(roi.sum()) < 32:
                continue
            batches.append({"index": index, "instance": instance, "camera": camera,
                            "image": image, "valid": valid, "roi": roi})
    if not all(any(b["instance"] == i for b in batches) for i in range(2)):
        raise NoTextureCandidates("Both instances require training observations")
    print(f"Shared template group: {group['source_count']} canonical splats, "
          f"{len(batches)} observed crops, {group['exported_gaussians']} exported splats", flush=True)

    def evaluate_training():
        totals = [{"squared_error": 0., "pixels": 0., "context_error": 0., "context_pixels": 0.} for _ in range(2)]
        with torch.no_grad():
            for b in batches:
                rgb = model.get_outputs(b["camera"])["rgb"]
                error = (rgb-b["image"]).square().mean(-1, keepdim=True)
                row = totals[b["instance"]]
                row["squared_error"] += float((error*b["roi"]).sum())
                row["pixels"] += float(b["roi"].sum())
                row["context_error"] += float((error*b["valid"]).sum())
                row["context_pixels"] += float(b["valid"].sum())
        return [{**r, "mse": r["squared_error"]/max(r["pixels"], 1),
                 "context_mse": r["context_error"]/max(r["context_pixels"], 1)} for r in totals]

    baseline_metrics = evaluate_training()
    write_json(output/"baseline_training.json", baseline_metrics)
    print(f"Original training: {baseline_metrics}", flush=True)
    rng = np.random.default_rng(seed)
    schedule = []
    while len(schedule) < iterations:
        schedule.extend(rng.permutation(len(batches)).tolist())
    schedule = schedule[:iterations]
    results, initial_values = {}, None
    own_initialization = (receiver_only_initialization(data, original, observations, candidate, worlds, group)
                          if receiver_only_control else None)
    geometry_initialization = (receiver_appearance_on_donor_basis(data, original, options, candidate, worlds[1], group)
                               if donor_geometry_control or (methods and "donor_basis_self_color" in methods) else None)
    shifted_initialization = (receiver_appearance_on_donor_basis(data, original, options, candidate, worlds[1], group,
                                                               phase_shift=[.37, .41])
                              if phase_shift_control else None)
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
        if not methods or len(set(methods)) != len(methods) or any(m not in TEXTURE_METHODS for m in methods):
            raise ValueError("Specify distinct supported texture methods")
        modes = [(m, m in {"shared_template", "shared_material", "shared_color"},
                  m in {"shared_material", "shared_color"}) for m in methods]
    for label, shared, independent_harmonics in modes:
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
        initial = evaluate_training()
        print(f"{label} initial training: {initial}", flush=True)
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
        trace = []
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
                trace.append(row); print(f"{label}: {row}", flush=True)
            optimizer.step()
        final = evaluate_training()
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
        export_ply(model, output/f"{label}.ply", filter_opacity=False)
        np.savez_compressed(output/f"{label}-parameters.npz", **{k: v.cpu().numpy() for k, v in baked.items()})
        results[label] = {"initial_training": initial, "final_training": final, "trace": trace,
                          "bake_max_rgb_error": bake_error, "exported_gaussians": len(baked["means"]),
                          "background_unchanged": True,
                          "shared_geometry": shared and label != "shared_color", "shared_dc": shared,
                          "shared_higher_order_sh": shared and not independent_harmonics,
                          "instance_rotations": params._pose()[0].detach().cpu().tolist(),
                          "instance_translations": params._pose()[1].detach().cpu().tolist()}
        write_json(output/f"{label}-training.json", results[label])
        print(f"{label} final training: {final}", flush=True)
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
        "baseline_training": baseline_metrics, "results": results, "local_depth_tolerance": cfg.local_depth_tolerance,
        "candidates": [candidate["metadata"]], "training_crops": len(batches),
        "protocol": "Joint shared versus independent templates have identical initialization/count/schedule. "
                    "Receiver-only and donor-basis/self-color controls change only initialization at matched count/schedule. "
                    "Original training photographs only; no donor target loss; standard PLY bake; final test untouched."})
    if native:
        from gamesplat.ns.native_prior_eval import evaluate_native

        return evaluate_native(output/"native", experiment=output.name, use_ply=True)
    return {"output": str(output), "results": results}


def evaluate_frozen_templates(output, experiments, primary_method="shared_material",
                              primary_control="receiver_only_template"):
    """Evaluate predeclared exports once on the separate final test split."""
    import hashlib

    from gamesplat.gaussian_ply import read_gaussian_ply
    from gamesplat.ns.native_prior_eval import evaluate_native
    from gamesplat.pipeline import safe_name

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= len(experiments) <= 6 or len(set(experiments)) != len(experiments):
        raise ValueError("Final evaluation requires a short fixed list of distinct experiments")
    output.mkdir(parents=True)
    frozen, reference_report, reference_charts, by_seed = [], None, None, {}
    allowed = {"independent_template", "shared_template", "shared_material", "shared_color",
               "receiver_only_template", "donor_basis_self_color", "phase_shifted_basis_self_color"}
    if primary_method not in allowed or primary_control not in allowed or primary_method == primary_control:
        raise ValueError("Declare distinct, known primary method and control before test access")
    for experiment in experiments:
        safe_name(experiment)
        root = Path("/data/texture_prior")/experiment
        report = json.loads((root/"prior_report.json").read_text())
        charts = np.load(root/"receiving_charts.npz")["world"]
        if reference_report is None:
            reference_report, reference_charts = report, charts
        else:
            if artifact_scene(report) != artifact_scene(reference_report):
                raise ValueError("Frozen experiments belong to different scenes or checkpoints")
            for key in ("audit", "iterations", "warmup", "local_depth_tolerance", "decay"):
                if report[key] != reference_report[key]:
                    raise ValueError("Reproducibility experiments have different method settings")
            for key in ("pair", "source_indices", "receiver_indices", "exported_gaussians"):
                if report["group"][key] != reference_report["group"][key]:
                    raise ValueError("Reproducibility experiments have different instance allocations")
            if not np.array_equal(charts, reference_charts):
                raise ValueError("Final evaluation must use identical predeclared receiving charts")
        models = {}
        if not report["results"] or not set(report["results"]).issubset(allowed):
            raise ValueError("Unknown frozen reconstruction arm")
        seed = report.get("seed", 46)
        seed_models = by_seed.setdefault(seed, {})
        for label in report["results"]:
            if label in seed_models:
                raise ValueError("Do not select among repeated fits with the same seed and method on test")
            ply = read_gaussian_ply(root/f"{label}.ply")
            saved = np.load(root/f"{label}-parameters.npz")
            if any(not np.array_equal(ply[k], saved[k]) for k in ply):
                raise ValueError("Exported PLY differs from the model selected using validation")
            hashes = {}
            for extension in ("ply", "parameters.npz"):
                path = root/(f"{label}.ply" if extension == "ply" else f"{label}-parameters.npz")
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024*1024), b""):
                        digest.update(chunk)
                hashes[extension] = digest.hexdigest()
            models[label] = {"hashes": hashes, "gaussians": len(ply["means"]), "ply_equals_evaluated_parameters": True}
            seed_models[label] = experiment
        frozen.append({"experiment": experiment, "seed": seed, "models": models})
    if len(by_seed) < 2:
        raise ValueError("Final evaluation requires at least two predeclared training orders")
    required = {primary_method, primary_control, "independent_template"}
    if any(not required.issubset(models) for models in by_seed.values()):
        raise ValueError("Every seed requires the primary method, capacity control and independent-copy control")
    # This manifest precedes access to any final-test RGB. No optimizer runs.
    write_json(output/"frozen_models.json", {"experiments": frozen, "by_seed": by_seed,
        "primary_method": primary_method, "primary_control": primary_control,
        "secondary_control": "independent_template",
        "protocol": "All fixed seeds and arms reported regardless of outcome; exact standard PLYs; no test-based model selection. "
                    "Primary comparison tests donor reuse beyond count; secondary tests continued sharing beyond donor initialization."})
    results = {}
    for experiment in experiments:
        results[experiment] = evaluate_native(output/experiment, experiment=experiment,
                                              evaluation_split="test", use_ply=True)
    write_json(output/"final_test_summary.json", results)
    comparisons = {}
    for seed, methods in by_seed.items():
        values = {label: results[experiment]["summary"][label] for label, experiment in methods.items()}
        baseline = results[next(iter(methods.values()))]["summary"]["baseline"]
        comparisons[seed] = {"baseline": baseline, "methods": values,
            "donor_reuse_gain_db": values[primary_method]["roi_psnr"]-values[primary_control]["roi_psnr"],
            "continued_sharing_gain_db": values[primary_method]["roi_psnr"]-values["independent_template"]["roi_psnr"]}
    write_json(output/"final_test_comparisons.json", comparisons)
    return results
