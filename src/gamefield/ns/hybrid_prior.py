"""Select independent geometry/color routes using receiving training images."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamefield.hybrid_texture import choose_patch_route, compose_hybrid, retained_indices
from gamefield.io import write_json
from gamefield.losses import image_metrics
from gamefield.ns.donor_layout import patch_frame
from gamefield.ns.material_refine import export_ply
from gamefield.ns.texture_prior import PriorScene, crop_camera
from gamefield.texture_prior import (
    build_prior_candidates,
    pixel_intersect,
    pixel_project,
    plane_depth_allowance,
)


def chart_key(metadata):
    return metadata["pair"], metadata.get("tile", 0), metadata["receiving_side"], tuple(metadata["crop"])


def select_hybrid(output, color_experiment="hybrid-color-control-v28",
                  geometry_experiment="donor-layout-prior-v24", native=True):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    color_root, geometry_root = [Path("/data/texture_prior")/name for name in (color_experiment, geometry_experiment)]
    color_report = json.loads((color_root/"prior_report.json").read_text())
    geometry_report = json.loads((geometry_root/"prior_report.json").read_text())
    for field in ("audit", "iterations", "local_depth_tolerance", "candidate_options"):
        if color_report.get(field) != geometry_report.get(field):
            raise ValueError(f"Hybrid proposals differ in {field}")
    keys = [chart_key(m) for m in color_report["candidates"]]
    if keys != [chart_key(m) for m in geometry_report["candidates"]]:
        raise ValueError("Hybrid proposals have different receiving charts")
    observations = np.load(Path("/data/texture_prior")/color_report["audit"]/"observations.npz")
    candidates, _ = build_prior_candidates(observations, maximum_tiles=color_report["maximum_tiles"],
                                           **color_report.get("candidate_options", {}))
    by_key = {chart_key(c["metadata"]): c for c in candidates}
    candidates = [by_key[k] for k in keys]
    data = PriorScene()
    model, device = data.model, data.device
    original = {k: v.detach().cpu().numpy().copy() for k, v in model.gauss_params.items()}
    color_dc = np.load(color_root/"repeat_weight_0p0-dc.npy")
    with np.load(geometry_root/"repeat_weight_0p0-parameters.npz") as saved:
        geometry = {k: saved[k].copy() for k in original}
    rows = geometry_report["layout_transfer"]
    child_count = sum(r["donor_gaussians"] for r in rows if "rejected" not in r)
    prefix = len(geometry["means"])-child_count
    retained = retained_indices(original["means"], original["scales"],
                                 geometry["means"][:prefix], geometry["scales"][:prefix])
    actual_removed = set(range(len(original["means"])))-set(retained.tolist())
    layout, cursor, reconstructed_removed = {}, prefix, set()
    means, radii = original["means"], np.exp(original["scales"]).max(-1)
    for row in rows:
        if "rejected" in row:
            continue
        chart = row["chart"]
        p, u, v, n, _ = patch_frame(candidates[chart]["world"])
        local = (means-p)@np.linalg.pinv(np.stack([u, v], -1)).T
        extent = min(np.linalg.norm(u), np.linalg.norm(v))
        removed = np.flatnonzero((local > 0).all(-1) & (local < 1).all(-1)
                    & (np.abs((means-p)@n-row["target_offset"]) < .08*extent) & (radii < .3*extent))
        if len(removed) != row["removed_receivers"]:
            raise ValueError("Could not reconstruct the exact geometry replacement")
        count = row["donor_gaussians"]
        layout[chart] = {"removed": removed, "children": np.arange(cursor, cursor+count)}
        cursor += count
        reconstructed_removed.update(removed.tolist())
    if actual_removed != reconstructed_removed or cursor != len(geometry["means"]):
        raise ValueError("Source geometry identity audit failed")
    # Exclusive parent ownership avoids applying a color proposal to another
    # chart's geometry. Use the same stock receiving-parent rules as refinement.
    owners = np.full(len(means), -1, np.int32)
    distance = np.full(len(means), np.inf)
    selected = np.zeros(len(means), bool); selected[color_report["selected_gaussians"]] = True
    alpha = 1/(1+np.exp(-original["opacities"].ravel().clip(-80, 80)))
    batches = []
    for chart, candidate in enumerate(candidates):
        world = candidate["world"]
        p, u, v, n, _ = patch_frame(world)
        plane = {"center": world.mean((0, 1)), "normal": n}
        extent = max(np.linalg.norm(u), np.linalg.norm(v))
        absolute = color_report["local_depth_tolerance"]*extent
        best = candidate["metadata"]["receiver_view"]
        k, pose = data.calibration(best)
        xy, z = pixel_project(means, k, pose)
        patch_xy, patch_z = pixel_project(world, k, pose)
        lo, hi = patch_xy.reshape(-1, 2).min(0), patch_xy.reshape(-1, 2).max(0)
        radius = radii*k[0]/np.maximum(z, 1e-8)
        keep = (selected & (z > .9*patch_z.min()) & (z < 1.1*patch_z.max()) & (alpha > .03)
                & (xy[:, 0] > lo[0]-2*radius) & (xy[:, 0] < hi[0]+2*radius)
                & (xy[:, 1] > lo[1]-2*radius) & (xy[:, 1] < hi[1]+2*radius)
                & (radius < .5*max(hi-lo)+4))
        local_distance = np.abs((means-plane["center"])@n)/extent
        use = keep & (local_distance < distance)
        owners[use] = chart; distance[use] = local_distance[use]
        for index in candidate["views"]:
            crop = crop_camera(data, index, world)
            if crop is None:
                continue
            camera, _, (x0, y0, x1, y1) = crop
            image, valid = data.batch(index)
            image, valid = image[y0:y1, x0:x1], valid[y0:y1, x0:x1]
            k_i, pose_i = data.calibration(index)
            points, _ = pixel_project(world, k_i, pose_i)
            roi = np.zeros((y1-y0, x1-x0), np.uint8)
            hull = cv2.convexHull(points.reshape(-1, 2).astype(np.float32))
            cv2.fillConvexPoly(roi, np.round(hull-[x0, y0]).astype(np.int32), 1)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            _, expected_z = pixel_intersect(np.stack([xx, yy], -1), k_i, pose_i, plane)
            with torch.no_grad():
                baseline = model.get_outputs(camera)
            depth = baseline["depth"][..., 0].cpu().numpy()
            allowed = np.minimum(.05*expected_z, plane_depth_allowance(expected_z, pose_i, plane, absolute))
            roi &= ((expected_z > 0) & (np.abs(depth-expected_z) < allowed)
                    & (baseline["accumulation"][..., 0].cpu().numpy() > .85)).astype(np.uint8)
            roi_t = torch.as_tensor(roi[..., None], device=device).float()*valid
            if float(roi_t.sum()) >= 16:
                fine_camera = crop_camera(data, index, world, scale=2)[0]
                batches.append((chart, int(index), camera, fine_camera, image, roi_t, valid*(1-roi_t)))
    if not batches:
        raise ValueError("No receiving training support for hybrid routing")

    def load(values):
        model.gauss_params = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.as_tensor(v, device=device), requires_grad=False)
                                                    for k, v in values.items()})

    def score(values):
        load(values)
        sums = [{"error": 0., "pixels": 0., "context_error": 0., "context_pixels": 0.,
                 "scale_error": 0., "fine_alpha_sum": 0., "views": 0}
                for _ in candidates]
        with torch.no_grad():
            for chart, _, camera, fine_camera, image, roi, context in batches:
                rgb = model.get_outputs(camera)["rgb"]
                fine = model.get_outputs(fine_camera)
                def downsample(value, size=rgb.shape[:2]):
                    return torch.nn.functional.interpolate(value.permute(2, 0, 1)[None],
                                  size=size, mode="area")[0].permute(1, 2, 0)

                fine_rgb = downsample(fine["rgb"])
                fine_alpha = downsample(fine["accumulation"])
                error = (rgb-image).square().mean(-1, keepdim=True)
                s = sums[chart]
                s["error"] += float((error*roi).sum()); s["pixels"] += float(roi.sum())
                s["context_error"] += float((error*context).sum()); s["context_pixels"] += float(context.sum())
                s["scale_error"] += float(((fine_rgb-rgb).square().mean(-1, keepdim=True)*roi).sum())
                s["fine_alpha_sum"] += float((fine_alpha*roi).sum())
                s["views"] += 1
        return [{"mse": s["error"]/max(s["pixels"], 1),
                 "context_mse": s["context_error"]/max(s["context_pixels"], 1),
                 "scale_mse": s["scale_error"]/max(s["pixels"], 1),
                 "fine_alpha": s["fine_alpha_sum"]/max(s["pixels"], 1),
                 "pixels": int(s["pixels"]), "views": s["views"]} for s in sums]

    baseline_scores = score(original)
    appearance_scores = score(dict(original, features_dc=color_dc))
    geometry_scores = score(geometry)
    decisions = []
    for chart in range(len(candidates)):
        scores = {"unchanged": baseline_scores[chart], "color_only": appearance_scores[chart],
                  "geometry_and_color": geometry_scores[chart] if chart in layout else None}
        decisions.append({"chart": chart, "scores": scores, "route": choose_patch_route(scores)})
    routes = [d["route"] for d in decisions]
    composed = compose_hybrid(original, color_dc, geometry, owners, routes, layout)
    # Composition can expose interactions at patch borders. Revert any selected
    # region that fails the same training/context gate in the assembled model.
    for _ in range(len(candidates)):
        combined_scores = score(composed)
        rejected = []
        for chart, route in enumerate(routes):
            if route == "unchanged":
                continue
            accepted = choose_patch_route({"unchanged": baseline_scores[chart], route: combined_scores[chart]})
            if accepted == "unchanged":
                routes[chart] = "unchanged"; rejected.append(chart)
        if not rejected:
            break
        composed = compose_hybrid(original, color_dc, geometry, owners, routes, layout)
    combined_scores = score(composed)
    for chart, decision in enumerate(decisions):
        decision["proposed_route"] = decision["route"]
        decision["route"] = routes[chart]
        decision["composed_training_score"] = combined_scores[chart]
    # Commit routing before any held-out RGB is read.
    write_json(output/"decisions.json", {"color_experiment": color_experiment,
               "geometry_experiment": geometry_experiment, "decisions": decisions,
               "training_views_used": sorted({b[1] for b in batches}),
               "protocol": "Training-fit heuristic; 2% color / 5% geometry gains; context, 2x render consistency and fine-scale opacity protected; no validation/test selection."})
    np.savez_compressed(output/"receiving_charts.npz", world=np.asarray([c["world"] for c in candidates]))
    modes = {"hybrid": (color_dc, geometry)}
    for mode in ("repeat", "self", "scrambled"):
        label = f"{mode}_weight_1p0"
        dc = np.load(color_root/f"{label}-dc.npy")
        with np.load(geometry_root/f"{label}-parameters.npz") as saved:
            params = {k: saved[k].copy() for k in original}
        modes[mode] = dc, params
    results = {}
    for label, (dc, params) in modes.items():
        values = compose_hybrid(original, dc, params, owners, routes, layout)
        load(values)
        export_ply(model, output/f"{label}.ply")
        np.savez_compressed(output/f"{label}-parameters.npz", **values)
        results[label] = {"gaussian_count": len(values["means"])}
    write_json(output/"prior_report.json", {"audit": color_report["audit"], "candidates": color_report["candidates"],
               "maximum_tiles": color_report["maximum_tiles"], "candidate_options": color_report["candidate_options"],
               "local_depth_tolerance": color_report["local_depth_tolerance"], "results": results,
               "test_views_read": False, "routes": routes})
    # Standard resolution validation is reported alongside the native check.
    validation = {}
    for label in ("baseline", *modes):
        if label == "baseline":
            load(original)
        else:
            with np.load(output/f"{label}-parameters.npz") as saved:
                load({k: saved[k] for k in original})
        per_view = []
        with torch.no_grad():
            for index in range(len(data.manager.eval_dataset)):
                target, mask = data.batch(index, "val")
                rgb = model.get_outputs(data.camera(index, "val"))["rgb"]
                per_view.append({k: float(v) for k, v in image_metrics(rgb, target, mask).items()})
        validation[label] = {"psnr": float(np.mean([r["masked_psnr"] for r in per_view])), "per_view": per_view}
    write_json(output/"validation.json", validation)
    result = {"output": str(output), "routes": routes,
              "validation_psnr": {k: v["psnr"] for k, v in validation.items()}}
    if native:
        from gamefield.ns.native_prior_eval import evaluate_native

        result["native"] = evaluate_native(output/"native", experiment=output.name)
    return result
