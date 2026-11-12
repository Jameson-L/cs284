"""Measure primitive ownership using exact rasterizer color derivatives."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.io import write_json
from gamesplat.ns.texture_prior import PriorScene, artifact_scene
from gamesplat.texture_geometry import patch_frame
from gamesplat.texture_prior import build_prior_candidates, local_jacobian, pixel_visible


def contribution_ownership(data, world, original, maximum_views=4):
    """Fraction of a Gaussian's rendered contribution inside a material chart.

    Constant positive colors remove SH clamping from this measurement. The
    derivative with respect to DC is then the actual alpha-compositing weight,
    including occlusion and the rasterizer footprint. All cameras are training
    cameras; RGB labels are unnecessary for these derivatives.
    """
    model, device = data.model, data.device
    n = len(original["means"])
    normal = patch_frame(world)[:, 2]
    extent = min(np.linalg.norm(world[0, -1]-world[0, 0]), np.linalg.norm(world[-1, 0]-world[0, 0]))
    plane = {"normal": normal, "center": world.mean((0, 1))}
    ranked = []
    for index in range(len(data.train)):
        k, pose = data.calibration(index)
        q = np.linalg.svd(local_jacobian(world, k, pose), compute_uv=False)[-1]
        ranked.append((float(q), index))
    ranked.sort(reverse=True)
    numerator, denominator = np.zeros(n), np.zeros(n)
    seen = np.zeros(n, np.int32)
    views = []

    def load(white=False):
        values = {k: torch.nn.Parameter(v.detach().clone(), requires_grad=False) for k, v in original.items()}
        if white:
            values["features_dc"] = torch.nn.Parameter(torch.zeros_like(original["features_dc"]))
            values["features_rest"] = torch.nn.Parameter(torch.zeros_like(original["features_rest"]), requires_grad=False)
        model.gauss_params = torch.nn.ParameterDict(values)

    try:
        for quality, index in ranked:
            if any(abs(index-v["index"]) < 5 for v in views):
                continue
            load()
            k, pose = data.calibration(index)
            _, valid = data.batch(index)
            with torch.no_grad():
                baseline = model.get_outputs(data.camera(index))
            xy, visible = pixel_visible(world, k, pose, baseline["depth"][..., 0].cpu().numpy(),
                             baseline["accumulation"][..., 0].cpu().numpy(), valid[..., 0].cpu().numpy(),
                             absolute_tolerance=.1*extent, plane=plane)
            if visible.mean() < .7:
                continue
            mask = np.zeros(tuple(valid.shape[:2]), np.uint8)
            hull = cv2.convexHull(xy[visible].astype(np.float32))
            cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
            roi = torch.as_tensor(mask[..., None], device=device)*valid
            load(white=True)
            rendered = model.get_outputs(data.camera(index))["rgb"]
            dc = model.gauss_params["features_dc"]
            inside = torch.autograd.grad((rendered*roi).sum(), dc, retain_graph=True)[0].mean(-1)
            total = torch.autograd.grad((rendered*valid).sum(), dc)[0].mean(-1)
            inside = inside.detach().cpu().numpy().clip(0)
            total = total.detach().cpu().numpy().clip(0)
            numerator += inside; denominator += total
            seen += inside > 1e-4
            views.append({"index": index, "quality": quality, "pixels": int(roi.sum())})
            print(f"Primitive ownership view {index}: {int(roi.sum())} pixels", flush=True)
            if len(views) >= maximum_views:
                break
    finally:
        load()
    ratio = numerator/np.maximum(denominator, 1e-8)
    return ratio.astype(np.float32), seen, views


def audit_primitive_ownership(output, audit=None, *, audit_path=None, data=None,
                              maximum_views=4):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    if audit_path is None and audit is None:
        raise ValueError("audit_primitive_ownership requires audit_path or audit")
    audit_root = Path(audit_path) if audit_path is not None else Path("/data/texture_prior")/audit
    observations = np.load(audit_root/"observations.npz")
    scene, source_run = artifact_scene(json.loads((audit_root/"audit.json").read_text()))
    candidates, _ = build_prior_candidates(observations, whole_chart=True, fuse_views=True)
    groups = {}
    for candidate in candidates:
        if candidate["metadata"]["receiving_side"] != 1:
            continue
        world = candidate["world"]
        key = np.round(world[[0, 0, -1, -1], [0, -1, -1, 0]], 6).tobytes()
        groups.setdefault(key, []).append(candidate)
    data = data if data is not None else PriorScene(scene, source_run)
    if (data.scene, data.source_run) != (scene, source_run):
        raise ValueError("Observation audit belongs to a different scene or checkpoint")
    original = {k: v.detach().clone() for k, v in data.model.gauss_params.items()}
    means = original["means"].cpu().numpy()
    radii = original["scales"].exp().max(-1).values.cpu().numpy()
    rows, saved = [], {}
    for group in groups.values():
        def errors(candidate):
            m = candidate["metadata"]
            errors = []
            for side, field in ((0, "donor_view"), (1, "receiver_view")):
                i = m[field]
                support = observations["visible"][i, m["pair"], side]
                residual = observations["images"][i, m["pair"], side]-observations["renders"][i, m["pair"], side]
                errors.append(float((residual[support]**2).mean()))
            return errors
        def priority(candidate):
            donor, receiver = errors(candidate)
            m = candidate["metadata"]
            return max(receiver-donor, 0)*np.sqrt(m["donor_resolution"]/max(m["receiver_resolution"], .01))
        candidate = max(group, key=priority)
        m = candidate["metadata"]
        row = {"pair": m["pair"], "metadata": m, "source_receiver_mse": errors(candidate), "sides": {}}
        for name in ("donor", "receiver"):
            world = candidate["donor_world"] if name == "donor" else candidate["world"]
            ratio, seen, views = contribution_ownership(data, world, original, maximum_views=maximum_views)
            u, v = world[0, -1]-world[0, 0], world[-1, 0]-world[0, 0]
            normal = patch_frame(world)[:, 2]
            extent = min(np.linalg.norm(u), np.linalg.norm(v))
            uv = (means-world[0, 0])@np.linalg.pinv(np.stack([u, v], -1)).T
            spatial = ((uv > 0).all(-1) & (uv < 1).all(-1)
                       & (abs((means-world.mean((0, 1)))@normal) < .1*extent) & (radii < .3*extent))
            owned = spatial & (ratio >= .8) & (seen >= 2)
            row["sides"][name] = {"views": views, "spatial_gaussians": int(spatial.sum()),
                                  "owned_gaussians": int(owned.sum()),
                                  "ownership_quantiles": np.quantile(ratio[spatial], [.1, .5, .9]).tolist() if spatial.any() else []}
            saved[f"pair_{m['pair']}_{name}_ratio"] = ratio
            saved[f"pair_{m['pair']}_{name}_seen"] = seen
            print(f"Primitive ownership pair {m['pair']} {name}: {row['sides'][name]}", flush=True)
        rows.append(row)
    np.savez_compressed(output/"ownership.npz", **saved)
    write_json(output/"ownership_report.json", {"audit": audit, "scene": scene, "source_run": source_run, "charts": rows,
        "protocol": "Exact white-color rasterizer contribution gradients; training cameras only; no validation/test access."})
    return {"output": str(output), "charts": rows}


def diagnose_scene_geometry(output, discovery, scene, source_run, maximum_views=4):
    """Inspect failed training patches without relaxing transfer acceptance."""
    from gamesplat.io import save_image
    from gamesplat.surface_materials import fit_plane, project, remap, unproject

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    discovery = json.loads((Path("/data/texture_prior")/discovery/"surface_matches.json").read_text())
    data = PriorScene(scene, source_run)
    cloud = data.manager.train_dataparser_outputs.metadata["points3D_xyz"].cpu().numpy()
    rows = []
    for record in discovery["discovery"]:
        if not record.get("plane_failures"):
            continue
        index = record["train_index"]
        image, valid = data.batch(index)
        k, pose = data.calibration(index)
        with torch.no_grad():
            result = data.model.get_outputs(data.camera(index))
        depth = result["depth"][..., 0].cpu().numpy()
        valid = valid[..., 0].cpu().numpy()
        xy, z = project(cloud, k, pose)
        h, w = depth.shape
        seen = ((z > 0) & (xy[:, 0] > 1) & (xy[:, 0] < w-2) & (xy[:, 1] > 1) & (xy[:, 1] < h-2))
        xy, z = xy[seen], z[seen]
        seen = remap(valid, xy[None])[0] > .999
        sampled = remap(depth, xy[None])[0]
        ratio = sampled[seen]/z[seen]
        row = {"index": index, "depth_quantiles": np.quantile(depth[valid > .999], [0, .1, .5, .9, 1]).tolist(),
               "sparse_depth_ratio_quantiles": np.quantile(ratio, [.1, .5, .9]).tolist(),
               "sparse_depth_fraction_within_15pct": float((abs(ratio-1) < .15).mean()), "patches": []}
        for failure in record["plane_failures"][:3]:
            x, y, size, _ = failure["pair"]["source_box"]
            yy, xx = np.mgrid[y:y+size:24j, x:x+size:24j].astype(np.float32)
            pixels = np.stack([xx, yy], -1)
            points = unproject(pixels, remap(depth, pixels), k, pose)
            plane = fit_plane(points, minimum_fraction=.01)
            row["patches"].append({"source_box": [x, y, size],
                "best_plane_inlier_fraction": plane["inlier_fraction"] if plane else None})
        rgb = image.cpu().numpy()
        save_image(output/f"training-{index:03d}.png", cv2.cvtColor((rgb*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        lo, hi = np.quantile(depth[valid > .999], [.02, .98])
        normalized = np.clip((depth-lo)/max(hi-lo, 1e-8), 0, 1)
        save_image(output/f"depth-{index:03d}.png", (normalized*255).astype(np.uint8))
        rows.append(row)
        print(f"Geometry diagnosis: {row}", flush=True)
        if len(rows) >= maximum_views:
            break
    report = {"scene": scene, "source_run": source_run, "training_views": rows,
              "protocol": "Training-only depth/planarity diagnostic; no acceptance changes, refinement or held-out scoring."}
    write_json(output/"geometry_diagnostic.json", report)
    return report
