"""Measure primitive ownership using exact rasterizer color derivatives."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.io import write_json
from gamesplat.ns.texture_prior import PriorScene, artifact_scene
from gamesplat.ns.donor_layout import patch_frame, transfer_layout
from gamesplat.texture_prior import build_prior_candidates, local_jacobian, pixel_visible


def contribution_ownership(data, world, original, maximum_views=4, *, eligible_views=None):
    """Fraction of a Gaussian's rendered contribution inside a material chart.

    Constant positive colors remove SH clamping from this measurement. The
    derivative with respect to DC is then the actual alpha-compositing weight,
    including occlusion and the rasterizer footprint. All cameras are training
    cameras; RGB labels are unnecessary for these derivatives.
    """
    model, device = data.model, data.device
    n = len(original["means"])
    normal = patch_frame(world)[3]
    extent = min(np.linalg.norm(world[0, -1]-world[0, 0]), np.linalg.norm(world[-1, 0]-world[0, 0]))
    plane = {"normal": normal, "center": world.mean((0, 1))}
    ranked = []
    for index in range(len(data.train)) if eligible_views is None else eligible_views:
        k, pose = data.calibration(index)
        q = np.linalg.svd(local_jacobian(world, k, pose), compute_uv=False)[-1]
        ranked.append((float(q), index))
    ranked.sort(reverse=True)
    numerator, denominator = np.zeros(n), np.zeros(n)
    seen = np.zeros(n, np.int32)
    views = []

    baseline_params = model.gauss_params
    white_params = torch.nn.ParameterDict({
        k: torch.nn.Parameter(v, requires_grad=False) for k, v in original.items()
    })
    dc = torch.nn.Parameter(torch.zeros_like(original["features_dc"]))
    white_params["features_dc"] = dc
    white_params["features_rest"] = torch.nn.Parameter(torch.zeros_like(original["features_rest"]), requires_grad=False)

    try:
        for quality, index in ranked:
            if any(abs(index-v["index"]) < 5 for v in views):
                continue
            model.gauss_params = baseline_params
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
            model.gauss_params = white_params
            rendered = model.get_outputs(data.camera(index))["rgb"]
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
        model.gauss_params = baseline_params
    ratio = numerator/np.maximum(denominator, 1e-8)
    return ratio.astype(np.float32), seen, views


def audit_primitive_ownership(output, audit=None, *, audit_path=None, data=None,
                              maximum_views=4, equal_resolution_consensus=False, detail_donor_ratio=1.5,
                              observations=None, candidates=None, maximum_candidates=None, maximum_rotation=15,
                              evidence_priority=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    if audit_path is None and audit is None:
        raise ValueError("audit_primitive_ownership requires audit_path or audit")
    audit_root = Path(audit_path) if audit_path is not None else Path("/data/texture_prior")/audit
    if observations is None:
        with np.load(audit_root/"observations.npz") as archive:
            observations = {key: archive[key] for key in ("images", "renders", "visible", "world",
                                                           "intrinsics", "poses", "base_support")}
    scene, source_run = artifact_scene(json.loads((audit_root/"audit.json").read_text()))
    if candidates is None:
        candidates, _ = build_prior_candidates(
            observations, whole_chart=True, fuse_views=True,
            equal_resolution_consensus=equal_resolution_consensus,
            detail_donor_ratio=detail_donor_ratio,
        )
    groups = {}
    for candidate in candidates:
        if equal_resolution_consensus and candidate["metadata"]["receiving_side"] != 1:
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
    def rank_candidate(candidate):
        m = candidate["metadata"]
        errors = []
        for name in ("donor", "receiver"):
            index = m[name+"_view"], m["pair"], m[name+"_side"] if name == "donor" else m["receiving_side"]
            support = observations["visible"][index]
            residual = observations["images"][index]-observations["renders"][index]
            errors.append(float((residual[support]**2).mean()))
        score = max(errors[1]-errors[0], 0)*np.sqrt(m["donor_resolution"]/m["receiver_resolution"])
        if evidence_priority is not None:
            score = evidence_priority.get((m["pair"], m["receiving_side"]), 0.)
        try:
            _, rotation, _ = transfer_layout(np.empty((0, 3)), candidate["donor_world"], candidate["world"],
                                             m["alignment"], 0., 0.)
        except ValueError:
            return 0., errors, candidate
        min_trace = 1 + 2*np.cos(np.deg2rad(maximum_rotation))
        return (score if np.trace(rotation) >= min_trace-1e-5 else 0.), errors, candidate

    ranked = [max(map(rank_candidate, group), key=lambda item: item[0]) for group in groups.values()]
    ranked = sorted((item for item in ranked if item[0] > 0), key=lambda item: -item[0])[:maximum_candidates]
    rows, saved = [], {}
    for score, errors, candidate in ranked:
        m = candidate["metadata"]
        row = {"pair": m["pair"], "metadata": m, "source_receiver_mse": errors, "priority": score, "sides": {}}
        for name in ("donor", "receiver"):
            world = candidate["donor_world"] if name == "donor" else candidate["world"]
            side = m["donor_side"] if name == "donor" else m["receiving_side"]
            visible = observations["visible"][:, m["pair"], side]
            eligible = np.flatnonzero(visible.mean((1, 2)) >= .7).tolist()
            ratio, seen, views = contribution_ownership(data, world, original, maximum_views=maximum_views,
                                                        eligible_views=eligible)
            u, v = world[0, -1]-world[0, 0], world[-1, 0]-world[0, 0]
            normal = patch_frame(world)[3]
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
