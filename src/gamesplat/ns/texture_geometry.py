"""Bake training-only fitted texture planes into ordinary Gaussian parameters."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.io import write_json
from gamesplat.metrics import masked_mean
from gamesplat.ns.material_refine import export_ply
from gamesplat.ns.texture_prior import PriorScene
from gamesplat.texture_geometry import patch_frame, plane_warp
from gamesplat.texture_prior import pixel_project, sample_at


def evaluate_pose_warps(output, fit_experiment, run_dir, native=True):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    root = Path("/data/texture_prior")/fit_experiment
    fit_report = json.loads((root/"fit_report.json").read_text())
    worlds = np.load(root/"fitted_world.npz")
    observations = np.load(Path("/data/texture_prior")/fit_report["audit"]/"observations.npz")
    output.mkdir(parents=True)
    data = PriorScene(run_dir=run_dir)
    model = data.model
    original = {k: v.detach().cpu().numpy().copy() for k, v in model.gauss_params.items()}
    means = original["means"]
    radii = np.exp(original["scales"]).max(-1)
    alpha = 1/(1+np.exp(-original["opacities"].ravel().clip(-80, 80)))
    arms, decisions = {"baseline": original}, []
    selected_by_chart = []
    for chart, row in enumerate(fit_report["charts"]):
        world = worlds["original"][chart]
        u, v = world[0, -1]-world[0, 0], world[-1, 0]-world[0, 0]
        normal = patch_frame(world)[:, 2]
        local = (means-world[0, 0])@np.linalg.pinv(np.stack([u, v], -1)).T
        extent = min(np.linalg.norm(u), np.linalg.norm(v))
        near = (np.abs((means-world.mean((0, 1)))@normal) < .1*extent)
        selected = np.flatnonzero((local > 0).all(-1) & (local < 1).all(-1)
                                 & near & (radii < .3*extent) & (alpha > .03))
        margin = np.minimum(local[selected], 1-local[selected]).min(-1)
        weight = np.clip(margin/.2, 0, 1)
        weight = weight**2*(3-2*weight)
        selected_by_chart.append((selected, weight))
    for mode in ("self", "repeat"):
        values = {k: v.copy() for k, v in original.items()}
        changed = set()
        for chart, row in enumerate(fit_report["charts"]):
            scores = row["receiving_consistency"]
            approved = scores[mode] <= .98*scores["original"]
            decision = {"mode": mode, "chart": chart, "pair": row["pair"],
                        "approved": approved, "receiving_consistency": scores,
                        "reference_view": row["receiver_view"]}
            selected, weight = selected_by_chart[chart]
            if not approved or not len(selected):
                decision["rejected"] = "receiving_consistency_gate" if not approved else "no_local_gaussians"
                decisions.append(decision); continue
            if changed.intersection(selected.tolist()):
                raise ValueError("Overlapping geometry ownership between material charts")
            _, pose = data.calibration(row["receiver_view"])
            moved, factors = plane_warp(means[selected], worlds["original"][chart], worlds[mode][chart],
                                         pose[:3, 3], weight)
            if np.abs(factors-1).max() > .03:
                decision["rejected"] = "excessive_depth_change"
                decisions.append(decision); continue
            values["means"][selected] = moved
            values["scales"][selected] += np.log(factors)[:, None]
            changed.update(selected.tolist())
            decision.update(gaussians=len(selected), maximum_relative_depth_change=float(abs(factors-1).max()),
                            selected_gaussians=selected.tolist())
            decisions.append(decision)
        arms[f"{mode}_geometry"] = values
    # Freeze every decision before looking at reconstruction validation RGB.
    write_json(output/"decisions.json", {"fits": fit_experiment, "decisions": decisions,
                                         "protocol": "Receiving training-view consistency only; poses, colors, opacity unchanged."})

    def load(values):
        model.gauss_params = torch.nn.ParameterDict({k: torch.nn.Parameter(
            torch.as_tensor(v, device=data.device), requires_grad=False) for k, v in values.items()})

    indices = sorted({i for row in fit_report["charts"] for i in
                      row["fits"]["self"]["fit_views"]+row["fits"]["self"]["score_views"]})
    training = {}
    for label, values in arms.items():
        load(values)
        global_mse, chart_errors = [], [[] for _ in fit_report["charts"]]
        for index in indices:
            image, valid = data.batch(index)
            k, pose = data.calibration(index)
            with torch.no_grad():
                rgb = model.get_outputs(data.camera(index))["rgb"]
            global_mse.append(float(masked_mean((rgb-image).square(), valid)))
            rgb = rgb.cpu().numpy()
            for chart, row in enumerate(fit_report["charts"]):
                if index not in row["fits"]["self"]["fit_views"]+row["fits"]["self"]["score_views"]:
                    continue
                world = worlds["original"][chart]
                xy, _ = pixel_project(world, k, pose)
                predicted = sample_at(rgb, xy)
                target = cv2.resize(observations["images"][index, row["pair"], row["receiving_side"]], (64, 64))
                mask = cv2.resize(observations["visible"][index, row["pair"], row["receiving_side"]].astype(np.uint8),
                                   (64, 64), interpolation=cv2.INTER_NEAREST) > 0
                if mask.any():
                    chart_errors[chart].append(float(((predicted-target)[mask]**2).mean()))
        training[label] = {"global_mse": float(np.mean(global_mse)),
                           "chart_mse": [float(np.mean(e)) if e else None for e in chart_errors]}
        print(f"Pose warp training {label}: {training[label]}", flush=True)
        if label != "baseline":
            export_ply(model, output/f"{label}.ply")
            np.savez_compressed(output/f"{label}-parameters.npz", **values)
    np.savez_compressed(output/"receiving_charts.npz", world=worlds["original"])
    write_json(output/"prior_report.json", {
        "audit": fit_report["audit"], "fit_experiment": fit_experiment,
        "candidates": [{"pair": r["pair"], "receiving_side": r["receiving_side"]} for r in fit_report["charts"]],
        "results": {k: {"training": v} for k, v in training.items() if k != "baseline"},
        "baseline_training": training["baseline"], "local_depth_tolerance": .1,
        "protocol": "Matched bounded plane fits; fixed original Gaussian basis; ordinary PLY exports; train-only selection."})
    if native:
        from gamesplat.ns.native_prior_eval import evaluate_native

        return evaluate_native(output/"native", experiment=output.name)
    return {"output": str(output), "training": training}
