"""Held-out native-resolution evaluation of existing repeated-texture arms."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gamefield.io import save_image, write_json
from gamefield.losses import masked_mean
from gamefield.ns.texture_prior import PriorScene, artifact_scene
from gamefield.texture_prior import (
    build_prior_candidates,
    pixel_intersect,
    pixel_project,
    pixel_visible,
    plane_depth_allowance,
    sample_at,
)


def verify_evaluation_filenames(manifest, split, filenames):
    """Prevent a final-test run from accidentally evaluating validation again."""
    if split not in ("val", "test"):
        raise ValueError("Unknown evaluation split")
    expected = [Path(p).name for p in manifest.get(split+"_filenames", [])]
    actual = [Path(p).name for p in filenames]
    if not expected or actual != expected:
        raise ValueError("Loaded evaluation images do not match the declared split")
    other = "val" if split == "test" else "test"
    forbidden = {Path(p).name for p in manifest.get("train_filenames", [])+manifest.get(other+"_filenames", [])}
    if forbidden.intersection(actual):
        raise ValueError("Evaluation split overlaps training or the other evaluation split")


def test_texture_signal(output, audit, candidate_options=None, local_depth_tolerance=.1):
    """Freeze training-only targets, then evaluate their direct native prediction."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    observations = np.load(Path("/data/texture_prior")/audit/"observations.npz")
    options = dict(candidate_options or {})
    candidates, diagnostics = build_prior_candidates(observations, **options)
    output.mkdir(parents=True)
    write_json(output/"prior_report.json", {
        "audit": audit, "candidate_options": options,
        "candidates": [c["metadata"] for c in candidates], "diagnostics": diagnostics,
        "local_depth_tolerance": local_depth_tolerance, "results": {},
        "protocol": "Training-only target selection precedes all native validation RGB access."})
    if not candidates:
        return {"output": str(output), "candidates": 0, "diagnostics": diagnostics,
                "validation_views_read": False, "test_views_read": False}
    np.savez_compressed(output/"receiving_charts.npz", world=np.asarray([c["world"] for c in candidates]))
    for i, candidate in enumerate(candidates):
        for name in ("target", "receiver", "donor"):
            save_image(output/f"candidate-{i:02d}-{name}.png",
                       cv2.cvtColor((candidate[name].clip(0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    result = evaluate_native(output/"oracle", experiment=output.name, oracle=True)
    return dict(result, candidates=len(candidates))


def texture_oracle(baseline, charts, k, pose, mode):
    """Diagnostic only: direct texture reprojection bypasses Gaussian capacity.

    This is not a deliverable renderer or a PLY result. It tests whether the
    current donor signal helps even before attempting to bake it into splats.
    """
    result = baseline.copy()
    for candidate, mask in charts:
        yy, xx = np.nonzero(mask)
        if not len(xx):
            continue
        world = candidate["world"]
        xy, _ = pixel_project(world, k, pose)
        current = sample_at(baseline, xy)
        target = candidate["target"] if "repeat" in mode else candidate["receiver"]
        n = world.shape[0]
        window = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
        window *= candidate.get("canonical_support", np.ones((n, n), bool))
        delta = target-current
        if "full" in mode:
            delta -= cv2.GaussianBlur(delta, (0, 0), 6)
            delta *= window[..., None]
        else:
            delta = np.fft.ifft2(np.fft.fft2(delta*window[..., None], axes=(0, 1))
                                 *candidate["band"][..., None], axes=(0, 1)).real.astype(np.float32)
            delta *= window[..., None]
        source = np.float32([[0, 0], [n-1, 0], [n-1, n-1], [0, n-1]])
        corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]].astype(np.float32)
        x0, y0, x1, y1 = int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1
        homography = cv2.getPerspectiveTransform(source, (corners-[x0, y0]).astype(np.float32))
        warped = cv2.warpPerspective(delta, homography, (x1-x0, y1-y0))
        result[y0:y1, x0:x1] += warped*mask[y0:y1, x0:x1, None]
    return result.clip(0, 1)


def evaluate_native(output, experiment="spectral-content-ablation-v6", oracle=False, oracle_options=None,
                    evaluation_split="val", use_ply=False, experiment_path=None):
    """No training or parameter selection; exact frames from a declared split.

    Native validation was specified before reading its pixels/scores. Training
    uses 1280-pixel images; this loads each saved reconstruction without fitting
    it and scales only the evaluation intrinsics to the original video size.
    Receiving regions and visibility are fixed from the original checkpoint.
    """
    output = Path(output)
    if evaluation_split == "test" and oracle:
        raise ValueError("Final test is for fixed exported reconstructions, not diagnostic targets")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    source = Path(experiment_path) if experiment_path is not None else Path("/data/texture_prior")/experiment
    report = json.loads((source/"prior_report.json").read_text())
    if oracle_options and not oracle:
        raise ValueError("Candidate changes are allowed only in the explicit texture diagnostic")
    candidate_options = dict(report.get("candidate_options", {}), **(oracle_options or {}))
    if (source/"receiving_charts.npz").exists() and not oracle:
        candidates = [{"world": w} for w in np.load(source/"receiving_charts.npz")["world"]]
    else:
        observations = np.load(Path("/data/texture_prior")/report["audit"]/"observations.npz")
        candidates, _ = build_prior_candidates(observations, maximum_tiles=report.get("maximum_tiles", 1),
                                               **candidate_options)

        def chart_key(metadata):
            return (metadata["pair"], metadata.get("tile", 0), metadata["receiving_side"], tuple(metadata["crop"]))

        chosen = {chart_key(c) for c in report["candidates"]}
        candidates = [c for c in candidates if chart_key(c["metadata"]) in chosen]
        if len(candidates) != len(chosen):
            raise ValueError("Native evaluation chart support differs from the saved experiment")
    scene, source_run = artifact_scene(report)
    data = PriorScene(scene, source_run, evaluation_split=evaluation_split, run_dir=report.get("source_run_dir"))
    root = data.dataset_path
    frame_manifest = json.loads((root/"frames.json").read_text())
    frame_map = {f["file"]: f for f in frame_manifest["frames"]}
    filenames = data.manager.eval_dataset.image_filenames
    verify_evaluation_filenames(json.loads((root/"transforms.json").read_text()), evaluation_split, filenames)
    wanted = {frame_map[p.name]["source_index"]: i for i, p in enumerate(filenames)}
    original = {k: v.detach().clone() for k, v in data.model.gauss_params.items()}
    arms = {"baseline": original}
    background_verified = {}
    for label in ([] if oracle else report["results"]):
        if use_ply:
            from gamefield.gaussian_ply import read_gaussian_ply

            saved = read_gaussian_ply(source/f"{label}.ply")
            values = {k: torch.as_tensor(saved[k], device=data.device) for k in original}
        elif (source/f"{label}-parameters.npz").exists():
            saved = np.load(source/f"{label}-parameters.npz")
            values = {k: torch.as_tensor(saved[k], device=data.device) for k in original}
        else:
            dc = torch.as_tensor(np.load(source/f"{label}-dc.npy"), device=data.device)
            if dc.shape != original["features_dc"].shape:
                raise ValueError("Missing full parameters for a changed Gaussian basis")
            values = dict(original, features_dc=dc)
        arms[label] = values
        group = report.get("group", {})
        if "source_indices" in group and "receiver_indices" in group:
            removed = np.union1d(group["source_indices"], group["receiver_indices"])
            retained = np.setdiff1d(np.arange(len(original["means"])), removed)
            retained = torch.as_tensor(retained, device=data.device)
            if any(not torch.equal(values[k][:len(retained)], v[retained]) for k, v in original.items()):
                raise ValueError("Export changed Gaussian parameters outside the selected template instances")
            background_verified[label] = True
    if oracle:
        arms.update({name: None for name in ("oracle_repeat_band", "oracle_self_band", "oracle_repeat_full", "oracle_self_full")})

    def load_arm(values):
        data.model.gauss_params = torch.nn.ParameterDict({k: torch.nn.Parameter(v, requires_grad=False)
                                                         for k, v in values.items()})
    rows = {name: [] for name in arms}
    video = root/Path(frame_manifest.get("source", "source_video.mov")).name
    if not video.is_file():
        retained = sorted(root.glob("source_video.*"))
        if len(retained) == 1:
            video = retained[0]
    if not video.is_file():
        raise FileNotFoundError("Native evaluation requires the retained source video in the checkpoint dataset")
    cap = cv2.VideoCapture(str(video))
    alignment = []
    index = 0
    try:
        while index <= max(wanted):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Source video ended before a validation frame")
            source_index = index
            index += 1
            if source_index not in wanted:
                continue
            i = wanted[source_index]
            low, valid_low = data.batch(i, evaluation_split)
            height, width = frame.shape[:2]
            small = cv2.cvtColor(cv2.resize(frame, (low.shape[1], low.shape[0]),
                                            interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)/255.
            difference = float(np.abs(small-low.cpu().numpy()).max())
            alignment.append({"view": i, "source_index": source_index, "max_rgb_error": difference})
            if difference > 1.01/255:
                raise ValueError(f"Native/frame alignment failed: {alignment[-1]}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)/255
            target = torch.as_tensor(rgb, device=data.device)
            mask = cv2.resize(valid_low[..., 0].cpu().numpy(), (width, height),
                              interpolation=cv2.INTER_NEAREST)
            valid = torch.as_tensor(mask[..., None], device=data.device)
            camera = data.camera(i, evaluation_split)
            sx, sy = width/int(camera.width), height/int(camera.height)
            camera.fx = camera.fx*sx; camera.cx = camera.cx*sx
            camera.fy = camera.fy*sy; camera.cy = camera.cy*sy
            camera.width = torch.full_like(camera.width, width)
            camera.height = torch.full_like(camera.height, height)
            k = np.array([float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy)])
            pose = camera.camera_to_worlds[0].detach().cpu().numpy()
            load_arm(original)
            with torch.no_grad():
                baseline = data.model.get_outputs(camera)
            depth = baseline["depth"][..., 0].cpu().numpy()
            alpha = baseline["accumulation"][..., 0].cpu().numpy()
            roi = np.zeros((height, width), np.uint8)
            oracle_charts = []
            for candidate in candidates:
                world = candidate["world"]
                normal = np.cross(world[1, 0]-world[0, 0], world[0, 1]-world[0, 0])
                normal /= np.linalg.norm(normal)
                plane = {"center": world.mean((0, 1)), "normal": normal}
                extent = max(np.linalg.norm(world[0, -1]-world[0, 0]), np.linalg.norm(world[-1, 0]-world[0, 0]))
                tolerance = report.get("local_depth_tolerance")
                absolute = tolerance*extent if tolerance is not None else None
                xy, visible = pixel_visible(world, k, pose, depth, alpha, mask, absolute_tolerance=absolute, plane=plane)
                if visible.mean() < .3:
                    continue
                hull = cv2.convexHull(xy[visible].astype(np.float32))
                local = np.zeros_like(roi)
                cv2.fillConvexPoly(local, np.round(hull).astype(np.int32), 1)
                yy, xx = np.nonzero(local)
                _, z = pixel_intersect(np.stack([xx, yy], -1), k, pose, plane)
                allowed = .05*z if absolute is None else np.minimum(.05*z, plane_depth_allowance(z, pose, plane, absolute))
                local[yy, xx] &= ((z > 0) & (np.abs(depth[yy, xx]-z) < allowed)
                                     & (alpha[yy, xx] > .85)).astype(np.uint8)
                roi |= local
                oracle_charts.append((candidate, local))
            roi_t = torch.as_tensor(roi[..., None], device=data.device).float()*valid
            yy, xx = np.nonzero(roi)
            bounds = None
            if len(xx):
                bounds = (max(0, int(xx.min())-24), max(0, int(yy.min())-24),
                          min(width, int(xx.max())+25), min(height, int(yy.max())+25))
                x0, y0, x1, y1 = bounds
                save_image(output/f"target-{i:03d}.png", frame[y0:y1, x0:x1])
                save_image(output/f"roi-{i:03d}.png", roi[y0:y1, x0:x1]*255)
            for label, values in arms.items():
                if values is not None:
                    load_arm(values)
                with torch.no_grad():
                    if label == "baseline":
                        prediction = baseline["rgb"]
                    elif oracle:
                        predicted = texture_oracle(baseline["rgb"].cpu().numpy(), oracle_charts, k, pose, label)
                        prediction = torch.as_tensor(predicted, device=data.device)
                    else:
                        prediction = data.model.get_outputs(camera)["rgb"]
                    mse = float(masked_mean((prediction-target).square(), valid))
                    row = {"index": i, "source_index": source_index,
                           "masked_mse": mse, "masked_psnr": -10*np.log10(max(mse, 1e-10)),
                           "roi_pixels": int(roi_t.sum()), "roi_fraction": float(roi_t.sum()/valid.sum()),
                           "crop_bounds": bounds}
                    if row["roi_pixels"] >= 32:
                        roi_mse = float(masked_mean((prediction-target).square(), roi_t))
                        row.update(roi_mse=roi_mse, roi_psnr=-10*np.log10(max(roi_mse, 1e-10)))
                    rows[label].append(row)
                    if bounds:
                        crop = prediction[y0:y1, x0:x1].clamp(0, 1).cpu().numpy()
                        save_image(output/f"{label}-{i:03d}.png",
                                   cv2.cvtColor((crop*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            print(f"Native {evaluation_split} {i}: {width}x{height}, {int(roi_t.sum())} ROI pixels", flush=True)
    finally:
        cap.release()
    summary = {}
    for name, values in rows.items():
        local = [r for r in values if "roi_psnr" in r]
        summary[name] = {"psnr": float(np.mean([r["masked_psnr"] for r in values])),
                         "roi_psnr": float(np.mean([r["roi_psnr"] for r in local])) if local else None,
                         "roi_pooled_mse": float(np.average([r["roi_mse"] for r in local],
                                                            weights=[r["roi_pixels"] for r in local])) if local else None}
    write_json(output/"native_report.json", {"experiment": experiment, "scene": scene, "source_run": source_run, "summary": summary,
               "metrics": rows, "frame_alignment": alignment, "test_views_read": evaluation_split == "test",
               "evaluation_split": evaluation_split, "evaluated_filenames": [p.name for p in filenames],
               "rendered_exported_ply": use_ply,
               "frozen_background_verified": background_verified,
               "oracle_diagnostic_only": oracle,
               "candidate_options": candidate_options,
               "protocol": f"Exact native source {evaluation_split} frames; training stays 1280x803; "
                           "fixed baseline-depth ROI and existing arms; native RGB never used to fit."})
    return {"output": str(output), "summary": summary}
