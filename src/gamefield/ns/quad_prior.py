"""Repeated planar-template discovery for small, feature-poor game surfaces."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from gamefield.io import save_image, write_json
from gamefield.ns.texture_prior import SCENE, SOURCE_RUN, PriorScene, sampling_scale
from gamefield.quad_textures import (
    discover_quads,
    rectangle_plane,
    repeated_quads,
    translated_instance,
)
from gamefield.surface_materials import sparse_patch_plane
from gamefield.texture_prior import (
    correlation,
    pixel_intersect,
    pixel_project,
    pixel_visible,
    sample_at,
)


def world_grid(corners, size):
    v, u = np.mgrid[0:1:complex(size), 0:1:complex(size)]
    return ((1-u)[..., None]*(1-v)[..., None]*corners[0]
            + u[..., None]*(1-v)[..., None]*corners[1]
            + u[..., None]*v[..., None]*corners[2]
            + (1-u)[..., None]*v[..., None]*corners[3]).astype(np.float32)


def discover_quad_instances(output, frames=48, minimum_correlation=.88, maximum_records=32,
                            scene=SCENE, source_run=SOURCE_RUN, data=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    data = data if data is not None else PriorScene(scene, source_run)
    scene, source_run = data.scene, data.source_run
    points = data.manager.train_dataparser_outputs.metadata.get("points3D_xyz")
    cloud = points.cpu().numpy() if points is not None else np.empty((0, 3), np.float32)
    views = {}

    def get_view(index):
        if index not in views:
            image, valid = data.batch(index)
            k, pose = data.calibration(index)
            with torch.no_grad():
                result = data.model.get_outputs(data.camera(index))
            views[index] = {"image": image.cpu().numpy(), "valid": valid[..., 0].cpu().numpy(),
                            "depth": result["depth"][..., 0].cpu().numpy(),
                            "alpha": result["accumulation"][..., 0].cpu().numpy(),
                            "intrinsics": k, "pose": pose}
        return views[index]

    rejected, records = Counter(), []
    indices = np.unique(np.linspace(0, len(data.train)-1, min(frames, len(data.train))).astype(int))
    for index in indices:
        index = int(index)
        view = get_view(index)
        image = cv2.cvtColor((view["image"]*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        quads = discover_quads(image, (view["valid"]*255).astype(np.uint8))
        proposals = repeated_quads(quads, minimum_correlation)
        plane_cache, accepted = {}, 0
        for proposal in proposals[:12]:
            donor, receiver = quads[proposal["donor"]], quads[proposal["receiver"]]
            source_pixels = np.roll(donor["expanded"], -proposal["rotation"], axis=0)
            target_pixels = receiver["expanded"]
            if proposal["donor"] not in plane_cache:
                xy = world_grid(np.c_[source_pixels, np.zeros(4)], 24)[..., :2]
                plane = sparse_patch_plane(cloud, xy, view)
                if plane is None:
                    plane = rectangle_plane(source_pixels, view["intrinsics"], view["pose"], view["depth"])
                plane_cache[proposal["donor"]] = plane
            plane = plane_cache[proposal["donor"]]
            if plane is None:
                rejected["source_plane"] += 1
                continue
            source_world, z = pixel_intersect(source_pixels, view["intrinsics"], view["pose"], plane)
            if not np.isfinite(source_world).all() or (z <= 0).any():
                rejected["invalid_source"] += 1
                continue
            translated = translated_instance(source_world, target_pixels, view["intrinsics"], view["pose"])
            if translated is None or translated[1] > 1.25:
                rejected["nonparallel_or_different_shape"] += 1
                continue
            target_world, error = translated
            _, target_z = pixel_project(target_world, view["intrinsics"], view["pose"])
            observed_z = sample_at(view["depth"], target_pixels)
            if np.median(np.abs(observed_z-target_z)/target_z) > .1:
                rejected["depth_disagreement"] += 1
                continue
            grids = np.asarray([world_grid(corners, 48) for corners in (source_world, target_world)])
            support = np.ones((48, 48), bool)
            colors = []
            for grid in grids:
                xy, visible = pixel_visible(grid, view["intrinsics"], view["pose"],
                                            view["depth"], view["alpha"], view["valid"])
                support &= visible
                colors.append(sample_at(view["image"], xy))
            if support.mean() < .5:
                rejected["reference_visibility"] += 1
                continue
            checks, verified_support = [], None
            for other in (index-1, index+1, index-2, index+2, index-4, index+4):
                if not 0 <= other < len(data.train):
                    continue
                independent = get_view(other)
                seen, normalized_colors, resolutions = [], [], []
                for grid in grids:
                    xy, visible = pixel_visible(grid, independent["intrinsics"], independent["pose"],
                                                independent["depth"], independent["alpha"], independent["valid"])
                    seen.append(visible)
                    normalized_colors.append(sample_at(independent["image"], xy))
                    resolutions.append(float(np.median(sampling_scale(xy))))
                common = support & seen[0] & seen[1]
                if common.mean() < .4:
                    continue
                sigma = max(.6, .4/max(min(resolutions), .08))
                a, b = [cv2.GaussianBlur(c, (0, 0), sigma) for c in normalized_colors]
                score = correlation(a, b, common)
                checks.append({"train_index": other, "correlation": score,
                               "support_fraction": float(common.mean())})
                if score >= .85:
                    verified_support = common
                    break
            if verified_support is None:
                rejected["independent_view"] += 1
                continue
            center = target_world.mean(0)
            extent = np.linalg.norm(target_world-center, axis=1).max()
            if any(np.linalg.norm(center-np.asarray(r["world_quads"])[1].mean(0)) < .3*extent
                   for r in records):
                rejected["duplicate_receiver"] += 1
                continue
            identifier = len(records)
            target_plane = dict(plane)
            target_plane["center"] = center
            record = {"id": identifier, "train_index": index, "kind": "parallel_planar_template",
                      "proposal": proposal, "world_quads": np.asarray([source_world, target_world]).tolist(),
                      "planes": [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in pl.items()}
                                 for pl in (plane, target_plane)],
                      "checks": checks, "reprojection_rms": error,
                      "support_file": f"support-{identifier:03d}.png"}
            records.append(record)
            save_image(output/record["support_file"], verified_support.astype(np.uint8)*255)
            preview = np.concatenate(colors, axis=1)
            save_image(output/f"match-{identifier:03d}.png",
                       cv2.cvtColor((preview.clip(0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            accepted += 1
            if len(records) >= maximum_records:
                break
        print(f"Quad view {index}: {len(quads)} quads, {len(proposals)} proposals, "
              f"{accepted} accepted; total {len(records)}; rejected {dict(rejected)}", flush=True)
        if len(records) >= maximum_records:
            break
    write_json(output/"surface_matches.json", {"verified": records, "rejections": dict(rejected),
               "scene": scene, "source_run": source_run,
               "configuration": {"frames": frames, "minimum_correlation": minimum_correlation},
               "assumption": "repeated planar templates with identical metric shape and parallel orientation"})
    return {"output": str(output), "verified_templates": len(records), "rejections": dict(rejected)}
