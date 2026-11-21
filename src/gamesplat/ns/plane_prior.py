"""Training-only repeated materials across rectified dominant scene planes."""

from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.io import save_image, write_json
from gamesplat.ns.texture_prior import PriorScene, sampling_scale
from gamesplat.plane_textures import dominant_planes, planar_grid, repeated_atlas_patches
from gamesplat.texture_prior import correlation, detail_correlation, pixel_visible, sample_at


def rgb_image(image):
    """Return the RGB channels used for photometric texture evidence."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError("Texture evidence requires an image with at least three channels")
    return image[..., :3]


def world_grid(corners, size):
    corners = np.asarray(corners, np.float32)
    u = np.linspace(0, 1, size, dtype=np.float32)
    y, x = np.meshgrid(u, u, indexing="ij")
    weights = np.stack([(1-x)*(1-y), x*(1-y), x*y, (1-x)*y], -1)
    return np.einsum("hwi,ij->hwj", weights, corners)


def discover_planar_repeats(output, frames=24, maximum_planes=8, maximum_records=32,
                            maximum_per_plane=8, atlas_reference=None, scene=None, source_run=None, data=None,
                            atlas_size=896, build_atlases_only=False, record_render=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    data = data if data is not None else PriorScene(scene, source_run)
    scene, source_run = data.scene, data.source_run
    points = data.manager.train_dataparser_outputs.metadata.get("points3D_xyz")
    cloud = points.cpu().numpy() if points is not None else np.empty((0, 3), np.float32)
    planes = dominant_planes(cloud, maximum=maximum_planes)
    atlases = []
    if atlas_reference:
        files = sorted((Path("/data/texture_prior")/atlas_reference).glob("atlas-*.npz"))
        if len(files) != len(planes):
            raise ValueError("Atlas cache does not match deterministic plane decomposition")
        atlases = [dict(np.load(p)) for p in files]
    else:
        for plane in planes:
            world, mask = planar_grid(plane, maximum_size=atlas_size)
            h, w = mask.shape
            atlases.append({"world": world, "mask": mask, "rgb": np.zeros((h, w, 3), np.float32),
                            "quality": np.zeros((h, w), np.float32), "view": np.full((h, w), -1, int)})
            if record_render:
                atlases[-1]["render"] = np.zeros((h, w, 3), np.float32)
    indices = np.unique(np.linspace(0, len(data.train)-1, min(frames, len(data.train))).astype(int))
    views = {}
    for index in indices:
        index = int(index)
        image, valid = data.batch(index)
        k, pose = data.calibration(index)
        with torch.no_grad():
            result = data.model.get_outputs(data.camera(index))
        view = {"image": rgb_image(image.cpu().numpy()), "valid": valid[..., 0].cpu().numpy(),
                "depth": result["depth"][..., 0].cpu().numpy(),
                "alpha": result["accumulation"][..., 0].cpu().numpy(), "k": k, "pose": pose}
        views[index] = view
        rendered = result["rgb"].cpu().numpy() if record_render else None
        for atlas in ([] if atlas_reference else atlases):
            xy, visible = pixel_visible(atlas["world"], k, pose, view["depth"], view["alpha"], view["valid"])
            s = sampling_scale(xy)
            quality = np.pad(s, 1, mode="edge")
            choose = visible & atlas["mask"] & (quality > atlas["quality"])
            sampled = sample_at(view["image"], xy)
            atlas["rgb"][choose] = sampled[choose]
            if rendered is not None and choose.any():
                atlas["render"][choose] = sample_at(rendered, xy[choose])
            atlas["quality"][choose] = quality[choose]
            atlas["view"][choose] = index
        print(f"Plane atlas view {index}; {len(planes)} planes", flush=True)
    records, diagnostics = [], []
    for plane_id, atlas in enumerate(atlases):
        plane_accepted = 0
        support = atlas["mask"] & (atlas["quality"] > .08)
        np.savez_compressed(output/f"atlas-{plane_id:02d}.npz", **atlas)
        save_image(output/f"atlas-{plane_id:02d}.png",
                   cv2.cvtColor((atlas["rgb"].clip(0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        save_image(output/f"atlas-{plane_id:02d}-mask.png", support.astype(np.uint8)*255)
        proposals = [] if build_atlases_only else repeated_atlas_patches(atlas["rgb"], support, atlas["quality"])
        print(f"Plane {plane_id}: {len(planes[plane_id]['points'])} sparse points, "
              f"{support.mean():.3f} supported, {len(proposals)} repeats", flush=True)
        for proposal in proposals:
            corners = []
            for side in ("donor", "receiver"):
                x, y = proposal[f"{side}_xy"]
                s = proposal["size"]-1
                corners.append(atlas["world"][[y, y, y+s, y+s], [x, x+s, x+s, x]])
            grids = np.asarray([world_grid(c, 64) for c in corners])
            checked = []
            for i, view in views.items():
                colors, masks = [], []
                for grid in grids:
                    xy, visible = pixel_visible(grid, view["k"], view["pose"], view["depth"],
                                                 view["alpha"], view["valid"])
                    masks.append(visible)
                    colors.append(sample_at(view["image"], xy))
                common = masks[0] & masks[1]
                if common.mean() < .8:
                    continue
                a, b = [cv2.GaussianBlur(c, (0, 0), 1.5) for c in colors]
                # Only one constant gain per channel: local texture cannot be
                # manufactured by a spatially varying lighting correction.
                gain = np.clip(a[common].mean(0)/np.maximum(b[common].mean(0), .03), .4, 2.5)
                b = b*gain
                ncc = correlation(a, b, common)
                detail = detail_correlation(a, b, common)
                if ncc >= .85 and detail >= .65:
                    checked.append((i, common, colors, ncc, detail))
            row = dict(plane=plane_id, **proposal, verified_views=len(checked))
            diagnostics.append(row)
            if len(checked) < 2:
                continue
            if any(np.linalg.norm(np.asarray(corners)[1].mean(0)-np.asarray(r["world_quads"])[1].mean(0))
                   < .4*np.linalg.norm(corners[1][2]-corners[1][0]) for r in records):
                continue
            i, common, colors, ncc, detail = checked[0]
            identifier = len(records)
            record = {"id": identifier, "train_index": i, "kind": "rectified_same_plane_repeat",
                      "proposal": row, "world_quads": np.asarray(corners).tolist(),
                      "checks": [{"train_index": j, "correlation": c, "detail_correlation": d}
                                 for j, _, _, c, d in checked],
                      "support_file": f"support-{identifier:03d}.png"}
            records.append(record)
            plane_accepted += 1
            save_image(output/record["support_file"], common.astype(np.uint8)*255)
            save_image(output/f"match-{identifier:03d}.png",
                       cv2.cvtColor((np.concatenate(colors, 1).clip(0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            if len(records) >= maximum_records or plane_accepted >= maximum_per_plane:
                break
        if len(records) >= maximum_records:
            break
    write_json(output/"surface_matches.json", {"verified": records, "diagnostics": diagnostics,
               "scene": scene, "source_run": source_run,
               "configuration": {"frames": frames, "maximum_planes": maximum_planes},
               "protocol": "Fixed COLMAP planes; disjoint equal-metric texture patches; two-view verification; train only."})
    return {"output": str(output), "verified": len(records), "planes": len(planes)}
