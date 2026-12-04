"""Train Splatfacto with seed Gaussians flattened onto the Minecraft block faces they lie on.

MineSplat raycasts its sparse points against the game's own geometry and writes them in world
coordinates, where a block model face sits on a 1/16-block plane along exactly one axis. That axis
is the face normal. Splatfacto otherwise seeds isotropic spheres with random orientations, which
leaves training to discover the flat surfaces; here each seed starts as a disc in its face.
"""

import json
import sys
from pathlib import Path

import numpy as np

MODEL_GRID = 1 / 16
GRID_TOLERANCE = 2e-6
THICKNESS_RATIO = 0.1


def grid_normals(points, *, grid=MODEL_GRID, tolerance=GRID_TOLERANCE):
    """Return the axis-aligned normal of each world point, or zeros when it is not one face.

    Points on a block edge sit on two grid planes, and points on diagonal geometry such as flower
    crosses sit on none; both stay unoriented.
    """
    points = np.asarray(points, dtype=np.float64)
    scaled = points / grid
    on_plane = np.abs(scaled - np.round(scaled)) <= tolerance / grid
    normals = np.zeros_like(points)
    single = on_plane.sum(axis=1) == 1
    normals[single] = on_plane[single]
    return normals


def disc_quaternions(normals):
    """WXYZ unit quaternions whose rotation carries the local z axis onto each normal."""
    normals = np.asarray(normals, dtype=np.float64)
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    # A disc looks the same from both sides; flipping into +z avoids the antipodal singularity.
    normals = np.where(normals[:, 2:] < 0, -normals, normals)
    x, y, z = normals.T
    quaternions = np.stack((1 + z, -y, x, np.zeros_like(z)), axis=1)
    return quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)


def _seed_source(datamanager):
    """Return the seed PLY and the transform Nerfstudio applied to its points."""
    data = Path(datamanager.dataparser.config.data)
    transforms = data if data.suffix == ".json" else data / "transforms.json"
    meta = json.loads(transforms.read_text())
    if meta.get("ply_file_path") is None:
        raise ValueError("Surface initialization requires the dataset's seed point PLY")
    outputs = datamanager.train_dataparser_outputs
    transform = np.vstack((outputs.dataparser_transform.double().numpy(), [0, 0, 0, 1]))
    # Nerfstudio moves the points without the applied transform it folds into the reported one.
    if "applied_transform" in meta:
        transform = transform @ np.linalg.inv(np.vstack((meta["applied_transform"], [0, 0, 0, 1])))
    return transforms.parent / meta["ply_file_path"], transform[:3], float(outputs.dataparser_scale)


def apply_surface_init(pipeline):
    """Flatten the seed Gaussians of a freshly populated Splatfacto model in place."""
    import open3d as o3d
    import torch

    model, datamanager = pipeline.model, pipeline.datamanager
    ply, transform, scale = _seed_source(datamanager)
    # The same reader, and so the same order, Nerfstudio used to seed the model.
    raw = np.asarray(o3d.io.read_point_cloud(str(ply)).points, dtype=np.float64)
    seeds = (raw.astype(np.float32) @ transform[:, :3].T + transform[:, 3]) * scale

    params = model.gauss_params
    means = params["means"].detach().double().cpu().numpy()
    if len(means) != len(raw):
        raise ValueError(f"Splatfacto seeded {len(means)} Gaussians from {len(raw)} PLY points")
    # Nerfstudio transforms in float32, which loses precision far from the world origin.
    if not np.allclose(means, seeds, rtol=0, atol=0.01 * scale):
        raise ValueError("Splatfacto seed positions do not match the dataset's PLY")

    world_normals = grid_normals(raw)
    rows = np.flatnonzero(world_normals.any(axis=1))
    if not len(rows):
        raise ValueError("No seed point lies on a Minecraft block face; is this a MineSplat capture?")
    rotation = transform[:, :3]
    normals = world_normals[rows] @ rotation.T
    with torch.no_grad():
        index = torch.from_numpy(rows).to(params["quats"].device)
        quats = torch.from_numpy(disc_quaternions(normals)).to(params["quats"])
        params["quats"][index] = quats
        params["scales"][index, 2] += float(np.log(THICKNESS_RATIO))
    print(f"Flattened {len(rows)} of {len(raw)} seed Gaussians onto block faces", flush=True)
    return len(rows)


def main():
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.scripts.train import entrypoint

    setup = Trainer.setup

    def setup_with_surfaces(trainer, *args, **kwargs):
        setup(trainer, *args, **kwargs)
        if trainer._start_step != 0:
            raise ValueError("Surface initialization only applies to training from scratch")
        apply_surface_init(trainer.pipeline)

    Trainer.setup = setup_with_surfaces
    sys.argv[0] = "ns-train"
    entrypoint()


if __name__ == "__main__":
    main()
