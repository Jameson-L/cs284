"""Convert an undistorted COLMAP text model into Nerfstudio training metadata."""

import json
from pathlib import Path

import numpy as np

from .io import write_json


def _camera_to_world(qvec, tvec):
    q = np.asarray(qvec, dtype=np.float64)
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("COLMAP image has an invalid quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    c2w = np.eye(4)
    c2w[:3, :3] = rotation.T
    c2w[:3, 3] = -rotation.T @ np.asarray(tvec, dtype=np.float64)
    c2w[:3, 1:3] *= -1
    return c2w


def _read_cameras(path: Path):
    cameras = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        identifier, model, width, height, *params = line.split()
        params = list(map(float, params))
        if model == "SIMPLE_PINHOLE":
            fx, cx, cy = params
            fy = fx
        elif model == "PINHOLE":
            fx, fy, cx, cy = params
        else:
            raise ValueError(f"Only undistorted pinhole cameras are supported, got {model}")
        cameras[int(identifier)] = {"fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
                                    "w": int(width), "h": int(height)}
    return cameras


def _read_images(path: Path):
    images = []
    with path.open() as stream:
        while line := stream.readline():
            if line.startswith("#") or not line.strip():
                continue
            values = line.strip().split(maxsplit=9)
            if len(values) != 10:
                raise ValueError(f"Invalid COLMAP image record: {line}")
            images.append({"id": int(values[0]), "qvec": list(map(float, values[1:5])),
                           "tvec": list(map(float, values[5:8])), "camera": int(values[8]),
                           "name": values[9]})
            if stream.readline() == "":
                raise ValueError("Truncated COLMAP image observation record")
    return sorted(images, key=lambda image: image["name"])


def prepare_colmap_dataset(dataset: Path, holdout_every: int = 8):
    """Write transforms and sparse initialization files using supplied COLMAP poses."""
    dataset = Path(dataset)
    transforms = dataset / "transforms.json"
    if transforms.is_file():
        return transforms
    model = dataset / "sparse" / "0"
    cameras_file, images_file = model / "cameras.txt", model / "images.txt"
    if not cameras_file.is_file() or not images_file.is_file():
        raise ValueError("Native COLMAP input requires sparse/0/cameras.txt and images.txt")
    cameras, images = _read_cameras(cameras_file), _read_images(images_file)
    available = {path.name for path in (dataset / "images").iterdir() if path.is_file()}
    if len(images) < 3 or any(image["name"] not in available for image in images):
        raise ValueError("COLMAP images must correspond to files in dataset/images")
    frames, splits, train_ids = [], {"train": [], "val": [], "test": []}, set()
    for index, image in enumerate(images):
        split = "val" if index % holdout_every == 0 else "test" if index % holdout_every == holdout_every // 2 else "train"
        relative = f"images/{image['name']}"
        splits[split].append(relative)
        if split == "train":
            train_ids.add(image["id"])
        frames.append({"file_path": relative, "transform_matrix": _camera_to_world(image["qvec"], image["tvec"]).tolist(),
                       **cameras[image["camera"]]})
    points = []
    points_file = model / "points3D.txt"
    if points_file.is_file():
        for line in points_file.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            values = line.split()
            if len(values) < 8:
                continue
            track_ids = set(map(int, values[8::2]))
            if not track_ids or len(track_ids & train_ids) >= 2:
                points.append(values[1:4] + values[4:7])
    if len(points) < 4:
        raise ValueError("COLMAP model must provide at least four sparse points")
    header = (f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    (dataset / "points3D.ply").write_text(header + "\n".join(" ".join(point) for point in points) + "\n")
    write_json(transforms, {"camera_model": "OPENCV", "k1": 0, "k2": 0, "p1": 0, "p2": 0,
                            "orientation_override": "none", "ply_file_path": "points3D.ply",
                            "applied_transform": np.eye(4)[:3].tolist(), "frames": frames,
                            **{f"{name}_filenames": files for name, files in splits.items()}})
    return transforms
