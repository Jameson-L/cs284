"""Project world coordinates into calibrated image pixels."""

import numpy as np


def pixel_project(points, intrinsics, pose):
    """OpenCV array coordinates, accounting for gsplat's j+0.5 pixel centers."""
    fx, fy, cx, cy = intrinsics
    local = (points-pose[:3, 3]) @ pose[:3, :3]
    depth = -local[..., 2]
    safe = np.maximum(depth, 1e-8)
    xy = np.stack([fx*local[..., 0]/safe+cx-.5,
                    -fy*local[..., 1]/safe+cy-.5], -1)
    return xy, depth
