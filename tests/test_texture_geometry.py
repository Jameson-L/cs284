import numpy as np
import pytest

pytest.importorskip("torch")

from gamesplat.texture_geometry import fit_patch_pose, plane_warp
from gamesplat.texture_prior import pixel_intersect, pixel_project


def grid(z, n=64):
    y, x = np.mgrid[-.5:.5:complex(n), -.5:.5:complex(n)]
    return np.stack([x, y, np.full_like(x, z)], -1).astype(np.float32)


def test_plane_warp_is_identity_or_preserves_reference_projection_and_footprint():
    old = grid(-3)
    new = grid(-3.03)
    means = old[::8, ::8].reshape(-1, 3).copy()
    means[:, 2] += np.linspace(-.01, .01, len(means))
    origin = np.array([.2, -.1, 0])
    unchanged, scales = plane_warp(means, old, old, origin)
    np.testing.assert_array_equal(unchanged, means)
    np.testing.assert_array_equal(scales, np.ones(len(means)))
    moved, scales = plane_warp(means, old, new, origin)
    pose = np.eye(4)[:3]; pose[:, 3] = origin
    before, depth_before = pixel_project(means, [200, 200, 160, 160], pose)
    after, depth_after = pixel_project(moved, [200, 200, 160, 160], pose)
    np.testing.assert_allclose(before, after, atol=1e-7)
    np.testing.assert_allclose(scales/depth_after, 1/depth_before, atol=1e-7)
    assert np.mean(moved[:, 2]-means[:, 2]) < -.029


def test_repeated_metric_template_recovers_plane_depth_from_multiple_views():
    true, old = grid(-3), grid(-3.06)
    poses = np.repeat(np.eye(4)[None, :3], 12, axis=0)
    poses[:, 0, 3] = np.linspace(-.8, .8, len(poses))
    poses[:, 1, 3] = .2*np.sin(np.arange(len(poses)))
    ks = np.repeat(np.array([[180., 170., 160., 160.]]), len(poses), axis=0)

    def texture(points):
        x, y = points[..., 0], points[..., 1]
        return np.stack([.4+.1*np.sin(2*np.pi*(3*x+y)),
                         .4+.12*np.cos(2*np.pi*(x+2*y)),
                         .4+.08*np.sin(2*np.pi*(2*x-3*y))], -1).astype(np.float32)

    images = []
    plane = {"center": np.array([0, 0, -3.]), "normal": np.array([0., 0., 1.])}
    for k, pose in zip(ks, poses):
        xy, _ = pixel_project(old, k, pose)
        points, _ = pixel_intersect(xy, k, pose, plane)
        images.append(texture(points))
    observations = {"world": old[None, None], "images": np.asarray(images)[:, None, None],
                    "visible": np.ones((len(poses), 1, 1, 64, 64), bool),
                    "base_support": np.ones((1, 64, 64), bool), "intrinsics": ks, "poses": poses}
    result = fit_patch_pose(observations, 0, 0, texture(true), iterations=180)
    assert abs(result["world"][..., 2].mean()+3) < .01
    assert result["metadata"]["final_score_error"] < .1*result["metadata"]["initial_score_error"]
