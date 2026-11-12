import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamesplat.surface_materials import (
    SurfaceParameters,
    fit_plane,
    independent_repeat_check,
    intersect_plane,
    project,
    quaternion_matrix,
    sparse_patch_plane,
    split_on_planes,
    unproject,
    visible_samples,
)


def test_camera_roundtrip_and_ray_plane_intersection():
    k = np.array([120., 115., 100., 80.])
    pose = np.eye(4)[:3]
    pose[:, 3] = [0.3, 1.2, -0.1]
    pixels = np.array([[[15., 20.], [130., 90.]]])
    z = np.array([[3., 3.]])
    world = unproject(pixels, z, k, pose)
    xy, depth = project(world, k, pose)
    np.testing.assert_allclose(xy, pixels)
    np.testing.assert_allclose(depth, z)
    plane = {"center": np.array([0., 0., -3.1]), "normal": np.array([0., 0., 1.])}
    hit, distance = intersect_plane(pixels, k, pose, plane)
    np.testing.assert_allclose(hit, world)
    np.testing.assert_allclose(distance, z)


def test_plane_fit_tolerates_outliers_but_rejects_steps_and_lines():
    rng = np.random.default_rng(42)
    xy = rng.uniform(-1, 1, (400, 2))
    points = np.c_[xy, 0.2*xy[:, 0]-0.3*xy[:, 1]+rng.normal(0, .002, 400)]
    points[:25, 2] += 0.5
    plane = fit_plane(points)
    assert plane is not None and plane["inlier_fraction"] > 0.9
    expected = np.array([-.2, .3, 1.]); expected /= np.linalg.norm(expected)
    assert abs(plane["normal"] @ expected) > .999
    stepped = np.c_[xy, np.where(xy[:, 0] > 0, 0.5, 0)]
    assert fit_plane(stepped) is None
    line = np.c_[np.linspace(-1, 1, 400), np.zeros((400, 2))]
    assert fit_plane(line) is None


def test_visibility_rejects_occluded_masked_and_behind_camera_points():
    pose = np.eye(4)[:3]; k = [100., 100., 50., 50.]
    depth = np.full((100, 100), 3., np.float32)
    alpha = np.ones_like(depth); valid = np.ones_like(depth)
    pixels = np.array([[[20., 20.], [70., 20.], [20., 70.], [70., 70.]]])
    world = unproject(pixels, np.array([[3., 4., 3., -3.]]), k, pose)
    valid[65:75, 15:25] = 0
    _, visible = visible_samples(world, k, pose, depth, alpha, valid)
    assert visible.tolist() == [[True, False, False, False]]


def base_parameters():
    return {"means": torch.tensor([[0., 0., -3.], [.3, 0., -3.]]),
            "scales": torch.tensor([[.2, .1, .02], [.1, .1, .02]]).log(),
            "quats": torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1),
            "features_dc": torch.zeros(2, 3), "features_rest": torch.zeros(2, 15, 3),
            "opacities": torch.ones(2, 1)}


def test_split_preserves_tangent_moments_and_gives_matched_initialization():
    p = base_parameters()
    plane = {"center": np.array([0., 0., -3.]), "normal": np.array([0., 0., 1.])}
    split, active, bases = split_on_planes(p, [0], [plane])
    assert len(split["means"]) == 5 and len(active) == 4
    centers = split["means"][active].numpy()
    rotations = quaternion_matrix(split["quats"][active].numpy())
    scales = split["scales"][active].exp().numpy()
    cov = np.mean([(r*s) @ (r*s).T for r, s in zip(rotations, scales)], 0)
    cov += centers.T @ centers/4 - np.outer(centers.mean(0), centers.mean(0))
    np.testing.assert_allclose(cov[:2, :2], np.diag([.2**2, .1**2]), atol=2e-7)
    np.testing.assert_allclose(centers[:, 2], -3.)
    a, b = SurfaceParameters(split, active, bases), SurfaceParameters(split, active, bases)
    for key, value in a.items():
        torch.testing.assert_close(value, b[key], rtol=0, atol=0)


def test_surface_parameter_gradients_move_only_active_splats_within_plane():
    p = base_parameters()
    normal = np.array([1., 2., 3.]); normal /= np.linalg.norm(normal)
    plane = {"center": np.array([0., 0., -3.]), "normal": normal}
    split, active, bases = split_on_planes(p, [0], [plane])
    params = SurfaceParameters(split, active, bases)
    optimizer = torch.optim.Adam(params.parameters(), lr=.1)
    loss = (params["means"][active, 0]-1).square().mean()
    loss += (params["scales"][active, 0]+1).square().mean()
    loss += (params["quats"][active, 3]-.2).square().mean()
    loss.backward()
    assert params.offset.grad.abs().sum() > 0
    assert params.size.grad.abs().sum() > 0
    assert params.angle.grad.abs().sum() > 0
    optimizer.step(); params.constrain()
    points = params["means"][active].detach().numpy()
    np.testing.assert_allclose((points-plane["center"]) @ normal, 0, atol=2e-7)
    for key, initial in split.items():
        torch.testing.assert_close(params[key][0], initial[0], rtol=0, atol=0)
    rotation = quaternion_matrix(params["quats"][active].detach().numpy())
    np.testing.assert_allclose(rotation[:, :, 2], np.tile(normal, (4, 1)), atol=1e-6)


def test_independent_check_needs_matching_texture_and_joint_visibility():
    rng = np.random.default_rng(2)
    texture = rng.uniform(.1, .9, (24, 24)).astype(np.float32)
    image = np.zeros((80, 160, 3), np.float32)
    image[20:44, 10:34] = texture[..., None]
    image[20:44, 100:124] = texture[..., None]*.8
    yy, xx = np.mgrid[20:44, 10:34]
    xy = np.stack([xx, yy], -1).astype(np.float32)
    k, pose = [100., 100., 80., 40.], np.eye(4)[:3]
    donor = unproject(xy, np.full((24, 24), 3), k, pose)
    receiver = unproject(xy+[90, 0], np.full((24, 24), 3), k, pose)
    view = {"image": image, "depth": np.full((80, 160), 3., np.float32),
            "alpha": np.ones((80, 160), np.float32), "valid": np.ones((80, 160), np.float32),
            "intrinsics": k, "pose": pose}
    score, _ = independent_repeat_check(donor, receiver, view)
    assert score > .99
    view["image"][20:44, 100:124] = rng.uniform(0, 1, (24, 24, 3))
    score, _ = independent_repeat_check(donor, receiver, view)
    assert score < .3
    view["depth"][:, 90:] = 2
    score, _ = independent_repeat_check(donor, receiver, view)
    assert score is None


def test_sparse_plane_uses_local_colmap_support_and_rejects_wrong_depth():
    rng = np.random.default_rng(4)
    xy = rng.uniform([15, 15], [85, 85], (300, 2)).astype(np.float32)
    k, pose = [100., 100., 50., 50.], np.eye(4)[:3]
    cloud = unproject(xy, np.full(300, 3.), k, pose)
    yy, xx = np.mgrid[30:70, 30:70]
    pixels = np.stack([xx, yy], -1)
    view = {"intrinsics": k, "pose": pose, "valid": np.ones((100, 100), np.float32),
            "depth": np.full((100, 100), 3., np.float32)}
    plane = sparse_patch_plane(cloud, pixels, view)
    assert plane is not None and plane["source"] == "existing_colmap_points"
    assert abs(plane["normal"][2]) > .999
    view["depth"][:] = 1.
    assert sparse_patch_plane(cloud, pixels, view) is None
