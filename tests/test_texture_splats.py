import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamesplat.surface_materials import quaternion_matrix
from gamesplat.texture_splats import (
    TangentTextureParameters,
    planar_texture_basis,
    split_texture_basis,
)


def test_split_texture_basis_preserves_full_covariance_centroid_and_mass():
    q = torch.tensor([[.7, .2, -.3, .4]])
    q /= q.norm(dim=-1, keepdim=True)
    p = {"means": torch.tensor([[1., 2., -3.]]), "scales": torch.tensor([[.02, .3, .1]]).log(),
         "quats": q, "opacities": torch.tensor([[.6]]), "features_dc": torch.tensor([[.1, .2, .3]])}
    result, ids = split_texture_basis(p, [0])
    means = result["means"][ids].numpy()
    np.testing.assert_allclose(means.mean(0), p["means"][0], atol=2e-7)
    r = quaternion_matrix(q.numpy())[0]
    expected = (r*np.array([.02, .3, .1]))@(r*np.array([.02, .3, .1])).T
    s = result["scales"][ids].exp().numpy()
    centers = means-means.mean(0)
    covariance = np.mean([(r*a)@(r*a).T for a in s], 0)+centers.T@centers/9
    np.testing.assert_allclose(covariance, expected, atol=2e-8)
    # Area shrinks by three, alpha by three, with nine children.
    child_mass = float(result["opacities"][ids].sigmoid().sum())/3
    assert child_mass == pytest.approx(float(p["opacities"].sigmoid()), rel=1e-6)
    torch.testing.assert_close(result["features_dc"], p["features_dc"].repeat(9, 1))


def test_planar_basis_replaces_only_local_surface_and_keeps_donor_out_of_initialization():
    p = {"means": torch.tensor([[.5, .5, -3.], [2., .5, -3.], [.5, .5, -2.]]),
         "scales": torch.full((3, 3), -3.), "quats": torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1),
         "opacities": torch.zeros(3, 1), "features_dc": torch.zeros(3, 3),
         "features_rest": torch.zeros(3, 15, 3)}
    y, x = np.mgrid[0:1:8j, 0:1:8j]
    world = np.stack([x, y, np.full_like(x, -3)], -1).astype(np.float32)
    support = np.ones((8, 8), bool); support[0] = False
    chart = {"grid": world, "rgb": np.full_like(world, .3), "support": support}
    result, ids, removed = planar_texture_basis(p, [chart])
    assert removed == [0] and len(ids) == 56
    torch.testing.assert_close(result["means"][:2], p["means"][1:])
    np.testing.assert_allclose(result["means"][ids, 2], -3)
    rgb = result["features_dc"][ids]*.28209479177387814+.5
    torch.testing.assert_close(rgb, torch.full_like(rgb, .3))
    normal = quaternion_matrix(result["quats"][ids].numpy())[:, :, 2]
    np.testing.assert_allclose(normal, np.tile([0, 0, 1], (56, 1)), atol=1e-6)


def test_cropped_virtual_camera_preserves_rays_without_mutating_source_intrinsics():
    from copy import copy
    from types import SimpleNamespace

    from gamesplat.ns.texture_prior import crop_camera
    from gamesplat.texture_prior import pixel_intersect

    original = SimpleNamespace(fx=torch.tensor([[100.]]), fy=torch.tensor([[110.]]),
                               cx=torch.tensor([[100.]]), cy=torch.tensor([[80.]]),
                               width=torch.tensor([[200]]), height=torch.tensor([[160]]))
    pose = np.eye(4)[:3]
    data = SimpleNamespace(device="cpu", camera=lambda *a: copy(original),
                           calibration=lambda *a: (np.array([100., 110., 100., 80.]), pose))
    y, x = np.mgrid[-.4:.4:12j, -.5:.5:12j]
    world = np.stack([x, y, np.full_like(x, -3)], -1)
    camera, grid, _ = crop_camera(data, 0, world, scale=2.3)
    assert float(original.cx) == 100 and float(original.fx) == 100
    assert int(original.width) == 200
    pixels = (grid[0].numpy()+1)/2*np.array([int(camera.width), int(camera.height)])-.5
    k = np.array([float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy)])
    reconstructed, _ = pixel_intersect(pixels, k, pose,
                  {"normal": np.array([0., 0., 1.]), "center": np.array([0., 0., -3.])})
    np.testing.assert_allclose(reconstructed, world, atol=2e-7)


def test_tangent_refinement_starts_exactly_at_baseline_and_keeps_normal_distance():
    p = {"means": torch.tensor([[0., 0., -3.], [.5, .5, -3.]]),
         "scales": torch.tensor([[.02, .3, .1], [.02, .3, .1]]).log(),
         "quats": torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1),
         "opacities": torch.zeros(2, 1), "features_dc": torch.zeros(2, 3)}
    n = np.array([1., 2., 3.]); n /= np.linalg.norm(n)
    u = np.cross(n, [1, 0, 0]); u /= np.linalg.norm(u)
    basis = np.stack([u, np.cross(n, u)], -1)
    params = TangentTextureParameters(p, torch.arange(2),
                   torch.tensor(np.tile(basis, (2, 1, 1)), dtype=torch.float32), torch.tensor([True, False]))
    for k, v in params.items():
        torch.testing.assert_close(v, p[k], atol=0, rtol=0)
    loss = (params["means"][0, 0]-1).square()+params["scales"][0, 1].square()
    loss.backward()
    assert params.offset.grad.abs().sum() > 0 and params.log_size.grad.abs().sum() > 0
    with torch.no_grad():
        params.offset.fill_(.8); params.log_size.fill_(.8); params.alpha.fill_(3)
    params.constrain()
    delta = (params["means"]-p["means"]).detach().numpy()
    np.testing.assert_allclose(delta@n, 0, atol=1e-7)
    torch.testing.assert_close(params["means"][1], p["means"][1])
    torch.testing.assert_close(params["opacities"][1], p["opacities"][1])
    # The smallest covariance axis retains its original thickness.
    torch.testing.assert_close(params["scales"][:, 0], p["scales"][:, 0])
