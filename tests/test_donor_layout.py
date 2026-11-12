from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamesplat.ns.donor_layout import build_donor_layout, project_covariance, transfer_layout
from gamesplat.surface_materials import quaternion_matrix
from gamesplat.texture_splats import HybridTextureParameters


def test_layout_transfer_preserves_texture_phase_and_receiver_surface_offset():
    y, x = np.mgrid[0:1:11j, 0:1:11j]
    donor = np.stack([x, y, np.full_like(x, -3)], -1)
    receiver = donor+[2, 0, 0]
    mapped, rotation, scale = transfer_layout(np.array([[.25, .5, -2.9]]), donor, receiver,
                                             [[1, 0, 2], [0, 1, 0]], .1, .2)
    np.testing.assert_allclose(mapped, [[2.05, .5, -2.8]], atol=1e-7)
    np.testing.assert_allclose(rotation, np.eye(3))
    assert scale == pytest.approx(1)


def test_surface_covariance_preserves_anisotropic_tangent_footprint():
    normal = np.array([1., 2., 3.]); normal /= np.linalg.norm(normal)
    a = np.array([[[.2, .03, .01], [.04, .1, .03], [.02, .01, .08]]])
    original = a@a.transpose(0, 2, 1)
    scales, quats = project_covariance(original, normal)
    r = quaternion_matrix(quats)
    actual = (r*scales[:, None])@(r*scales[:, None]).transpose(0, 2, 1)
    projection = np.eye(3)-np.outer(normal, normal)
    np.testing.assert_allclose(projection@actual@projection, projection@original@projection, atol=1e-10)
    np.testing.assert_allclose(r[:, :, 2], normal[None], atol=1e-10)
    assert scales[0, 2] <= .1*scales[0, :2].min()+1e-12


def layout_scene(source_count=25):
    y, x = np.mgrid[-.4:.4:5j, -.4:.4:5j]
    source = np.stack([x, y, np.full_like(x, -10)], -1).reshape(-1, 3)
    target = source+[3, 0, 0]
    means = torch.tensor(np.r_[source[:source_count], target], dtype=torch.float32)
    n = len(means)
    p = {"means": means, "scales": torch.full((n, 3), np.log(.02)),
         "quats": torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1),
         "opacities": torch.full((n, 1), 2.), "features_dc": torch.full((n, 3), 8.),
         "features_rest": torch.ones(n, 15, 3)}
    y, x = np.mgrid[-.5:.5:64j, -.5:.5:64j]
    world = np.stack([x, y, np.full_like(x, -10)], -1).astype(np.float32)
    candidate = {"world": world+[3, 0, 0], "donor_world": world,
                 "metadata": {"donor_view": 0, "receiver_view": 1, "alignment": [[1, 0, 0], [0, 1, 0]]}}
    def outputs(index):
        return {"rgb": torch.full((200, 200, 3), .8 if index == 0 else .2),
                "depth": torch.full((200, 200, 1), 10.), "accumulation": torch.ones(200, 200, 1)}

    data = SimpleNamespace(device="cpu", camera=lambda i: i,
                           calibration=lambda i: (np.array([100., 100., 100., 100.]), np.eye(4)[:3]),
                           batch=lambda i: (torch.zeros(200, 200, 3), torch.ones(200, 200, 1)),
                           model=SimpleNamespace(get_outputs=outputs))
    return p, data, candidate


def test_layout_initial_color_uses_receiver_only_and_preserves_donor_parameters():
    p, data, candidate = layout_scene()
    result, active, removed, _ = build_donor_layout(data, p, [candidate])
    assert len(active) == len(removed) == 25
    torch.testing.assert_close(result["features_dc"][:25], p["features_dc"][:25])
    rgb = result["features_dc"][active]*.28209479177387814+.5
    torch.testing.assert_close(rgb, torch.full_like(rgb, .2))
    assert not result["features_rest"][active].any()


def test_failed_geometry_still_refines_receiver_color_with_exact_original_geometry():
    p, data, candidate = layout_scene(source_count=1)
    working, active, removed, rows = build_donor_layout(data, p, [candidate], color_fallback=True,
                                                       receiver_ids=[list(range(1, 26))])
    assert removed == [] and active.tolist() == list(range(1, 26))
    assert rows[0]["route"] == "color_only"
    for key in p:
        torch.testing.assert_close(working[key], p[key], atol=0, rtol=0)
    params = HybridTextureParameters(working, active, torch.zeros(len(active), dtype=torch.bool))
    optimizer = torch.optim.Adam([params.colors], lr=.1)
    loss = params["features_dc"][active].square().mean()
    loss.backward(); optimizer.step()
    assert params.colors.grad.abs().sum() > 0
    assert not torch.equal(params["features_dc"][active], p["features_dc"][active])
    with torch.no_grad():
        params.alpha.fill_(3)
    for key in ("means", "scales", "quats", "opacities", "features_rest"):
        torch.testing.assert_close(params[key], p[key], atol=0, rtol=0)
    torch.testing.assert_close(params["features_dc"][0], p["features_dc"][0])


def test_mixed_routes_remap_retained_receiver_indices_after_geometry_replacement():
    p, data, first = layout_scene()
    p = {k: torch.cat([v, v[25:].clone()]) for k, v in p.items()}
    p["means"][50:, 0] += 3
    second = dict(first, world=first["world"]+[3, 0, 0], donor_world=first["donor_world"]+[9, 0, 0])
    working, active, removed, rows = build_donor_layout(data, p, [first, second], color_fallback=True,
                                 receiver_ids=[list(range(25, 50)), list(range(50, 75))])
    assert removed == list(range(25, 50))
    assert [r["route"] for r in rows] == ["geometry_and_color", "color_only"]
    assert active.tolist() == list(range(25, 75))
    opacity_mask = active >= len(p["means"])-len(removed)
    assert opacity_mask.tolist() == [False]*25+[True]*25
    torch.testing.assert_close(working["means"][active[:25]], p["means"][50:])


def test_image_space_texture_warp_can_allow_color_while_disallowing_layout_reuse():
    p, data, candidate = layout_scene()
    candidate["metadata"]["alignment"] = [[1.1, .02, 0], [0, 1., 0]]
    result, active, removed, rows = build_donor_layout(data, p, [candidate], color_fallback=True,
                                                       receiver_ids=[list(range(25, 50))])
    assert rows[0]["rejected"] == "nonrigid_texture_warp"
    assert rows[0]["route"] == "color_only" and removed == []
    assert active.tolist() == list(range(25, 50))
    for key, value in p.items():
        torch.testing.assert_close(result[key], value)
