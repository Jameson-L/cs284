from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamesplat.ns.projected_texture import color_fit, fit_native_guides, surface_bake_basis
from gamesplat.ns.layout_residual import fit_layout_residual
from gamesplat.ns.native_texels import pixel_texels
from gamesplat.ns import projected_texture
from gamesplat.ns.shared_template import fit_donor_detail_residual
from gamesplat.shared_template import SH_C0, InstancedGaussianParameters, quaternion_rotation


def template_scene(shared=True, independent_harmonics=False, independent_geometry=False, sh_count=15, **kwargs):
    original = {"means": torch.tensor([[10., 0, -3], [11, 0, -3], [.1, .2, -3], [.7, .8, -3], [3, 0, -3]]),
                "scales": torch.full((5, 3), np.log(.02)),
                "quats": torch.tensor([[1., 0, 0, 0]]).repeat(5, 1),
                "features_dc": torch.arange(15, dtype=torch.float32).reshape(5, 3)/20,
                "features_rest": torch.ones(5, sh_count, 3)*.1, "opacities": torch.ones(5, 1)}
    rotations = np.asarray([np.eye(3), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]], np.float32)
    centers = np.array([[.5, .5, -3], [3.5, .5, -3]], np.float32)
    model = InstancedGaussianParameters(original, torch.tensor([0, 1]), torch.tensor([2, 3]),
        rotations, [[0, 0, 0], [4, 0, 0]], [1, 1], centers,
        np.asarray([np.eye(3), np.eye(3)]), [1, 1], [[.1, .2], [.7, .8]],
        [[1, 1, 1], [.8, 1.1, 1]], shared=shared, independent_harmonics=independent_harmonics,
        independent_geometry=independent_geometry, **kwargs)
    return original, model


def test_shared_and_independent_initializations_and_background_are_identical():
    original, shared = template_scene(True)
    _, independent = template_scene(False)
    for key in original:
        torch.testing.assert_close(shared[key], independent[key], rtol=0, atol=0)
        torch.testing.assert_close(shared[key][:2], original[key][:2], rtol=0, atol=0)
        torch.testing.assert_close(shared[key][2:4], original[key][2:4], rtol=0, atol=0)
    expected = original["means"][2:4]@shared.rotations[1].T+shared.translations[1]
    torch.testing.assert_close(shared["means"][4:], expected)
    torch.testing.assert_close(quaternion_rotation(shared["quats"][4:]), shared.rotations[1].expand(2, 3, 3))
    assert shared["means"].shape == (6, 3)


def test_receiver_gradient_updates_common_template_but_not_independent_source():
    for sharing in (True, False):
        _, model = template_scene(sharing)
        before = model["features_dc"][2:4].detach().clone()
        optimizer = torch.optim.SGD([model.colors], lr=.1)
        model["features_dc"][4:].sum().backward(); optimizer.step()
        changed = not torch.equal(before, model["features_dc"][2:4])
        assert changed == sharing


def test_shared_material_preserves_dc_sharing_with_independent_directional_appearance():
    _, model = template_scene(True, independent_harmonics=True)
    _, control = template_scene(False)
    for key in model.names:
        torch.testing.assert_close(model[key], control[key], rtol=0, atol=0)
    before = model["features_rest"][2:4].detach().clone()
    optimizer = torch.optim.SGD([model.harmonics], lr=.1)
    model["features_rest"][4:].sum().backward();optimizer.step()
    torch.testing.assert_close(model["features_rest"][2:4], before, rtol=0, atol=0)
    assert model.harmonics.grad[1].abs().sum() > 0
    before = model["features_dc"][2:4].detach().clone()
    optimizer = torch.optim.SGD([model.colors], lr=.1)
    model["features_dc"][4:].sum().backward();optimizer.step()
    assert not torch.equal(model["features_dc"][2:4], before)


def test_pose_and_covariance_gradients_are_finite_with_fixed_source_gauge():
    _, model = template_scene()
    loss = model["means"].square().sum()+model["quats"].sum()+model["scales"].sum()
    loss.backward()
    for parameter in (model.pose_translation, model.pose_rotation, model.orientation, model.log_size):
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert model.pose_translation.grad[0].abs().sum() == 0
    assert model.pose_rotation.grad[0].abs().sum() == 0


def test_color_only_sharing_allows_instance_specific_geometry_and_directional_appearance():
    _, model = template_scene(True, independent_harmonics=True, independent_geometry=True)
    _, control = template_scene(False)
    for key in model.names:
        torch.testing.assert_close(model[key], control[key], rtol=0, atol=0)
    before = model['means'][2:4].detach().clone()
    optimizer = torch.optim.SGD([model.offset, model.colors], lr=.1)
    (model['means'][4:].sum()+model['features_dc'][4:].sum()).backward()
    optimizer.step()
    torch.testing.assert_close(model['means'][2:4], before, rtol=0, atol=0)
    assert model.offset.grad[1].abs().sum() > 0
    assert model.colors.grad[0].abs().sum() > 0


def test_appearance_is_baked_into_standard_sh_without_extra_runtime_fields():
    original, model = template_scene()
    rgb = model["features_dc"][4:]*.28209479177387814+.5
    expected = (original["features_dc"][2:4]*.28209479177387814+.5)*model.base_gain[1]
    torch.testing.assert_close(rgb, expected)
    with torch.no_grad():
        model.colors.normal_(0, .1); model.offset.normal_(0, .1)
        model.light_gain.normal_(0, .1); model.pose_rotation.normal_(0, .1)
    exported = model.materialize()
    assert set(exported) == set(original)
    for key, value in exported.items():
        assert not value.requires_grad
        torch.testing.assert_close(value, model[key], rtol=0, atol=0)
        torch.testing.assert_close(value[:2], original[key][:2], rtol=0, atol=0)


def test_receiver_only_control_preserves_its_own_world_parameters_without_donor_content():
    original, model = template_scene(False)
    desired = {key: value[2:4].clone() for key, value in original.items()}
    desired['means'] += torch.tensor([4., .2, .3])
    desired['features_dc'] += .4
    desired['features_rest'] *= .3
    desired['scales'] += .2
    desired['opacities'] -= .5
    model.set_independent_instance(1, desired, [[.2, .7], [.6, .3]])
    for key in original:
        torch.testing.assert_close(model[key][4:], desired[key], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(model[key][2:4], original[key][2:4], rtol=0, atol=0)


def test_degree_zero_sh_has_a_finite_regularizer_and_standard_export_shape():
    _, model = template_scene(sh_count=0)
    assert torch.isfinite(model.regularization())
    assert model.materialize()['features_rest'].shape == (6, 0, 3)


def test_zero_bounds_freeze_geometry_and_instance_lighting():
    _, model = template_scene(tangent_offset_limit=0, normal_offset_limit=0,
        scale_limit=1, rotation_limit=0, opacity_limit=0, light_gain_limit=0,
        light_bias_limit=0, translation_limit=0, angle_limit=0)
    before = model.materialize()
    with torch.no_grad():
        for value in (model.offset, model.log_size, model.orientation, model.alpha,
                      model.pose_translation, model.pose_rotation, model.light_gain, model.light_bias):
            value.fill_(3)
    for name, value in model.materialize().items():
        torch.testing.assert_close(value, before[name], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("target, should_transfer", [(.52, True), (.48, False)])
def test_donor_residual_requires_cross_view_support_and_preserves_geometry(target, should_transfer):
    size = 32
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    world = np.stack([x, y, np.zeros_like(x)], axis=-1).astype(np.float32)
    donor = np.repeat((.5+.02*np.cos(4*np.pi*x))[..., None], 3, axis=-1).astype(np.float32)
    reference = np.full_like(donor, .5)
    original = {"means": torch.zeros(2, 3), "features_dc": torch.zeros(2, 3)}
    initial_parameters = torch.nn.ParameterDict(original)

    class LinearRenderer:
        gauss_params = initial_parameters

        def get_outputs(self, _camera):
            rgb = .5+SH_C0*self.gauss_params["features_dc"][1]
            return {"rgb": rgb.reshape(1, 1, 3)}

    data = SimpleNamespace(model=LinearRenderer(), device="cpu")
    candidate = {"metadata": {"receiver_view": 0, "pair": 0, "receiving_side": 1},
                 "world": world, "target": donor, "band": np.ones((size, size), np.float32),
                 "canonical_support": np.ones((size, size), dtype=bool)}
    observations = {"renders": np.stack([reference, reference])[None, None]}
    batches = [{"instance": 1, "camera": None, "image": torch.full((1, 1, 3), target),
                "valid": torch.ones(1, 1, 1)} for _ in range(4)]
    fitted, report = fit_donor_detail_residual(
        data, original, observations, candidate, {"receiver_indices": [1]}, batches,
    )
    assert (report["training_cross_view_mse_reduction"] > 0) == should_transfer
    assert bool(torch.any(fitted["features_dc"][1] > 0)) == should_transfer
    torch.testing.assert_close(fitted["features_dc"][0], original["features_dc"][0])
    torch.testing.assert_close(fitted["means"], original["means"])
    assert data.model.gauss_params is initial_parameters


def test_projected_fit_applies_donor_loss_only_to_receiver_colors():
    original = {"means": torch.zeros(2, 3), "features_dc": torch.zeros(2, 3)}
    initial_parameters = torch.nn.ParameterDict(original)

    class LinearRenderer:
        gauss_params = initial_parameters

        def get_outputs(self, _camera):
            rgb = .5+SH_C0*self.gauss_params["features_dc"][1]
            return {"rgb": rgb.expand(2, 2, 3)}

    device = "cpu"
    renderer = LinearRenderer()
    data = SimpleNamespace(model=renderer, device=device)
    mask = torch.ones(2, 2, 1)
    batch = {"camera": None, "image": torch.full((2, 2, 3), .5), "valid": mask, "roi": mask}
    axes = torch.tensor([-.5, .5])
    y, x = torch.meshgrid(axes, axes, indexing="ij")
    grid = torch.stack((x, y), dim=-1)[None]
    target = torch.fft.fft2(torch.full((2, 2, 3), .55), dim=(0, 1), norm="ortho")
    transfer = None, grid, mask, mask, target
    fitted = color_fit(data, original, [1], [batch], transfer, .3, 30, 1)
    control = color_fit(data, original, [1], [batch], transfer, 0., 30, 1)
    assert fitted["features_dc"][1].min() > 0
    torch.testing.assert_close(control["features_dc"], original["features_dc"])
    torch.testing.assert_close(fitted["features_dc"][0], original["features_dc"][0])
    torch.testing.assert_close(fitted["means"], original["means"])
    assert renderer.gauss_params is initial_parameters


def test_native_fit_uses_color_deltas_from_the_exact_baseline_render():
    original = {"means": torch.zeros(2, 3), "features_dc": torch.zeros(2, 3)}
    initial_parameters = torch.nn.ParameterDict(original)

    class LinearRenderer:
        gauss_params = initial_parameters

        def get_outputs(self, _camera):
            rgb = .5+SH_C0*self.gauss_params["features_dc"][1]
            return {"rgb": rgb.expand(2, 2, 3)}

    renderer = LinearRenderer()
    data = SimpleNamespace(model=renderer, device="cpu")
    y, x = torch.meshgrid(torch.tensor([-.5, .5]), torch.tensor([-.5, .5]), indexing="ij")
    mask = torch.ones(2, 2, 1)
    batch = {"camera": None, "chart_grid": torch.stack((x, y), dim=-1)[None], "valid": mask, "roi": mask,
             "image": torch.full((2, 2, 3), .515)}
    guide = {"support": np.ones((2, 2), bool), "derivatives": {
        "receiver_photo": np.zeros((2, 2, 3), np.float32),
        "masked_registration": np.full((2, 2, 3), .03, np.float32),
    }}
    control, _ = fit_native_guides(data, original, [1], [(batch, guide)], [1., 0.], 60, 1)
    fitted, stats = fit_native_guides(data, original, [1], [(batch, guide)], [.5, .5], 60, 1)
    torch.testing.assert_close(control["features_dc"], original["features_dc"])
    assert fitted["features_dc"][1].min() > 0
    torch.testing.assert_close(fitted["features_dc"][0], original["features_dc"][0])
    torch.testing.assert_close(fitted["means"], original["means"])
    assert stats["guide_error_reduction"] > .9
    assert renderer.gauss_params is initial_parameters


def test_surface_bake_preserves_source_primitives_and_uses_common_visible_interior():
    original, _ = template_scene()
    y, x = np.mgrid[:16, :16]/15
    world = np.stack([x, y, np.full_like(x, -3)], axis=-1)
    support = np.ones((16, 16), dtype=bool)
    support[:4] = False
    guide = {"support": support, "baseline": np.full((16, 16, 3), .5, np.float32)}
    selected = [({"index": index}, guide) for index in range(2)]
    poses = np.broadcast_to(np.eye(4), (2, 4, 4))
    values, ids = surface_bake_basis(original, world, [2, 3], selected, poses)
    assert ids == [2, 3, *range(5, 53)]
    for key in original:
        torch.testing.assert_close(values[key][:5], original[key])
    assert torch.all(values["means"][5:, 1] > 4/15)
    assert torch.all(values["means"][5:, 2] > -3)
    torch.testing.assert_close(values["features_dc"][5:], torch.zeros(48, 3))


def test_native_camera_pixel_integrates_texels_on_both_sides_of_an_edge():
    y, x = np.mgrid[:32, :32]
    world = np.stack([x, -y, -np.ones_like(x)], -1).astype(np.float32)
    bins, inside, _ = pixel_texels(world, np.array([[12, 10], [10, 10], [0, 0]]),
                                     [1, 1, .5, .5], np.eye(4), [[4, 4], [0, 0]], np.zeros(2))
    np.testing.assert_array_equal(inside, [True, True, False])
    np.testing.assert_array_equal(np.unique(bins[0], return_counts=True)[1], [8, 8])
    assert (bins[1] == bins[0].min()).all()


def test_projected_screen_evaluates_the_same_color_delta_that_will_be_baked(monkeypatch):
    original = {"features_dc": torch.zeros(1, 3)}
    target = object()
    monkeypatch.setattr(projected_texture, "projected_training_target", lambda *args: target)

    def color_fit(_data, _original, _ids, _fit, _target, weight, _steps, _seed):
        return {"features_dc": torch.full((1, 3), {0.: -.14, .08: -.06, .3: -.20}[weight])}

    monkeypatch.setattr(projected_texture, "color_fit", color_fit)
    monkeypatch.setattr(projected_texture, "crop_score", lambda _data, values, _batches, **kwargs:
                        float((values["features_dc"]-.08).square().mean()))
    bands = {"sampling": np.ones(1), "reconstruction": np.ones(1)}
    _, strength, metrics = projected_texture.screen_projected_colors(
        None, original, None, {"receiver_indices": [0]}, None, [{"instance": 1}]*8, bands, 46, delta=True,
    )
    assert strength == .08
    assert metrics["delta_gain"] == 1.
    assert metrics["delta_roi_cross_view_mse"] < 1e-10
    assert metrics["donor_cross_view_mse"] > metrics["baseline_cross_view_mse"]


def test_projected_target_uses_shared_window_in_a_valid_receiver_view(monkeypatch):
    size = 32
    visible = np.ones((3, 1, 2, size, size), dtype=bool)
    visible[1:, 0, 1] = False
    visible[1:, 0, 1, 8:24, 8:24] = True
    candidate = {
        "target": np.zeros((size, size, 3), dtype=np.float32), "world": None,
        "canonical_support": np.ones((size, size), dtype=bool), "views": [1, 2],
        "receiver_matrices": np.repeat(np.eye(2)[None], 3, axis=0),
        "metadata": {"donor_resolution": 2., "receiver_resolution": 1., "pair": 0,
                     "donor_view": 0, "donor_side": 0, "receiver_view": 1, "receiving_side": 1,
                     "alignment": np.eye(2, 3)},
    }
    monkeypatch.setattr(projected_texture, "crop_camera", lambda data, index, world, **kwargs:
                        (index, None, None) if index == 2 else None)
    target = projected_texture.projected_training_target(SimpleNamespace(device="cpu"), {"visible": visible},
                                                        candidate, np.ones((size, size)))
    assert target[0] == 2
    assert int(target[2].count_nonzero()) == 16**2


def test_donor_overlay_fits_added_primitives_without_replacing_receiver():
    original = {"features_dc": torch.zeros(1, 3), "means": torch.zeros(1, 3), "opacities": torch.zeros(1, 1)}
    additions = {**original, "means": torch.tensor([[1., 0., 0.]]), "features_dc": torch.full((1, 3), .4)}
    initial_parameters = torch.nn.ParameterDict(original)

    class OverlayRenderer:
        gauss_params = initial_parameters

        def get_outputs(self, _camera):
            alpha = self.gauss_params["opacities"][1:].sigmoid()
            rgb = .5+SH_C0*(alpha*self.gauss_params["features_dc"][1:]).sum(0)
            return {"rgb": rgb.expand(2, 2, 3)}

    renderer = OverlayRenderer()
    data = SimpleNamespace(model=renderer)
    mask = torch.ones(2, 2, 1)
    batch = {"camera": None, "image": torch.full((2, 2, 3), .515), "valid": mask, "roi": mask}
    baked, metrics = fit_layout_residual(data, original, additions, [batch], 100, 1)
    for key in original:
        torch.testing.assert_close(baked[key][:1], original[key])
    torch.testing.assert_close(baked["means"][1:], additions["means"])
    assert metrics["mean_opacity"] > .02
    assert renderer.gauss_params is initial_parameters
