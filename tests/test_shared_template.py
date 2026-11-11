import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamefield.shared_template import InstancedGaussianParameters, quaternion_rotation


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
