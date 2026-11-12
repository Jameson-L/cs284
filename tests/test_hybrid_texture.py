import numpy as np
import pytest

from gamesplat.hybrid_texture import choose_patch_route, compose_hybrid, retained_indices


def score(mse, context=.01, views=5):
    return {"mse": mse, "context_mse": context, "views": views}


def test_geometry_failure_does_not_disqualify_good_color_proposal():
    values = {"unchanged": score(.1), "color_only": score(.08), "geometry_and_color": score(.12)}
    assert choose_patch_route(values) == "color_only"
    values["geometry_and_color"] = None
    assert choose_patch_route(values) == "color_only"
    values["geometry_and_color"] = score(.06)
    assert choose_patch_route(values) == "geometry_and_color"


def test_reliable_mapping_and_context_are_required_independently_of_improvement():
    values = {"unchanged": score(.1), "color_only": score(.08), "geometry_and_color": score(.01, context=.03)}
    assert choose_patch_route(values) == "color_only"
    assert choose_patch_route(values, alignment_ok=False) == "unchanged"
    assert choose_patch_route(values, texture_ok=False) == "unchanged"
    values["color_only"] = score(.02, views=2)
    assert choose_patch_route(values) == "unchanged"


def test_negligible_or_nonfinite_changes_abstain():
    values = {"unchanged": score(.1), "color_only": score(.099), "geometry_and_color": score(np.nan)}
    assert choose_patch_route(values) == "unchanged"


def test_resolution_unstable_geometry_falls_back_without_discarding_color():
    baseline = dict(score(.1), scale_mse=.0001, fine_alpha=.99)
    color = dict(score(.08), scale_mse=.0001, fine_alpha=.99)
    geometry = dict(score(.01), scale_mse=.01, fine_alpha=.99)
    values = {"unchanged": baseline, "color_only": color, "geometry_and_color": geometry}
    assert choose_patch_route(values) == "color_only"
    geometry.update(scale_mse=.0001, fine_alpha=.9)
    assert choose_patch_route(values) == "color_only"
    geometry["fine_alpha"] = .99
    assert choose_patch_route(values) == "geometry_and_color"


def test_retained_basis_identity_uses_scale_and_preserves_order():
    means = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]])
    scales = np.array([[1, 1, 1], [1, 1, 1], [2, 2, 2], [1, 1, 1]])
    ids = retained_indices(means, scales, means[[0, 2, 3]], scales[[0, 2, 3]])
    assert ids.tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="ordered"):
        retained_indices(means, scales, means[[3, 0]], scales[[3, 0]])


def test_hybrid_assembly_preserves_color_only_geometry_and_unchanged_regions():
    original = {"means": np.arange(12, dtype=np.float32).reshape(4, 3),
                "features_dc": np.zeros((4, 3), np.float32), "opacities": np.ones((4, 1), np.float32)}
    appearance = np.full((4, 3), .4, np.float32)
    proposal = {k: np.concatenate([v[:3], v[:2]+10]) for k, v in original.items()}
    owners = np.array([0, 0, 1, -1])
    layout = {1: {"removed": [2], "children": [3, 4]}}
    result = compose_hybrid(original, appearance, proposal, owners,
                             ["color_only", "geometry_and_color"], layout)
    np.testing.assert_array_equal(result["means"][:3], original["means"][[0, 1, 3]])
    np.testing.assert_array_equal(result["opacities"][:3], original["opacities"][[0, 1, 3]])
    np.testing.assert_array_equal(result["features_dc"][:2], appearance[:2])
    np.testing.assert_array_equal(result["features_dc"][2], original["features_dc"][3])
    for key in original:
        np.testing.assert_array_equal(result[key][3:], proposal[key][[3, 4]])
    frozen = compose_hybrid(original, appearance, proposal, owners, ["unchanged"]*2, layout)
    for key, value in original.items():
        np.testing.assert_array_equal(frozen[key], value)
