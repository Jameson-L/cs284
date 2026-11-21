import cv2
import numpy as np

from gamesplat.texture_diagnostic import (
    blend_probes, fit_normal_shift, footprint_filter, normal_shift_derivatives, probe_summary,
)
from gamesplat.texel_texture import reconstruct_texels
from gamesplat.texture_prior import (
    align_affine,
    align_translation,
    build_prior_candidates,
    correlation,
    detail_correlation,
    frequency_confidence,
    frequency_fuse,
    independent_donor_consensus,
    masked_blur,
    model_error_confidence,
    pixel_intersect,
    pixel_project,
    pixel_visible,
    registration_interior,
    spectral_prior,
)


def test_camera_translation_predicts_chart_parallax_from_plane_depth_error():
    y, x = np.mgrid[:16, :16]/15
    world = np.stack([x, y, np.full_like(x, -3.)], -1)
    cameras = np.c_[np.linspace(-1, 1, 12), np.full(12, .5), np.zeros(12)]
    derivatives = normal_shift_derivatives(world, cameras)
    relative = derivatives-derivatives[0]
    np.testing.assert_allclose(relative[:, 0], -(cameras[:, 0]-cameras[0, 0])*5)
    np.testing.assert_allclose(relative[:, 1], 0)
    result = fit_normal_shift(relative, relative*.03)
    np.testing.assert_allclose(result["normal_offset_fraction"], .03)
    assert result["cross_view_shift_error_reduction"] > .999


def test_partial_visibility_is_excluded_before_blurring_and_registration():
    image = np.full((64, 64, 3), .4, np.float32)
    mask = np.ones((64, 64), bool)
    mask[:, :12] = False
    image[:, :12] = 1
    result = masked_blur(image, mask, 3)
    np.testing.assert_allclose(result[mask], .4, atol=1e-6)
    interior = registration_interior(mask, 5)
    assert not interior[:, :19].any()
    assert interior[:, 19].any()
    assert not interior[:7].any()


def test_translation_keeps_valid_phase_estimate_when_ecc_fails(monkeypatch):
    def fail_ecc(*args):
        raise cv2.error("no convergence")

    image = np.random.default_rng(99).random((48, 48, 3), dtype=np.float32)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 2], [0, 1, -1]]), (48, 48))
    monkeypatch.setattr(cv2, "phaseCorrelate", lambda *args: ((2., -1.), .9))
    monkeypatch.setattr(cv2, "findTransformECC", fail_ecc)
    aligned, transform = align_translation(image, moved, np.ones((48, 48), bool))
    np.testing.assert_allclose(transform[:, 2], [2, -1])
    np.testing.assert_array_equal(aligned[4:-4, 4:-4], image[4:-4, 4:-4])


def test_footprint_filter_respects_anisotropic_receiver_resolution():
    y, x = np.mgrid[:64, :64]
    stripe_x = np.cos(2*np.pi*12*x/64)
    stripe_y = np.cos(2*np.pi*12*y/64)
    image = np.stack([stripe_x, stripe_y, stripe_y], axis=-1).astype(np.float32)
    same = footprint_filter(image, np.eye(2), np.eye(2))
    filtered = footprint_filter(image, np.eye(2), np.diag([.2, 1.]))
    np.testing.assert_allclose(same, image, atol=1e-6)
    assert filtered[8:-8, 8:-8, 0].std() < .2*stripe_x.std()
    np.testing.assert_allclose(filtered[..., 1], image[..., 1], atol=1e-6)


def test_donor_probe_calibration_does_not_reward_inconsistent_view_signals():
    consistent = probe_summary([(1, .5, 1)]*8)
    conflicting = probe_summary([(1, .5, 1), (1, .5, 1), (1, -.5, 1), (1, -.5, 1)]*2)
    assert consistent["cross_view_error_reduction"] == .25
    assert conflicting["cross_view_error_reduction"] < 0
    assert conflicting["per_view_oracle_error_reduction"] > 0


def test_joint_blend_reports_donor_gain_only_for_complementary_information():
    complementary = blend_probes([(1., np.eye(2), np.asarray([.4, .5]))]*8)
    redundant = blend_probes([(1., np.ones((2, 2)), np.asarray([.4, .4]))]*8)
    assert complementary["shared"]["error_reduction"] > complementary["receiver"]["error_reduction"]
    np.testing.assert_allclose(complementary["shared"]["weights"], [.4, .5])
    np.testing.assert_allclose(redundant["shared"]["error_reduction"], redundant["receiver"]["error_reduction"])


def test_texel_lattice_recovers_nondefault_pitch_from_color_steps():
    rng = np.random.default_rng(91)
    colors = rng.uniform(.2, .8, (12, 12, 3)).astype(np.float32)
    image = cv2.resize(colors, (84, 84), interpolation=cv2.INTER_NEAREST)
    observed = cv2.GaussianBlur(image, (0, 0), .8)
    result = reconstruct_texels(observed, np.ones((84, 84), dtype=bool))
    assert result is not None
    restored, support, lattice = result
    np.testing.assert_allclose(lattice["pitch"], [7., 7.], atol=.15)
    assert np.mean((restored[support]-image[support])**2) < np.mean((observed[support]-image[support])**2)


def test_strict_detail_direction_can_reverse_the_atlas_proposal():
    size = 64
    y, x = np.mgrid[:size, :size]
    color = .5+.14*np.cos(2*np.pi*x*3/size)+.04*np.cos(2*np.pi*y*15/size)
    image = np.repeat(color[..., None], 3, axis=-1).astype(np.float32)
    chart = np.stack([x/size, y/size, np.full_like(x, -4)], axis=-1).astype(np.float32)
    observations = {
        "images": np.stack([image, image])[None, None],
        "visible": np.ones((1, 1, 2, size, size), dtype=bool),
        "base_support": np.ones((1, size, size), dtype=bool),
        "world": np.stack([chart, chart+[0, 0, 3]])[None],
        "intrinsics": np.asarray([[44., 44., 32., 32.]]),
        "poses": np.eye(4)[None, :3],
    }
    candidates, _ = build_prior_candidates(observations, whole_chart=True, fuse_views=True)
    assert len(candidates) == 1
    metadata = candidates[0]["metadata"]
    assert metadata["donor_side"] == 1 and metadata["receiving_side"] == 0
    assert metadata["evidence_mode"] == "detail_transfer"


def test_model_confidence_can_detect_underfitting_in_an_observable_frequency():
    n = 64
    y, x = np.mgrid[:n, :n]
    low = .08*np.cos(2*np.pi*6*x/n)
    high = .04*np.cos(2*np.pi*16*y/n)
    receiver_error = np.repeat((low+high)[..., None], 3, -1)
    donor_error = np.repeat((.1*low+2*high)[..., None], 3, -1)
    observable = frequency_confidence([np.eye(2)*2], n)
    band = model_error_confidence(receiver_error, donor_error, observable, np.ones((n, n), bool))
    assert observable[0, 6] == 1 and band[0, 6] > .9
    assert band[16, 0] == 0 and band[0, 0] == 0
    equal = model_error_confidence(receiver_error, receiver_error, observable, np.ones((n, n), bool))
    np.testing.assert_array_equal(equal, np.zeros((n, n)))


def test_consensus_needs_distinct_donors_predicting_the_same_missing_detail():
    rng = np.random.default_rng(42)
    image = rng.uniform(.2, .7, (64, 64, 3)).astype(np.float32)
    y, x = np.mgrid[:64, :64]
    world = np.stack([x/64, y/64, x*0.], -1).astype(np.float32)
    band = 1-frequency_confidence([np.eye(2)*.25], 64)

    def candidate(pair, offset, value):
        return {"world": world, "donor_world": world+[offset, 0, 0],
                "canonical_support": np.ones((64, 64), bool),
                "donor": value, "target": value, "band": band,
                "metadata": {"pair": pair, "donor_resolution": 1.}}

    first = candidate(0, 2, image)
    agreeing = candidate(1, 4, image*.8)
    result, rejected = independent_donor_consensus([first, agreeing])
    assert len(result) == 1 and not rejected
    assert result[0]["metadata"]["independent_donors"] == 2
    np.testing.assert_allclose(result[0]["target"], image*.9, atol=1e-7)
    result, rejected = independent_donor_consensus([first, candidate(1, 2, image)])
    assert not result and rejected[0]["rejected"] == "no_independent_material_donor"
    other = rng.uniform(.2, .7, image.shape).astype(np.float32)
    result, rejected = independent_donor_consensus([first, candidate(1, 4, other)])
    assert not result and rejected[0]["rejected"] == "observed_donors_disagree"


def test_pixel_centers_match_rasterizer_and_roundtrip():
    k = np.array([100., 110., 50., 40.])
    pose = np.eye(4)[:3]
    point = np.array([[[0., 0., -3.]]])
    xy, z = pixel_project(point, k, pose)
    np.testing.assert_allclose(xy, [[[49.5, 39.5]]])
    plane = {"normal": np.array([0., 0., 1.]), "center": np.array([0., 0., -3.])}
    world, depth = pixel_intersect(xy, k, pose, plane)
    np.testing.assert_allclose(world, point)
    np.testing.assert_allclose(depth, z)


def test_frequency_confidence_uses_any_observed_camera_and_direction():
    n = 64
    x_view = np.diag([1., .2])
    y_view = np.diag([.2, 1.])
    x = frequency_confidence([x_view], n)
    y = frequency_confidence([y_view], n)
    combined = frequency_confidence([x_view, y_view], n)
    assert x[0, 16] > .99 and x[16, 0] == 0
    assert y[16, 0] > .99 and y[0, 16] == 0
    np.testing.assert_allclose(combined, np.maximum(x, y))


def test_equal_or_better_observed_receiver_abstains_exactly():
    rng = np.random.default_rng(10)
    receiver = rng.uniform(.2, .8, (64, 64, 3)).astype(np.float32)
    donor = rng.uniform(.2, .8, (64, 64, 3)).astype(np.float32)
    result, band = spectral_prior(receiver, donor, [np.eye(2)], [np.eye(2)*.5])
    assert band.max() == 0
    np.testing.assert_array_equal(result, receiver)


def test_spectral_prior_injects_unresolved_detail_preserving_observed_frequencies():
    n = 64
    x = np.arange(n)[None, :, None]
    receiver = np.full((n, n, 3), .4, np.float32)
    donor = receiver+.08*np.cos(2*np.pi*12*x/n)+.1*np.cos(2*np.pi*2*x/n)
    result, band = spectral_prior(receiver, donor, [np.eye(2)*.25], [np.eye(2)])
    delta = np.fft.fft2(result-receiver, axes=(0, 1))
    assert band[0, 12] > .99 and band[0, 2] == 0
    assert np.abs(delta[0, 12]).mean() > 100
    assert np.abs(delta[0, 2]).max() < 1e-4
    np.testing.assert_allclose(result.mean((0, 1)), receiver.mean((0, 1)), atol=3e-5)


def test_shared_coarse_edge_does_not_certify_shared_texture_detail():
    rng = np.random.default_rng(17)
    x = np.arange(96)[None, :, None]
    base = np.tile(.2+.5/(1+np.exp(-(x-48)/8)), (96, 1, 3)).astype(np.float32)
    a = base+rng.normal(0, .025, base.shape).astype(np.float32)
    b = base+rng.normal(0, .025, base.shape).astype(np.float32)
    support = np.ones((96, 96), bool)
    assert correlation(a, b, support) > .97
    assert detail_correlation(a, b, support) < .25


def test_small_translation_alignment_reduces_chart_registration_error():
    rng = np.random.default_rng(8)
    reference = cv2.GaussianBlur(rng.uniform(.1, .9, (80, 80, 3)).astype(np.float32), (5, 5), 0)
    moved = cv2.warpAffine(reference, np.float32([[1, 0, 2], [0, 1, -1]]), (80, 80),
                            borderMode=cv2.BORDER_REFLECT101)
    mask = np.zeros((80, 80), bool); mask[10:-10, 10:-10] = True
    aligned, transform = align_translation(reference, moved, mask)
    before = np.mean((reference[mask]-moved[mask])**2)
    after = np.mean((reference[mask]-aligned[mask])**2)
    assert after < .05*before
    np.testing.assert_allclose(transform[:, 2], [2, -1], atol=.15)


def test_surface_normal_visibility_rejects_nearby_occluder_without_overrejecting_grazing_plane():
    k, pose = [100., 100., 50., 50.], np.eye(4)[:3]
    points = np.array([[[0., 0., -10.]]])
    depth = np.full((100, 100), 9.8, np.float32)
    valid = np.ones_like(depth)
    plane = {"center": points[0, 0], "normal": np.array([0., 0., 1.])}
    assert pixel_visible(points, k, pose, depth, valid, valid)[1].all()
    assert not pixel_visible(points, k, pose, depth, valid, valid,
                             absolute_tolerance=.02, plane=plane)[1].any()
    plane["normal"] = np.array([1., 0., .01]); plane["normal"] /= np.linalg.norm(plane["normal"])
    assert pixel_visible(points, k, pose, depth, valid, valid,
                          absolute_tolerance=.02, plane=plane)[1].all()


def test_frequency_fusion_uses_complementary_views_and_rejects_unresolved_aliases():
    n = 64
    y, x = np.mgrid[:n, :n]
    horizontal = .07*np.cos(2*np.pi*12*x/n)
    vertical = .05*np.cos(2*np.pi*12*y/n)
    wrong_x = .08*np.cos(2*np.pi*20*x/n)
    wrong_y = .08*np.cos(2*np.pi*20*y/n)
    a = np.repeat((.4+horizontal+wrong_y)[..., None], 3, -1).astype(np.float32)
    b = np.repeat((.4+vertical+wrong_x)[..., None], 3, -1).astype(np.float32)
    confidence = [frequency_confidence([np.diag([1., .2])], n),
                  frequency_confidence([np.diag([.2, 1.])], n)]
    fused = frequency_fuse([a, b], confidence)
    truth = np.repeat((.4+horizontal+vertical)[..., None], 3, -1)
    np.testing.assert_allclose(fused, truth, atol=2e-7)


def test_small_affine_texture_correction_recovers_scale_and_shear_in_image_space():
    rng = np.random.default_rng(24)
    reference = cv2.GaussianBlur(rng.uniform(.1, .9, (96, 96, 3)).astype(np.float32), (5, 5), 0)
    transform = np.float32([[1.04, .025, -2], [-.015, .97, 2]])
    moved = cv2.warpAffine(reference, transform, (96, 96), borderMode=cv2.BORDER_REFLECT101)
    support = np.zeros((96, 96), bool); support[12:-12, 12:-12] = True
    aligned, estimated, accepted = align_affine(reference, moved, support)
    assert accepted
    assert np.mean((aligned[support]-reference[support])**2) < .25*np.mean((moved[support]-reference[support])**2)
    np.testing.assert_allclose(estimated[:, :2], transform[:, :2], atol=.006)


def test_affine_registration_abstains_on_unidentifiable_flat_texture():
    value = np.full((64, 64, 3), .4, np.float32)
    aligned, transform, accepted = align_affine(value, value, np.ones((64, 64), bool))
    assert not accepted
    np.testing.assert_array_equal(aligned, value)
    np.testing.assert_array_equal(transform, np.eye(2, 3, dtype=np.float32))
