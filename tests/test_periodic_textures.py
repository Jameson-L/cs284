import cv2
import numpy as np

from gamesplat.periodic_textures import (
    donor_agreement,
    donor_frequency_agreement,
    match_material_bank,
    material_periods,
    propose_material_pairs,
    recoverable_texture_error,
    rectify_material_axes,
    shared_scene_period,
    whole_material_proposals,
)


def test_material_periods_recover_whole_texture_despite_holes_and_lighting():
    rng = np.random.default_rng(31)
    tile = cv2.GaussianBlur(rng.uniform(.15, .7, (32, 40, 3)).astype(np.float32), (3, 3), 0)
    image = np.tile(tile, (6, 7, 1))
    image *= np.linspace(.7, 1.2, image.shape[1])[None, :, None]
    mask = np.ones(image.shape[:2], bool); mask[40:80, 80:140] = False
    px, _ = material_periods(image, mask, 1)
    py, _ = material_periods(image, mask, 0)
    strong_x = [p["period"] for p in px if p["correlation"] > .9]
    strong_y = [p["period"] for p in py if p["correlation"] > .9]
    assert abs(min(strong_x)-40) < .2 and abs(min(strong_y)-32) < .2


def test_unrelated_texture_does_not_certify_a_period():
    rng = np.random.default_rng(40)
    image = rng.uniform(.1, .8, (180, 220, 3)).astype(np.float32)
    peaks, _ = material_periods(image, np.ones(image.shape[:2], bool), 1)
    assert peaks == []


def test_frequency_confidence_keeps_shared_detail_and_suppresses_conflicting_detail():
    n = 64
    y, x = np.mgrid[:n, :n]
    shared = .08*np.cos(2*np.pi*10*x/n)
    conflicting = .08*np.cos(2*np.pi*20*y/n)
    a = np.repeat((.4+shared+conflicting)[..., None], 3, -1).astype(np.float32)
    b = np.repeat((.4+shared-conflicting)[..., None], 3, -1).astype(np.float32)
    confidence = donor_frequency_agreement(a, b, np.ones((n, n), bool))
    assert confidence[0, 10] > .99
    assert confidence[20, 0] < .01
    np.testing.assert_allclose(confidence, confidence[np.ix_((-np.arange(n)) % n, (-np.arange(n)) % n)], atol=1e-6)


def test_material_axis_rectification_preserves_a_known_planar_signal():
    y, x = np.mgrid[:80, :100]
    angle = .13
    u = np.array([np.cos(angle), np.sin(angle), 0.])
    v = np.array([-np.sin(angle), np.cos(angle), 0.])
    world = np.stack([x, y], -1)@np.stack([u, v])*.01+[1., 2., -3.]
    image = np.stack([x/200, y/160, (x+y)/360], -1).astype(np.float32)
    atlas = {"world": world, "rgb": image, "quality": np.ones((80, 100), np.float32),
             "mask": np.ones((80, 100), bool)}
    aligned = rectify_material_axes(atlas, [u])
    dx = aligned["world"][0, -1]-aligned["world"][0, 0]
    assert abs(dx/np.linalg.norm(dx)@u) > .999999
    valid = aligned["mask"]
    assert valid.sum() >= .9*80*100
    # RGB is an affine function of world coordinates, so resampling preserves it.
    p = aligned["world"]-[1., 2., -3.]
    truth = np.stack([p@u/2, p@v/1.6, (p@u+p@v)/3.6], -1)
    np.testing.assert_allclose(aligned["rgb"][valid], truth[valid], atol=.0003)


def tile_scene(values, resolutions):
    y, x = np.mgrid[:128, :128]
    image = np.full((128, 128, 3), .4, np.float32)
    quality = np.full((128, 128), .2, np.float32)
    for (yy, xx), tile, q in zip([(1, 1), (1, 2), (2, 1), (2, 2)], values, resolutions):
        image[32*yy:32*(yy+1), 32*xx:32*(xx+1)] = tile
        quality[32*yy:32*(yy+1), 32*xx:32*(xx+1)] = q
    return {"rgb": image, "world": np.stack([x, y, np.zeros_like(x)], -1).astype(np.float32),
            "quality": quality, "mask": np.ones((128, 128), bool)}


def test_whole_material_requires_two_distinct_predictive_donors():
    rng = np.random.default_rng(54)
    y, x = np.mgrid[:32, :32]
    coarse = .4+.1*np.cos(2*np.pi*x/32)+.1*np.sin(2*np.pi*y/32)
    texture = np.repeat(coarse[..., None], 3, -1).astype(np.float32)
    texture += .04*cv2.resize(rng.uniform(-1, 1, (16, 16, 3)).astype(np.float32), (32, 32))
    low = cv2.resize(cv2.resize(texture, (10, 10), interpolation=cv2.INTER_AREA), (32, 32))
    atlas = tile_scene([texture, texture, low], [2., 2., .35])
    result = whole_material_proposals(atlas, [32, 32], phase_steps=1)
    assert result["pairs"]
    for pair in result["pairs"]:
        assert len(set(pair["donors"])) == 2 and pair["receiver"] not in pair["donors"]
        assert pair["agreement"]["correlation"] > .95


def test_agreeing_edge_does_not_hide_conflicting_interior_texture():
    rng = np.random.default_rng(99)
    _y, x = np.mgrid[:64, :64]
    coarse = np.repeat((.3+.2*(x > 32))[..., None], 3, -1).astype(np.float32)
    a = coarse+rng.normal(0, .07, coarse.shape).astype(np.float32)
    b = coarse+rng.normal(0, .07, coarse.shape).astype(np.float32)
    band = np.ones((64, 64), np.float32)
    band[:5, :5] = 0
    agreement = donor_agreement(a, b, band)
    assert agreement["local_quartile"] < .5


def test_shared_period_prefers_supported_fundamental_over_arrangement_harmonic():
    y, x = np.mgrid[:100, :100]
    world = np.stack([x, y, np.zeros_like(x)], -1).astype(np.float32)*.01
    atlases = {0: {"world": world}, 1: {"world": world}}
    reports = {str(i): {"periods": {f"resolved-{axis}": {"peaks": [
                   {"period": 20., "correlation": .85}, {"period": 80., "correlation": .95}]}
                   for axis in (0, 1)}} for i in atlases}
    period, _ = shared_scene_period(atlases, reports)
    assert abs(period-.2) < 1e-6


def test_material_donors_must_be_physical_patches_rather_than_phase_variants():
    from gamesplat.periodic_textures import material_disjoint

    y, x = np.mgrid[:8, :8]/7
    world = np.stack([x, y, x*0], -1).astype(np.float32)
    a = {"world": world}
    assert not material_disjoint(a, {"world": world+[.25, 0, 0]})
    assert not material_disjoint(a, {"world": np.rot90(world, 1)})
    assert material_disjoint(a, {"world": world+[1, 0, 0]})
    assert material_disjoint(a, {"world": world+[0, 0, 1]})


def test_bank_matches_separate_surfaces_and_rejects_duplicate_phase_evidence():
    rng = np.random.default_rng(88)
    y, x = np.mgrid[:64, :64]
    coarse = .4+.1*np.cos(2*np.pi*x/64)+.1*np.sin(2*np.pi*y/64)
    texture = np.repeat(coarse[..., None], 3, -1).astype(np.float32)
    texture += .06*cv2.resize(rng.uniform(-1, 1, (24, 24, 3)).astype(np.float32), (64, 64))
    low = cv2.resize(cv2.resize(texture, (16, 16), interpolation=cv2.INTER_AREA), (64, 64))
    world = np.stack([x/64, y/64, x*0], -1).astype(np.float32)
    tiles = [{"rgb": im, "world": world+[0, 0, z], "resolution": q,
              "support": np.ones((64, 64), bool), "plane": i}
             for i, (im, z, q) in enumerate([(low, 0, .25), (texture, 2, 1), (texture*.8, 4, 1)])]
    pairs, _ = match_material_bank(tiles)
    assert len(pairs) == 1 and pairs[0]["receiver"] == 0
    assert set(pairs[0]["donors"]) == {1, 2}
    tiles[2]["world"] = tiles[1]["world"].copy()
    pairs, _ = match_material_bank(tiles)
    assert not pairs


def test_bank_accepts_equal_resolution_repeat_consensus():
    rng = np.random.default_rng(90)
    y, x = np.mgrid[:64, :64]
    texture = cv2.GaussianBlur(rng.uniform(.2, .8, (64, 64, 3)).astype(np.float32), (0, 0), 1)
    world = np.stack([x/64, y/64, x*0], -1).astype(np.float32)
    tiles = [{"rgb": texture, "world": world+[0, 0, z], "resolution": .8,
              "support": np.ones((64, 64), bool), "plane": i}
             for i, z in enumerate((0, 2, 4))]
    pairs, diagnostics = match_material_bank(tiles)
    assert pairs and not diagnostics
    assert pairs[0]["evidence_mode"] == "equal_resolution_consensus"


def test_proposals_retain_equal_atlas_scales_for_full_view_direction_check():
    rng = np.random.default_rng(91)
    y, x = np.mgrid[:64, :64]
    world = np.stack([x/64, y/64, x*0], -1).astype(np.float32)
    texture = cv2.resize(rng.random((16, 16, 3), dtype=np.float32), (64, 64))
    tiles = [{"rgb": texture, "world": world+[0, 0, z], "resolution": .8}
             for z in (0, 0, 2)]
    pairs = propose_material_pairs(tiles, neighbors=1, maximum_pairs=1, maximum_rotation=15)
    assert len(pairs) == 1
    _, first, second, rotation = pairs[0]
    assert 2 in (first, second)
    assert rotation == 0


def test_texture_error_prioritizes_the_poorly_reconstructed_repeat():
    rng = np.random.default_rng(92)
    y, x = np.mgrid[:64, :64]
    world = np.stack([x/64, y/64, x*0], -1).astype(np.float32)
    texture = cv2.resize(rng.random((16, 16, 3), dtype=np.float32), (64, 64))
    tiles = [{"rgb": texture, "world": world+[0, 0, z], "texture_error": error}
             for z, error in enumerate((.01, .001, .001))]
    pairs = propose_material_pairs(tiles, neighbors=2, maximum_pairs=1, maximum_rotation=15,
                                   proposal_priority="texture_error")
    _, first, second, _ = pairs[0]
    assert 0 in (first, second)


def test_recoverable_error_prefers_donor_signal_consistent_with_missing_detail():
    rng = np.random.default_rng(103)
    donor_detail = rng.normal(0, .018, (64, 64, 3)).astype(np.float32)
    metadata = {"resolution": 1., "support": np.ones((64, 64), bool), "mean_rgb": np.full(3, .5)}
    receiver = {**metadata, "photo_detail": donor_detail, "render_detail": donor_detail*.5}
    same = {**metadata, "photo_detail": np.rot90(donor_detail, 1)}
    wrong = {**metadata, "photo_detail": np.roll(donor_detail, 5, axis=1)}
    assert recoverable_texture_error(receiver, same, 3) > .00005
    assert recoverable_texture_error(receiver, wrong, 0) == 0.
