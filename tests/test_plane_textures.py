import json

import cv2
import numpy as np

from gamesplat.plane_textures import dominant_planes, repeated_atlas_patches
from gamesplat.ns.plane_prior import rgb_image
from gamesplat.texture_prior import sample_at


def test_plane_sampling_handles_more_than_opencv_short_limit_points():
    y, x = np.mgrid[:220, :230]
    image = (x+3*y).astype(np.float32)
    xy = np.stack([x, y], -1).astype(np.float32)
    np.testing.assert_array_equal(sample_at(image, xy), image)


def test_plane_atlas_uses_rgb_channels_from_rgba_input():
    image = np.zeros((3, 4, 4), np.float32)
    image[..., 3] = .5
    assert rgb_image(image).shape == (3, 4, 3)


def test_dominant_planes_recover_two_surfaces_with_outliers():
    r = np.random.default_rng(1)
    a = np.c_[r.uniform(-2, 2, (800, 2)), r.normal(0, .001, 800)]
    b = np.c_[r.uniform(-2, 2, 300), np.ones(300), r.uniform(-1, 1, 300)]
    planes = dominant_planes(np.r_[a, b, r.uniform(-2, 2, (100, 3))], maximum=3, trials=200)
    assert len(planes) == 2
    assert abs(planes[0]["normal"][2]) > .999
    assert abs(planes[1]["normal"][1]) > .999


def test_rectified_match_uses_disjoint_better_resolved_instance():
    r = np.random.default_rng(5)
    tile = cv2.GaussianBlur(r.uniform(.1, .8, (40, 40, 3)).astype(np.float32), (3, 3), 0)
    image = np.tile(tile, (1, 3, 1))
    quality = np.full(image.shape[:2], .4, np.float32)
    quality[:, :40] = 1.2
    proposals = repeated_atlas_patches(image, np.ones(image.shape[:2], bool), quality, sizes=(30,))
    assert proposals
    assert all(p["donor_xy"][0] <= 10 for p in proposals)
    assert all(p["receiver_xy"][0] >= 30 for p in proposals)
    assert all(p["resolution_ratio"] > 2 for p in proposals)


def test_retrieval_refines_texture_period_that_is_not_on_sampling_grid():
    r = np.random.default_rng(16)
    tile = cv2.GaussianBlur(r.uniform(.1, .8, (40, 37, 3)).astype(np.float32), (3, 3), 0)
    image = np.tile(tile, (1, 7, 1))
    quality = np.full(image.shape[:2], .3, np.float32)
    quality[:, :111] = 1.2
    proposals = repeated_atlas_patches(image, np.ones(image.shape[:2], bool), quality, sizes=(30,))
    assert len(proposals) >= 3
    json.dumps(proposals, allow_nan=False)
    for p in proposals:
        dx, dy = np.asarray(p["receiver_xy"])-p["donor_xy"]
        assert dx % 37 == 0 and dy == 0
