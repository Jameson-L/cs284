import cv2
import numpy as np

from gamefield.materials import RepeatConfig, discover_repeats, verify_patch


def textured_image():
    rng = np.random.default_rng(13)
    tile = rng.integers(15, 230, (100, 100, 3), dtype=np.uint8)
    tile = cv2.GaussianBlur(tile, (3, 3), 0)
    # Larger landmarks support SIFT without relying on one arbitrary texture.
    for _ in range(50):
        xy = tuple(rng.integers(5, 95, 2).tolist())
        color = tuple(rng.integers(0, 255, 3).tolist())
        cv2.circle(tile, xy, int(rng.integers(2, 6)), color, -1)
    im = np.full((220, 420, 3), 90, np.uint8)
    im[50:150, 30:130] = tile
    im[50:150, 250:350] = np.clip(tile.astype(float) * 0.8 + 15, 0, 255).astype(np.uint8)
    return im


def test_finds_disjoint_repeat_with_brightness_change():
    im = textured_image()
    pairs, _ = discover_repeats(im, cfg=RepeatConfig(patch_size=64, max_proposals=300))
    assert pairs
    # Mapping should recover the repeated copy, not a nearly identity warp.
    pair = max(pairs, key=lambda p: p["correlation"])
    x, y, size, _ = pair["source_box"]
    center = np.float32([[[x + size / 2, y + size / 2]]])
    target = cv2.perspectiveTransform(center, np.array(pair["homography"]))
    np.testing.assert_allclose(np.abs(target - center), [[[220, 0]]], atol=2)


def test_uniform_and_unrelated_noise_abstain():
    for im in [np.full((220, 420, 3), 90, np.uint8),
               np.random.default_rng(7).integers(0, 256, (220, 420, 3), dtype=np.uint8)]:
        pairs, _ = discover_repeats(im, cfg=RepeatConfig(max_proposals=100))
        assert not pairs


def test_ignored_target_is_not_accepted():
    im = textured_image()
    valid = np.full(im.shape[:2], 255, np.uint8)
    valid[:, 220:] = 0
    H = np.array([[1., 0., 220.], [0., 1., 0.], [0., 0., 1.]])
    assert verify_patch(im, valid, (40, 60, 64, 64), H, RepeatConfig()) is None
    pairs, _ = discover_repeats(im, valid, RepeatConfig(patch_size=64))
    assert not pairs


def test_rejects_collapsed_and_overlapping_homographies():
    im = textured_image()
    valid = np.full(im.shape[:2], 255, np.uint8)
    cfg = RepeatConfig()
    assert verify_patch(im, valid, (40, 60, 64, 64), np.eye(3), cfg) is None
    H = np.array([[0.001, 0., 240.], [0., 1., 0.], [0., 0., 1.]])
    assert verify_patch(im, valid, (40, 60, 64, 64), H, cfg) is None


def test_verifies_projective_repeat_and_rejects_wrong_detail():
    im = textured_image()
    src = np.float32([[30, 50], [130, 50], [130, 150], [30, 150]])
    dst = np.float32([[245, 45], [355, 55], [345, 153], [255, 145]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(im, H, (420, 220))
    im[:, 200:] = warped[:, 200:]
    valid = np.full(im.shape[:2], 255, np.uint8)
    assert verify_patch(im, valid, (42, 62, 64, 64), H, RepeatConfig()) is not None
    im[:, 200:] = np.random.default_rng(23).integers(0, 256, im[:, 200:].shape, dtype=np.uint8)
    assert verify_patch(im, valid, (42, 62, 64, 64), H, RepeatConfig()) is None
