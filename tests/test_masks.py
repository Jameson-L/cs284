import json

import cv2
import numpy as np
import pytest

from gamesplat.config import MaskConfig
from gamesplat.io import save_image
from gamesplat.masks import (
    apply_mask_policy,
    apply_polygons,
    build_masks,
    propose_common_pixels,
    propose_hud,
    propose_hud_candidates,
    save_mask_policy,
)


def moving_scene(root, static=False):
    rng = np.random.default_rng(42)
    texture = rng.integers(0, 256, (96, 160, 3), dtype=np.uint8)
    paths = []
    for i in range(12):
        frame = np.roll(texture, 0 if static else i * 7, axis=1)
        frame[5:23, 5:44] = 0
        cv2.putText(frame, "HUD", (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        path = root / "images" / f"frame_{i:06d}.png"
        save_image(path, frame)
        paths.append(path)
    return paths


def test_detects_static_hud_over_moving_world(tmp_path):
    images = moving_scene(tmp_path)
    mask, report = propose_hud(images, MaskConfig(analysis_width=160))
    # Initial exclusions are raw measured edge pixels; only candidates grow.
    assert (mask[7:22, 8:40] == 0).mean() > 0.15
    assert (mask[35:75, 50:120] == 255).mean() > 0.95
    assert not report["warnings"]


def test_static_camera_abstains(tmp_path):
    mask, report = propose_hud(moving_scene(tmp_path, static=True), MaskConfig())
    assert np.all(mask == 255)
    assert report["warnings"]


def test_configurable_center_radius_captures_off_center_reticle(tmp_path):
    rng = np.random.default_rng(7)
    texture = rng.integers(0, 256, (96, 160, 3), dtype=np.uint8)
    paths = []
    for i in range(12):
        frame = np.roll(texture, i * 7, axis=1)
        cv2.rectangle(frame, (84, 40), (98, 56), (0, 0, 0), -1)
        cv2.rectangle(frame, (88, 45), (94, 51), (255, 255, 255), 1)
        path = tmp_path / "images" / f"frame_{i:06d}.png"
        save_image(path, frame)
        paths.append(path)
    cfg = MaskConfig(analysis_width=160, center_radius=0.035)
    narrow, _ = propose_hud(paths, cfg)
    cfg.center_radius = 0.1
    wide, _ = propose_hud(paths, cfg)
    assert (narrow[44:53, 87:96] == 0).sum() == 0
    assert (wide[44:53, 87:96] == 0).sum() > 0


def test_candidate_refinement_candidates_and_manual_restore(tmp_path):
    moving_scene(tmp_path)
    manual = tmp_path / "manual.json"
    manual.write_text(json.dumps({"include": [[[0, 0], [0.3, 0], [0.3, 0.3], [0, 0.3]]]}))
    report = build_masks(
        tmp_path,
        MaskConfig(mode="auto", analysis_width=160, foreground_component_min_area=1_000_000),
        manual,
        True,
    )
    candidates = cv2.imread(str(tmp_path / "candidates.png"), 0)
    training_mask = cv2.imread(str(tmp_path / "masks/frame_000000.png"), 0)
    colmap_mask = cv2.imread(str(tmp_path / "colmap_masks/frame_000000.png.png"), 0)
    assert report["mode"] == "auto"
    assert report["candidate_refinement"]
    assert (candidates[:28, :47] == 0).all()
    assert np.all(colmap_mask[candidates != 0] == 0)
    assert np.any((training_mask != 0) & (colmap_mask == 0))
    assert report["mean_colmap_mask_fraction"] > report["mean_mask_fraction"]
    assert (tmp_path / "previews/frame_000000.png").is_file()


def test_saved_broad_policy_is_reused_without_dense_redetection(tmp_path):
    moving_scene(tmp_path)
    report = build_masks(
        tmp_path,
        MaskConfig(mode="auto", analysis_width=160, foreground_component_min_area=1_000_000),
        candidate_refinement=True,
    )
    save_mask_policy(tmp_path, "initial", report=report)
    expected_train = cv2.imread(str(tmp_path / "masks/frame_000000.png"), 0)
    expected_colmap = cv2.imread(str(tmp_path / "colmap_masks/frame_000000.png.png"), 0)
    # Simulate a dense extract whose local temporal evidence would be unlike
    # the broad stream: applying a policy must inspect neither content nor time.
    for image in (tmp_path / "images").glob("*.png"):
        save_image(image, np.full((96, 160, 3), 17, np.uint8))
    reused = apply_mask_policy(tmp_path, "initial")
    actual_train = cv2.imread(str(tmp_path / "masks/frame_000003.png"), 0)
    actual_colmap = cv2.imread(str(tmp_path / "colmap_masks/frame_000003.png.png"), 0)
    np.testing.assert_array_equal(actual_train, expected_train)
    np.testing.assert_array_equal(actual_colmap, expected_colmap)
    assert reused["mask_detection"] == "reused_broad_policy"


def test_candidate_growth_does_not_expand_initial_exclusions(tmp_path):
    images = moving_scene(tmp_path)
    no_margin = MaskConfig(analysis_width=160, candidate_dilation_pixels=0)
    initial, candidates, _ = propose_hud_candidates(images, no_margin)
    with_margin = MaskConfig(analysis_width=160, candidate_dilation_pixels=5)
    initial_with_margin, candidates_with_margin, _ = propose_hud_candidates(images, with_margin)
    np.testing.assert_array_equal(initial, initial_with_margin)
    assert (candidates_with_margin != 0).sum() > (candidates != 0).sum()


def test_patch_foreground_is_applied_and_colmap_uses_full_union(tmp_path):
    moving_scene(tmp_path)
    cfg = MaskConfig(
        mode="auto",
        analysis_width=160,
        candidate_dilation_pixels=0,
        foreground_sample_count=3,
        foreground_analysis_width=64,
        foreground_shift_radius=4,
        foreground_patch_size=5,
        foreground_dilation_pixels=1,
        foreground_component_min_area=2,
        max_mask_fraction=0.9,
    )
    report = build_masks(tmp_path, cfg, candidate_refinement=True)
    assert report["foreground_patch"]["sample_count"] == 3
    proposal = cv2.imread(str(tmp_path / "foreground_patch.png"), 0)
    candidates = cv2.imread(str(tmp_path / "candidates.png"), 0)
    assert proposal is not None
    train_mask = cv2.imread(str(tmp_path / "masks/frame_000000.png"), 0)
    assert np.all(train_mask[proposal != 0] == 0)
    colmap_mask = cv2.imread(str(tmp_path / "colmap_masks/frame_000000.png.png"), 0)
    assert np.all(colmap_mask[train_mask == 0] == 0)
    assert np.all(colmap_mask[candidates != 0] == 0)
    np.testing.assert_array_equal(colmap_mask == 0, (train_mask == 0) | (candidates != 0))
    for path in sorted((tmp_path / "masks").glob("*.png")):
        np.testing.assert_array_equal(cv2.imread(str(path), 0), train_mask)


def test_auto_mask_trusts_candidates_without_refinement(tmp_path):
    moving_scene(tmp_path)
    report = build_masks(
        tmp_path,
        MaskConfig(mode="auto", analysis_width=160, foreground_component_min_area=1_000_000),
    )
    candidates = cv2.imread(str(tmp_path / "candidates.png"), 0)
    training = cv2.imread(str(tmp_path / "masks/frame_000000.png"), 0)
    assert report["candidate_policy"] == "hard"
    assert np.all(training[candidates != 0] == 0)


def test_center_prior_requires_persistent_edge_evidence(tmp_path):
    cfg = MaskConfig(
        mode="auto", analysis_width=160,
        center_radius=0.09, candidate_dilation_pixels=0,
        candidate_edge_persistence=1.0,
    )
    paths = moving_scene(tmp_path)
    initial, candidates, _ = propose_hud_candidates(paths, cfg)
    assert initial[48, 80] == 255
    assert candidates[48, 80] == 0
    _, static_candidates, report = propose_hud_candidates(moving_scene(tmp_path, static=True), cfg)
    assert report["warnings"]
    assert not static_candidates.any()


def test_common_pixels_use_all_frames(tmp_path):
    images = moving_scene(tmp_path)
    mask, report = propose_common_pixels(images, MaskConfig(temporal_std_threshold=0))
    assert mask[6, 6] == 0
    assert mask[50, 80] == 255
    assert report["sample_count"] == len(images)
    build_masks(tmp_path, MaskConfig(mode="common", temporal_std_threshold=0))
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "masks/frame_000000.png"), 0), mask)


def test_manual_restore_exclude_and_invalid_coordinates():
    mask = np.zeros((20, 20), np.uint8)
    mask = apply_polygons(
        mask,
        {
            "include": [[[0, 0], [1, 0], [1, 1], [0, 1]]],
            "exclude": [[[0, 0], [0.2, 0], [0.2, 0.2]]],
        },
    )
    assert mask[15, 15] == 255
    assert mask[0, 0] == 0
    with pytest.raises(ValueError):
        apply_polygons(mask, {"exclude": [[[0, 0], [1.1, 0], [0, 1]]]})


def test_colmap_filename_and_global_manual_mask(tmp_path):
    moving_scene(tmp_path)
    manual = tmp_path / "manual.json"
    manual.write_text(json.dumps({"exclude": [[[0, 0], [1, 0], [1, 0.1], [0, 0.1]]]}))
    build_masks(tmp_path, MaskConfig(mode="manual"), manual=manual)
    actual = cv2.imread(str(tmp_path / "colmap_masks/frame_000000.png.png"), 0)
    assert (actual[:10] == 0).all()
    for path in sorted((tmp_path / "colmap_masks").glob("*.png")):
        np.testing.assert_array_equal(cv2.imread(str(path), 0), actual)
    assert (tmp_path / "previews/frame_000000.png").exists()


def test_rejects_excessive_mask(tmp_path):
    moving_scene(tmp_path)
    manual = tmp_path / "manual.json"
    manual.write_text(json.dumps({"exclude": [[[0, 0], [1, 0], [1, 1], [0, 1]]]}))
    with pytest.raises(ValueError, match="removes"):
        build_masks(tmp_path, MaskConfig(mode="manual"), manual=manual)


def test_failed_rebuild_invalidates_success_marker(tmp_path):
    moving_scene(tmp_path)
    build_masks(tmp_path, MaskConfig(mode="none"))
    assert (tmp_path / "mask_report.json").exists()
    manual = tmp_path / "manual.json"
    manual.write_text(json.dumps({"exclude": [[[0, 0], [1, 0], [1, 1], [0, 1]]]}))
    with pytest.raises(ValueError):
        build_masks(tmp_path, MaskConfig(mode="manual"), manual=manual)
    assert not (tmp_path / "mask_report.json").exists()
