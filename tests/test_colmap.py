import json

import numpy as np
import pytest

from gamefield.colmap import (
    camera_to_world,
    export_dataset,
    read_images,
    reconstruct,
    select_best_pose_component,
    select_smooth_pose_segment,
)
from gamefield.config import Config, SfMConfig


def test_guided_matching_settings_are_validated():
    assert SfMConfig(guided_matching=True, sift_matching_max_ratio=.75)
    with pytest.raises(ValueError):
        Config(sfm=SfMConfig(sift_matching_max_ratio=0)).validate()


def test_pose_conversion_center_and_axes():
    pose = camera_to_world([1, 0, 0, 0], [1, 2, 3])
    np.testing.assert_allclose(pose[:3, 3], [-1, -2, -3])
    np.testing.assert_allclose(pose[:3, :3], np.diag([1, -1, -1]))
    # OpenGL forward (-Z) is COLMAP camera forward (+Z).
    np.testing.assert_allclose(pose[:3, :3] @ [0, 0, -1], [0, 0, 1])


def test_rotated_pose_round_trip():
    q = [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]
    pose = camera_to_world(q, [1, 0, 0])
    rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    np.testing.assert_allclose(rotation @ pose[:3, 3] + [1, 0, 0], 0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(pose[:3, :3]), 1)


def fixture_model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    records = []
    for i in range(16):
        name = f"frame_{i:06d}.png"
        (tmp_path / "images" / name).touch()
        (tmp_path / "masks" / name).touch()
        records.append(f"{i + 1} 1 0 0 0 {i / 10} 0 0 1 {name}\n\n")
    (model / "images.txt").write_text("# header\n" + "".join(records))
    (model / "cameras.txt").write_text("1 SIMPLE_PINHOLE 64 48 50 32 24\n")
    (model / "points3D.txt").write_text(
        "\n".join(f"{i} {i} 0 3 255 128 0 0.4 2 0 3 0" for i in range(10))
    )
    return model


def test_blank_observation_lines_and_disjoint_splits(tmp_path):
    model = fixture_model(tmp_path)
    assert len(read_images(model / "images.txt")) == 16
    report = export_dataset(model, tmp_path, SfMConfig())
    meta = json.loads((tmp_path / "transforms.json").read_text())
    train, val, test = [set(meta[f"{split}_filenames"]) for split in ("train", "val", "test")]
    assert not (train & val or train & test or val & test)
    assert len(train | val | test) == 16
    assert report["seed_points"] == 10
    vertices = (tmp_path / "points3D.ply").read_text().split("end_header\n")[1].splitlines()
    assert all(line.split()[-3:] == ["128", "128", "128"] for line in vertices)
    assert meta["frames"][0]["mask_path"] == "masks/frame_000000.png"
    np.testing.assert_allclose(meta["applied_transform"], np.eye(4)[:3])


def test_export_dataset_restricts_training_to_selected_poses(tmp_path):
    model = fixture_model(tmp_path)
    selected = read_images(model / "images.txt")[:12]
    report = export_dataset(model, tmp_path, SfMConfig(), selected_images=selected)
    meta = json.loads((tmp_path / "transforms.json").read_text())
    assert report["registered_images"] == 16
    assert report["selected_images"] == 12
    assert report["selected_fraction"] == pytest.approx(12 / 16)
    assert [frame["file_path"] for frame in meta["frames"]] == [
        f"images/frame_{index:06d}.png" for index in range(12)
    ]
    selected_paths = {frame["file_path"] for frame in meta["frames"]}
    for split in ("train", "val", "test"):
        assert set(meta[f"{split}_filenames"]) <= selected_paths


def test_quality_gate_does_not_emit_training_transforms(tmp_path):
    model = fixture_model(tmp_path)
    with pytest.raises(ValueError, match="quality gate"):
        export_dataset(model, tmp_path, SfMConfig(min_registered_images=20))
    assert not (tmp_path / "transforms.json").exists()
    assert (tmp_path / "sfm_report.json").exists()


def test_pose_angle_cap_selects_longest_smooth_temporal_run():
    def pose(degrees):
        radians = np.radians(degrees)
        matrix = np.eye(4)
        matrix[:3, :3] = [
            [np.cos(radians), 0, np.sin(radians)],
            [0, 1, 0],
            [-np.sin(radians), 0, np.cos(radians)],
        ]
        return {"transform_matrix": matrix.tolist()}

    transforms = {"frames": [pose(degrees) for degrees in (0, 10, 20, 100, 110, 120, 130)]}
    start, end, angles = select_smooth_pose_segment(transforms, 30)
    assert (start, end) == (3, 7)
    assert angles[2] == pytest.approx(80)


def test_pose_angle_cap_prefers_smooth_component_over_larger_component(tmp_path):
    def component(name, degrees):
        model = tmp_path / name
        model.mkdir()
        records = []
        for index, angle in enumerate(degrees):
            radians = np.radians(angle) / 2
            records.append(
                f"{index + 1} {np.cos(radians)} 0 {np.sin(radians)} 0 0 0 0 1 "
                f"frame_{index:06d}.png\n\n"
            )
        (model / "images.txt").write_text("".join(records))
        return len(degrees), model

    fragmented = component("fragmented", (0, 10, 100, 110, 20, 30, 120, 130))
    smooth = component("smooth", (0, 10, 20, 30, 40))
    model, report = select_best_pose_component([fragmented, smooth], 30)
    assert model.name == "smooth"
    assert report["smooth_track_frames"] == 5


def test_dense_reconstruction_records_broad_then_dense_passes(tmp_path, monkeypatch):
    cfg = Config(sfm=SfMConfig(max_pose_rotation_deg=30))
    calls = []

    def fake_once(dataset, sfm, **kwargs):
        calls.append(kwargs.get("root_name", "colmap"))
        return {"registered_images": 8, "selected_images": 6}

    monkeypatch.setattr("gamefield.colmap._reconstruct_once", fake_once)
    monkeypatch.setattr(
        "gamefield.colmap._refine_from_pose_track",
        lambda dataset, config, policy: {"enabled": True, "mask_policy": policy},
    )
    reconstruct(tmp_path, cfg)
    assert calls == ["coarse_colmap", "colmap"]
    passes = json.loads((tmp_path / "sfm_passes.json").read_text())["passes"]
    assert [(item["phase"], item["scope"], item["mask_policy"]) for item in passes] == [
        ("initial", "broad", "initial"),
        ("initial", "dense", "initial"),
    ]
