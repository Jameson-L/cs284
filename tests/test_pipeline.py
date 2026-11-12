import json
from copy import deepcopy

import cv2
import numpy as np
import pytest

from gamefield.config import Config, config_from_dict
from gamefield.frames import extract_frames
from gamefield.pipeline import (
    artifact_command,
    execute_workflow,
    run_workflow,
    safe_name,
    training_command,
)


def test_video_frame_selection_and_no_overwrite(tmp_path):
    path = tmp_path / "capture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 48))
    assert writer.isOpened()
    for i in range(40):
        writer.write(np.full((48, 80, 3), i * 5, np.uint8))
    writer.release()
    cfg = Config().extract
    cfg.fps, cfg.max_frames, cfg.max_width = 2, 5, 40
    cfg.start_seconds = 0.5
    output = tmp_path / "dataset"
    report = extract_frames(path, output, cfg)
    assert report["accepted"] == 5
    assert [r["source_index"] for r in report["frames"]] == [5, 10, 15, 20, 25]
    image = cv2.imread(str(output / "images/frame_000000.png"))
    assert image.shape[:2] == (24, 40)
    with pytest.raises(FileExistsError):
        extract_frames(path, output, cfg)


def test_bad_config_and_path_rejected():
    with pytest.raises(ValueError):
        config_from_dict({"train": {"method": "unknown"}})
    with pytest.raises(TypeError):
        config_from_dict({"mask": {"typo": 5}})
    with pytest.raises(ValueError):
        safe_name("../../oops")
    with pytest.raises(ValueError, match="max_pose_rotation_deg"):
        config_from_dict({"sfm": {"max_pose_rotation_deg": 180}})


def test_baseline_disables_cel_flags_and_artifacts(tmp_path):
    cfg = Config()
    cfg.train.method = "game-splat-baseline"
    command = training_command(tmp_path, tmp_path / "run", cfg)
    for flag in ("edge-weight", "flat-weight", "edge-boost"):
        assert command[command.index(f"--pipeline.model.{flag}") + 1] == "0"
    (tmp_path / "run.json").write_text(
        json.dumps({"status": "complete", "config_path": "/foo/config.yml"})
    )
    assert artifact_command("evaluate", tmp_path)[0] == "ns-eval"
    assert artifact_command("render", tmp_path)[1] == "interpolate"
    assert artifact_command("export", tmp_path)[1] == "gaussian-splat"


def test_stock_splatfacto_uses_no_custom_loss_flags_and_can_refine_poses(tmp_path):
    cfg = Config()
    cfg.train.method = "splatfacto"
    command = training_command(tmp_path, tmp_path / "run", cfg)
    assert "--pipeline.model.edge-weight" not in command
    assert command[command.index("--pipeline.model.camera-optimizer.mode") + 1] == "SO3xR3"


@pytest.mark.parametrize("failure", ["prepare", "reconstruct", "train", "export", "render"])
def test_workflow_stops_and_records_failure(failure):
    names = ["prepare", "reconstruct", "train", "export", "render"]
    calls, reports = [], []

    def stage(name):
        calls.append(name)
        if name == failure:
            raise RuntimeError("stage broke")

    with pytest.raises(RuntimeError, match="stage broke"):
        execute_workflow([(name, lambda name=name: stage(name)) for name in names],
                         lambda report: reports.append(deepcopy(report)))
    assert calls == names[:names.index(failure) + 1]
    assert reports[-1]["status"] == "failed"
    assert reports[-1]["current_stage"] == failure
    assert reports[-1]["completed_stages"] == names[:names.index(failure)]


def test_workflow_resume_requires_an_ordered_completed_prefix():
    calls = []
    result = execute_workflow(
        [("prepare", lambda: calls.append("prepare")), ("reconstruct", lambda: calls.append("reconstruct"))],
        lambda state: None,
        completed_stages=["prepare"],
    )
    assert calls == ["reconstruct"]
    assert result["completed_stages"] == ["prepare", "reconstruct"]
    with pytest.raises(ValueError, match="ordered prefix"):
        execute_workflow([("prepare", lambda: None)], lambda state: None, completed_stages=["train"])


def test_local_workflow_orders_stages_and_writes_completion(tmp_path, monkeypatch):
    calls = []
    video = tmp_path / "capture.mp4"
    video.touch()
    monkeypatch.setattr("gamefield.pipeline.prepare", lambda *args: calls.append("prepare"))
    monkeypatch.setattr("gamefield.colmap.reconstruct", lambda *args: calls.append("reconstruct"))
    monkeypatch.setattr("gamefield.pipeline.train", lambda *args: calls.append("train"))
    monkeypatch.setattr("gamefield.pipeline.produce_artifact", lambda action, *args: calls.append(action))
    result = run_workflow(video, tmp_path / "scene", tmp_path / "run", Config())
    assert calls == ["prepare", "reconstruct", "train", "export", "render"]
    assert result["status"] == "complete"
    manifest = json.loads((tmp_path / "run-workflow.json").read_text())
    assert manifest["completed_stages"] == calls


def test_local_workflow_inserts_refined_colmap_before_final_training(tmp_path, monkeypatch):
    calls = []
    video = tmp_path / "capture.mp4"
    video.touch()
    cfg = Config()
    cfg.train.disagreement_refinement = True
    monkeypatch.setattr("gamefield.pipeline.prepare", lambda *args: calls.append("prepare"))
    monkeypatch.setattr("gamefield.colmap.reconstruct", lambda *args: calls.append("reconstruct"))
    monkeypatch.setattr("gamefield.pipeline.refine_hud", lambda *args: calls.append("hud_refine"))
    monkeypatch.setattr("gamefield.colmap.reconstruct_refined", lambda *args: calls.append("reconstruct_refined"))
    monkeypatch.setattr("gamefield.pipeline.train", lambda *args: calls.append("train"))
    monkeypatch.setattr("gamefield.pipeline.produce_artifact", lambda action, *args: calls.append(action))
    result = run_workflow(video, tmp_path / "scene", tmp_path / "run", cfg)
    assert calls == ["prepare", "reconstruct", "hud_refine", "reconstruct_refined", "train", "export", "render"]
    assert result["status"] == "complete"


def test_local_workflow_rejects_existing_scene_before_any_stages(tmp_path):
    video = tmp_path / "capture.mp4"
    video.touch()
    scene = tmp_path / "scene"
    scene.mkdir()
    with pytest.raises(FileExistsError, match="Workflow output already exists"):
        run_workflow(video, scene, tmp_path / "run", Config())
    assert not (tmp_path / "run-workflow.json").exists()


@pytest.mark.parametrize("dataset,run_dir", [("scene", "scene"), ("scene", "scene/run"),
                                             ("output/scene", "output")])
def test_local_workflow_rejects_nested_outputs(tmp_path, dataset, run_dir):
    video = tmp_path / "capture.mp4"
    video.touch()
    with pytest.raises(ValueError, match="non-nested"):
        run_workflow(video, tmp_path / dataset, tmp_path / run_dir, Config())
