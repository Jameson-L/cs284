import json
from copy import deepcopy

import pytest

from gamesplat.config import Config, config_from_dict
from gamesplat.colmap_dataset import prepare_colmap_dataset
from gamesplat.pipeline import execute_workflow, run_workflow, safe_name, training_command


def calibrated_dataset(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "transforms.json").write_text(json.dumps({"frames": [{"file_path": "images/000.png"}]}))
    return dataset


def test_configuration_and_names_are_strict():
    assert config_from_dict({"train": {"iterations": 10}}).train.iterations == 10
    assert config_from_dict({"texture": {"detail_donor_ratio": 1.2}}).texture.detail_donor_ratio == 1.2
    with pytest.raises(ValueError, match="only train and texture"):
        config_from_dict({"mask": {}})
    with pytest.raises(ValueError, match="Invalid configuration field"):
        config_from_dict({"texture": {"enabled": True}})
    with pytest.raises(ValueError):
        safe_name("../../oops")


def test_splatfacto_holds_input_poses_fixed(tmp_path):
    command = training_command(calibrated_dataset(tmp_path), tmp_path / "run", Config())
    assert command[command.index("--pipeline.model.camera-optimizer.mode") + 1] == "off"


@pytest.mark.parametrize("failure", ["train", "texture"])
def test_workflow_stops_and_records_failure(failure):
    names = ["train", "texture"]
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


def test_workflow_resume_requires_an_ordered_completed_prefix():
    calls = []
    result = execute_workflow(
        [("train", lambda: calls.append("train")), ("texture", lambda: calls.append("texture"))],
        lambda state: None, completed_stages=["train"],
    )
    assert calls == ["texture"]
    assert result["completed_stages"] == ["train", "texture"]
    with pytest.raises(ValueError, match="ordered prefix"):
        execute_workflow([("train", lambda: None)], lambda state: None, completed_stages=["texture"])


def test_local_workflow_orders_baseline_and_texture_fit(tmp_path, monkeypatch):
    calls = []
    dataset = calibrated_dataset(tmp_path)
    monkeypatch.setattr("gamesplat.pipeline.train", lambda *args: calls.append("train"))
    monkeypatch.setattr("gamesplat.pipeline.run_texture", lambda *args: calls.append("texture"))
    result = run_workflow(dataset, tmp_path / "run", Config())
    assert calls == ["train", "texture"]
    assert result["status"] == "complete"
    manifest = json.loads((tmp_path / "run-workflow.json").read_text())
    assert manifest["completed_stages"] == calls


def test_workflow_retries_texture_without_retraining_completed_baseline(tmp_path, monkeypatch):
    dataset, run_dir = calibrated_dataset(tmp_path), tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({"status": "complete"}))
    (run_dir / "texture" / "shared_material").mkdir(parents=True)
    outputs = []

    monkeypatch.setattr("gamesplat.pipeline.train", lambda *args: pytest.fail("baseline must not rerun"))
    monkeypatch.setattr("gamesplat.pipeline.run_texture", lambda *args: outputs.append(args[2]))
    result = run_workflow(dataset, run_dir, Config())

    assert result["status"] == "complete"
    assert outputs == [run_dir / "texture" / "shared_material-1"]


def test_workflow_requires_calibrated_input(tmp_path):
    with pytest.raises(ValueError, match="transforms.json"):
        run_workflow(tmp_path / "missing", tmp_path / "run", Config())


def test_native_colmap_text_input_writes_fixed_pose_metadata(tmp_path):
    dataset = tmp_path / "colmap"
    (dataset / "images").mkdir(parents=True)
    model = dataset / "sparse" / "0"
    model.mkdir(parents=True)
    for index in range(3):
        (dataset / "images" / f"{index:03d}.png").touch()
    (model / "cameras.txt").write_text("1 PINHOLE 8 8 4 4 4 4\n")
    (model / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 000.png\n\n2 1 0 0 0 1 0 0 1 001.png\n\n3 1 0 0 0 0 1 0 1 002.png\n\n"
    )
    (model / "points3D.txt").write_text(
        "1 0 0 0 255 0 0 0\n2 1 0 0 0 255 0 0\n3 0 1 0 0 0 255 0\n4 0 0 1 255 255 255 0\n"
    )
    transforms = json.loads(prepare_colmap_dataset(dataset).read_text())
    assert len(transforms["frames"]) == 3
    assert (dataset / "points3D.ply").is_file()
