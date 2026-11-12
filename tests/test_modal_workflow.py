import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gamesplat.config import Config, config_from_dict

pytest.importorskip("modal")
spec = importlib.util.spec_from_file_location("modal_app", Path(__file__).parents[1] / "modal_app.py")
modal_app = importlib.util.module_from_spec(spec)
sys.modules["modal_app"] = modal_app
spec.loader.exec_module(modal_app)


@pytest.mark.parametrize("failure", [None, "prepare", "reconstruct", "train", "export", "render"])
def test_modal_workflow_sequences_remote_stages(tmp_path, monkeypatch, failure):
    calls = []

    def stage(action, *args):
        calls.append(action)
        if action == failure:
            raise RuntimeError("remote failure")

    volume = SimpleNamespace(reload=lambda: None, commit=lambda: None)
    monkeypatch.setattr(modal_app, "MOUNT", tmp_path)
    monkeypatch.setattr(modal_app, "volume", volume)
    monkeypatch.setattr(modal_app, "cpu_stage", SimpleNamespace(remote=stage))
    monkeypatch.setattr(modal_app, "gpu_stage", SimpleNamespace(remote=stage))
    names = ["prepare", "reconstruct", "train", "export", "render"]
    if failure:
        with pytest.raises(RuntimeError, match="remote failure"):
            modal_app.full_workflow.local("scene", "run", Config().to_dict(), "upload")
        assert calls == names[:names.index(failure) + 1]
    else:
        result = modal_app.full_workflow.local("scene", "run", Config().to_dict(), "upload")
        assert calls == names
        assert result["status"] == "complete"
    report = json.loads((tmp_path / "workflows/scene/run.json").read_text())
    assert report["status"] == ("failed" if failure else "complete")
    assert report["current_stage"] == failure


def test_modal_texture_stage_is_optional_and_failure_stops_export(tmp_path, monkeypatch):
    calls = []

    def stage(action, *args):
        calls.append(action)
        if action == "texture":
            raise RuntimeError("texture failed")

    monkeypatch.setattr(modal_app, "MOUNT", tmp_path)
    monkeypatch.setattr(modal_app, "volume", SimpleNamespace(reload=lambda: None, commit=lambda: None))
    monkeypatch.setattr(modal_app, "cpu_stage", SimpleNamespace(remote=stage))
    monkeypatch.setattr(modal_app, "gpu_stage", SimpleNamespace(remote=stage))
    cfg = config_from_dict({"texture": {"enabled": True}})
    with pytest.raises(RuntimeError, match="texture failed"):
        modal_app.full_workflow.local("scene", "run", cfg.to_dict(), "upload")
    assert calls == ["prepare", "reconstruct", "train", "texture"]
    report = json.loads((tmp_path/"workflows/scene/run.json").read_text())
    assert report["current_stage"] == "texture"


def test_modal_workflow_inserts_refined_colmap_between_preliminary_and_final_training(tmp_path, monkeypatch):
    calls = []

    def stage(action, *args):
        calls.append(action)

    monkeypatch.setattr(modal_app, "MOUNT", tmp_path)
    monkeypatch.setattr(modal_app, "volume", SimpleNamespace(reload=lambda: None, commit=lambda: None))
    monkeypatch.setattr(modal_app, "cpu_stage", SimpleNamespace(remote=stage))
    monkeypatch.setattr(modal_app, "gpu_stage", SimpleNamespace(remote=stage))
    cfg = Config()
    cfg.train.disagreement_refinement = True
    modal_app.full_workflow.local("scene", "run", cfg.to_dict(), "upload")
    assert calls == [
        "prepare", "reconstruct", "hud_refine", "reconstruct_refined", "train", "export", "render"
    ]


def test_modal_workflow_resumes_a_running_manifest_after_prepare(tmp_path, monkeypatch):
    calls = []

    def stage(action, *args):
        calls.append(action)

    (tmp_path / "scenes" / "scene").mkdir(parents=True)
    manifest = tmp_path / "workflows" / "scene" / "run.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "status": "running", "current_stage": "reconstruct", "completed_stages": ["prepare"],
        "scene": "scene", "run_id": "run",
    }))
    monkeypatch.setattr(modal_app, "MOUNT", tmp_path)
    monkeypatch.setattr(modal_app, "volume", SimpleNamespace(reload=lambda: None, commit=lambda: None))
    monkeypatch.setattr(modal_app, "cpu_stage", SimpleNamespace(remote=stage))
    monkeypatch.setattr(modal_app, "gpu_stage", SimpleNamespace(remote=stage))
    modal_app.full_workflow.local("scene", "run", Config().to_dict(), "upload")
    assert calls == ["reconstruct", "train", "export", "render"]


def test_reused_gpu_container_can_keep_its_current_volume_view(monkeypatch):
    class OpenFilesVolume:
        def reload(self):
            raise RuntimeError("there are open files preventing the operation")

    monkeypatch.setattr(modal_app, "volume", OpenFilesVolume())
    modal_app.reload_volume_if_possible()
