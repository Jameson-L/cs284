import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gamefield.config import Config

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
