import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gamefield.config import TEXTURE_METHODS, Config, config_from_dict
from gamefield.pipeline import artifact_command, produce_artifact, run_workflow
from gamefield.texture import active_texture, resolve_manifest_path, run_texture


def source_run(tmp_path):
    run = tmp_path/"arbitrary-run"
    run.mkdir()
    (run/"run.json").write_text(json.dumps({"status": "complete", "config_path": "/original/config.yml"}))
    return run


def test_manifest_paths_support_run_relative_and_legacy_local_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path/"runs"/"example"
    run.mkdir(parents=True)
    (run/"outputs").mkdir()
    (tmp_path/"data").mkdir()
    assert resolve_manifest_path(run, "outputs") == run/"outputs"
    assert resolve_manifest_path(run, "runs/example/outputs") == run/"outputs"
    assert resolve_manifest_path(run, "data") == tmp_path/"data"
    with pytest.raises(FileNotFoundError):
        resolve_manifest_path(run, "missing")


@pytest.mark.parametrize("method", TEXTURE_METHODS)
def test_supported_methods_roundtrip_and_default_is_opt_in(method):
    cfg = config_from_dict({"texture": {"enabled": True, "method": method}})
    assert config_from_dict(cfg.to_dict()).texture.method == method
    assert not Config().texture.enabled


@pytest.mark.parametrize("settings", [
    {"method": "spectral_prior"}, {"compare_methods": ["independent_template"]},
    {"iterations": 199}, {"warmup": 2000}, {"maximum_instance_rotation": 90},
    {"minimum_seen_views": 5}, {"scale_limit": .9}, {"color_lr": float("nan")},
    {"minimum_ownership": .1}, {"discovery": "manual"},
])
def test_invalid_texture_configs_are_rejected(settings):
    with pytest.raises(ValueError):
        config_from_dict({"texture": settings})


@pytest.mark.parametrize("status", ["complete", "skipped"])
def test_texture_artifact_is_activated_and_used_by_all_artifact_commands(tmp_path, monkeypatch, status):
    run = source_run(tmp_path)
    original = (run/"run.json").read_bytes()
    cfg = config_from_dict({"texture": {"enabled": True}})

    def backend(source, output, settings):
        assert source == run
        ply = output/"splat.ply"; ply.write_bytes(b"verified-ply")
        config = "/refined/config.yml" if status == "complete" else "/original/config.yml"
        return {"status": status, "ply_path": str(ply), "config_path": config}

    monkeypatch.setitem(sys.modules, "gamefield.ns.texture_refine", SimpleNamespace(refine_texture=backend))
    report = run_texture(run, cfg)
    assert active_texture(run)["status"] == status
    assert (run/"run.json").read_bytes() == original
    for action in ("export", "evaluate", "render"):
        command = artifact_command(action, run)
        assert command[command.index("--load-config")+1] == report["config_path"]
    exported = produce_artifact("export", run)
    assert Path(exported["ply_path"]).read_bytes() == b"verified-ply"
    assert "export-baseline" in artifact_command("export", run, baseline=True)[-1]
    assert artifact_command("render", run, baseline=True)[-1].endswith("flythrough-baseline.mp4")
    with pytest.raises(FileExistsError):
        run_texture(run, cfg)
    (run/"run.json").write_text(json.dumps({"status": "complete", "config_path": "/changed.yml"}))
    with pytest.raises(ValueError, match="different source"):
        active_texture(run)


def test_texture_failure_is_recorded_without_activating_a_partial_model(tmp_path, monkeypatch):
    run = source_run(tmp_path)
    cfg = config_from_dict({"texture": {"enabled": True}})

    def backend(*args):
        raise RuntimeError("rasterizer failed")

    monkeypatch.setitem(sys.modules, "gamefield.ns.texture_refine", SimpleNamespace(refine_texture=backend))
    with pytest.raises(RuntimeError, match="rasterizer failed"):
        run_texture(run, cfg)
    assert not (run/"texture.json").exists()
    report = json.loads((run/"texture"/cfg.texture.method/"report.json").read_text())
    assert report["status"] == "failed"


def test_configured_texture_stage_cannot_silently_export_stock(tmp_path):
    run = source_run(tmp_path)
    manifest = json.loads((run/"run.json").read_text())
    manifest["configuration"] = {"texture": {"enabled": True}}
    (run/"run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="stage is enabled but missing"):
        artifact_command("export", run)
    assert "/original/config.yml" in artifact_command("export", run, baseline=True)


def test_optional_local_stage_precedes_export_and_render(tmp_path, monkeypatch):
    calls = []
    video = tmp_path/"capture.mp4"; video.touch()
    monkeypatch.setattr("gamefield.pipeline.prepare", lambda *a: calls.append("prepare"))
    monkeypatch.setattr("gamefield.colmap.reconstruct", lambda *a: calls.append("reconstruct"))
    monkeypatch.setattr("gamefield.pipeline.train", lambda *a: calls.append("train"))
    monkeypatch.setattr("gamefield.pipeline.run_texture", lambda *a: calls.append("texture"))
    monkeypatch.setattr("gamefield.pipeline.produce_artifact", lambda action, *a: calls.append(action))
    cfg = config_from_dict({"texture": {"enabled": True}})
    result = run_workflow(video, tmp_path/"scene", tmp_path/"run", cfg)
    assert calls == ["prepare", "reconstruct", "train", "texture", "export", "render"]
    assert result["status"] == "complete"
