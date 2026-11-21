import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gamesplat.config import TEXTURE_METHODS, config_from_dict
from gamesplat.pipeline import artifact_command, produce_artifact
from gamesplat.texture import active_texture, resolve_manifest_path, run_texture


def source_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"status": "complete", "config_path": "/original/config.yml"}))
    return run


def test_manifest_paths_support_run_relative_and_legacy_local_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runs" / "example"
    run.mkdir(parents=True)
    (run / "outputs").mkdir()
    (tmp_path / "data").mkdir()
    assert resolve_manifest_path(run, "outputs") == run / "outputs"
    assert resolve_manifest_path(run, "runs/example/outputs") == run / "outputs"
    assert resolve_manifest_path(run, "data") == tmp_path / "data"


@pytest.mark.parametrize("method", TEXTURE_METHODS)
def test_supported_methods_roundtrip(method):
    cfg = config_from_dict({"texture": {"method": method}})
    assert config_from_dict(cfg.to_dict()).texture.method == method


@pytest.mark.parametrize("settings", [
    {"method": "spectral_prior"}, {"compare_methods": ["shared_material", "shared_material"]},
    {"iterations": 199}, {"warmup": 2000}, {"maximum_instance_rotation": 90},
    {"minimum_seen_views": 5}, {"scale_limit": .9}, {"color_lr": float("nan")},
    {"minimum_ownership": .1}, {"discovery": "manual"},
])
def test_invalid_texture_configs_are_rejected(settings):
    with pytest.raises(ValueError):
        config_from_dict({"texture": settings})


@pytest.mark.parametrize("status", ["complete", "skipped"])
def test_texture_artifact_is_activated_and_used_by_artifact_commands(tmp_path, monkeypatch, status):
    run = source_run(tmp_path)
    original = (run / "run.json").read_bytes()
    cfg = config_from_dict({})

    def backend(source, output, settings):
        assert source == run
        ply = output / "splat.ply"
        ply.write_bytes(b"verified-ply")
        return {"status": status, "ply_path": str(ply),
                "config_path": "/refined/config.yml" if status == "complete" else "/original/config.yml"}

    monkeypatch.setitem(sys.modules, "gamesplat.ns.texture_refine", SimpleNamespace(refine_texture=backend))
    validation = {"split": "val", "summary": {"baseline": {"psnr": 20.0}}}
    monkeypatch.setitem(sys.modules, "gamesplat.ns.texture_validation",
                        SimpleNamespace(evaluate_texture_validation=lambda *args, **kwargs: validation))
    report = run_texture(run, cfg)
    assert active_texture(run)["status"] == status
    if status == "complete":
        assert report["validation"] == validation
    assert (run / "run.json").read_bytes() == original
    for action in ("export", "evaluate", "render"):
        assert artifact_command(action, run)[artifact_command(action, run).index("--load-config") + 1] == report["config_path"]
    exported = produce_artifact("export", run)
    assert Path(exported["ply_path"]).read_bytes() == b"verified-ply"
    assert "export-baseline" in artifact_command("export", run, baseline=True)[-1]


def test_texture_failure_is_recorded_without_activating_partial_model(tmp_path, monkeypatch):
    run = source_run(tmp_path)

    def backend(*args):
        raise RuntimeError("rasterizer failed")

    monkeypatch.setitem(sys.modules, "gamesplat.ns.texture_refine", SimpleNamespace(refine_texture=backend))
    with pytest.raises(RuntimeError, match="rasterizer failed"):
        run_texture(run, config_from_dict({}))
    assert not (run / "texture.json").exists()
    report = json.loads((run / "texture" / "shared_material" / "report.json").read_text())
    assert report["status"] == "failed"


def test_repeat_presets_load_without_experimental_methods():
    from gamesplat.config import REPEAT_METHODS, load_config

    root = Path(__file__).resolve().parents[1]
    for method in REPEAT_METHODS:
        path = root / "configs" / f"texture-{method.replace('_', '-')}.yaml"
        config = load_config(path)
        assert config.texture.method == method
        assert config.texture.repeat_continuation_steps > 0
    assert load_config(root / "configs" / "texture-donor-initialization.yaml").texture.repeat_warmup_steps == 2000


def test_repeat_methods_dispatch_through_texture_stage(tmp_path, monkeypatch):
    from gamesplat.ns import texture_refine

    run = source_run(tmp_path)
    output = tmp_path / "result"
    cfg = config_from_dict({"texture": {"method": "donor_initialization"}})
    expected = {"status": "skipped"}
    backend = SimpleNamespace(refine_rgb_texture=lambda *args: expected)
    monkeypatch.setitem(sys.modules, "gamesplat.ns.rgb_repeat", backend)
    assert texture_refine.refine_texture(run, output, cfg.texture) == expected
