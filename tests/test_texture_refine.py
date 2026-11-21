import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamesplat.config import TextureConfig
from gamesplat.ns import texture_refine
from gamesplat.texture import NoTextureCandidates


@dataclass
class InferenceConfig:
    output_dir: Path
    pipeline: object
    method_name: str = "splatfacto"
    experiment_name: str = "original"
    timestamp: str = "original"
    relative_model_dir: Path = Path("nerfstudio_models")

    def get_checkpoint_dir(self):
        return self.output_dir/self.experiment_name/self.method_name/self.timestamp/self.relative_model_dir


def test_inference_bundle_replaces_only_gaussians_and_preserves_source(tmp_path):
    checkpoint = tmp_path/"source.ckpt"
    state = {"_model.gauss_params.means": torch.zeros(2, 3),
             "_model.gauss_params.scales": torch.ones(2, 3),
             "_model.camera_optimizer.pose_adjustment": torch.ones(4, 6)}
    torch.save({"step": 4999, "pipeline": state, "optimizers": {"stale": "state"}}, checkpoint)
    source_bytes = checkpoint.read_bytes()
    manager = SimpleNamespace(data=tmp_path, dataparser=SimpleNamespace(data=tmp_path))
    config = InferenceConfig(tmp_path, SimpleNamespace(datamanager=manager))
    data = SimpleNamespace(config=config, dataset_path=tmp_path, step=4999, checkpoint_path=checkpoint)
    values = {"means": np.ones((3, 3), np.float32), "scales": np.zeros((3, 3), np.float32)}
    config_path, path = texture_refine.write_inference_checkpoint(data, values, tmp_path/"derived")
    saved = torch.load(path, weights_only=False)
    assert config_path.exists() and saved["step"] == 4999
    assert saved["optimizers"] == {}
    torch.testing.assert_close(saved["pipeline"]["_model.gauss_params.means"], torch.ones(3, 3))
    torch.testing.assert_close(saved["pipeline"]["_model.camera_optimizer.pose_adjustment"], torch.ones(4, 6))
    assert checkpoint.read_bytes() == source_bytes
    assert config.experiment_name == "original"


@pytest.mark.parametrize("policy", ["skip", "error"])
def test_real_backend_no_match_policy_preserves_baseline_and_never_fits(tmp_path, monkeypatch, policy):
    original = {"means": torch.zeros(2, 3)}
    checkpoint = tmp_path/"source.ckpt"; checkpoint.write_bytes(b"source")
    (tmp_path/"transforms.json").write_text(json.dumps({"frames": [{"file_path": "images/000.png"}]}))
    model = SimpleNamespace(gauss_params=torch.nn.ParameterDict({
        k: torch.nn.Parameter(v.clone(), requires_grad=False) for k, v in original.items()}))
    data = SimpleNamespace(model=model, checkpoint_path=checkpoint, step=17,
                           dataset_path=tmp_path, config_path=tmp_path/"config.yml")
    monkeypatch.setattr(texture_refine, "PriorScene", lambda **kwargs: data)
    monkeypatch.setattr(texture_refine, "export_gaussian_ply", lambda model, path, **kwargs: path.write_bytes(b"exact-baseline"))
    monkeypatch.setattr(texture_refine, "read_gaussian_ply", lambda path: {"means": np.zeros((2, 3), np.float32)})
    attempts = []

    def discover(scene, output, cfg):
        attempts.append("periodic")
        output.mkdir(parents=True)
        (output/"surface_matches.json").write_text(json.dumps({"verified": []}))
        return {"output": str(output)}

    monkeypatch.setattr(texture_refine, "discover_repeated_material", discover)
    monkeypatch.setattr(texture_refine, "run_shared_template", lambda *a, **kw: pytest.fail("No-match path must not fit"))
    output = tmp_path/"result"; output.mkdir()
    cfg = TextureConfig(on_no_match=policy)
    if policy == "error":
        with pytest.raises(NoTextureCandidates):
            texture_refine.refine_texture(tmp_path, output, cfg)
    else:
        result = texture_refine.refine_texture(tmp_path, output, cfg)
        assert result["status"] == "skipped" and result["baseline_unchanged"]
        assert (output/"splat.ply").read_bytes() == b"exact-baseline"
        assert not result["test_views_evaluated"]
    assert attempts == ["periodic"]
    torch.testing.assert_close(model.gauss_params["means"], original["means"])


def test_seed_checkpoint_preserves_parent_and_restored_adam_slots():
    from gamesplat.ns.continuation import seed_checkpoint

    means = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    state = {"pipeline": {"_model.gauss_params.means": means},
             "optimizers": {"means": {"state": {0: {"exp_avg": means.clone(),
                                                  "exp_avg_sq": means.square(), "step": 30}}}}}
    seed = torch.full((1, 3), -1.)
    seed_checkpoint(state, {"means": seed})
    torch.testing.assert_close(state["pipeline"]["_model.gauss_params.means"], torch.cat((means, seed)))
    slots = state["optimizers"]["means"]["state"][0]
    torch.testing.assert_close(slots["exp_avg"], torch.cat((means, torch.zeros_like(seed))))
    torch.testing.assert_close(slots["exp_avg_sq"], torch.cat((means.square(), torch.zeros_like(seed))))
    assert slots["step"] == 30
