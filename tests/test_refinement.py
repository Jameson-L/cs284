import json

import cv2
import numpy as np
import pytest

from gamefield.config import Config
from gamefield.io import save_image
from gamefield.ns.refine import candidate_disagreement, persistent_disagreement, write_refined_masks
from gamefield.pipeline import train


def test_disagreement_requires_both_checkpoints():
    first = np.array([[0.9, 0.7], [0.2, 0.9]])
    last = np.array([[0.8, 0.1], [0.8, 0.6]])
    np.testing.assert_array_equal(
        persistent_disagreement([first, last], 0.6), [[True, False], [False, True]]
    )
    with pytest.raises(ValueError, match="two"):
        persistent_disagreement([first], 0.6)


def test_candidates_gate_persistent_disagreement():
    vote = np.ones((9, 9), np.float32)
    candidate = np.zeros((9, 9), bool)
    candidate[2:7, 2:7] = True
    later = vote.copy()
    later[4, 4] = 0
    result = candidate_disagreement([vote, later], candidate, 0.6)
    assert not result[0, 0]
    assert not result[4, 4]
    assert not np.any(result & ~candidate)


def test_refined_masks_preserve_test_masks(tmp_path):
    names = ["train.png", "test.png"]
    for name in names:
        save_image(tmp_path / "masks" / name, np.full((8, 8), 255, np.uint8))
    frames = [{"file_path": f"images/{name}", "mask_path": f"masks/{name}"} for name in names]
    transforms = {"train_filenames": ["images/train.png"], "frames": frames}
    (tmp_path / "transforms.json").write_text(json.dumps(transforms))
    invalid = np.zeros((8, 8), bool)
    invalid[2:4, 2:4] = True
    write_refined_masks(tmp_path, invalid, 0.45, closing_pixels=1)
    result = json.loads((tmp_path / "transforms.json").read_text())
    assert result["frames"][0]["mask_path"] == "refined_masks/train.png"
    assert result["frames"][1]["mask_path"] == "masks/test.png"
    refined = cv2.imread(str(tmp_path / "refined_masks/train.png"), 0)
    assert (refined[2:4, 2:4] == 0).all()
    assert (cv2.imread(str(tmp_path / "masks/train.png"), 0) == 255).all()


def test_global_cleanup_fills_holes_in_existing_final_mask(tmp_path):
    initial = np.full((9, 9), 255, np.uint8)
    initial[2:7, 2:7] = 0
    initial[4, 4] = 255
    save_image(tmp_path / "masks" / "train.png", initial)
    transforms = {
        "train_filenames": ["images/train.png"],
        "frames": [{"file_path": "images/train.png", "mask_path": "masks/train.png"}],
    }
    (tmp_path / "transforms.json").write_text(json.dumps(transforms))
    write_refined_masks(tmp_path, np.zeros((9, 9), bool), 0.45, closing_pixels=1)
    refined = cv2.imread(str(tmp_path / "refined_masks/train.png"), 0)
    assert refined[4, 4] == 0


def test_refinement_runs_preliminary_then_final(tmp_path, monkeypatch):
    cfg = Config()
    cfg.train.disagreement_refinement = True
    calls = []
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "mask_report.json").write_text(json.dumps({"mode": "auto", "candidate_refinement": True}))
    (scene / "candidates.png").touch()

    def fake_train(dataset, run_dir, config):
        calls.append((dataset, run_dir, config.train.iterations, config.train.refine_poses))
        run_dir.mkdir(parents=True)
        return {"config_path": str(run_dir / "config.yml"), "status": "complete"}

    def fake_refine(command, log):
        assert command[2] == "gamefield.ns.refine"
        assert command[-6] == str(cfg.train.disagreement_threshold)

    monkeypatch.setattr("gamefield.pipeline._train_once", fake_train)
    monkeypatch.setattr("gamefield.pipeline.run", fake_refine)
    result = train(tmp_path / "scene", tmp_path / "run", cfg)
    assert calls[0][2:] == (cfg.train.preliminary_iterations, False)
    assert calls[1][0] == tmp_path / "run-preliminary" / "refined_dataset"
    assert calls[1][2:] == (cfg.train.iterations, cfg.train.refine_poses)
    assert result["status"] == "complete"


def test_refinement_rejects_dataset_without_candidates(tmp_path):
    cfg = Config()
    cfg.train.disagreement_refinement = True
    with pytest.raises(ValueError, match="Prepare a new dataset"):
        train(tmp_path / "scene", tmp_path / "run", cfg)
