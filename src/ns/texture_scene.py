"""Load the frozen Splatfacto scene and its calibrated training and evaluation views."""

import json
from pathlib import Path

import numpy as np
import torch

from gamesplat.projection import pixel_project
from gamesplat.texture import resolve_manifest_path


class TextureScene:
    def __init__(self, run_dir, evaluation_split="val"):
        from nerfstudio.utils.eval_utils import eval_setup

        if evaluation_split not in ("val", "test"):
            raise ValueError("Evaluation split must be validation or final test")
        run_dir = Path(run_dir).resolve()
        manifest = json.loads((run_dir/"run.json").read_text())
        if manifest["status"] != "complete":
            raise ValueError("Source reconstruction is incomplete")
        if not manifest.get("dataset"):
            raise ValueError("The completed source run manifest must record its dataset path")
        config_path = resolve_manifest_path(run_dir, manifest["config_path"])
        dataset = resolve_manifest_path(run_dir, manifest["dataset"])

        def update(config):
            config.pipeline.datamanager.data = dataset
            config.pipeline.datamanager.dataparser.data = dataset
            # eval_setup derives load_dir from get_checkpoint_dir after this callback.
            config.relative_model_dir = (config_path.parent/"nerfstudio_models").resolve()
            return config

        config, pipeline, checkpoint_path, step = eval_setup(
            config_path, test_mode=evaluation_split, update_config_callback=update)
        self.manager, self.model = pipeline.datamanager, pipeline.model
        if self.model.camera_optimizer.config.mode != "off":
            raise ValueError("Texture refinement requires a fixed-pose Splatfacto checkpoint")
        self.model.eval()
        self.model.step = step+1
        self.device = self.model.device
        self.dataset_path = dataset
        self.config, self.checkpoint_path, self.step = config, checkpoint_path, step
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @property
    def train(self):
        return self.manager.cached_train

    def camera(self, index, split="train"):
        dataset = self.manager.train_dataset if split == "train" else self.manager.eval_dataset
        return dataset.cameras[index:index+1].to(self.device)

    def calibration(self, index, split="train"):
        camera = self.camera(index, split)
        k = np.array([float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy)])
        return k, camera.camera_to_worlds[0].detach().cpu().numpy()

    def batch(self, index, split="train"):
        cached = self.train if split == "train" else self.manager.cached_eval
        batch = cached[index]
        image = batch["image"].to(self.device)
        image = image.float()/255 if image.dtype == torch.uint8 else image.float()
        if image.ndim != 3 or image.shape[-1] < 3:
            raise ValueError("Texture refinement requires RGB or RGBA training images")
        image = image[..., :3]
        valid = batch.get("mask")
        valid = torch.ones_like(image[..., :1]) if valid is None else valid.to(self.device).float()
        if valid.ndim == 2:
            valid = valid[..., None]
        return image, valid


def crop_camera(data, index, world, *, padding):
    camera = data.camera(index)
    k, pose = data.calibration(index)
    xy, z = pixel_project(world, k, pose)
    if (z <= 0).any():
        return None
    width, height = int(camera.width), int(camera.height)
    lo = np.floor(xy.reshape(-1, 2).min(0)-padding).astype(int).clip(0, [width-1, height-1])
    hi = np.ceil(xy.reshape(-1, 2).max(0)+padding+1).astype(int).clip(1, [width, height])
    x0, y0 = lo.tolist()
    x1, y1 = hi.tolist()
    if x1-x0 < 2 or y1-y0 < 2:
        return None
    camera.cx = camera.cx-x0
    camera.cy = camera.cy-y0
    camera.width = torch.full_like(camera.width, x1-x0)
    camera.height = torch.full_like(camera.height, y1-y0)
    return camera, (x0, y0, x1, y1)
