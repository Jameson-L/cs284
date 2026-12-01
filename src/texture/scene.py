"""Load the frozen Splatfacto scene and its calibrated training and evaluation views."""

import numpy as np
import torch


class TextureScene:
    def __init__(self, dataset, config_path, evaluation_split="val"):
        from nerfstudio.utils.eval_utils import eval_setup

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

    def camera(self, index, split="train"):
        dataset = self.manager.train_dataset if split == "train" else self.manager.eval_dataset
        return dataset.cameras[index:index+1].to(self.device)

    def batch(self, index, split="train"):
        cached = self.manager.cached_train if split == "train" else self.manager.cached_eval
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


def camera_calibration(camera):
    intrinsics = np.array([float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy)])
    return intrinsics, camera.camera_to_worlds[0].detach().cpu().numpy()


def pixel_project(points, intrinsics, pose):
    """OpenCV array coordinates, accounting for gsplat's j+0.5 pixel centers."""
    fx, fy, cx, cy = intrinsics
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = -local[..., 2]
    safe = np.maximum(depth, 1e-8)
    pixels = np.stack([fx * local[..., 0] / safe + cx - .5,
                       -fy * local[..., 1] / safe + cy - .5], -1)
    return pixels, depth


def crop_camera(camera, pixels, *, padding):
    width, height = int(camera.width), int(camera.height)
    lo = np.floor(pixels.min(0)-padding).astype(int).clip(0, [width-1, height-1])
    hi = np.ceil(pixels.max(0)+padding+1).astype(int).clip(1, [width, height])
    x0, y0 = lo.tolist()
    x1, y1 = hi.tolist()
    if x1-x0 < 2 or y1-y0 < 2:
        return None
    camera.cx = camera.cx-x0
    camera.cy = camera.cy-y0
    camera.width = torch.full_like(camera.width, x1-x0)
    camera.height = torch.full_like(camera.height, y1-y0)
    return x0, y0, x1, y1
