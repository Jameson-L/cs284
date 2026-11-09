from dataclasses import dataclass, field

import torch
from nerfstudio.models.splatfacto import SplatfactoModel, SplatfactoModelConfig

from gamefield.losses import cel_losses, image_metrics, valid_mask


@dataclass
class GameSplatModelConfig(SplatfactoModelConfig):
    _target: type = field(default_factory=lambda: GameSplatModel)
    edge_weight: float = 0.15
    flat_weight: float = 0.02
    edge_boost: float = 2.0
    flat_threshold: float = 0.025
    use_bilateral_grid: bool = False
    use_scale_regularization: bool = False


class GameSplatModel(SplatfactoModel):
    config: GameSplatModelConfig

    def _targets(self, outputs, batch):
        target = self.composite_with_background(
            self.get_gt_img(batch["image"]), outputs["background"]
        )
        # Use exactly the same stride/cropping as get_gt_img, including odd image sizes.
        mask = batch.get("mask")
        if mask is not None:
            mask = self._downscale_if_required(mask.float())
        mask = valid_mask(mask, outputs["rgb"])
        return target, mask

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        if self.config.use_bilateral_grid:
            raise ValueError(
                "GameField requires use_bilateral_grid=False for controlled comparisons"
            )
        target, mask = self._targets(outputs, batch)
        losses = cel_losses(
            outputs["rgb"],
            target,
            mask,
            edge_weight=self.config.edge_weight,
            flat_weight=self.config.flat_weight,
            edge_boost=self.config.edge_boost,
            flat_threshold=self.config.flat_threshold,
            ssim_weight=self.config.ssim_lambda,
        )
        if self.config.use_scale_regularization and self.step % 10 == 0:
            scale = self.scales.exp()
            ratio = scale.amax(dim=-1) / scale.amin(dim=-1).clamp_min(1e-10)
            losses["scale_reg"] = 0.1 * (ratio - self.config.max_gauss_ratio).clamp_min(0).mean()
        if self.training:
            self.camera_optimizer.get_loss_dict(losses)
        return losses

    def get_metrics_dict(self, outputs, batch):
        target, mask = self._targets(outputs, batch)
        metrics = image_metrics(outputs["rgb"], target, mask)
        metrics["gaussian_count"] = self.num_points
        self.camera_optimizer.get_metrics_dict(metrics)
        return metrics

    def get_image_metrics_and_images(self, outputs, batch):
        target, mask = self._targets(outputs, batch)
        pred = outputs["rgb"]
        metrics = {key: float(value) for key, value in image_metrics(pred, target, mask).items()}
        # Magenta identifies ignored pixels in side-by-side evaluation artifacts.
        ignored = pred.new_tensor([1.0, 0.0, 1.0])
        images = {
            "comparison": torch.cat(
                [target * mask + ignored * (1 - mask), pred * mask + ignored * (1 - mask)], dim=1
            ),
            "render": pred,
        }
        return metrics, images
