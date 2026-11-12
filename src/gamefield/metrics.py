"""Mask-safe image metrics used by texture refinement diagnostics."""

import torch
import torch.nn.functional as F


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(value).expand_as(value)
    return (value * weights).sum() / weights.sum().clamp_min(1)


def valid_mask(mask: torch.Tensor | None, prediction: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones_like(prediction[..., :1])
    if mask.ndim == 2:
        mask = mask[..., None]
    mask = mask.to(device=prediction.device, dtype=prediction.dtype)
    if mask.shape[:2] != prediction.shape[:2]:
        mask = F.interpolate(mask.permute(2, 0, 1)[None], size=prediction.shape[:2], mode="area")[0]
        mask = mask.permute(1, 2, 0)
    return (mask >= 1 - 1e-6).to(prediction)


def erode_mask(mask: torch.Tensor, kernel: int) -> torch.Tensor:
    x = mask.permute(2, 0, 1)[None]
    x = F.pad(x, [kernel // 2] * 4, value=0)
    return (-F.max_pool2d(-x, kernel, stride=1))[0].permute(1, 2, 0)


def masked_ssim(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, window: int = 11):
    def average(value):
        return F.avg_pool2d(value, window, stride=1, padding=window // 2)

    x, y = [image.permute(2, 0, 1)[None] for image in (pred, target)]
    ux, uy = average(x), average(y)
    vx, vy = (average(x * x) - ux * ux).clamp_min(0), (average(y * y) - uy * uy).clamp_min(0)
    cov = average(x * y) - ux * uy
    score = (2 * ux * uy + 0.01**2) * (2 * cov + 0.03**2)
    score /= (ux * ux + uy * uy + 0.01**2) * (vx + vy + 0.03**2)
    support = erode_mask(mask, window)
    return masked_mean(score[0].permute(1, 2, 0), support), support


@torch.no_grad()
def image_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> dict:
    mask = valid_mask(mask, pred)
    if not bool(mask.any()):
        raise ValueError("Cannot evaluate a fully masked image")
    mse = masked_mean((pred - target).square(), mask)
    ssim, support = masked_ssim(pred, target, mask)
    return {
        "masked_psnr": -10 * torch.log10(mse.clamp_min(1e-10)),
        "masked_l1": masked_mean((pred - target).abs(), mask),
        "masked_ssim": ssim,
        "ssim_valid_fraction": support.mean(),
        "valid_fraction": mask.mean(),
    }
