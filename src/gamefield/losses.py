"""Mask-safe image losses, independent of Nerfstudio (torch is an optional local dep).

Every spatial term requires its entire footprint to be valid. Invalid RGB values
therefore cannot create silhouette/SSIM gradients at a HUD boundary.
"""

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
        # Area downsampling rejects pixels touched by even a fraction of the HUD.
        mask = F.interpolate(mask.permute(2, 0, 1)[None], size=prediction.shape[:2], mode="area")[
            0
        ].permute(1, 2, 0)
    return (mask >= 1 - 1e-6).to(prediction)


def erode_mask(mask: torch.Tensor, kernel: int) -> torch.Tensor:
    x = mask.permute(2, 0, 1)[None]
    # Image boundary also lacks a complete neighborhood.
    x = F.pad(x, [kernel // 2] * 4, value=0)
    return (-F.max_pool2d(-x, kernel, stride=1))[0].permute(1, 2, 0)


def image_gradients(image: torch.Tensor) -> torch.Tensor:
    channels = image.shape[-1]
    kernel = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    kernels = torch.stack([kernel, kernel.T])[:, None].repeat(channels, 1, 1, 1)
    result = F.conv2d(image.permute(2, 0, 1)[None], kernels, padding=1, groups=channels)
    return result[0].permute(1, 2, 0)


def masked_ssim(pred, target, mask, window: int = 11):
    """Uniform-window SSIM, only over fully valid windows; returns score + support."""

    def average(x):
        return F.avg_pool2d(x, window, stride=1, padding=window // 2)

    x, y = [im.permute(2, 0, 1)[None] for im in (pred, target)]
    ux, uy = average(x), average(y)
    vx, vy = (average(x * x) - ux * ux).clamp_min(0), (average(y * y) - uy * uy).clamp_min(0)
    cov = average(x * y) - ux * uy
    score = (
        (2 * ux * uy + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((ux * ux + uy * uy + 0.01**2) * (vx + vy + 0.03**2))
    )
    support = erode_mask(mask, window)
    return masked_mean(score[0].permute(1, 2, 0), support), support


def cel_losses(
    pred,
    target,
    mask,
    *,
    edge_weight=0.15,
    flat_weight=0.02,
    edge_boost=2.0,
    flat_threshold=0.025,
    ssim_weight=0.2,
):
    mask = valid_mask(mask, pred)
    if not bool(mask.any()):
        raise ValueError("Training image has no valid pixels at the current resolution")
    pg, tg = image_gradients(pred), image_gradients(target)
    interior = erode_mask(mask, 3)
    magnitude = tg.detach().abs().amax(dim=-1, keepdim=True)
    rgb_weights = mask * (1 + edge_boost * magnitude.clamp(0, 1) * interior)
    l1 = masked_mean((pred - target).abs(), rgb_weights)
    ssim, support = masked_ssim(pred, target, mask)
    # Tiny/unusually masked images may have no full 11x11 window.
    structural = (1 - ssim) * (support.sum() > 0).to(pred)
    return {
        "rgb_loss": (1 - ssim_weight) * l1 + ssim_weight * structural,
        "edge_loss": edge_weight * masked_mean((pg - tg).abs(), interior),
        "flat_loss": flat_weight * masked_mean(pg.abs(), interior * (magnitude < flat_threshold)),
    }


@torch.no_grad()
def image_metrics(pred, target, mask):
    mask = valid_mask(mask, pred)
    if not bool(mask.any()):
        raise ValueError("Cannot evaluate a fully masked image")
    mse = masked_mean((pred - target).square(), mask)
    ssim, support = masked_ssim(pred, target, mask)
    interior = erode_mask(mask, 3)
    return {
        "masked_psnr": -10 * torch.log10(mse.clamp_min(1e-10)),
        "masked_l1": masked_mean((pred - target).abs(), mask),
        "masked_ssim": ssim,
        "ssim_valid_fraction": support.mean(),
        "masked_edge_l1": masked_mean(
            (image_gradients(pred) - image_gradients(target)).abs(), interior
        ),
        "valid_fraction": mask.mean(),
    }
