"""Footprint-selected appearance transfer between verified repeated patches."""

import numpy as np
import torch
import torch.nn.functional as F


def transfer_samples(image, pairs, valid=None, minimum_scale=1.15):
    """Build fixed donor samples; select the better resolved side automatically.

    Coordinates are normalized against the original image, so they can also
    sample a supersampled render from the same camera. Reject anisotropic cases
    where neither patch is better resolved in both surface directions.
    """
    h, w = image.shape[:2]
    result = []
    for pair in pairs:
        x, y, size, _ = pair["source_box"]
        H = np.asarray(pair["homography"], dtype=np.float32)
        center = np.float32([[[x + size / 2, y + size / 2],
                              [x + size / 2 + 1, y + size / 2],
                              [x + size / 2, y + size / 2 + 1]]])
        mapped = cv_transform(center, H)[0]
        jacobian = np.stack([mapped[1] - mapped[0], mapped[2] - mapped[0]], axis=1)
        singular = np.linalg.svd(jacobian, compute_uv=False)
        if singular.min() >= minimum_scale:
            reverse = True
            count = min(192, int(np.ceil(size * singular.min())))
        elif singular.max() <= 1 / minimum_scale:
            reverse = False
            count = size
        else:
            continue
        yy, xx = np.meshgrid(np.linspace(y, y + size - 1, count),
                             np.linspace(x, x + size - 1, count), indexing="ij")
        source = np.stack([xx, yy], axis=-1).astype(np.float32)
        destination = cv_transform(source.reshape(1, -1, 2), H).reshape(count, count, 2)
        if reverse:
            source, destination = destination, source
        grids = []
        for points in (source, destination):
            normalized = (points + 0.5) / np.array([w, h], np.float32) * 2 - 1
            grids.append(torch.as_tensor(normalized, device=image.device)[None])
        donor = sample_image(image, grids[0]).detach()
        receiver = sample_image(image, grids[1]).detach()
        # Fit only a constant RGB gain. It cannot freely absorb texture detail.
        gain = (receiver.mean((0, 1)) / donor.mean((0, 1)).clamp_min(0.03)).clamp(0.4, 2.5)
        expected = (donor * gain).clamp(0, 1)
        support = torch.ones_like(expected[..., :1])
        if valid is not None:
            for grid in grids:
                support *= (sample_image(valid.float(), grid) > 0.999).float()
        result.append({"grid": grids[1], "donor_grid": grids[0],
                       "expected": expected, "support": support,
                       "sampling_singular_values": singular.tolist(), "reverse": reverse})
    return result


def cv_transform(points, H):
    import cv2

    return cv2.perspectiveTransform(points, H)


def sample_image(image, grid):
    return F.grid_sample(image.permute(2, 0, 1)[None], grid.to(image),
                         mode="bilinear", padding_mode="zeros", align_corners=False)[
                             0].permute(1, 2, 0)


def repeat_transfer_loss(prediction, samples):
    if not samples:
        return prediction.sum() * 0
    losses = []
    for sample in samples:
        pred = sample_image(prediction, sample["grid"])
        support = sample["support"].to(pred)
        losses.append(((pred - sample["expected"].to(pred)).abs() * support).sum()
                      / (support.sum() * 3).clamp_min(1))
    return torch.stack(losses).mean()
