"""Fit donor texture through the receiver's existing Gaussian footprints."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from gamesplat.ns.texture_prior import crop_camera
from gamesplat.shared_template import SH_C0


class ReceiverColors(torch.nn.Module):
    def __init__(self, original, ids):
        super().__init__()
        self.original = original
        self.ids = torch.as_tensor(ids, device=original["means"].device)
        self.delta = torch.nn.Parameter(torch.zeros_like(original["features_dc"][self.ids]))

    def __getitem__(self, name):
        original = self.original[name]
        return original.index_add(0, self.ids, self.delta/SH_C0) if name == "features_dc" else original

    def items(self):
        return ((name, self[name]) for name in self.original)

    def materialize(self):
        return {name: value.detach() for name, value in self.items()}


def projected_training_target(data, observations, candidate, band):
    """A zoomed training camera samples the receiver chart at donor resolution."""
    m = candidate["metadata"]
    n = candidate["target"].shape[0]
    j = m["donor_view"], m["pair"], m["donor_side"]
    donor_mask = cv2.resize(observations["visible"][j].astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST)
    donor_mask = cv2.warpAffine(donor_mask, np.asarray(m["alignment"], dtype=np.float32), (n, n),
                                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    verified = (donor_mask.astype(bool) & candidate["canonical_support"]
                & candidate.get("transfer_support", candidate["canonical_support"]))
    window = np.outer(np.hanning(n), np.hanning(n))
    energy = window**2
    matrices = candidate.get("receiver_matrices")
    resolution = (np.linalg.svd(matrices, compute_uv=False)[:, -1] if matrices is not None else None)
    view = m["receiver_view"]
    alternatives = sorted((i for i in candidate.get("views", ()) if i != view),
                          key=lambda i: -resolution[i] if resolution is not None else 0.)
    for index in [view, *alternatives]:
        i = index, m["pair"], m["receiving_side"]
        mask = cv2.resize(observations["visible"][i].astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST)
        support = mask.astype(bool) & verified
        # The loss already ignores the chart boundary through its squared window.
        # Count the energy in the same samples the loss will actually use.
        if support.sum() < 128 or (support.mean() < .4 and energy[support].sum() < .4*energy.sum()):
            continue
        scale = resolution[index] if resolution is not None else m["receiver_resolution"]
        zoom = np.clip(m["donor_resolution"]/max(scale, 1e-8), 1., 3.)
        crop = crop_camera(data, index, candidate["world"], scale=float(zoom), padding=8)
        if crop is not None:
            camera, grid, _ = crop
            break
    else:
        return None
    weight = torch.as_tensor(window*support, device=data.device, dtype=torch.float32)[..., None]
    target = torch.as_tensor(candidate["target"], device=data.device)
    frequency_weight = torch.as_tensor(band, device=data.device)[..., None]
    target_spectrum = torch.fft.fft2((target*weight).contiguous(), dim=(0, 1), norm="ortho")
    return camera, grid, weight, frequency_weight, target_spectrum


def color_fit(data, original, ids, batches, donor_target, strength, iterations, seed):
    """Keep camera, geometry, opacity and view-dependent terms fixed during fitting."""
    model = data.model
    old_parameters = model.gauss_params
    colors = ReceiverColors(original, ids)
    optimizer = torch.optim.Adam(colors.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    try:
        model.gauss_params = colors
        for step in range(iterations):
            if step % len(batches) == 0:
                order = rng.permutation(len(batches))
            batch = batches[order[step % len(batches)]]
            optimizer.zero_grad(set_to_none=True)
            prediction = model.get_outputs(batch["camera"])["rgb"]
            mse = ((prediction-batch["image"]).square()*batch["valid"]).sum() / (3*batch["roi"].sum())
            loss = mse + .03*colors.delta.square().mean()
            if donor_target is not None and strength > 0:
                camera, grid, weight, frequency_weight, target = donor_target
                zoomed = model.get_outputs(camera)["rgb"].permute(2, 0, 1)[None]
                chart = F.grid_sample(zoomed, grid, align_corners=False)[0].permute(1, 2, 0)
                spectrum = torch.fft.fft2((chart*weight).contiguous(), dim=(0, 1), norm="ortho")
                loss = loss + strength*((spectrum-target).abs().square()*frequency_weight).sum() / (3*weight.square().sum())
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                colors.delta.clamp_(-.06, .06)
            optimizer.param_groups[0]["lr"] = .001*(1-.9*(step+1)/iterations)
        return colors.materialize()
    finally:
        model.gauss_params = old_parameters


@torch.no_grad()
def crop_score(data, values, batches, *, receiver_region=False):
    old_parameters = data.model.gauss_params
    try:
        data.model.gauss_params = torch.nn.ParameterDict({
            name: torch.nn.Parameter(value, requires_grad=False) for name, value in values.items()
        })
        error, count = 0., 0.
        for batch in batches:
            rgb = data.model.get_outputs(batch["camera"])["rgb"]
            mask = batch["roi"] if receiver_region else batch["valid"]
            error += float(((rgb-batch["image"]).square()*mask).sum())
            count += 3*float(batch["roi"].sum())
        return error/count
    finally:
        data.model.gauss_params = old_parameters


def bake_color_delta(original, assisted, receiver_only, gain=1.):
    correction = gain*(assisted["features_dc"]-receiver_only["features_dc"])
    correction = correction.clamp(-.12/SH_C0, .12/SH_C0)
    return {**original, "features_dc": original["features_dc"]+correction}


def screen_projected_colors(data, original, candidate, group, observations, batches, bands, seed, *, delta=False):
    receiver_batches = [batch for batch in batches if batch["instance"] == 1]
    if len(receiver_batches) < 6:
        return None
    # Reserve contiguous groups of nearby training frames for each fold.
    folds = [[], []]
    for index, batch in enumerate(receiver_batches):
        folds[index//2 % 2].append(batch)
    target = projected_training_target(data, observations, candidate,
                                       np.maximum(bands["sampling"], bands["reconstruction"]))
    if target is None:
        return None
    strengths = (0., .08, .3)
    scores = dict.fromkeys(strengths, 0.)
    delta_scores = dict.fromkeys(((strength, gain) for strength in strengths[1:] for gain in (.5, 1.)), 0.)
    baseline, roi_baseline = 0., 0.
    for probe, fit in (folds, folds[::-1]):
        baseline += crop_score(data, original, probe)/2
        bakes = {}
        for strength in strengths:
            values = color_fit(data, original, group["receiver_indices"], fit, target, strength, 90, seed)
            bakes[strength] = values
            scores[strength] += crop_score(data, values, probe)/2
        if delta:
            roi_baseline += crop_score(data, original, probe, receiver_region=True)/2
            for strength, gain in delta_scores:
                baked = bake_color_delta(original, bakes[strength], bakes[0.], gain)
                delta_scores[strength, gain] += crop_score(data, baked, probe, receiver_region=True)/2
    delta_metrics = {}
    if delta:
        strength, gain = min(delta_scores, key=delta_scores.__getitem__)
        delta_metrics = {"delta_roi_baseline_cross_view_mse": roi_baseline,
                         "delta_roi_cross_view_mse": delta_scores[strength, gain], "delta_gain": gain}
    else:
        strength = min(strengths[1:], key=scores.__getitem__)
    return target, strength, {"baseline_cross_view_mse": baseline, "control_cross_view_mse": scores[0.],
                              "donor_cross_view_mse": scores[strength], "donor_strength": strength,
                              "receiver_crops": len(receiver_batches), **delta_metrics}
