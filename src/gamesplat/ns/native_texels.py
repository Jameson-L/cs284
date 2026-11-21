"""Recover a repeated material palette from native pixel footprints."""

import cv2
import numpy as np
import torch

from gamesplat.ns.donor_layout import patch_frame
from gamesplat.texel_texture import texel_axis
from gamesplat.texture_diagnostic import blend_probes
from gamesplat.texture_prior import masked_blur, pixel_intersect


def pixel_texels(world, pixels, intrinsics, pose, lattice, shift):
    """Map a supersampled sensor-pixel box to canonical material texels."""
    center, u, v, normal, _ = patch_frame(world)
    size = np.asarray(world.shape[:2][::-1])-1
    subpixel = (np.arange(4)+.5)/4-.5
    dx, dy = np.meshgrid(subpixel, subpixel)
    locations = pixels[:, None, :]+np.stack((dx.ravel(), dy.ravel()), -1)
    points, _ = pixel_intersect(locations, intrinsics, pose, {"center": center, "normal": normal})
    chart = ((points-center)@np.linalg.pinv(np.stack((u, v), -1)).T)*size
    pitch, phase = lattice
    dimensions = np.ceil((size+2)/pitch).astype(int)+4
    inside = np.isfinite(chart).all((1, 2)) & ((chart >= 5) & (chart <= size-5)).all((1, 2))
    label = np.floor((chart[inside]+shift-phase)/pitch).astype(int)+2
    available = ((label >= 0) & (label < dimensions)).all((1, 2))
    inside[inside] = available
    label = label[available]
    return label[..., 1]*dimensions[0]+label[..., 0], inside, int(dimensions.prod())


def native_samples(observations, candidate, batch, lattice):
    m = candidate["metadata"]
    receiving = batch["instance"] == 1
    world = candidate["world" if receiving else "donor_world"]
    shift = np.asarray(m["alignment"])[:, 2] if receiving else np.zeros(2)
    index = batch["index"]
    x0, y0, _, _ = batch["bounds"]
    roi = batch["roi"][..., 0].detach().cpu().numpy() > 0
    y, x = np.nonzero(roi)
    bins, inside, count = pixel_texels(world, np.c_[x+x0, y+y0], observations["intrinsics"][index],
                                       observations["poses"][index], lattice, shift)
    if inside.sum() < 64:
        return None
    y, x = y[inside], x[inside]
    baseline = batch["baseline_rgb"]
    sigma = np.clip(.12*np.sqrt(roi.sum()), 2, 24)
    light = masked_blur(baseline.cpu().numpy(), roi, float(sigma))[y, x]
    light = baseline.new_tensor(light.clip(.04, 1.)/.35)
    addresses = torch.as_tensor(bins, device=baseline.device)
    weights = baseline.new_full(addresses.shape, 1/addresses.shape[1])
    design = baseline.new_zeros((len(y), count)).scatter_add_(1, addresses, weights)
    target = batch["image"][y, x]
    gram = design.T@design
    vector = design.T@(target/light)
    return {"batch": batch, "pixels": (y, x), "baseline": baseline[y, x], "true": target,
            "light": light, "entries": addresses, "gram": gram, "vector": vector}


def solve_palette(samples):
    gram = torch.stack([row["gram"] for row in samples]).sum(0)
    vector = torch.stack([row["vector"] for row in samples]).sum(0)
    gram.diagonal().add_(.2)
    return torch.linalg.solve(gram, vector+.2*.35).clamp(0., 1.)


@torch.no_grad()
def screen_native_texels(observations, candidate, batches):
    """Measure the value of donor colors with a common, pixel-integrated lattice."""
    m = candidate["metadata"]
    shape = candidate["world"].shape[:2]
    location = m["donor_view"], m["pair"], m["donor_side"]
    size = shape[::-1]
    rgb = cv2.resize(observations["images"][location], size)
    mask = cv2.resize(observations["visible"][location].astype(np.uint8), size,
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    axes = [texel_axis(rgb, mask, axis) for axis in (1, 0)]
    if any(axis is None for axis in axes):
        return None
    lattice = np.asarray(axes).T[:2]
    samples = [native_samples(observations, candidate, batch, lattice) for batch in batches]
    donor = [sample for sample in samples if sample is not None and sample["batch"]["instance"] == 0]
    receiver = [sample for sample in samples if sample is not None and sample["batch"]["instance"] == 1]
    if len(donor) < 2 or len(receiver) < 6:
        return None
    source_palette = solve_palette(donor)

    def guide(row, palette):
        return (palette[row["entries"]].mean(1)*row["light"]).clamp(0, 1)-row["baseline"]

    folds = [int(index//3 % 2) for index in range(len(receiver))]
    palettes = [solve_palette([row for row, fold in zip(receiver, folds) if fold != held]) for held in (0, 1)]
    probes = []
    for row, fold in zip(receiver, folds):
        residual = (row["true"]-row["baseline"]).flatten()
        corrections = torch.stack([guide(row, palette).flatten() for palette in (palettes[fold], source_palette)])
        probes.append((float(residual@residual), (corrections@corrections.T).cpu().numpy(),
                       (corrections@residual).cpu().numpy()))
    scores = blend_probes(probes)
    if scores is None:
        return None
    fitted = solve_palette(receiver)
    views = [(row["batch"], {"pixels": row["pixels"], "derivatives": {
        "receiver_photo": guide(row, fitted), "masked_registration": guide(row, source_palette),
    }}) for row in receiver]
    metrics = {**scores, "raw_receiver_error_reduction": scores["receiver"]["error_reduction"],
               "receiver_crops": len(receiver), "donor_crops": len(donor),
               "texture_model": "native_texels", "texel_lattice": {"pitch": lattice[0].tolist(),
                                                                      "phase": lattice[1].tolist()}}
    return {"shared": views, "receiver": views}, metrics
