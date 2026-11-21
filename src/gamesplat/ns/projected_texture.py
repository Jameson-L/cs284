"""Fit donor texture through the receiver's existing Gaussian footprints."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from gamesplat.ns.donor_layout import patch_frame
from gamesplat.ns.texture_prior import crop_camera
from gamesplat.shared_template import SH_C0, rotation_quaternion
from gamesplat.texture_diagnostic import chart_blend_probes, common_guide_support, native_chart_guides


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


def screen_native_guides(observations, candidate, batches, texture_model):
    if texture_model == "borrowed_lattice":
        shared_guides, coverage = native_chart_guides(observations, candidate, guide_lattice="donor")
        receiver_guides, receiver_coverage = native_chart_guides(observations, candidate, guide_lattice="receiver")
        shared_guides, receiver_guides = common_guide_support(shared_guides, receiver_guides)
        coverage["receiver_lattice"] = receiver_coverage.get("texel_lattice")
    else:
        shared_guides, coverage = native_chart_guides(observations, candidate)
        receiver_guides = shared_guides
    selected, metrics = {}, {**coverage, "texture_model": texture_model}
    for mode, samples in (("receiver", receiver_guides), ("shared", shared_guides)):
        views = [(batch, samples[batch["index"]]) for batch in batches
                 if batch["instance"] == 1 and batch["index"] in samples]
        score = chart_blend_probes({batch["index"]: guide for batch, guide in views})
        if score is None:
            return None
        control = "shared" if texture_model == "borrowed_lattice" else mode
        metrics[mode] = score[control]
        if mode == "receiver":
            metrics["raw_receiver_error_reduction"] = score["receiver"]["error_reduction"]
        selected[mode] = views
    return selected, {**metrics, "receiver_crops": len(selected["receiver"])}


def surface_bake_basis(original, world, ids, selected, poses):
    """Add a thin, receiver-local layer with finer footprints than the original fit."""
    origin, u, v, normal, frame = patch_frame(world)
    supports = np.asarray([guide["support"] for _, guide in selected])
    coverage = supports.sum(0)
    stable = coverage >= max(2, len(supports)//3)
    y, x = np.nonzero(stable[1::2, 1::2])
    y, x = 2*y+1, 2*x+1
    if len(y) < 32:
        return None
    camera_origins = np.asarray([poses[batch["index"], :3, 3] for batch, _ in selected])
    sides = (camera_origins-world.mean((0, 1)))@normal
    if np.any(sides > 0) and np.any(sides < 0):
        return None
    facing = normal*np.sign(np.median(sides))
    local_depths = (original["means"][ids].cpu().numpy()-origin)@facing
    # Put the fine layer just in front of most of the owned receiver support.
    # It will still be occluded by closer scene geometry in the normal renderer.
    spacing = 2*np.array([np.linalg.norm(u), np.linalg.norm(v)])/(np.asarray(coverage.shape[::-1])-1)
    depth = np.quantile(local_depths, .8)+.1*spacing.min()
    uv = np.c_[x, y]/(np.asarray(coverage.shape[::-1])-1)
    positions = origin+uv[:, :1]*u+uv[:, 1:]*v+depth*facing
    rgb = sum(guide["baseline"][y, x]*guide["support"][y, x, None] for _, guide in selected)
    rgb /= coverage[y, x, None]
    tensor = original["means"].new_tensor
    quat = rotation_quaternion(tensor(cv2.Rodrigues(frame)[0].ravel()))
    scales = np.r_[.42*spacing, .04*spacing.min()]
    additions = {
        "means": tensor(positions),
        "scales": tensor(np.log(scales)).expand(len(y), -1),
        "quats": quat.expand(len(y), -1),
        "opacities": tensor(-1.05).expand(len(y), 1),
        "features_dc": tensor((rgb-.5)/SH_C0),
        "features_rest": original["features_rest"].new_zeros((len(y), *original["features_rest"].shape[1:])),
    }
    values = {key: torch.cat([value, additions[key]]) for key, value in original.items()}
    extra_ids = list(range(len(original["means"]), len(values["means"])))
    return values, [*ids, *extra_ids]


def guide_footprint(guide, locations, valid):
    """Protect pixels outside projected guide support, including inside the ROI."""
    height, width = valid.shape[:2]
    if "pixels" in guide:
        mask = torch.zeros_like(valid)
        mask[locations] = 1
        return mask
    projected = (locations[0].cpu().numpy()+1)*np.array([width, height])/2-.5
    h, w = guide["support"].shape
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    target = projected[[0, 0, -1, -1], [0, -1, -1, 0]].astype(np.float32)
    warp = cv2.getPerspectiveTransform(corners, target)
    mask = cv2.warpPerspective(guide["support"].astype(np.float32), warp, (width, height))
    mask = cv2.dilate((mask > .25).astype(np.uint8), np.ones((3, 3), np.uint8))
    return valid.new_tensor(mask[..., None])


def fit_native_guides(data, original, ids, selected, weights, iterations, seed, *, basis=None):
    """Fit a predicted residual at each native camera's sampling footprint."""
    model = data.model
    old_parameters = model.gauss_params
    colors = ReceiverColors(*(basis if basis is not None else (original, ids)))
    limit = colors.delta.new_full((len(colors.ids), 1), .06)
    limit[colors.ids >= len(original["means"])] = .32
    lr = .003 if basis is not None else .0015
    optimizer = torch.optim.Adam(colors.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    batches = []

    def read_samples(rgb, locations):
        if isinstance(locations, tuple):
            return rgb[locations]
        return F.grid_sample(rgb.permute(2, 0, 1)[None], locations, align_corners=False)[0].permute(1, 2, 0)

    with torch.no_grad():
        for batch, guide in selected:
            locations = guide.get("pixels", batch["chart_grid"])
            baseline = model.get_outputs(batch["camera"])["rgb"]
            samples = read_samples(baseline, locations)
            delta = sum(weight*guide["derivatives"][name] for weight, name in
                        zip(weights, ("receiver_photo", "masked_registration")))
            target = samples+torch.as_tensor(delta, device=data.device, dtype=samples.dtype)
            support = (torch.as_tensor(guide["support"][..., None], device=data.device, dtype=samples.dtype)
                       if "support" in guide else torch.ones_like(samples[..., :1]))
            footprint = guide_footprint(guide, locations, batch["valid"])
            outside = batch["valid"]*(1-footprint)
            footprint_size = (batch["valid"]*footprint).sum().clamp_min(1.)
            truth = read_samples(batch["image"], locations)
            batches.append((batch["camera"], locations, baseline, target, support, outside, footprint_size, truth))
    try:
        model.gauss_params = colors
        for step in range(iterations):
            if step % len(batches) == 0:
                order = rng.permutation(len(batches))
            camera, locations, baseline, target, support, outside, count, _ = batches[order[step % len(batches)]]
            optimizer.zero_grad(set_to_none=True)
            rgb = model.get_outputs(camera)["rgb"]
            samples = read_samples(rgb, locations)
            error = ((samples-target).square()*support).sum() / (3*support.sum())
            spill = ((rgb-baseline).square()*outside).sum() / (3*count)
            loss = error + .5*spill + .01*colors.delta.square().mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                colors.delta.clamp_(-limit, limit)
            optimizer.param_groups[0]["lr"] = lr*(1-.9*(step+1)/iterations)
        with torch.no_grad():
            errors = colors.delta.new_zeros(4)
            for camera, locations, baseline, target, support, _, _, truth in batches:
                before = read_samples(baseline, locations)
                after = read_samples(model.get_outputs(camera)["rgb"], locations)
                errors += torch.stack([((rgb-reference).square()*support).sum()
                                       for rgb, reference in ((before, target), (after, target),
                                                              (before, truth), (after, truth))])
        before, after, photo_before, photo_after = errors.tolist()
        return colors.materialize(), {
            "guide_error_reduction": 1-after/max(before, 1e-12),
            "training_chart_error_reduction": 1-photo_after/max(photo_before, 1e-12),
            "added_splats": len(colors.original["means"])-len(original["means"]),
        }
    finally:
        model.gauss_params = old_parameters
