"""Fit a shared Gaussian template and its independent-patch control."""

import hashlib
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .transform import (
    HarmonicRotation,
    quaternion_matrix,
    quaternion_product,
    rotation_quaternion,
    transform_gaussians,
)

SH_SHARED_WEIGHT = .8
OFFSET_L1_WEIGHT = .0005
DSSIM_WEIGHT = .2
GEOMETRY = ("means", "scales", "quats", "opacities")


def _bounded_geometry(name, base, delta, radius):
    change = delta.tanh()
    if name == "means":
        return base + .5 * radius * change
    if name == "scales":
        return base + math.log(1.5) * change
    if name == "quats":
        return quaternion_product(rotation_quaternion(math.pi / 12 * change), base)
    return base + 4 * change


class RepeatTemplate(torch.nn.Module):
    """Materialize two world-space instances of a donor-coordinate template."""

    def __init__(self, template, rotation, translation, scale):
        super().__init__()
        tensor = template["means"].new_tensor
        self.template = template
        self.base_rotation = rotation_quaternion(tensor(cv2.Rodrigues(rotation)[0].ravel()))
        self.center = template["means"].mean(0)
        self.receiver_center = scale * (self.center @ tensor(rotation).T) + tensor(translation)
        self.scale = scale
        self.pose_rotation = torch.nn.Parameter(tensor([0., 0., 0.]))
        self.pose_translation = torch.nn.Parameter(tensor([0., 0., 0.]))
        self.radius = template["scales"].exp().amax(-1)[:, None]
        self.delta = torch.nn.ParameterDict({
            key: torch.nn.Parameter(torch.zeros_like(value))
            for key, value in template.items() if key not in {"features_rest", "quats"}
        })
        self.delta["quats"] = torch.nn.Parameter(torch.zeros_like(template["means"]))
        self.harmonics = torch.nn.Parameter(torch.zeros_like(template["features_rest"]))
        self.dc_offsets = torch.nn.Parameter(torch.zeros_like(template["features_dc"].expand(2, -1, -1)))
        self.sh_offsets = torch.nn.Parameter(torch.zeros_like(template["features_rest"].expand(2, -1, -1, -1)))
        self.rotate_harmonics = HarmonicRotation(
            torch.cat((template["features_dc"][:, None], template["features_rest"]), dim=1)
        )

    def receiver_rotation(self):
        return quaternion_product(rotation_quaternion(self.pose_rotation), self.base_rotation)

    def __getitem__(self, name):
        base = self.template[name]
        if name in ("features_dc", "features_rest"):
            delta = self.delta["features_dc"] if name == "features_dc" else self.harmonics
            offsets = self.dc_offsets if name == "features_dc" else self.sh_offsets
            shared = base + delta
            copies = SH_SHARED_WEIGHT * shared + (1 - SH_SHARED_WEIGHT) * offsets
            donor, receiver = copies.unbind(0)
            if name == "features_rest":
                # The degree-zero band is rotation invariant.
                coefficients = torch.cat((torch.zeros_like(self.template["features_dc"][:, None]), receiver), dim=1)
                receiver = self.rotate_harmonics(coefficients, quaternion_matrix(self.receiver_rotation()))[:, 1:]
        else:
            donor = _bounded_geometry(name, base, self.delta[name], self.radius)
            if name == "means":
                rotation = quaternion_matrix(self.receiver_rotation())
                receiver = self.scale * ((donor - self.center) @ rotation.T) + self.receiver_center + self.pose_translation
            elif name == "scales":
                receiver = donor + math.log(self.scale)
            elif name == "quats":
                receiver = quaternion_product(self.receiver_rotation(), donor)
            else:
                receiver = donor
        return torch.cat((donor, receiver))


class Patch(torch.nn.Module):
    """Independent splats with the same local fitting bounds as the template."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.radius = original["scales"].exp().amax(-1)[:, None]
        self.delta = torch.nn.ParameterDict({
            name: torch.nn.Parameter(torch.zeros_like(value))
            for name, value in original.items() if name != "quats"
        })
        self.delta["quats"] = torch.nn.Parameter(torch.zeros_like(original["means"]))

    def __getitem__(self, name):
        base, delta = self.original[name], self.delta[name]
        if name in GEOMETRY:
            return _bounded_geometry(name, base, delta, self.radius)
        return base + delta


class PatchScene(torch.nn.Module):
    """Render all independently selected regions against one copy of the background."""

    def __init__(self, background, patches):
        super().__init__()
        self.background = background
        self.patches = torch.nn.ModuleList(patches)

    def __getitem__(self, name):
        return torch.cat((self.background[name], *(patch[name] for patch in self.patches)))


def _patch_groups(deltas, dc, harmonics):
    return [
        {"params": [delta[key] for delta in deltas for key in GEOMETRY], "lr": .003},
        {"params": dc, "lr": .002},
        {"params": harmonics, "lr": .0002},
    ]


def fit_union(data, original, pairs, cfg):
    """Fit paired templates and the independent control on one full-image schedule."""
    retained = np.ones(len(original["means"]), dtype=bool)
    all_ids = np.concatenate([pair[side + "_ids"] for pair in pairs for side in ("donor", "receiver")])
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Each Gaussian can belong to at most one instance")
    retained[all_ids] = False
    background = {key: value[retained] for key, value in original.items()}
    templates = []
    patches = []
    for pair in pairs:
        candidate = pair["candidate"]
        rotation = np.asarray(candidate["rotation"])
        translation = np.asarray(candidate["translation"])
        scale = candidate["scale"]
        donor = {key: value[pair["donor_ids"]] for key, value in original.items()}
        receiver = {key: value[pair["receiver_ids"]] for key, value in original.items()}
        canonical = transform_gaussians(receiver, rotation.T, -(translation @ rotation) / scale, 1 / scale)
        template = {key: torch.cat((value, canonical[key])) for key, value in donor.items()}
        templates.append(RepeatTemplate(template, rotation, translation, scale))
        patches.extend((Patch(donor), Patch(receiver)))

    rng = np.random.default_rng(cfg.seed)
    iterations = cfg.iterations
    training_images = len(data.manager.train_dataset)
    epochs = (iterations + training_images - 1) // training_images
    schedule = np.concatenate([rng.permutation(training_images) for _ in range(epochs)])[:iterations]
    shared = PatchScene(background, templates)
    groups = _patch_groups(
        [template.delta for template in templates],
        [param for template in templates for param in (template.delta["features_dc"], template.dc_offsets)],
        [param for template in templates for param in (template.harmonics, template.sh_offsets)],
    )
    pose = [param for template in templates for param in (template.pose_rotation, template.pose_translation)]
    groups.append({"params": pose, "lr": .001})
    fitted = _fit_images(
        data, shared, torch.optim.Adam(groups), schedule, original,
        label="union", dc_offsets=[template.dc_offsets for template in templates],
    )
    protocol = {
        "seed": cfg.seed, "additional_steps": iterations, "training_images": training_images,
        "schedule_sha256": hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest(),
        "frozen_gaussians": int(retained.sum()),
    }
    details = {
        **protocol,
        "exported_gaussians": len(fitted["means"]),
        "shared_sh_weight": SH_SHARED_WEIGHT,
        "offset_l1_weight": OFFSET_L1_WEIGHT,
        "pairs": [
            {
                "candidate_index": pair["candidate"]["candidate_index"],
                "splats_per_instance": len(template.template["means"]),
                "pose_rotation_delta_degrees": math.degrees(float(template.pose_rotation.detach().norm())),
                "pose_translation_delta": template.pose_translation.detach().cpu().tolist(),
            }
            for pair, template in zip(pairs, templates, strict=True)
        ],
    }
    independent = PatchScene(background, patches)
    deltas = [patch.delta for patch in patches]
    groups = _patch_groups(deltas, [delta["features_dc"] for delta in deltas],
                           [delta["features_rest"] for delta in deltas])
    control = _fit_images(
        data, independent, torch.optim.Adam(groups), schedule, original, label="union control",
    )
    control_details = {
        **protocol,
        "exported_gaussians": len(control["means"]),
    }
    for result in (fitted, control):
        for key, base in background.items():
            if not torch.equal(result[key][:len(base)], base):
                raise RuntimeError(f"Fitting changed the frozen {key} rows")
    return fitted, details, control, control_details


def _image_loss(prediction, target):
    """Match the upstream RGB loss, including its zero-padded SSIM window."""
    l1 = (prediction - target).abs().mean()
    prediction = prediction.movedim(-1, 0)
    target = target.movedim(-1, 0)
    channels = target.shape[0]
    radius = 5
    coordinates = torch.arange(-radius, radius + 1, device=prediction.device, dtype=torch.float32)
    weights = torch.exp(-coordinates.square() / (2 * 1.5**2))
    weights = weights / weights.sum()
    window = torch.outer(weights, weights).to(prediction).expand(channels, 1, -1, -1).contiguous()

    def smooth(image):
        return F.conv2d(image, window, padding=radius, groups=channels)

    prediction_mean = smooth(prediction)
    target_mean = smooth(target)
    prediction_variance = smooth(prediction.square()) - prediction_mean.square()
    target_variance = smooth(target.square()) - target_mean.square()
    mean_product = prediction_mean * target_mean
    covariance = smooth(prediction * target) - mean_product
    c1, c2 = .01**2, .03**2
    luminance = (2 * mean_product + c1) / (prediction_mean.square() + target_mean.square() + c1)
    contrast = (2 * covariance + c2) / (prediction_variance + target_variance + c2)
    return (1 - DSSIM_WEIGHT) * l1 + DSSIM_WEIGHT * (1 - (luminance * contrast).mean())


def _fit_images(data, scene, optimizer, schedule, original, *, label, dc_offsets=()):
    model = data.model
    old = model.gauss_params
    rates = [group["lr"] for group in optimizer.param_groups]
    iterations = len(schedule)
    try:
        model.gauss_params = scene
        for step, index in enumerate(schedule):
            index = int(index)
            decay = 1 - .9 * step / iterations
            for group, rate in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = rate * decay
            optimizer.zero_grad(set_to_none=True)
            target, _ = data.batch(index)
            prediction = model.get_outputs(data.camera(index))["rgb"]
            loss = _image_loss(prediction, target)
            if dc_offsets:
                loss = loss + OFFSET_L1_WEIGHT * torch.stack(
                    [offsets.abs().mean() for offsets in dc_offsets]
                ).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {label} objective")
            loss.backward()
            optimizer.step()
            if (step + 1) % 500 == 0:
                print(f"{label} step {step + 1}/{iterations}: loss {loss.item():.6g}", flush=True)
        with torch.no_grad():
            return {name: scene[name] for name in original}
    finally:
        model.gauss_params = old
