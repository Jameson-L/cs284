"""Fit a shared Gaussian template and its independent-patch control."""

import hashlib
import math

import cv2
import numpy as np
import torch

from gamesplat.ns.gaussian_transform import (
    HarmonicRotation,
    quaternion_matrix,
    quaternion_product,
    rotation_quaternion,
    transform_gaussians,
)

SH_SHARED_WEIGHT = .8
GEOMETRY = ("means", "scales", "quats", "opacities")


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
            # The shared coefficients start at base / lambda, with zero instance offsets.
            copies = base + SH_SHARED_WEIGHT * delta + (1 - SH_SHARED_WEIGHT) * offsets
            donor, receiver = copies.unbind(0)
            if name == "features_rest":
                # The degree-zero band is rotation invariant.
                coefficients = torch.cat((torch.zeros_like(self.template["features_dc"][:, None]), receiver), dim=1)
                receiver = self.rotate_harmonics(coefficients, quaternion_matrix(self.receiver_rotation()))[:, 1:]
        else:
            delta = self.delta[name]
            if name == "means":
                donor = base + .5 * self.radius * delta.tanh()
                rotation = quaternion_matrix(self.receiver_rotation())
                receiver = self.scale * ((donor - self.center) @ rotation.T) + self.receiver_center + self.pose_translation
            elif name == "scales":
                donor = base + math.log(1.5) * delta.tanh()
                receiver = donor + math.log(self.scale)
            elif name == "quats":
                donor = quaternion_product(rotation_quaternion(math.pi / 12 * delta.tanh()), base)
                receiver = quaternion_product(self.receiver_rotation(), donor)
            else:
                donor = receiver = base + 4 * delta.tanh()
        return torch.cat((donor, receiver))

    def regularization(self):
        geometry = sum(self.delta[key].tanh().square().mean() for key in GEOMETRY)
        appearance = self.delta["features_dc"].square().mean()
        offsets = self.dc_offsets.abs().mean()
        if self.harmonics.numel():
            appearance = appearance + .1 * self.harmonics.square().mean()
            offsets = offsets + self.sh_offsets.abs().mean()
        return 1e-4 * geometry + 1e-5 * (appearance + offsets)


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
        if name == "means":
            return base + .5 * self.radius * delta.tanh()
        if name == "scales":
            return base + math.log(1.5) * delta.tanh()
        if name == "quats":
            return quaternion_product(rotation_quaternion(math.pi / 12 * delta.tanh()), base)
        if name == "opacities":
            return base + 4 * delta.tanh()
        return base + delta

    def regularization(self):
        geometry = sum(self.delta[key].tanh().square().mean() for key in GEOMETRY)
        appearance = self.delta["features_dc"].square().mean()
        if self.delta["features_rest"].numel():
            appearance = appearance + .1 * self.delta["features_rest"].square().mean()
        return 1e-4 * geometry + 1e-5 * appearance


class PatchScene(torch.nn.Module):
    """Render all independently selected regions against one copy of the background."""

    def __init__(self, background, patches):
        super().__init__()
        self.background = background
        self.patches = torch.nn.ModuleList(patches)

    def __getitem__(self, name):
        return torch.cat((self.background[name], *(patch[name] for patch in self.patches)))

    def regularization(self):
        return sum(patch.regularization() for patch in self.patches) / len(self.patches)


def _patch_groups(deltas, dc, harmonics):
    return [
        {"params": [delta[key] for delta in deltas for key in GEOMETRY], "lr": .003},
        {"params": dc, "lr": .002},
        {"params": harmonics, "lr": .0002},
    ]


def fit_union(data, original, pairs, cfg):
    """Fit paired templates and the independent control on one shared crop schedule."""
    retained = np.ones(len(original["means"]), dtype=bool)
    all_ids = np.concatenate([pair[side + "_ids"] for pair in pairs for side in ("donor", "receiver")])
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Each Gaussian can belong to at most one instance")
    retained[all_ids] = False
    background = {key: value[retained] for key, value in original.items()}
    templates = []
    patches = []
    batches = []
    donor_crops = []
    crop_ends = [0]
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
        for side in ("donor", "receiver"):
            crops = pair[side]["train"]
            batches.extend(crops)
            donor_crops.extend([side == "donor"] * len(crops))
        crop_ends.append(len(batches))

    with torch.no_grad():
        references = [data.model.get_outputs(batch["camera"])["rgb"].detach().clone() for batch in batches]

    rng = np.random.default_rng(cfg.seed)
    iterations = cfg.refinement_iterations
    epochs = (iterations + len(batches) - 1) // len(batches)
    schedule = np.concatenate([rng.permutation(len(batches)) for _ in range(epochs)])[:iterations]
    shared = PatchScene(background, templates)
    groups = _patch_groups(
        [template.delta for template in templates],
        [param for template in templates for param in (template.delta["features_dc"], template.dc_offsets)],
        [param for template in templates for param in (template.harmonics, template.sh_offsets)],
    )
    pose = [param for template in templates for param in (template.pose_rotation, template.pose_translation)]
    groups.append({"params": pose, "lr": .001})
    fitted = _fit_crops(
        data.model, shared, torch.optim.Adam(groups),
        batches, references, schedule, original, cfg.freeze, label="union",
    )
    donor_steps = int(np.count_nonzero(np.asarray(donor_crops)[schedule]))
    protocol = {
        "seed": cfg.seed, "additional_steps": iterations, "donor_crop_steps": donor_steps,
        "receiver_crop_steps": iterations - donor_steps,
        "schedule_sha256": hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest(),
        "frozen_gaussians": int(retained.sum()) if cfg.freeze else 0,
    }
    details = {
        **protocol,
        "exported_gaussians": len(fitted["means"]),
        "shared_sh_weight": SH_SHARED_WEIGHT,
        "pairs": [
            {
                "candidate_index": pair["candidate"]["candidate_index"],
                "splats_per_instance": len(template.template["means"]),
                "crop_steps": int(np.count_nonzero((schedule >= start) & (schedule < end))),
                "pose_rotation_delta_degrees": math.degrees(float(template.pose_rotation.detach().norm())),
                "pose_translation_delta": template.pose_translation.detach().cpu().tolist(),
            }
            for pair, template, start, end in zip(pairs, templates, crop_ends[:-1], crop_ends[1:], strict=True)
        ],
    }
    independent = PatchScene(background, patches)
    deltas = [patch.delta for patch in patches]
    groups = _patch_groups(deltas, [delta["features_dc"] for delta in deltas],
                           [delta["features_rest"] for delta in deltas])
    control = _fit_crops(
        data.model, independent, torch.optim.Adam(groups), batches, references, schedule, original,
        cfg.freeze, label="union control",
    )
    control_details = {
        **protocol,
        "exported_gaussians": len(control["means"]),
    }
    if cfg.freeze:
        for result in (fitted, control):
            for key, base in background.items():
                if not torch.equal(result[key][:len(base)], base):
                    raise RuntimeError(f"Fitting changed the frozen {key} rows")
    return fitted, details, control, control_details


def _fit_crops(model, scene, patch_optimizer, batches, references, schedule, original, freeze, *, label):
    old = model.gauss_params
    background_optimizer = None
    if not freeze:
        scene.background = torch.nn.ParameterDict({
            key: torch.nn.Parameter(value.clone()) for key, value in scene.background.items()
        })
        background_optimizer = torch.optim.Adam([
            {"params": [scene.background["means"]], "lr": .00016},
            {"params": [scene.background[key] for key in GEOMETRY[1:]], "lr": .003},
            {"params": [scene.background["features_dc"]], "lr": .002},
            {"params": [scene.background["features_rest"]], "lr": .0002},
        ])
    optimizers = [patch_optimizer]
    if background_optimizer is not None:
        optimizers.append(background_optimizer)
    rates = {
        optimizer: [group["lr"] for group in optimizer.param_groups]
        for optimizer in optimizers
    }
    iterations = len(schedule)
    try:
        model.gauss_params = scene
        for step, index in enumerate(schedule):
            batch = batches[index]
            decay = 1 - .9 * step / iterations
            for optimizer in optimizers:
                for group, rate in zip(optimizer.param_groups, rates[optimizer]):
                    group["lr"] = rate * decay
                optimizer.zero_grad(set_to_none=True)
            prediction = model.get_outputs(batch["camera"])["rgb"]
            roi = batch["roi"]
            photo = ((prediction - batch["image"]).square() * roi).sum()
            spill = ((prediction - references[index]).square() * (batch["valid"] - roi)).sum()
            loss = (photo + .5 * spill) / (3 * roi.sum()) + scene.regularization()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {label} objective")
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()
            if (step + 1) % 500 == 0:
                print(f"{label} step {step + 1}/{iterations}: loss {loss.item():.6g}", flush=True)
        with torch.no_grad():
            return {name: scene[name] for name in original}
    finally:
        model.gauss_params = old
