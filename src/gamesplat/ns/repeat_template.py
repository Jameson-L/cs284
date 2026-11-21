"""Fit a shared Gaussian template and its independent-patch control."""

import math

import cv2
import numpy as np
import torch

from gamesplat.ns.gaussian_transform import quaternion_product, rotation_quaternion, transform_gaussians


SH_C0 = .28209479177387814
GEOMETRY = ("means", "scales", "quats", "opacities")


class RepeatTemplate(torch.nn.Module):
    """Materialize two world-space instances of a donor-coordinate template."""

    def __init__(self, background, template, receiver_harmonics, rotation, translation, scale):
        super().__init__()
        tensor = template["means"].new_tensor
        self.background = background
        self.template = template
        self.harmonic_base = torch.stack((template["features_rest"], receiver_harmonics))
        self.rotations = tensor(np.stack((np.eye(3), rotation)))
        self.translations = tensor(np.stack((np.zeros(3), translation)))
        self.scales = tensor([1., scale])
        rotation_vector = tensor(cv2.Rodrigues(rotation)[0].ravel())
        self.rotation_quats = rotation_quaternion(torch.stack((torch.zeros_like(rotation_vector), rotation_vector)))
        self.radius = template["scales"].exp().amax(-1)[:, None]
        self.delta = torch.nn.ParameterDict({
            key: torch.nn.Parameter(torch.zeros_like(value))
            for key, value in template.items() if key not in {"features_rest", "quats"}
        })
        self.delta["quats"] = torch.nn.Parameter(torch.zeros_like(template["means"]))
        self.harmonics = torch.nn.Parameter(torch.zeros_like(self.harmonic_base))
        self.receiver_bias = torch.nn.Parameter(template["means"].new_zeros((3,)))

    def __getitem__(self, name):
        if name == "features_rest":
            copies = self.harmonic_base + self.harmonics
        else:
            base, delta = self.template[name], self.delta[name]
            if name == "means":
                local = base + .5 * self.radius * delta.tanh()
                copies = torch.bmm(local.expand(2, -1, -1), self.rotations.transpose(1, 2))
                copies = copies * self.scales[:, None, None] + self.translations[:, None, :]
            elif name == "scales":
                local = base + math.log(1.5) * delta.tanh()
                copies = local + self.scales.log()[:, None, None]
            elif name == "quats":
                local = quaternion_product(rotation_quaternion(math.pi / 12 * delta.tanh()), base)
                copies = quaternion_product(self.rotation_quats[:, None], local)
            elif name == "opacities":
                copies = (base + 4 * delta.tanh()).expand(2, -1, -1)
            else:
                bias = .1 * self.receiver_bias.tanh() / SH_C0
                biases = torch.stack((torch.zeros_like(bias), bias))
                copies = base + delta + biases[:, None, :]
        return torch.cat((self.background[name], copies.flatten(0, 1)))

    def regularization(self):
        geometry = sum(self.delta[key].tanh().square().mean() for key in GEOMETRY)
        appearance = self.delta["features_dc"].square().mean()
        if self.harmonics.numel():
            appearance = appearance + .1 * self.harmonics.square().mean()
        return 1e-4 * (geometry + self.receiver_bias.tanh().square().mean()) + 1e-5 * appearance


class Patch(torch.nn.Module):
    """Independent splats with the same local fitting bounds as the template."""

    def __init__(self, original, receiver):
        super().__init__()
        self.original = original
        self.radius = original["scales"].exp().amax(-1)[:, None]
        self.delta = torch.nn.ParameterDict({
            name: torch.nn.Parameter(torch.zeros_like(value))
            for name, value in original.items() if name != "quats"
        })
        self.delta["quats"] = torch.nn.Parameter(torch.zeros_like(original["means"]))
        self.bias = torch.nn.Parameter(original["means"].new_zeros(3)) if receiver else None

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
        if name == "features_dc" and self.bias is not None:
            return base + delta + .1 * self.bias.tanh() / SH_C0
        return base + delta

    def regularization(self):
        geometry = sum(self.delta[key].tanh().square().mean() for key in GEOMETRY)
        if self.bias is not None:
            geometry = geometry + self.bias.tanh().square().mean()
        appearance = self.delta["features_dc"].square().mean()
        if self.delta["features_rest"].numel():
            appearance = appearance + .1 * self.delta["features_rest"].square().mean()
        return 1e-4 * geometry + 1e-5 * appearance


class IndependentPatches(torch.nn.Module):
    def __init__(self, background, donor, receiver):
        super().__init__()
        self.background = background
        self.patches = torch.nn.ModuleList([Patch(donor, receiver=False), Patch(receiver, receiver=True)])
        self.active = 0

    def __getitem__(self, name):
        donor, receiver = (patch[name] for patch in self.patches)
        if self.active == 0:
            receiver = receiver.detach()
        else:
            donor = donor.detach()
        return torch.cat((self.background[name], donor, receiver))

    def regularization(self):
        return self.patches[self.active].regularization()


def _patch_optimizer(delta, harmonics, bias):
    groups = [
        {"params": [delta[key] for key in GEOMETRY], "lr": .003},
        {"params": [delta["features_dc"]], "lr": .002},
        {"params": [harmonics], "lr": .0002},
    ]
    if bias is not None:
        groups.append({"params": [bias], "lr": .005})
    return torch.optim.Adam(groups)


def fit_union(data, original, donor_ids, receiver_ids, candidate, batches, cfg, *, donor_crops):
    """Fit shared copies of the pooled splats and the matched control."""
    rotation = np.asarray(candidate["rotation"])
    translation = np.asarray(candidate["translation"])
    scale = candidate["scale"]

    retained = np.ones(len(original["means"]), dtype=bool)
    retained[donor_ids] = retained[receiver_ids] = False
    background = {key: value[retained] for key, value in original.items()}
    donor = {key: value[donor_ids] for key, value in original.items()}
    receiver = {key: value[receiver_ids] for key, value in original.items()}
    canonical = transform_gaussians(receiver, rotation.T, -(translation @ rotation) / scale, 1 / scale)
    template = {key: torch.cat((value, canonical[key])) for key, value in donor.items()}
    with torch.no_grad():
        references = [data.model.get_outputs(batch["camera"])["rgb"].detach().clone() for batch in batches]
        directional = transform_gaussians(template, rotation, translation, scale)["features_rest"]

    rng = np.random.default_rng(cfg.seed)
    iterations = cfg.refinement_iterations
    epochs = (iterations + len(batches) - 1) // len(batches)
    schedule = np.concatenate([rng.permutation(len(batches)) for _ in range(epochs)])[:iterations]
    shared = RepeatTemplate(background, template, directional, rotation, translation, scale)
    fitted = _fit_crops(
        data.model, shared, [_patch_optimizer(shared.delta, shared.harmonics, shared.receiver_bias)],
        batches, references, schedule, original, cfg.freeze, label="union",
    )
    details = {
        "splats_per_instance": len(template["means"]),
        "exported_gaussians": len(fitted["means"]),
        "frozen_gaussians": int(retained.sum()) if cfg.freeze else 0,
    }
    independent = IndependentPatches(background, donor, receiver)
    optimizers = [
        _patch_optimizer(patch.delta, patch.delta["features_rest"], patch.bias)
        for patch in independent.patches
    ]
    control = _fit_crops(
        data.model, independent, optimizers, batches, references, schedule, original, cfg.freeze,
        label="union control", donor_crops=donor_crops,
    )
    donor_steps = int(np.count_nonzero(schedule < donor_crops))
    control_details = {
        "additional_steps": iterations,
        "donor_crop_steps": donor_steps,
        "receiver_crop_steps": iterations - donor_steps,
        "exported_gaussians": len(control["means"]),
        "frozen_gaussians": details["frozen_gaussians"],
    }
    return fitted, details, control, control_details


def _fit_crops(model, scene, optimizers, batches, references, schedule, original, freeze, *,
               label, donor_crops=None):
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
    rates = {
        optimizer: [group["lr"] for group in optimizer.param_groups]
        for optimizer in [*optimizers, background_optimizer] if optimizer is not None
    }
    iterations = len(schedule)
    try:
        model.gauss_params = scene
        for step, index in enumerate(schedule):
            active = 0
            if donor_crops is not None:
                active = scene.active = int(index >= donor_crops)
            active_optimizers = [optimizers[active]]
            if background_optimizer is not None:
                active_optimizers.append(background_optimizer)
            batch = batches[index]
            decay = 1 - .9 * step / iterations
            for optimizer in active_optimizers:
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
            for optimizer in active_optimizers:
                optimizer.step()
            if (step + 1) % 500 == 0:
                print(f"{label} step {step + 1}/{iterations}: loss {loss.item():.6g}", flush=True)
        with torch.no_grad():
            return {name: scene[name] for name in original}
    finally:
        model.gauss_params = old
