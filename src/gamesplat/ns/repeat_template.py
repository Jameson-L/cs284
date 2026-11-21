"""Fit a shared Gaussian template for a verified 3D repeat."""

import math

import cv2
import numpy as np
import torch

from gamesplat.ns.gaussian_transform import quaternion_product, rotation_quaternion, transform_gaussians


SH_C0 = .28209479177387814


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

    def items(self):
        return ((key, self[key]) for key in self.template)

    def regularization(self):
        geometry = sum(self.delta[key].tanh().square().mean() for key in ("means", "scales", "quats", "opacities"))
        appearance = self.delta["features_dc"].square().mean()
        if self.harmonics.numel():
            appearance = appearance + .1 * self.harmonics.square().mean()
        return 1e-4 * (geometry + self.receiver_bias.tanh().square().mean()) + 1e-5 * appearance


def fit_union(data, original, donor_ids, receiver_ids, candidate, batches, cfg):
    """Fit shared copies of the pooled splats to the donor and receiver crops."""
    model = data.model
    old = model.gauss_params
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
        references = [model.get_outputs(batch["camera"])["rgb"].detach().clone() for batch in batches]
        directional = transform_gaussians(template, rotation, translation, scale)["features_rest"]

    rng = np.random.default_rng(cfg.seed)
    iterations = cfg.refinement_iterations
    epochs = (iterations + len(batches) - 1) // len(batches)
    schedule = np.concatenate([rng.permutation(len(batches)) for _ in range(epochs)])[:iterations]
    params = RepeatTemplate(background, template, directional, rotation, translation, scale)
    optimizer = torch.optim.Adam([
        {"params": [params.delta[key] for key in ("means", "scales", "quats", "opacities")], "lr": .003},
        {"params": [params.delta["features_dc"]], "lr": .002},
        {"params": [params.harmonics], "lr": .0002},
        {"params": [params.receiver_bias], "lr": .005},
    ])
    rates = [group["lr"] for group in optimizer.param_groups]
    try:
        model.gauss_params = params
        for step, index in enumerate(schedule):
            batch = batches[index]
            decay = 1 - .9 * step / iterations
            for group, rate in zip(optimizer.param_groups, rates):
                group["lr"] = rate * decay
            optimizer.zero_grad(set_to_none=True)
            prediction = model.get_outputs(batch["camera"])["rgb"]
            roi = batch["roi"]
            photo = ((prediction - batch["image"]).square() * roi).sum()
            spill = ((prediction - references[index]).square() * (batch["valid"] - roi)).sum()
            loss = (photo + .5 * spill) / (3 * roi.sum()) + params.regularization()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite union template objective")
            loss.backward()
            optimizer.step()
            if (step + 1) % 500 == 0:
                print(f"union step {step + 1}/{iterations}: loss {loss.item():.6g}", flush=True)
        fitted = {name: value.detach() for name, value in params.items()}
    finally:
        model.gauss_params = old
    return fitted, {
        "splats_per_instance": len(template["means"]),
        "exported_gaussians": len(fitted["means"]),
    }
