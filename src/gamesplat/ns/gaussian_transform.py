"""Similarity transforms for Gaussian geometry and directional appearance."""

import math

import cv2
import numpy as np
import torch


def quaternion_product(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw], -1)


def rotation_quaternion(vector):
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return torch.cat([torch.cos(angle/2), vector*(.5*torch.sinc(angle/(2*math.pi)))], -1)


def rotate_harmonics(values, rotation):
    from gsplat.cuda._wrapper import spherical_harmonics

    tensor = values["means"].new_tensor
    coeff = torch.cat((values["features_dc"][:, None], values["features_rest"]), dim=1)
    count = coeff.shape[1]
    degree = round(np.sqrt(count)) - 1
    angles = np.arange(4 * count, dtype=np.float32)
    x = (2 * angles + 1) / len(angles) - 1
    radial = np.sqrt(1 - x * x)
    directions = tensor(
        np.stack(
            (radial * np.cos(angles * 2.399963), radial * np.sin(angles * 2.399963), x), axis=1
        )
    )
    translated = directions @ tensor(rotation)

    def design(rays):
        columns = []
        for first in range(0, count, 3):
            identity = tensor(np.eye(count, dtype=np.float32)[:, first : first + 3])
            if identity.shape[1] < 3:
                identity = torch.nn.functional.pad(identity, (0, 3 - identity.shape[1]))
            basis = identity[None].expand(len(rays), -1, -1).contiguous()
            columns.append(spherical_harmonics(degree, rays.contiguous(), basis))
        return torch.cat(columns, dim=1)[:, :count]

    base = design(directions)
    target = design(translated)
    change = (torch.linalg.pinv(base) @ target).detach()
    if (base @ change - target).abs().max() > 1.0e-4:
        raise ValueError("Rotation failed the directional appearance check")
    rotated = change @ coeff
    return rotated[:, 0], rotated[:, 1:]


def transform_gaussians(values, rotation, translation, scale):
    """Place ordinary Gaussian parameters into a new world coordinate frame."""
    tensor = values["means"].new_tensor
    rotation_vector = cv2.Rodrigues(rotation)[0].ravel()
    dc, harmonics = rotate_harmonics(values, rotation)
    return {
        **values,
        "means": scale * (values["means"] @ tensor(rotation).T) + tensor(translation),
        "scales": values["scales"] + np.log(scale),
        "quats": quaternion_product(rotation_quaternion(tensor(rotation_vector)), values["quats"]),
        "features_dc": dc,
        "features_rest": harmonics,
    }
