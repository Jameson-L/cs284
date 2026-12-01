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


def quaternion_matrix(quaternion):
    """Convert a unit WXYZ quaternion to its active rotation matrix."""
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), dim=-1).unflatten(-1, (3, 3))


def _sh_basis(directions, count):
    """Evaluate gsplat's real SH basis, with gradients through the direction."""
    x, y, z = directions.unbind(-1)
    bases = [torch.full_like(x, .28209479177387814)]
    if count >= 4:
        bases.extend((-.4886025119029199 * y, .4886025119029199 * z, -.4886025119029199 * x))
    if count >= 9:
        xx, yy, zz = x*x, y*y, z*z
        bases.extend((1.0925484305920792*x*y, -1.0925484305920792*y*z,
                      .31539156525252005*(2*zz-xx-yy), -1.0925484305920792*x*z,
                      .5462742152960396*(xx-yy)))
    if count == 16:
        bases.extend((-.5900435899266435*y*(3*xx-yy), 2.890611442640554*x*y*z,
                      -.4570457994644658*y*(4*zz-xx-yy), .3731763325901154*z*(2*zz-3*xx-3*yy),
                      -.4570457994644658*x*(4*zz-xx-yy), 1.445305721320277*z*(xx-yy),
                      -.5900435899266435*x*(xx-3*yy)))
    return torch.stack(bases, dim=-1)


class HarmonicRotation:
    """Reuse a fixed SH design matrix while the instance pose is optimized."""

    def __init__(self, coefficients):
        self.count = coefficients.shape[-2]
        if self.count not in (1, 4, 9, 16):
            raise ValueError("Instance fitting supports spherical harmonics of degrees 0 through 3")
        angles = np.arange(4 * self.count)
        z = (2 * angles + 1) / len(angles) - 1
        radius = np.sqrt(1 - z*z)
        self.directions = coefficients.new_tensor(np.stack((
            radius * np.cos(angles * 2.399963), radius * np.sin(angles * 2.399963), z,
        ), axis=1))
        self.inverse = torch.linalg.pinv(_sh_basis(self.directions, self.count))

    def __call__(self, coefficients, rotation):
        target = _sh_basis(self.directions @ rotation, self.count)
        return (self.inverse @ target) @ coefficients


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


def transform_centers(means, rotation, translation, scale):
    tensor = means.new_tensor
    return scale * (means @ tensor(rotation).T) + tensor(translation)


def transform_gaussians(values, rotation, translation, scale):
    """Place ordinary Gaussian parameters into a new world coordinate frame."""
    tensor = values["means"].new_tensor
    rotation_vector = cv2.Rodrigues(rotation)[0].ravel()
    dc, harmonics = rotate_harmonics(values, rotation)
    return {
        **values,
        "means": transform_centers(values["means"], rotation, translation, scale),
        "scales": values["scales"] + np.log(scale),
        "quats": quaternion_product(rotation_quaternion(tensor(rotation_vector)), values["quats"]),
        "features_dc": dc,
        "features_rest": harmonics,
    }
