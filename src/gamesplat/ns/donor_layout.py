"""Reuse well-observed Gaussian patch layouts at verified repeated surfaces."""

import numpy as np
import torch

from gamesplat.texture_prior import pixel_project, pixel_visible, sample_at


def patch_frame(world):
    origin = world[0, 0]
    u, v = world[0, -1]-origin, world[-1, 0]-origin
    normal = np.cross(u, v); normal /= np.linalg.norm(normal)
    unit = u/np.linalg.norm(u)
    return origin, u, v, normal, np.stack([unit, np.cross(normal, unit), normal], -1)


def transfer_layout(means, donor, receiver, alignment, source_offset, target_offset):
    """Same-metric planar patch transfer, including registered texture phase."""
    d0, du, dv, _, dframe = patch_frame(donor)
    r0, ru, rv, rn, rframe = patch_frame(receiver)
    ratios = np.array([np.linalg.norm(ru)/np.linalg.norm(du), np.linalg.norm(rv)/np.linalg.norm(dv)])
    if abs(ratios[0]/ratios[1]-1) > .05:
        raise ValueError("A repeated patch layout must have a consistent metric scale")
    scale = float(ratios.mean())
    rotation = rframe@dframe.T
    shift = np.asarray(alignment)[:, 2]/(donor.shape[0]-1)
    translation = r0-scale*(rotation@d0)-shift[0]*ru-shift[1]*rv
    translation += (target_offset-scale*source_offset)*rn
    return means@rotation.T*scale+translation, rotation, scale


def project_covariance(covariances, normal):
    """Retain each anisotropic tangent footprint and make it a thin surfel."""
    import cv2

    u = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))]); u /= np.linalg.norm(u)
    basis = np.stack([u, np.cross(normal, u)], -1)
    eigenvalues, vectors = np.linalg.eigh(basis.T@covariances@basis)
    tangent = np.sqrt(eigenvalues.clip(1e-12))
    normals = np.sqrt(np.einsum("i,nij,j->n", normal, covariances, normal).clip(1e-12))
    scales = np.c_[tangent, np.minimum(normals, .1*tangent.min(-1))]
    quats = []
    for vec in vectors:
        a = basis@vec[:, 0]
        rotation = np.stack([a, np.cross(normal, a), normal], -1)
        axis = cv2.Rodrigues(rotation)[0].ravel(); angle = np.linalg.norm(axis)
        quats.append(np.r_[np.cos(angle/2), axis*np.sin(angle/2)/max(angle, 1e-10)])
    return scales, np.asarray(quats)
