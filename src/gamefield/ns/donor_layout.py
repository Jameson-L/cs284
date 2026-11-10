"""Reuse well-observed Gaussian patch layouts at verified repeated surfaces."""

import numpy as np
import torch

from gamefield.surface_materials import quaternion_matrix
from gamefield.texture_prior import pixel_project, pixel_visible, sample_at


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


def build_donor_layout(data, original, candidates, maximum_per_chart=4096,
                        color_fallback=False, receiver_ids=None):
    """Geometry is copied; initial RGB comes only from the receiving baseline."""
    cpu = {k: p.detach().cpu().numpy() for k, p in original.items()}
    means = cpu["means"]
    scales = np.exp(cpu["scales"]).max(-1)
    alpha = 1/(1+np.exp(-cpu["opacities"].ravel()))
    remove = np.zeros(len(means), bool)
    children = {k: [] for k in cpu}
    views, rows, fallback_ids = {}, [], set()
    if color_fallback and (receiver_ids is None or len(receiver_ids) != len(candidates)):
        raise ValueError("Color fallback requires independently selected receivers for every chart")

    def reject_geometry(chart, row, reason):
        row["rejected"] = reason
        row["route"] = "color_only" if color_fallback and receiver_ids[chart] else "unchanged"
        if color_fallback:
            fallback_ids.update(receiver_ids[chart])
            row["fallback_original_indices"] = list(receiver_ids[chart])
        rows.append(row)

    def view(index):
        if index not in views:
            _, mask = data.batch(index)
            k, pose = data.calibration(index)
            with torch.no_grad():
                result = data.model.get_outputs(data.camera(index))
            views[index] = {"k": k, "pose": pose, "valid": mask[..., 0].cpu().numpy(),
                            "rgb": result["rgb"].cpu().numpy(), "depth": result["depth"][..., 0].cpu().numpy(),
                            "alpha": result["accumulation"][..., 0].cpu().numpy()}
        return views[index]

    def normal_offset(world, v):
        p, _, _, n, _ = patch_frame(world)
        xy, z = pixel_project(world, v["k"], v["pose"])
        _, seen = pixel_visible(world, v["k"], v["pose"], v["depth"], v["alpha"], v["valid"])
        if seen.sum() < 128:
            raise ValueError("No reliable training-only surface offset")
        actual = v["pose"][:3, 3]+(world-v["pose"][:3, 3])*(sample_at(v["depth"], xy)/np.maximum(z, 1e-8))[..., None]
        return float(np.median(((actual-p)@n)[seen]))

    for chart, candidate in enumerate(candidates):
        if np.linalg.norm(np.asarray(candidate["metadata"]["alignment"])[:, :2]-np.eye(2)) > .02:
            reject_geometry(chart, {"chart": chart, "donor_gaussians": 0}, "nonrigid_texture_warp")
            continue
        donor, receiver = candidate["donor_world"], candidate["world"]
        d0, _, _, dn, _ = patch_frame(donor)
        r0, ru, rv, rn, _ = patch_frame(receiver)
        extent = min(np.linalg.norm(ru), np.linalg.norm(rv))
        source = view(candidate["metadata"]["donor_view"])
        target = view(candidate["metadata"]["receiver_view"])
        try:
            source_offset, target_offset = normal_offset(donor, source), normal_offset(receiver, target)
            mapped, rotation, scale = transfer_layout(means, donor, receiver,
                        candidate["metadata"]["alignment"], source_offset, target_offset)
        except ValueError as error:
            reject_geometry(chart, {"chart": chart, "donor_gaussians": 0}, str(error))
            continue
        mapped -= (((mapped-r0)@rn)-target_offset)[:, None]*rn
        target_uv = (mapped-r0)@np.linalg.pinv(np.stack([ru, rv], -1)).T
        source_distance = np.abs((means-d0)@dn-source_offset)
        keep = ((target_uv > -.08).all(-1) & (target_uv < 1.08).all(-1)
                & (source_distance < .08*extent/scale) & (scales < .3*extent/scale) & (alpha > .03))
        ids = np.flatnonzero(keep)
        if len(ids) > maximum_per_chart:
            ids = ids[np.argsort(alpha[ids])[-maximum_per_chart:]]
        plane = {"center": r0+target_offset*rn, "normal": rn}
        xy, visible = pixel_visible(mapped[ids], target["k"], target["pose"], target["depth"],
                    target["alpha"], target["valid"], absolute_tolerance=.1*extent, plane=plane)
        ids, xy = ids[visible], xy[visible]
        row = {"chart": chart, "donor_gaussians": len(ids), "source_offset": source_offset,
               "target_offset": target_offset, "metric_scale": scale}
        if len(ids) < 16:
            reject_geometry(chart, row, "insufficient_visible_donor_basis")
            continue
        local = (means-r0)@np.linalg.pinv(np.stack([ru, rv], -1)).T
        distance = np.abs((means-r0)@rn-target_offset)
        replaced = ((local > 0).all(-1) & (local < 1).all(-1)
                    & (distance < .08*extent) & (scales < .3*extent))
        remove |= replaced
        values = {k: p[ids].copy() for k, p in cpu.items()}
        values["means"] = mapped[ids].astype(np.float32)
        source_rotation = quaternion_matrix(values["quats"])
        source_scales = np.exp(values["scales"])
        covariance = (source_rotation*source_scales[:, None])@(source_rotation*source_scales[:, None]).transpose(0, 2, 1)
        covariance = rotation@covariance@rotation.T*scale**2
        new_scales, new_quats = project_covariance(covariance, rn)
        values["scales"] = np.log(new_scales).astype(np.float32)
        values["quats"] = new_quats.astype(np.float32)
        rgb = sample_at(target["rgb"], xy)
        values["features_dc"] = ((rgb-.5)/.28209479177387814).astype(np.float32)
        values["features_rest"] *= 0
        for k, arrays in children.items():
            arrays.append(values[k])
        row.update(removed_receivers=int(replaced.sum()), source_indices=ids.tolist(), route="geometry_and_color")
        rows.append(row)
    if not children["means"] and not fallback_ids:
        raise ValueError("No reliable repeated Gaussian layout")
    device = original["means"].device
    retained = torch.as_tensor(~remove, device=device)
    result = {k: (torch.cat([p.detach()[retained], torch.as_tensor(np.concatenate(children[k]), device=device, dtype=p.dtype)])
                  if children[k] else p.detach().clone()) for k, p in original.items()}
    old_to_new = np.full(len(means), -1, np.int64)
    old_to_new[~remove] = np.arange((~remove).sum())
    fallback = sorted({int(old_to_new[i]) for i in fallback_ids if old_to_new[i] >= 0})
    active = torch.cat([torch.as_tensor(fallback, device=device, dtype=torch.long),
                        torch.arange(int(retained.sum()), len(result["means"]), device=device)])
    return result, active, np.flatnonzero(remove).tolist(), rows
