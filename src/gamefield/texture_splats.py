"""Matched Gaussian capacity expansion without snapping existing geometry."""

import cv2
import numpy as np
import torch

from gamefield.surface_materials import SurfaceParameters, quaternion_matrix


class HybridTextureParameters(SurfaceParameters):
    """Color on every active receiver; opacity only on accepted new layouts."""

    def __init__(self, parameters, active, opacity_mask):
        bases = torch.zeros(len(active), 3, 2, device=active.device)
        super().__init__(parameters, active, bases, geometry=False)
        self.register_buffer("opacity_mask", opacity_mask.float())

    def __getitem__(self, name):
        if name == "opacities":
            base = self.base_opacities
            return base.index_copy(0, self.active, base[self.active]+self.alpha*self.opacity_mask[:, None])
        return super().__getitem__(name)


class TangentTextureParameters(SurfaceParameters):
    """Keep the exact stock initialization; permit bounded tangent refinement."""

    def __init__(self, parameters, active, bases, geometry_mask):
        super().__init__(parameters, active, bases*geometry_mask[:, None, None], geometry=True)
        self.size.requires_grad_(False)
        self.angle.requires_grad_(False)
        scale = parameters["scales"][active].exp()
        axes = scale.topk(2, dim=-1).indices
        self.radius = scale.topk(2, dim=-1).values.min(-1).values
        self.register_buffer("geometry_mask", geometry_mask.float())
        self.register_buffer("axis_mask", torch.zeros_like(scale).scatter_(1, axes, 1)*geometry_mask[:, None])
        self.log_size = torch.nn.Parameter(torch.zeros_like(scale))

    def __getitem__(self, name):
        base = getattr(self, "base_"+name)
        if name == "scales":
            return base.index_copy(0, self.active, base[self.active]+self.log_size*self.axis_mask)
        if name == "opacities":
            return base.index_copy(0, self.active, base[self.active]+self.alpha*self.geometry_mask[:, None])
        return super().__getitem__(name)

    def regularization(self):
        return self.offset.square().mean()+self.log_size.square().mean()+.1*self.alpha.square().mean()

    @torch.no_grad()
    def constrain(self):
        super().constrain()
        self.log_size.clamp_(-np.log(1.5), np.log(1.5))


def split_texture_basis(parameters, selected):
    """Nine children preserve parent centroid and full covariance moments.

    Two largest covariance axes get offsets {-s, 0, s} and child scale s/sqrt(3).
    Parent orientation, third-axis scale and features are retained. Dividing
    alpha by three preserves first-order integrated projected opacity on the
    tangent plane, not exact nonlinear compositing. Evaluate this initialization
    and give every ablation exactly the same children.
    """
    device = parameters["means"].device
    selected = torch.as_tensor(selected, device=device, dtype=torch.long)
    keep = torch.ones(len(parameters["means"]), device=device, dtype=torch.bool)
    keep[selected] = False
    result = {k: torch.cat([v.detach()[keep], v.detach()[selected].repeat_interleave(9, 0)])
              for k, v in parameters.items()}
    parent_scale = parameters["scales"][selected].exp().detach().cpu().numpy()
    rotation = quaternion_matrix(parameters["quats"][selected].detach().cpu().numpy())
    shifts, scales = [], []
    signs = np.asarray([(a, b) for a in (-1., 0., 1.) for b in (-1., 0., 1.)])
    for s, r in zip(parent_scale, rotation):
        axes = np.argsort(s)[-2:]
        shifts.extend((signs*s[axes])@r[:, axes].T)
        child = s.copy()
        child[axes] /= np.sqrt(3)
        scales.extend(np.tile(child, (9, 1)))
    active = torch.arange(int(keep.sum()), len(result["means"]), device=device)
    result["means"][active] += torch.as_tensor(np.asarray(shifts), device=device, dtype=result["means"].dtype)
    result["scales"][active] = torch.as_tensor(np.log(scales), device=device, dtype=result["scales"].dtype)
    alpha = result["opacities"][active].sigmoid()/3
    result["opacities"][active] = torch.logit(alpha.clamp(1e-6, 1-1e-6))
    return result, active


def planar_texture_basis(parameters, charts):
    """Replace local surface centers with a fixed, visibility-checked planar grid.

    Each chart supplies training-initialized RGB and support on its world grid.
    Existing splats outside the world-space chart or away from its plane remain.
    Every arm gets exactly this same initialization, independent of donor RGB.
    """
    means = parameters["means"].detach().cpu().numpy()
    removed = np.zeros(len(means), bool)
    new = {k: [] for k in parameters}
    for chart in charts:
        world, colors, support = chart["grid"], chart["rgb"], chart["support"]
        u = world[0, -1]-world[0, 0]
        v = world[-1, 0]-world[0, 0]
        normal = np.cross(u, v); normal /= np.linalg.norm(normal)
        local = (means-world[0, 0])@np.linalg.pinv(np.stack([u, v], -1)).T
        distance = np.abs((means-world[0, 0])@normal)
        # Grid includes a small apron; remove centers in its inner 90% only.
        removed |= ((local > .05).all(-1) & (local < .95).all(-1)
                    & (distance < .08*min(np.linalg.norm(u), np.linalg.norm(v))))
        r_u = u/np.linalg.norm(u)
        r_v = np.cross(normal, r_u)
        rotation = np.stack([r_u, r_v, normal], -1)
        angle_vector = cv2.Rodrigues(rotation.astype(np.float64))[0].ravel()
        angle = np.linalg.norm(angle_vector)
        quat = np.r_[np.cos(angle/2), angle_vector*np.sin(angle/2)/max(angle, 1e-10)]
        sx = np.linalg.norm(u)/(world.shape[1]-1)
        sy = np.linalg.norm(v)/(world.shape[0]-1)
        n = int(support.sum())
        if not n:
            raise ValueError("Empty visibility-checked plane grid")
        new["means"].append(world[support])
        new["scales"].append(np.tile(np.log([.75*sx, .75*sy, .02*min(sx, sy)]), (n, 1)))
        new["quats"].append(np.tile(quat, (n, 1)))
        new["features_dc"].append((colors[support]-.5)/.28209479177387814)
        new["features_rest"].append(np.zeros((n,)+tuple(parameters["features_rest"].shape[1:]), np.float32))
        new["opacities"].append(np.full((n, 1), np.log(.999/.001)))
    device = parameters["means"].device
    keep = torch.as_tensor(~removed, device=device)
    result = {k: torch.cat([p.detach()[keep], torch.as_tensor(np.concatenate(new[k]), device=device, dtype=p.dtype)])
              for k, p in parameters.items()}
    active = torch.arange(int(keep.sum()), len(result["means"]), device=device)
    return result, active, np.flatnonzero(removed).tolist()
