"""Classical projective checks and plane-constrained Gaussian refinement.

The two repeated patches represent DISTINCT surface points. Each is lifted to
its own fitted plane, then checked in another camera; they are never triangulated
as if they were observations of the same physical point.
"""

import cv2
import numpy as np
import torch
from torch import nn


def unproject(pixels, depth, intrinsics, camera_to_world):
    fx, fy, cx, cy = intrinsics
    x, y = np.moveaxis(np.asarray(pixels), -1, 0)
    points = np.stack([(x - cx) / fx * depth, -(y - cy) / fy * depth, -depth], -1)
    return points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def project(points, intrinsics, camera_to_world):
    fx, fy, cx, cy = intrinsics
    local = (points - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    depth = -local[..., 2]
    safe = np.maximum(depth, 1e-8)
    xy = np.stack([fx * local[..., 0] / safe + cx, -fy * local[..., 1] / safe + cy], -1)
    return xy, depth


def remap(image, xy):
    return cv2.remap(image, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def fit_plane(points, minimum_fraction=0.85, trials=256, minimum_points=64):
    points = np.asarray(points, np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(1)]
    if len(points) < minimum_points:
        return None
    center = np.median(points, axis=0)
    extent = float(np.quantile(np.linalg.norm(points - center, axis=1), 0.9))
    if extent < 1e-5:
        return None
    tolerance = extent * 0.025
    rng = np.random.default_rng(42)
    best = np.zeros(len(points), bool)
    for _ in range(trials):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < extent**2 * 1e-5:
            continue
        normal /= length
        inside = np.abs((points - a) @ normal) < tolerance
        if inside.sum() > best.sum():
            best = inside
    if best.mean() < minimum_fraction:
        return None
    center = points[best].mean(0)
    _, singular, axes = np.linalg.svd(points[best] - center, full_matrices=False)
    if singular[1] < 0.08 * singular[0]:  # A line does not establish a surface.
        return None
    normal = axes[-1]
    errors = np.abs((points - center) @ normal)
    inside = errors < tolerance
    if inside.mean() < minimum_fraction:
        return None
    return {"center": center, "normal": normal, "extent": extent,
            "inlier_fraction": float(inside.mean()), "tolerance": tolerance,
            "rms": float(np.sqrt(np.mean(errors[inside]**2)))}


def intersect_plane(pixels, intrinsics, camera_to_world, plane):
    origin = camera_to_world[:3, 3]
    rays = unproject(pixels, np.ones(pixels.shape[:-1]), intrinsics, camera_to_world) - origin
    normal = plane["normal"]
    denominator = rays @ normal
    safe = np.where(np.abs(denominator) > 1e-8, denominator, np.nan)
    depth = ((plane["center"] - origin) @ normal) / safe
    return origin + rays * depth[..., None], depth


def visible_samples(points, intrinsics, camera_to_world, depth, alpha, valid,
                    relative_tolerance=0.02):
    xy, z = project(points, intrinsics, camera_to_world)
    h, w = depth.shape
    inside = ((xy[..., 0] >= 1) & (xy[..., 0] < w - 2)
              & (xy[..., 1] >= 1) & (xy[..., 1] < h - 2) & (z > 0))
    observed = remap(depth, xy)
    visible = (inside & (remap(valid, xy) > 0.999) & (remap(alpha, xy) > 0.85)
               & (np.abs(observed - z) < relative_tolerance * np.maximum(z, 1e-6)))
    return xy, visible


def independent_repeat_check(donor, receiver, view, depth_tolerance=0.02):
    """Check paired surface samples using an independent training observation."""
    a, va = visible_samples(donor, view["intrinsics"], view["pose"],
                            view["depth"], view["alpha"], view["valid"], depth_tolerance)
    b, vb = visible_samples(receiver, view["intrinsics"], view["pose"],
                            view["depth"], view["alpha"], view["valid"], depth_tolerance)
    support = va & vb
    if support.sum() < 128 or support.mean() < 0.3:
        return None, support
    gray = cv2.cvtColor(view["image"], cv2.COLOR_RGB2GRAY)
    x, y = remap(gray, a)[support], remap(gray, b)[support]
    x, y = x - x.mean(), y - y.mean()
    if min(x.std(), y.std()) < 0.02:
        return None, support
    correlation = float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-10))
    return correlation, support


def sparse_patch_plane(cloud, pixels, view):
    """Fit existing COLMAP points near a patch when rendered depth is irregular."""
    if len(cloud) < 16:
        return None
    xy, z = project(cloud, view["intrinsics"], view["pose"])
    lo, hi = pixels.reshape(-1, 2).min(0), pixels.reshape(-1, 2).max(0)
    center, half = (lo+hi)/2, (hi-lo)*0.875
    keep = ((z > 0) & (xy > center-half).all(-1) & (xy < center+half).all(-1))
    ids = np.flatnonzero(keep)
    h, w = view["depth"].shape
    loc = np.round(xy[ids]).astype(int)
    good = (loc >= 0).all(-1) & (loc < [w, h]).all(-1)
    ids, loc = ids[good], loc[good]
    depth = view["depth"][loc[:, 1], loc[:, 0]]
    good = ((view["valid"][loc[:, 1], loc[:, 0]] > .999)
            & (np.abs(depth-z[ids]) < 0.15*z[ids]))
    ids = ids[good]
    plane = fit_plane(cloud[ids], minimum_fraction=.7, minimum_points=16)
    if plane is None:
        return None
    inliers = np.abs((cloud[ids]-plane["center"]) @ plane["normal"]) < plane["tolerance"]
    hull = cv2.convexHull(xy[ids][inliers].astype(np.float32))
    if cv2.contourArea(hull) < .2 * np.prod(hi-lo):
        return None
    plane["source"] = "existing_colmap_points"
    plane["point_count"] = len(ids)
    return plane


def quaternion_matrix(quats):
    q = quats / np.linalg.norm(quats, axis=-1, keepdims=True).clip(1e-10)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(-1, 3, 3)


def split_on_planes(parameters, selected, planes):
    """Four deterministic children; equal allocation for both geometry arms.

    Equal-weight children preserve the projected parent's in-plane covariance
    moments. Half the parent's alpha approximates preservation of integrated
    opacity because each child has half the in-plane Gaussian area. Actual alpha
    compositing is nonlinear, so the split initialization is evaluated separately.
    """
    device = parameters["means"].device
    selected = np.asarray(selected, np.int64)
    if len(selected) == 0 or len(selected) != len(planes) or len(np.unique(selected)) != len(selected):
        raise ValueError("Expected distinct parents with one plane per parent")
    indices = torch.as_tensor(selected, device=device)
    rest = torch.ones(len(parameters["means"]), dtype=torch.bool, device=device)
    rest[indices] = False
    result = {k: torch.cat([v.detach()[rest], v.detach()[indices].repeat_interleave(4, 0)])
              for k, v in parameters.items()}
    means = parameters["means"][indices].detach().cpu().numpy()
    scales = parameters["scales"][indices].detach().exp().cpu().numpy()
    rotations = quaternion_matrix(parameters["quats"][indices].detach().cpu().numpy())
    child_means, child_scales, child_quats, bases = [], [], [], []
    signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) / np.sqrt(2)
    for mean, scale, rotation, plane in zip(means, scales, rotations, planes):
        n = np.asarray(plane["normal"])
        seed = np.eye(3)[np.argmin(np.abs(n))]
        u = np.cross(n, seed); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        basis = np.stack([u, v], axis=-1)
        covariance = (rotation * scale[None]) @ (rotation * scale[None]).T
        _, vectors = np.linalg.eigh(basis.T @ covariance @ basis)
        u = basis @ vectors[:, -1]
        v = np.cross(n, u)
        basis = np.stack([u, v], -1)
        tangent = np.sqrt(np.array([u @ covariance @ u, v @ covariance @ v])).clip(1e-6)
        normal_scale = min(float(np.sqrt(max(n @ covariance @ n, 1e-12))),
                           0.2 * tangent.min())
        center = mean - ((mean - plane["center"]) @ n) * n
        child_means.extend(center + (signs * tangent) @ basis.T)
        child_scales.extend(np.tile(np.r_[tangent / np.sqrt(2), normal_scale], (4, 1)))
        matrix = np.stack([u, v, n], axis=-1)
        axis_angle = cv2.Rodrigues(matrix.astype(np.float64))[0].ravel()
        theta = np.linalg.norm(axis_angle)
        quat = np.r_[np.cos(theta / 2), axis_angle * (np.sin(theta / 2) / max(theta, 1e-10))]
        child_quats.extend([quat] * 4)
        bases.extend([basis] * 4)
    start = int(rest.sum())
    active = torch.arange(start, len(result["means"]), device=device)
    for name, values in (("means", child_means), ("scales", np.log(child_scales)),
                          ("quats", child_quats)):
        result[name][active] = torch.as_tensor(np.asarray(values), device=device,
                                              dtype=result[name].dtype)
    alpha = result["opacities"][active].sigmoid() / 2
    result["opacities"][active] = torch.logit(alpha.clamp(1e-5, 1-1e-5))
    return result, active, torch.as_tensor(np.asarray(bases), device=device, dtype=torch.float32)


class SurfaceParameters(nn.Module):
    """Nerfstudio-compatible parameter access with EXACT planar motion constraints."""

    def __init__(self, parameters, active, bases, geometry=True):
        super().__init__()
        self.names = tuple(parameters)
        for name, values in parameters.items():
            self.register_buffer("base_" + name, values.detach().clone())
        self.register_buffer("active", active)
        self.register_buffer("bases", bases)
        radius = parameters["scales"][active, :2].exp().min(-1).values.clamp_min(1e-6)
        self.register_buffer("radius", radius)
        n = len(active)
        options = {"device": active.device, "dtype": parameters["means"].dtype}
        self.colors = nn.Parameter(torch.zeros(n, 3, **options))
        self.offset = nn.Parameter(torch.zeros(n, 2, **options), requires_grad=geometry)
        self.size = nn.Parameter(torch.zeros(n, 2, **options), requires_grad=geometry)
        self.angle = nn.Parameter(torch.zeros(n, **options), requires_grad=geometry)
        self.alpha = nn.Parameter(torch.zeros(n, 1, **options), requires_grad=geometry)

    def __getitem__(self, name):
        base = getattr(self, "base_" + name)
        selected = base[self.active]
        if name == "features_dc":
            selected = selected + self.colors
        elif name == "means":
            selected = selected + torch.einsum("nij,nj->ni", self.bases,
                                               self.offset * self.radius[:, None])
        elif name == "scales":
            selected = selected + torch.cat([self.size, torch.zeros_like(self.angle[:, None])], -1)
        elif name == "quats":
            # q_base * rotation_about_local_z preserves the fitted surface normal.
            c, s = torch.cos(self.angle / 2), torch.sin(self.angle / 2)
            w, x, y, z = selected.unbind(-1)
            selected = torch.stack([w*c-z*s, x*c+y*s, y*c-x*s, z*c+w*s], -1)
        elif name == "opacities":
            selected = selected + self.alpha
        else:
            return base
        return base.index_copy(0, self.active, selected)

    def items(self):
        return ((name, self[name]) for name in self.names)

    def regularization(self):
        return (self.offset.square().mean() + self.size.square().mean()
                + self.angle.square().mean() + 0.1 * self.alpha.square().mean())

    @torch.no_grad()
    def constrain(self):
        self.offset.clamp_(-0.5, 0.5)
        self.size.clamp_(-np.log(1.5), np.log(1.5))
        self.angle.clamp_(-np.pi/12, np.pi/12)
        self.alpha.clamp_(-2, 2)
