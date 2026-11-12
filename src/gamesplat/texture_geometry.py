"""Bounded classical plane fitting from repeated-texture photometry."""

import cv2
import numpy as np

from gamesplat.texture_prior import local_jacobian, pixel_project


def patch_frame(world):
    u = world[0, -1]-world[0, 0]
    v = world[-1, 0]-world[0, 0]
    u /= np.linalg.norm(u)
    v -= u*(v@u); v /= np.linalg.norm(v)
    return np.stack([u, v, np.cross(u, v)], -1)


def plane_warp(means, old_world, new_world, origin, weight=None):
    """Change plane depth while preserving each reference-camera ray.

    Preserve the original means' deviation from the initial fitted plane.
    Identical planes are exactly an identity, without flattening the splats.
    Returned uniform covariance scales preserve their reference-view footprints.
    """
    old_n, new_n = patch_frame(old_world)[:, 2], patch_frame(new_world)[:, 2]
    rays = means-origin
    old_denom, new_denom = rays@old_n, rays@new_n
    if (np.abs(old_denom) < 1e-8).any() or (np.abs(new_denom) < 1e-8).any():
        raise ValueError("Near-parallel camera ray in proposed plane warp")
    old_t = ((old_world.mean((0, 1))-origin)@old_n)/old_denom
    new_t = ((new_world.mean((0, 1))-origin)@new_n)/new_denom
    factor = 1+(new_t-old_t)*(1 if weight is None else weight)
    if not np.isfinite(factor).all() or (factor <= 0).any():
        raise ValueError("Invalid depth in proposed plane warp")
    return means+rays*(factor-1)[:, None], factor


def fit_patch_pose(observations, pair, receiving_side, template, iterations=250,
                   maximum_views=24, translation_limit=.1, angle_limit=5., size=64,
                   reference_view=None):
    """Fit a metric rigid texture chart using training images only.

    Photometric gain/offset are eliminated per view; shape and metric scale stay
    fixed. A deterministic subset of training observations is reserved for
    scoring, rather than optimizing, the pose. Full reconstruction validation
    and test images never enter this function.
    """
    import torch
    from torch.nn import functional

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    old = observations["world"][pair, receiving_side]
    world = cv2.resize(old, (size, size)).astype(np.float32)
    images = observations["images"][:, pair, receiving_side]
    masks = observations["visible"][:, pair, receiving_side]
    ks, poses = observations["intrinsics"], observations["poses"]
    matrices = np.asarray([local_jacobian(world, k, p) for k, p in zip(ks, poses)])
    resolution = np.linalg.svd(matrices, compute_uv=False)[:, -1]
    coverage = masks.mean((1, 2))
    eligible = np.flatnonzero((coverage >= .8) & (resolution >= max(.15, .5*resolution[coverage >= .8].max(initial=0))))
    if len(eligible) < 6:
        raise ValueError("Too few independently useful training observations for plane fitting")
    if len(eligible) > maximum_views:
        eligible = eligible[np.linspace(0, len(eligible)-1, maximum_views).round().astype(int)]
    score_mask = np.arange(len(eligible)) % 4 == 3
    if reference_view is not None:
        score_mask[eligible == reference_view] = False
    fit_mask = ~score_mask
    center = world.mean((0, 1))
    frame = patch_frame(world)
    extent = max(np.linalg.norm(world[0, -1]-world[0, 0]), np.linalg.norm(world[-1, 0]-world[0, 0]))
    n = old.shape[0]
    sigma = max(1.5, .5/resolution[eligible].min())
    blurred = np.asarray([cv2.GaussianBlur(images[i], (0, 0), sigma*n/size) for i in eligible])
    teacher = cv2.GaussianBlur(cv2.resize(template, (size, size)).astype(np.float32), (0, 0), sigma)
    # The cached images are samples on the original plane, not arbitrary crops.
    # Inverse homographies map a new 3D projection back into that cache.
    corners = np.float32([[0, 0], [n-1, 0], [n-1, n-1], [0, n-1]])
    old_corners = old[[0, 0, -1, -1], [0, -1, -1, 0]]
    inverse = np.asarray([np.linalg.inv(cv2.getPerspectiveTransform(
        corners, pixel_project(old_corners, ks[i], poses[i])[0].astype(np.float32))) for i in eligible])
    mask = np.asarray([cv2.resize(masks[i].astype(np.uint8), (size, size),
                                 interpolation=cv2.INTER_NEAREST) > 0 for i in eligible])
    mask[:, :10] = False; mask[:, -10:] = False
    mask[:, :, :10] = False; mask[:, :, -10:] = False
    support = cv2.resize(observations["base_support"][pair].astype(np.uint8),
                         (size, size), interpolation=cv2.INTER_NEAREST) > 0
    mask &= support
    if (mask.sum((1, 2)) < 256).any():
        raise ValueError("Insufficient fixed interior support for plane fitting")
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)
    values = tensor(blurred).permute(0, 3, 1, 2)
    fixed = tensor(mask)[..., None]
    counts = fixed.sum((1, 2), keepdim=True)
    target = tensor(teacher)[None]
    target_mean = (target*fixed).sum((1, 2), keepdim=True)/counts
    target_centered = target-target_mean
    target_variance = (target_centered.square()*fixed).sum((1, 2), keepdim=True)/counts
    k = tensor(ks[eligible]); pose = tensor(poses[eligible]); inv = tensor(inverse)
    base, center_t, axes = tensor(world), tensor(center), tensor(frame)
    theta = torch.nn.Parameter(torch.zeros(6))
    optimizer = torch.optim.Adam([theta], lr=.035)

    def moved_world():
        bounded = theta.tanh()
        shift = axes@(bounded[:3]*translation_limit*extent)
        rotation = axes@(bounded[3:]*np.deg2rad(angle_limit))
        zero = rotation[0]*0
        skew = torch.stack([zero, -rotation[2], rotation[1], rotation[2], zero,
                            -rotation[0], -rotation[1], rotation[0], zero]).reshape(3, 3)
        return (base-center_t)@torch.linalg.matrix_exp(skew).T+center_t+shift

    def sample(points):
        camera = torch.einsum("vhwj,vjk->vhwk", points[None]-pose[:, None, None, :3, 3], pose[:, :3, :3])
        depth = -camera[..., 2]
        xy = torch.stack([camera[..., 0]/depth*k[:, None, None, 0]+k[:, None, None, 2]-.5,
                          -camera[..., 1]/depth*k[:, None, None, 1]+k[:, None, None, 3]-.5,
                          torch.ones_like(depth)], -1)
        canonical = torch.einsum("vhwj,vkj->vhwk", xy, inv)
        grid = (canonical[..., :2]/canonical[..., 2:]/(n-1))*2-1
        rgb = functional.grid_sample(values, grid, align_corners=True, padding_mode="border").permute(0, 2, 3, 1)
        return rgb, grid

    def errors(points):
        rgb, grid = sample(points)
        mean = (rgb*fixed).sum((1, 2), keepdim=True)/counts
        centered = rgb-mean
        variance = (centered.square()*fixed).sum((1, 2), keepdim=True)/counts
        covariance = (centered*target_centered*fixed).sum((1, 2), keepdim=True)/counts
        gain = (covariance/(variance+1e-6)).clamp(.4, 2.5)
        residual = centered*gain-target_centered
        loss = (residual.square()*fixed).sum((1, 2, 3))/(counts.flatten()*target_variance.mean((1, 2, 3)).clamp_min(1e-4)*3)
        return loss, grid

    with torch.no_grad():
        initial, _ = errors(base)
    for _ in range(iterations):
        optimizer.zero_grad()
        per_view, grid = errors(moved_world())
        boundary = ((grid.abs()-.98).clamp_min(0).square()*fixed).mean()
        loss = per_view[fit_mask].mean()+.001*theta.tanh().square().mean()+boundary
        loss.backward(); optimizer.step()
    with torch.no_grad():
        fitted = moved_world()
        final, _ = errors(fitted)
    fitted = fitted.numpy()
    return {"world": fitted, "metadata": {
        "pair": int(pair), "receiving_side": int(receiving_side), "iterations": iterations,
        "fit_views": eligible[fit_mask].tolist(), "score_views": eligible[score_mask].tolist(),
        "initial_fit_error": float(initial[fit_mask].mean()), "final_fit_error": float(final[fit_mask].mean()),
        "initial_score_error": float(initial[score_mask].mean()), "final_score_error": float(final[score_mask].mean()),
        "bounded_pose": theta.detach().tanh().tolist(), "extent": float(extent), "sigma": float(sigma),
        "center_shift": (fitted.mean((0, 1))-center).tolist(),
        "normal_angle_degrees": float(np.rad2deg(np.arccos(np.clip(patch_frame(fitted)[:, 2]@frame[:, 2], -1, 1))))}}


def photometric_consistency(observations, pair, receiving_side, world, fit_views, score_views):
    """Score a plane with receiving pixels, independently of its fit template.

    Fixed gains and evaluated support come from the original plane. A prototype
    estimated from fit views predicts separate receiving score views. Donor RGB
    does not enter this comparison, so its scores are comparable across arms.
    """
    old = observations["world"][pair, receiving_side]
    size, n = world.shape[0], old.shape[0]
    images = observations["images"][:, pair, receiving_side]
    visible = observations["visible"][:, pair, receiving_side]
    ks, poses = observations["intrinsics"], observations["poses"]
    indices = list(fit_views)+list(score_views)
    original_grid = cv2.resize(old, (size, size))
    q = [np.linalg.svd(local_jacobian(original_grid, ks[i], poses[i]), compute_uv=False)[-1] for i in indices]
    sigma = max(1.5, .5/min(q))
    corners = np.float32([[0, 0], [n-1, 0], [n-1, n-1], [0, n-1]])
    old_corners = old[[0, 0, -1, -1], [0, -1, -1, 0]]
    colors, masks = [], []
    for i in indices:
        mask = cv2.resize(visible[i].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
        mask[:10] = False; mask[-10:] = False; mask[:, :10] = False; mask[:, -10:] = False
        mask &= cv2.resize(observations["base_support"][pair].astype(np.uint8), (size, size),
                           interpolation=cv2.INTER_NEAREST) > 0
        inv = np.linalg.inv(cv2.getPerspectiveTransform(corners,
                        pixel_project(old_corners, ks[i], poses[i])[0].astype(np.float32)))
        xy, _ = pixel_project(world, ks[i], poses[i])
        uv = cv2.perspectiveTransform(xy.astype(np.float32).reshape(1, -1, 2), inv).reshape(size, size, 2)
        inside = (uv[..., 0] >= 1) & (uv[..., 0] < n-2) & (uv[..., 1] >= 1) & (uv[..., 1] < n-2)
        if not inside[mask].all():
            raise ValueError("Proposed geometry leaves the fixed scoring support")
        image = cv2.GaussianBlur(images[i], (0, 0), sigma*n/size)
        original = cv2.resize(image, (size, size))
        mean, std = original[mask].mean(0), original[mask].std(0).clip(.01)
        sampled = cv2.remap(image, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
        colors.append((sampled-mean)/std); masks.append(mask)
    colors, masks = np.asarray(colors), np.asarray(masks)
    count = masks[:len(fit_views)].sum(0)
    prototype = (colors[:len(fit_views)]*masks[:len(fit_views), ..., None]).sum(0)/np.maximum(count[..., None], 1)
    valid = masks[len(fit_views):] & (count >= 2)
    error = (colors[len(fit_views):]-prototype)**2
    if not valid.any():
        raise ValueError("No jointly observed receiving scoring support")
    return float(error[valid].mean())
