"""Automatic, image-only discovery of repeated material patches.

This is a proposal/verification stage, not a material segmenter or splat refiner.
Matches are between disjoint regions of the SAME frame: ordinary temporal
tracking of a single surface cannot masquerade as material repetition.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .io import save_image, write_json


@dataclass
class RepeatConfig:
    patch_size: int = 80
    max_features: int = 5000
    max_proposals: int = 700
    max_pairs: int = 12
    min_inliers: int = 7
    min_correlation: float = 0.82
    min_gradient_correlation: float = 0.55


def correlation(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-10))


def verify_patch(image, valid, source_box, homography, cfg):
    """Verify a homography on dense held-out pixels, rejecting collapsed warps."""
    x, y, size, _ = source_box
    h, w = image.shape[:2]
    if x < 0 or y < 0 or size < 1 or x + size > w or y + size > h:
        return None
    corners = np.float32([[x, y], [x + size, y], [x + size, y + size], [x, y + size]])
    if not np.isfinite(homography).all():
        return None
    projected = cv2.perspectiveTransform(corners[None], homography)[0]
    if not np.isfinite(projected).all() or not cv2.isContourConvex(projected):
        return None
    area = abs(cv2.contourArea(projected))
    if not 0.2 * size**2 < area < 5 * size**2:
        return None
    if (projected < 2).any() or (projected[:, 0] >= w - 2).any() or (
        projected[:, 1] >= h - 2
    ).any():
        return None
    intersection, _ = cv2.intersectConvexConvex(corners, projected.astype(np.float32))
    if intersection > 0.02 * min(size**2, area):
        return None
    yy, xx = np.mgrid[y:y + size, x:x + size].astype(np.float32)
    coordinates = np.stack([xx, yy], axis=-1)
    target_xy = cv2.perspectiveTransform(coordinates.reshape(1, -1, 2), homography)
    target_xy = target_xy.reshape(size, size, 2)
    warped_valid = cv2.remap(valid, target_xy[..., 0], target_xy[..., 1], cv2.INTER_NEAREST)
    source_valid = valid[y:y + size, x:x + size]
    if np.mean((warped_valid > 0) & (source_valid > 0)) < 0.98:
        return None
    source = image[y:y + size, x:x + size]
    target = cv2.remap(image, target_xy[..., 0], target_xy[..., 1], cv2.INTER_LINEAR)
    sg = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tg = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Constant-color surfaces have no evidence of a shared authored texture.
    if min(sg.std(), tg.std()) < 8:
        return None
    # Correlation is insensitive to an affine brightness change. Compare both
    # fine and coarse structure; descriptor agreement alone is insufficient.
    dense = correlation(sg[::2, 1::2], tg[::2, 1::2])
    coarse = correlation(cv2.GaussianBlur(sg, (0, 0), 2),
                         cv2.GaussianBlur(tg, (0, 0), 2))
    gradients = []
    for g in (sg, tg):
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        gradients.append(np.stack([gx, gy], axis=-1)[2:-2, 2:-2])
    grad = correlation(*gradients)
    if dense < cfg.min_correlation or coarse < cfg.min_correlation or (
        grad < cfg.min_gradient_correlation
    ):
        return None
    return {
        "source_box": list(map(int, source_box)),
        "target_quad": projected.tolist(),
        "homography": homography.tolist(),
        "correlation": dense,
        "coarse_correlation": coarse,
        "gradient_correlation": grad,
    }


def discover_repeats(image, valid=None, cfg=None):
    """Find verified local repeat mappings, with no clicks or material labels."""
    cfg = cfg or RepeatConfig()
    if image is None or image.ndim != 3:
        raise ValueError("Expected a BGR image")
    if (cfg.patch_size < 24 or cfg.max_proposals < 1 or cfg.min_inliers < 4
            or cfg.max_pairs < 1 or cfg.max_features < cfg.min_inliers
            or not 0 < cfg.min_correlation <= 1
            or not 0 < cfg.min_gradient_correlation <= 1):
        raise ValueError("Invalid repeat detector configuration")
    h, w = image.shape[:2]
    valid = np.full((h, w), 255, np.uint8) if valid is None else valid
    if valid.shape != (h, w):
        raise ValueError("Mask dimensions do not match the image")
    sift = cv2.SIFT_create(nfeatures=cfg.max_features, contrastThreshold=0.015)
    keypoints, desc = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), valid)
    stats = {"keypoints": len(keypoints), "tested_proposals": 0, "verified_pairs": 0}
    if desc is None or len(desc) < cfg.min_inliers:
        return [], stats
    desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    points = np.float32([k.pt for k in keypoints])
    sizes = np.float32([k.size for k in keypoints])
    angles = np.float32([k.angle for k in keypoints])
    neighbors = cv2.BFMatcher().knnMatch(desc, desc, k=min(12, len(desc)))
    seeds = []
    for i, group in enumerate(neighbors):
        for m in group:
            j = m.trainIdx
            if j <= i or m.distance > 0.32:
                continue
            if np.linalg.norm(points[i] - points[j]) < cfg.patch_size * 1.4:
                continue
            ratio = sizes[j] / sizes[i]
            if 0.5 < ratio < 2:
                seeds.append((m.distance, i, j))
    seeds.sort()
    pairs = []
    attempted = set()
    for _, i, j in seeds:
        size = cfg.patch_size
        x, y = np.round(points[i] - size / 2).astype(int)
        if x < 2 or y < 2 or x + size >= w - 2 or y + size >= h - 2:
            continue
        # Limit repeated attempts at almost the same patch mapping.
        signature = tuple(np.round(np.r_[points[i], points[j]] / (size / 4)).astype(int))
        if signature in attempted:
            continue
        attempted.add(signature)
        if any(np.linalg.norm(points[i] - np.array(p["source_box"][:2]) - size / 2)
               < size * 0.6 and np.linalg.norm(points[j] - np.mean(p["target_quad"], axis=0))
               < size * 0.8 for p in pairs):
            continue
        stats["tested_proposals"] += 1
        if stats["tested_proposals"] > cfg.max_proposals:
            stats["tested_proposals"] -= 1
            break
        ids = np.flatnonzero((points[:, 0] >= x) & (points[:, 0] < x + size)
                             & (points[:, 1] >= y) & (points[:, 1] < y + size))
        if len(ids) < cfg.min_inliers:
            continue
        theta = np.deg2rad(angles[j] - angles[i])
        scale = sizes[j] / sizes[i]
        rotation = scale * np.array([[np.cos(theta), -np.sin(theta)],
                                     [np.sin(theta), np.cos(theta)]], np.float32)
        predicted = (points[ids] - points[i]) @ rotation.T + points[j]
        targets = np.flatnonzero(np.linalg.norm(points - points[j], axis=1) < size * scale)
        if len(targets) < cfg.min_inliers:
            continue
        distance = np.linalg.norm(desc[ids, None] - desc[targets][None], axis=-1)
        position_error = np.linalg.norm(predicted[:, None] - points[targets][None], axis=-1)
        distance[position_error > max(12, 0.22 * size * scale)] = np.inf
        a, b = np.unravel_index(np.argsort(distance, axis=None), distance.shape)
        used_a, used_b, assignments = set(), set(), []
        for aa, bb in zip(a, b):
            if distance[aa, bb] > 0.38:
                break
            if aa not in used_a and bb not in used_b:
                used_a.add(aa)
                used_b.add(bb)
                assignments.append((ids[aa], targets[bb]))
        if len(assignments) < cfg.min_inliers:
            continue
        si, ti = np.array(assignments).T
        cv2.setRNGSeed(42)
        H, inliers = cv2.findHomography(points[si], points[ti], cv2.RANSAC, 2.0,
                                       maxIters=1000)
        if H is None or inliers.sum() < cfg.min_inliers:
            continue
        keep = inliers[:, 0].astype(bool)
        support = abs(cv2.contourArea(cv2.convexHull(points[si[keep]])))
        if support < 0.12 * size**2:
            continue
        verified = verify_patch(image, valid, (x, y, size, size), H, cfg)
        if verified is None:
            continue
        verified["inliers"] = int(inliers.sum())
        pairs.append(verified)
        if len(pairs) >= cfg.max_pairs:
            break
    stats["verified_pairs"] = len(pairs)
    return pairs, stats


def write_repeat_report(dataset: Path, output: Path, cfg=None):
    """Analyze prepared frames and write image-space mappings and QA images."""
    cfg = cfg or RepeatConfig()
    if output.exists():
        raise FileExistsError(f"Repeat report already exists: {output}")
    paths = sorted((dataset / "images").glob("*.png"))
    if not paths:
        raise ValueError("Dataset has no PNG frames")
    output.mkdir(parents=True)
    frames = []
    total = 0
    for path in paths:
        image = cv2.imread(str(path))
        mask_path = dataset / "masks" / path.name
        valid = cv2.imread(str(mask_path), 0)
        if valid is None:
            raise ValueError(f"Missing valid-scene mask: {mask_path}")
        pairs, stats = discover_repeats(image, valid, cfg)
        print(f"{path.name}: {stats}", flush=True)
        frame = {"file": path.name, "image_size": list(image.shape[:2]),
                 "statistics": stats, "pairs": pairs}
        frames.append(frame)
        total += len(pairs)
        if pairs:
            annotated = image.copy()
            tiles = []
            for index, pair in enumerate(pairs):
                x, y, size, _ = pair["source_box"]
                color = tuple(int(v) for v in np.random.default_rng(index).integers(60, 256, 3))
                cv2.rectangle(annotated, (x, y), (x + size, y + size), color, 2)
                quad = np.int32(pair["target_quad"])
                cv2.polylines(annotated, [quad], True, color, 2)
                cv2.putText(annotated, str(index), (x, y - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                H = np.asarray(pair["homography"])
                yy, xx = np.mgrid[y:y + size, x:x + size].astype(np.float32)
                xy = cv2.perspectiveTransform(np.stack([xx, yy], -1).reshape(1, -1, 2), H)
                xy = xy.reshape(size, size, 2)
                target = cv2.remap(image, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
                tile = np.concatenate([image[y:y + size, x:x + size], target], axis=1)
                tile = cv2.resize(tile, (320, 160))
                cv2.putText(tile, f"{index}: corr={pair['correlation']:.2f}", (4, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                tiles.append(tile)
            save_image(output / f"{path.stem}-locations.png", annotated)
            save_image(output / f"{path.stem}-pairs.png", np.concatenate(tiles, axis=0))
    report = {
        "dataset": str(dataset.resolve()), "frames": frames,
        "configuration": asdict(cfg),
        "verified_pair_count": total,
        "scope": "automatic same-frame local appearance repetition; no material IDs or 3D mapping",
        "limitations": ["Pairs are not yet verified across multiple views.",
                        "No splat refinement or reconstruction improvement has been tested.",
                        "Separate pairs and frames can rediscover the same physical repetitions."],
    }
    write_json(output / "repeat_report.json", report)
    return {"report": str((output / "repeat_report.json").resolve()),
            "frames": len(frames), "verified_pairs": total}
