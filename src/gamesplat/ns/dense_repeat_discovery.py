"""Search local calibrated image charts for repeated appearance.

Local support comes from the capture's input point cloud. Dense image
comparisons need no repeat tracks, periodic atlas, or Splatfacto depth.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

SIZE = 33
CENTER = (SIZE - 1) // 2
CORE = 10
CORE_SLICE = slice(CENTER - CORE, CENTER + CORE + 1)
AXIS = np.linspace(-1., 1., SIZE)
GRID = np.stack(np.meshgrid(AXIS, AXIS), axis=-1)
ROTATIONS = np.asarray([[[1, 0], [0, 1]], [[0, -1], [1, 0]],
                        [[-1, 0], [0, -1]], [[0, 1], [-1, 0]]])


def _camera_stations(poses):
    centers = poses[:, :, 3]
    epsilon = max(float(np.linalg.norm(np.ptp(centers, axis=0))) * 2e-6, 1e-9)
    stations, assignments = [], []
    for center in centers:
        existing = np.flatnonzero(
            np.linalg.norm(np.asarray(stations).reshape(-1, 3) - center, axis=1) <= epsilon
        )
        if len(existing):
            assignments.append(int(existing[0]))
        else:
            assignments.append(len(stations))
            stations.append(center)
    return np.asarray(assignments)


def _fit_similarity(source, target):
    """Estimate a proper rotation, uniform scale and translation."""
    center_a, center_b = source.mean(0), target.mean(0)
    a, b = source - center_a, target - center_b
    variance = float((a * a).sum())
    if variance < 1e-12:
        return None
    u, values, vh = np.linalg.svd(b.T @ a)
    if values[1] < 0.025 * values[0]:
        return None
    signs = np.ones(3)
    signs[-1] = -1 if np.linalg.det(u @ vh) < 0 else 1
    rotation = (u * signs) @ vh
    scale = float(values @ signs / variance)
    return rotation, scale, center_b - scale * (rotation @ center_a)


def _normalized(image):
    image = image.astype(np.float32)
    centered = image - image.mean()
    return centered / max(float(np.linalg.norm(centered)), 1e-6)


def _filtered(image, sampling, size=SIZE):
    sigma = max(.55, .55 * size / max(sampling, 1))
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _descriptor(image):
    # Use a common low bandwidth for indexing, regardless of donor sharpness.
    small = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
    return _normalized(small).ravel()


def _agreement(a, b, pixels):
    a = _filtered(a, pixels, a.shape[0])
    b = _filtered(b, pixels, b.shape[0])
    brightness = float(np.sum(_normalized(a) * _normalized(b)))
    def gradient(image):
        return np.stack((cv2.Sobel(image, -1, 1, 0), cv2.Sobel(image, -1, 0, 1)))

    gradients = float(np.sum(_normalized(gradient(a)) * _normalized(gradient(b))))
    return .75 * brightness + .25 * gradients


def _site_geometry(points, span, seed):
    tree = cKDTree(points)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(points))
    for halfwidth in np.asarray([.012, .021, .035]) * span:
        cells = np.floor(points[order] / (halfwidth * .68)).astype(np.int64)
        _, unique = np.unique(cells, axis=0, return_index=True)
        anchors = order[np.sort(unique)[:1600]]
        distance, indices = tree.query(points[anchors], k=min(28, len(points)))
        for ident, dd, ids in zip(anchors, distance, indices):
            support = points[ids[dd <= halfwidth * 1.28]]
            if len(support) < 8:
                continue
            center = points[ident]
            average = support.mean(0)
            _, values, axes = np.linalg.svd(support - average, full_matrices=False)
            if values[1] < .16 * halfwidth * np.sqrt(len(support)) or values[2] > .26 * values[1]:
                continue
            n = axes[2] * (1 if axes[2, np.argmax(abs(axes[2]))] >= 0 else -1)
            center = center - n * ((center - average) @ n)
            axis = np.eye(3)[np.argmin(abs(n))]
            u = axis - n * (axis @ n)
            u /= np.linalg.norm(u)
            basis = np.column_stack((u, np.cross(n, u)))
            yield center, basis, float(halfwidth)


class _Capture:
    def __init__(self, data):
        self.training = data.manager.train_dataset
        self.masks = data.manager.train_dataparser_outputs.mask_filenames
        cameras = self.training.cameras
        self.names = np.asarray([p.name for p in self.training.image_filenames])
        self.poses = cameras.camera_to_worlds.detach().cpu().numpy().astype(np.float64) * [1, -1, -1, 1]
        self.centers = self.poses[:, :, 3]
        self.rotations = self.poses[:, :, :3]
        self.sizes = np.column_stack([cameras.width.cpu().numpy().ravel(), cameras.height.cpu().numpy().ravel()])
        self.focal = np.column_stack([cameras.fx.cpu().numpy().ravel(), cameras.fy.cpu().numpy().ravel()])
        self.principal = np.column_stack([cameras.cx.cpu().numpy().ravel(), cameras.cy.cpu().numpy().ravel()])
        self.stations = _camera_stations(self.poses)
        self.reserved = self.stations % 5 == 2

    @lru_cache(maxsize=320)
    def observation(self, index):
        image = cv2.imread(str(self.training.image_filenames[index]), cv2.IMREAD_GRAYSCALE)
        if image is None or tuple(image.shape[::-1]) != tuple(self.sizes[index]):
            raise ValueError(f"Image dimensions disagree with calibration for {self.names[index]}")
        mask = None if self.masks is None else cv2.imread(str(self.masks[index]), cv2.IMREAD_GRAYSCALE)
        if self.masks is not None and (mask is None or mask.shape != image.shape):
            raise ValueError(f"Mask dimensions disagree with calibration for {self.names[index]}")
        return image, mask

    def views(self, center, frame, halfwidth):
        # Project the four chart corners into every calibrated training frame.
        corners = center + halfwidth * np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) @ frame.T
        camera = np.einsum("vki,vpk->vpi", self.rotations, corners[None] - self.centers[:, None])
        z = camera[..., 2]
        pixels = camera[..., :2] / np.maximum(z[..., None], 1e-7)
        pixels = pixels * self.focal[:, None, :] + self.principal[:, None, :] - .5
        visible = (z > 0).all(1) & (pixels > 3).all((1, 2)) & (pixels < self.sizes[:, None, :] - 4).all((1, 2))
        u, v = pixels[:, 1] - pixels[:, 0], pixels[:, 2] - pixels[:, 0]
        jacobian = np.stack((u, v), -1)
        # Small principal dimension captures foreshortening in oblique views.
        area = abs(jacobian[:, 0, 0] * jacobian[:, 1, 1] - jacobian[:, 0, 1] * jacobian[:, 1, 0])
        sampling = area / np.maximum(np.sqrt(np.sum(jacobian ** 2, axis=(1, 2))), 1e-6)
        score = np.where(visible & (sampling >= 9), sampling, 0)
        return score

    def charts(self, center, frame, halfwidth, indices, scores, limit):
        planes = center + halfwidth * GRID @ frame.T
        rows, stations = [], set()
        for index in indices:
            station = int(self.stations[index])
            if station in stations:
                continue
            local = (planes - self.centers[index]) @ self.rotations[index]
            xy = local[:, :, :2] / local[:, :, 2:] * self.focal[index] + self.principal[index] - .5
            xy = xy.astype(np.float32)
            im, mask = self.observation(int(index))
            if mask is not None:
                valid = cv2.remap(mask, xy, None, cv2.INTER_NEAREST)
                if np.mean(valid > 127) < .98:
                    continue
            patch = cv2.remap(im, xy, None, cv2.INTER_LINEAR).astype(np.float32) / 255.
            if patch.std() < .012:
                continue
            rows.append((int(index), float(scores[index]), patch))
            stations.add(station)
            if len(rows) >= limit:
                break
        return rows


@dataclass
class _Chart:
    center: np.ndarray
    basis: np.ndarray
    halfwidth: float
    image: np.ndarray
    sampling: float
    fit_crops: list
    reserved_frames: list
    view_sampling: np.ndarray


def _build_library(capture, points, span, seed):
    library = []
    counts = Counter()
    for center, frame, halfwidth in _site_geometry(points, span, seed):
        counts["planes"] += 1
        score = capture.views(center, frame, halfwidth)
        choices = np.argsort(-score, kind="stable")
        fit = [i for i in choices if score[i] > 0 and not capture.reserved[i]]
        reserved = [i for i in choices if score[i] > 0 and capture.reserved[i]]
        if len(fit) < 3 or len(reserved) < 2:
            continue
        crops = capture.charts(center, frame, halfwidth, fit, score, 8)
        if len(crops) < 3:
            continue
        # Pick the view that agrees with the most other stations. A single
        # foreground occluder can produce a sharp but inconsistent chart.
        agreement = np.eye(len(crops), dtype=np.float32)
        for i, (_, q, patch) in enumerate(crops):
            for j in range(i):
                _, other_q, other = crops[j]
                agreement[i, j] = agreement[j, i] = _agreement(patch, other, min(q, other_q))
        good = agreement >= .62
        best = max(range(len(crops)), key=lambda i: (int(good[i].sum()), crops[i][1]))
        support = [row for row, keep in zip(crops, good[best]) if keep]
        if len(support) < 3:
            continue
        _, _, reference = crops[best]
        quality = float(np.median(sorted([row[1] for row in support], reverse=True)[:3]))
        library.append(_Chart(center, frame, halfwidth, reference, quality, support, reserved, score))
    return library, dict(counts)


def _discover_points(capture, points, maximum_candidates, seed):
    """Produce dense, multi-view-verified matches in the production fitter schema."""
    span = float(np.linalg.norm(np.ptp(capture.centers, axis=0)))
    if len(points) < 16 or span <= 0:
        return {}, [], {"input_points": len(points)}
    library, stats = _build_library(capture, points, span, seed)
    stats.update(input_points=len(points), charts=len(library))
    print(f"Dense library: {stats}", flush=True)
    if len(library) < 2:
        return {}, [], stats
    aliases = np.asarray([
        _descriptor(np.rot90(chart.image, k)[CORE_SLICE, CORE_SLICE])
        for chart in library for k in range(4)
    ])
    index = cKDTree(aliases)
    query = aliases[::4]
    _, nearest = index.query(query, k=min(len(aliases), 52), workers=4)
    xy = np.stack(np.meshgrid(np.linspace(-.57, .57, 9), np.linspace(-.57, .57, 9)), axis=-1).reshape(-1, 2)
    proposed = []
    hypotheses = 0
    for receiver_id, options in enumerate(nearest):
        receiver = library[receiver_id]
        if receiver.sampling < 11:
            continue
        target = receiver.image[CORE_SLICE, CORE_SLICE]
        core_sampling = receiver.sampling * len(target) / SIZE
        target_filtered = _filtered(target, core_sampling, len(target))
        matches = []
        ranked = []
        for encoded in options:
            donor_id, quarter = divmod(int(encoded), 4)
            donor = library[donor_id]
            ratio = donor.sampling / receiver.sampling
            distance = np.linalg.norm(donor.center - receiver.center)
            if ratio < 1.18 or abs(np.log(receiver.halfwidth / donor.halfwidth)) > .65 or (
                    distance < 2.6 * max(receiver.halfwidth, donor.halfwidth)):
                continue
            rotated = np.rot90(donor.image, quarter)
            filtered = _filtered(rotated.copy(), receiver.sampling)
            response = cv2.matchTemplate(filtered, target_filtered, cv2.TM_CCOEFF_NORMED)
            _, peak, _, loc = cv2.minMaxLoc(response)
            if peak < .72:
                continue
            x, y = loc
            core = rotated[y:y + len(target), x:x + len(target)]
            agreement = _agreement(core, target, core_sampling)
            if agreement >= .72:
                ranked.append((agreement, ratio, donor, quarter, loc, core))
        if not ranked:
            continue
        hypotheses += len(ranked)
        reserved_crops = capture.charts(receiver.center, receiver.basis, receiver.halfwidth,
                                        receiver.reserved_frames, receiver.view_sampling, 7)
        for agreement, ratio, donor, quarter, loc, core in sorted(ranked, key=lambda row: -row[0])[:6]:
            fit_views = [frame for frame, q, image in receiver.fit_crops
                         if _agreement(core, image[CORE_SLICE, CORE_SLICE], q * len(target) / SIZE) >= .68]
            verified = [{"frame": frame, "dense_score": value} for frame, q, image in reserved_crops
                        if (value := _agreement(core, image[CORE_SLICE, CORE_SLICE], q * len(target) / SIZE)) >= .70]
            if len(fit_views) < 3 or len(verified) < 2:
                continue
            shift = (np.asarray(loc) - (CENTER - CORE)) / CENTER
            source = donor.center + donor.halfwidth * ((xy + shift) @ ROTATIONS[quarter].T) @ donor.basis.T
            dest = receiver.center + receiver.halfwidth * xy @ receiver.basis.T
            fit = _fit_similarity(source, dest)
            if fit is None:
                continue
            rotation, scale, translation = fit
            if not .55 <= scale <= 1.85:
                continue
            confidence = float(np.median([item["dense_score"] for item in verified]))
            priority = min(2., np.log2(ratio)) * confidence
            matches.append((priority, source, dest, rotation, scale, translation, min(ratio, 8.),
                            [row[0] for row in donor.fit_crops], fit_views, verified))
        if matches:
            proposed.append(max(matches, key=lambda row: row[0]))
    stats.update(photometric_hypotheses=hypotheses, multi_view_receivers=len(proposed))

    world, seen, candidates, neighborhoods = [], [], [], []
    for priority, source, dest, rotation, scale, translation, ratio, donor_views, fit_views, verified in sorted(
        proposed, key=lambda row: -row[0]
    ):
        center = dest.mean(0)
        radius = float(np.linalg.norm(dest - center, axis=1).max())
        if any(np.linalg.norm(center - c) < .65 * (radius + r) for c, r in neighborhoods):
            continue
        neighborhoods.append((center, radius))
        start = len(world)
        world.extend(source)
        world.extend(dest)
        seen.extend([donor_views] * len(source))
        seen.extend([fit_views] * len(dest))
        candidates.append({
            "candidate_index": len(candidates),
            "source_ids": list(range(start, start + len(source))),
            "receiver_ids": list(range(start + len(source), len(world))),
            "rotation": rotation.tolist(), "translation": translation.tolist(), "scale": scale,
            "donor_sampling_ratio": ratio, "receiver_radius": radius, "score": priority,
            "reserved_verification": {"views": verified},
        })
        if len(candidates) >= maximum_candidates:
            break
    stats["verified_candidates"] = len(candidates)
    tracks = {
        "training_names": capture.names, "poses": capture.poses,
        "camera_stations": capture.stations, "means": np.asarray(world, dtype=np.float32).reshape(-1, 3),
        "views": np.concatenate(seen) if seen else np.empty(0, dtype=np.int64),
        "offsets": np.r_[0, np.cumsum([len(row) for row in seen], dtype=np.int64)],
    }
    k = np.repeat(np.eye(3)[None], len(capture.names), axis=0)
    k[:, 0, 0], k[:, 1, 1] = capture.focal.T
    k[:, 0, 2], k[:, 1, 2] = capture.principal.T
    tracks["intrinsics"] = k
    return tracks, candidates, stats


def discover_dense_repeats(data, maximum_candidates, seed):
    """Discover repeat correspondences from calibrated, undistorted training images."""
    xyz = data.manager.train_dataparser_outputs.metadata.get("points3D_xyz")
    if xyz is None:
        return {}, [], {"reason": "Dense matching requires a calibrated input point cloud"}
    training = data.manager.train_dataset
    distortion = training.cameras.distortion_params
    if distortion is not None and distortion.abs().max().item() > 1e-8:
        raise ValueError("Dense repeat discovery requires undistorted perspective images")

    calibration = json.loads((data.dataset_path / "transforms.json").read_text())
    names = {path.name for path in training.image_filenames}
    declared = {Path(path).name for path in calibration.get("train_filenames", [])}
    held_out = {Path(path).name for split in ("val_filenames", "test_filenames")
                for path in calibration.get(split, [])}
    if "train_filenames" in calibration and names != declared:
        raise ValueError("Dense discovery cameras differ from the declared training split")
    if names & held_out:
        raise ValueError("Dense discovery requires training images disjoint from evaluation splits")

    points = xyz.detach().cpu().numpy()
    capture = _Capture(data)
    try:
        return _discover_points(capture, points[np.isfinite(points).all(1)], maximum_candidates, seed)
    finally:
        capture.observation.cache_clear()
