"""Feature tracks from calibrated RGB frames, with no scene-model depth."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    xy: np.ndarray
    descriptors: np.ndarray
    scale: np.ndarray


def extract(gray, detector, mask=None):
    keypoints, descriptors = detector.detectAndCompute(gray, mask)
    if descriptors is None:
        return Features(
            np.empty((0, 2), np.float32), np.empty((0, 128), np.float32), np.empty(0, np.float32)
        )
    xy = np.asarray([point.pt for point in keypoints], np.float32) + 0.5
    scale = np.array([point.size for point in keypoints], np.float32)
    descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-6)
    np.sqrt(descriptors, out=descriptors)
    return Features(xy, descriptors, scale)


def skew(point):
    x, y, z = point
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], np.float64)


def fundamental(first, second, k_first, k_second):
    """World poses store the OpenCV right/down/forward camera axes."""
    a, b = first[:, :3], second[:, :3]
    translation = b.T @ (first[:, 3] - second[:, 3])
    return np.linalg.inv(k_second).T @ skew(translation) @ (b.T @ a) @ np.linalg.inv(k_first)


def nearest_index(descriptors):
    if len(descriptors) < 8:
        return None
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 64})
    matcher.add([descriptors])
    matcher.train()
    return matcher


def visible_in_both(source, target, target_index, f_matrix, max_distance):
    """Select distinctive descriptor matches after checking epipolar distance."""
    if not len(source.xy) or target_index is None:
        return {}
    guesses = target_index.knnMatch(source.descriptors, k=8)
    source_h = np.column_stack((source.xy, np.ones(len(source.xy))))
    target_h = np.column_stack((target.xy, np.ones(len(target.xy))))
    a_lines = source_h @ f_matrix.T
    a_norm = np.linalg.norm(a_lines[:, :2], axis=1)
    b_lines = target_h @ f_matrix
    b_norm = np.linalg.norm(b_lines[:, :2], axis=1)
    matches = {}
    for i, options in enumerate(guesses):
        if a_norm[i] < 1e-12:
            continue
        inliers = []
        for option in options:
            if option.distance > 0.53:
                break
            j = option.trainIdx
            product = abs(float(target_h[j] @ a_lines[i]))
            if product > max_distance * min(a_norm[i], b_norm[j]):
                continue
            inliers.append((option.distance, j))
            if len(inliers) == 2:
                break
        if inliers and (len(inliers) == 1 or inliers[0][0] < 0.84 * inliers[1][0]):
            distance, j = inliers[0]
            matches[i] = j, distance
    return matches


def pair_matches(first, second, pose_a, pose_b, k_a, k_b, index_a, index_b, max_distance=1.8):
    if np.linalg.norm(pose_a[:, 3] - pose_b[:, 3]) < 1e-5:
        return []
    f = fundamental(pose_a, pose_b, k_a, k_b)
    forward = visible_in_both(first, second, index_b, f, max_distance)
    reverse = visible_in_both(second, first, index_a, f.T, max_distance)
    return [
        (i, j, distance) for i, (j, distance) in forward.items() if reverse.get(j, (-1,))[0] == i
    ]


def project(points, poses, intrinsics):
    camera = np.einsum("nki,nk->ni", poses[:, :, :3], points - poses[:, :, 3])
    xyw = np.einsum("nij,nj->ni", intrinsics, camera)
    return xyw[:, :2] / np.maximum(xyw[:, 2:], 1e-12), camera[:, 2]


def fit_track(xy, poses, intrinsics, max_error=2.2, min_angle=1.25):
    homog = np.column_stack((xy, np.ones(len(xy))))
    camera_rays = np.linalg.solve(intrinsics, homog[..., None]).squeeze(-1)
    world_rays = np.einsum("nij,nj->ni", poses[:, :, :3], camera_rays)
    world_rays /= np.linalg.norm(world_rays, axis=1, keepdims=True)
    centers = poses[:, :, 3]
    ray_dot = world_rays @ world_rays.T
    normals = np.eye(3)[None] - world_rays[:, :, None] * world_rays[:, None, :]
    rhs = np.einsum("nij,nj->ni", normals, centers)
    mask = np.ones(len(xy), bool)

    def solve(ids):
        try:
            return np.linalg.solve(normals[ids].sum(0), rhs[ids].sum(0))
        except np.linalg.LinAlgError:
            return None

    for _ in range(4):
        if mask.sum() < 3 or ray_dot[np.ix_(mask, mask)].min() > np.cos(np.deg2rad(min_angle)):
            return None
        point = solve(mask)
        if point is None:
            return None
        pixels, depth = project(point, poses, intrinsics)
        errors = np.linalg.norm(xy - pixels, axis=-1)
        keep = (errors <= max_error) & (depth > 0)
        if keep.sum() >= 3:
            if np.array_equal(keep, mask):
                sampling = np.sqrt(intrinsics[:, 0, 0] * intrinsics[:, 1, 1]) / np.maximum(
                    depth, 1e-8
                )
                return point, mask, errors[mask], sampling[mask]
            mask = keep
        else:
            worst = np.where(mask, errors, -1).argmax()
            mask[worst] = False
    return None


def camera_stations(poses):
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


def view_graph(poses, stations, neighbors=7):
    groups = {i: np.flatnonzero(stations == i) for i in np.unique(stations)}
    stations_order = list(groups)
    representatives = np.asarray([poses[groups[i][0], :, 3] for i in stations_order])
    graph = [set() for _ in poses]
    for a, pose in enumerate(poses):
        distances = np.linalg.norm(representatives - pose[:, 3], axis=1)
        usable = []
        for k, station in enumerate(stations_order):
            if station == stations[a] or distances[k] < 1e-8:
                continue
            group = groups[station]
            scores = poses[group, :, 2] @ pose[:, 2]
            best = int(scores.argmax())
            alignment = float(scores[best])
            if alignment >= 0.66:
                usable.append((distances[k] / alignment**3, int(group[best])))
        for _, b in sorted(usable)[:neighbors]:
            first, second = min(a, b), max(a, b)
            graph[first].add(second)
    return [sorted(rows) for rows in graph]


def track_features(features, poses, intrinsics, graph, max_distance=2.0):
    """Merge mutual matches into tracks with at most one point per frame."""
    starts = np.r_[0, np.cumsum([len(item.xy) for item in features])]
    frame_of = np.repeat(np.arange(len(features)), np.diff(starts))
    if len(frame_of) == 0:
        return [], {"observations": 0, "links": 0, "track_components": 0}
    parent = np.arange(len(frame_of), dtype=np.int32)
    lengths = np.ones(len(frame_of), dtype=np.int32)
    frames_by_root = {}
    xy = np.concatenate([item.xy for item in features])
    descriptors = np.concatenate([item.descriptors for item in features])
    index = [nearest_index(item.descriptors) for item in features]
    edges = []
    for a, first in enumerate(features):
        for b in graph[a]:
            matches = pair_matches(
                first,
                features[b],
                poses[a],
                poses[b],
                intrinsics[a],
                intrinsics[b],
                index[a],
                index[b],
                max_distance=max_distance,
            )
            edges.extend(
                (distance, int(starts[a] + i), int(starts[b] + j)) for i, j, distance in matches
            )
        if a % 24 == 23:
            print(
                f"Matched frame {a + 1}/{len(features)} with {len(edges)} accepted links",
                flush=True,
            )
    del index

    def find(i):
        j = i
        while j != parent[j]:
            j = int(parent[j])
        while i != j:
            k = int(parent[i])
            parent[i] = j
            i = k
        return j

    for _, a, b in sorted(edges):
        a, b = find(a), find(b)
        if a == b:
            continue
        used_a = frames_by_root.get(a, 1 << int(frame_of[a]))
        used_b = frames_by_root.get(b, 1 << int(frame_of[b]))
        if used_a & used_b:
            continue
        if lengths[b] > lengths[a]:
            a, b = b, a
        parent[b] = a
        lengths[a] += lengths[b]
        frames_by_root[a] = used_a | used_b
        frames_by_root.pop(b, None)

    components = {}
    for i in range(len(parent)):
        root = find(i)
        if lengths[root] >= 3:
            components.setdefault(root, []).append(i)
    tracks = []
    for members in components.values():
        members = np.asarray(members, np.int32)
        frames = frame_of[members]
        fitted = fit_track(xy[members], poses[frames], intrinsics[frames])
        if fitted is None:
            continue
        point, mask, errors, sampling = fitted
        members, frames = members[mask], frames[mask]
        descriptor = descriptors[members].mean(0)
        descriptor /= max(np.linalg.norm(descriptor), 1e-8)
        tracks.append((point, descriptor, frames, xy[members], sampling, errors))
    return tracks, {
        "observations": len(frame_of),
        "links": len(edges),
        "track_components": len(components),
    }


def pack_tracks(tracks, discovery_frames):
    starts = np.r_[0, np.cumsum([len(row[2]) for row in tracks])]
    discovery_frames = np.asarray(discovery_frames)
    return {
        "means": np.array([row[0] for row in tracks], dtype=np.float32).reshape(-1, 3),
        "descriptors": np.array([row[1] for row in tracks], dtype=np.float32).reshape(-1, 128),
        "offsets": starts,
        "views": np.concatenate([discovery_frames[row[2]] for row in tracks])
        if tracks
        else np.zeros(0, int),
        "pixels": np.concatenate([row[3] for row in tracks]) if tracks else np.zeros((0, 2)),
        "sampling": np.concatenate([row[4] for row in tracks]) if tracks else np.zeros(0),
        "reprojection_error": np.concatenate([row[5] for row in tracks]) if tracks else np.zeros(0),
    }
