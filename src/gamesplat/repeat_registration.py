"""Find repeated local 3D configurations among triangulated image features."""

from itertools import pairwise

import cv2
import numpy as np

from .calibrated_tracks import project


def fit_similarity(source, target):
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


def transform(points, model):
    rotation, scale, translation = model
    return points @ rotation.T * scale + translation


def nearest(values, query, count, checks=80):
    index = cv2.flann_Index(
        np.ascontiguousarray(values, dtype=np.float32), {"algorithm": 1, "trees": 5}
    )
    return index.knnSearch(
        np.ascontiguousarray(query, dtype=np.float32),
        min(count, len(values)),
        params={"checks": checks},
    )


def unique_support(ids_a, ids_b, pixel_errors, limit):
    available = np.flatnonzero(pixel_errors < limit)
    selected, used_a, used_b = [], set(), set()
    for index in available[np.argsort(pixel_errors[available], kind="stable")]:
        a, b = ids_a[index], ids_b[index]
        if a in used_a or b in used_b:
            continue
        used_a.add(a)
        used_b.add(b)
        selected.append(index)
    return np.asarray(selected, int)


def geometric_consensus(means, a, b, ids_a, ids_b, radius, rng):
    source, target = means[ids_a], means[ids_b]
    limit = 0.065 * radius
    extent = np.linalg.norm(means[a] - means[b])
    if extent < 1.35 * radius:
        return None
    weights = np.minimum(
        np.linalg.norm(source - means[a], axis=-1), np.linalg.norm(target - means[b], axis=-1)
    )
    pair_options = np.flatnonzero(weights > 0.10 * radius)
    if len(pair_options) < 5:
        return None
    best = None
    anchor = 0
    for pair in rng.integers(len(pair_options), size=(32, 2)):
        p, q = pair_options[pair]
        if ids_a[p] == ids_a[q] or ids_b[p] == ids_b[q]:
            continue
        model = fit_similarity(source[[anchor, p, q]], target[[anchor, p, q]])
        if model is None or not 0.55 <= model[1] <= 1.85:
            continue
        errors = np.linalg.norm(transform(source, model) - target, axis=-1)
        selected = unique_support(ids_a, ids_b, errors, limit)
        if len(selected) < 7:
            continue
        score = len(selected) - float(np.mean(errors[selected])) / max(limit, 1e-10)
        if best is None or score > best[0]:
            best = score, selected
    if best is None:
        return None
    selected = best[1]
    model = fit_similarity(source[selected], target[selected])
    if model is None or not 0.55 <= model[1] <= 1.85:
        return None
    errors = np.linalg.norm(transform(source, model) - target, axis=-1)
    selected = unique_support(ids_a, ids_b, errors, limit)
    if len(selected) < 7 or np.median(errors[selected]) > 0.045 * radius:
        return None
    a_ids, b_ids = ids_a[selected], ids_b[selected]
    centered = means[b_ids] - means[b_ids].mean(0)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular[1] / np.sqrt(len(selected)) < 0.075 * radius:
        return None
    return model, a_ids, b_ids, float(np.median(errors[selected]))


def repeat_hypotheses(data, *, maximum_seeds=2500, maximum_candidates=90):
    means, descriptors = data["means"], data["descriptors"]
    if len(means) < 80:
        return
    offsets = data["offsets"]
    peak = np.array(
        [np.max(data["sampling"][start:stop]) for start, stop in pairwise(offsets)]
    )
    rng = np.random.default_rng(46)
    local, sq_distance = nearest(means, means, 36)
    extent = np.sqrt(sq_distance[:, -1]).clip(min=1e-5)
    neighbors, squared = nearest(descriptors, descriptors, 48, checks=90)
    global_candidates = []
    shortlist = screening = 0
    seen_pairs = set()
    seed_order = np.argsort(-np.diff(offsets), kind="stable")
    seed_order = np.concatenate(
        (seed_order[: len(seed_order) // 3], rng.permutation(seed_order[len(seed_order) // 3 :]))
    )
    for a in seed_order:
        for b, difference in zip(neighbors[a], squared[a]):
            if a == b or difference > 0.24:
                continue
            a, b = int(a), int(b)
            # The seed endpoint with finer sampling supplies the donor.
            if peak[a] < 1.18 * peak[b] or np.linalg.norm(means[a] - means[b]) < 1.4 * max(
                extent[a], extent[b]
            ):
                continue
            pair = a, b
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            circle = local[a, 1:]
            matches = neighbors[circle]
            validity = (squared[circle] < 0.205) & np.isin(matches, local[b, 1:])
            ia, ib = np.nonzero(validity)
            if len(ia) < 6 or len(np.unique(ia)) < 6 or len(np.unique(matches[ia, ib])) < 6:
                continue
            screening += 1
            candidates_a = np.r_[a, circle[ia]]
            candidates_b = np.r_[b, matches[ia, ib]]
            outcome = geometric_consensus(means, a, b, candidates_a, candidates_b, extent[b], rng)
            if outcome is None:
                if screening >= maximum_seeds:
                    break
                continue
            model, ids_a, ids_b, error = outcome
            rotation, scale, translation = model
            quality = float(np.median(peak[ids_a] / (scale * peak[ids_b])))
            if quality >= 1.18:
                center = means[ids_b].mean(0)
                radius = float(np.linalg.norm(means[ids_b] - center, axis=-1).max())
                score = len(ids_a) * np.log2(min(quality, 4.5)) / (1 + error / (0.05 * extent[b]))
                global_candidates.append(
                    {
                        "source_ids": ids_a.tolist(),
                        "receiver_ids": ids_b.tolist(),
                        "rotation": rotation.tolist(),
                        "translation": translation.tolist(),
                        "scale": scale,
                        "geometry_error": error,
                        "receiver_radius": radius,
                        "donor_sampling_ratio": quality,
                        "score": float(score),
                    }
                )
            if screening >= maximum_seeds:
                break
        if screening >= maximum_seeds:
            break
    selected = []
    for item in sorted(global_candidates, key=lambda row: -row["score"]):
        center = means[item["receiver_ids"]].mean(0)
        radius = item["receiver_radius"]
        if any(
            np.linalg.norm(center - previous) < 0.65 * (radius + size)
            for previous, size in selected
        ):
            continue
        selected.append((center, radius))
        yield item
        shortlist += 1
        if shortlist >= maximum_candidates:
            return


def verify_in_reserved_frames(data, candidate, read_features):
    means, descriptors, starts = data["means"], data["descriptors"], data["offsets"]
    source = np.asarray(candidate["source_ids"])
    receiver = np.asarray(candidate["receiver_ids"])
    model = (
        np.asarray(candidate["rotation"]),
        candidate["scale"],
        np.asarray(candidate["translation"]),
    )
    world = transform(means[source], model)
    reference_views = np.unique(
        np.concatenate([data["views"][starts[i] : starts[i + 1]] for i in receiver])
    )
    reserved = data["development_frames"]
    relative_centers = (
        data["poses"][reserved, None, :, 3] - data["poses"][reference_views][None, :, :, 3]
    )
    distance = np.linalg.norm(relative_centers, axis=-1)
    angular_overlap = data["poses"][reserved, :, 2] @ data["poses"][reference_views, :, 2].T
    spacing = np.linalg.norm(np.ptp(data["poses"][:, :, 3], axis=0))
    plausible = np.where(
        angular_overlap >= 0.70, distance / np.maximum(angular_overlap, 0.01) ** 2, np.inf
    )
    view_scores = plausible.min(axis=1)
    nearby = np.flatnonzero(view_scores <= 0.21 * spacing)
    adjacent = reserved[nearby[np.argsort(view_scores[nearby], kind="stable")[:45]]]
    scores, heldout_hits = [], set()
    for i in adjacent:
        pixels, depth = project(
            world,
            np.repeat(data["poses"][i : i + 1], len(world), axis=0),
            np.repeat(data["intrinsics"][i : i + 1], len(world), axis=0),
        )
        inside = (
            (pixels > 5).all(-1)
            & (pixels < np.array([data["widths"][i] - 5, data["heights"][i] - 5])).all(-1)
            & (depth > 0)
        )
        if inside.sum() < 6:
            continue
        features = read_features(int(i))
        if not len(features.xy):
            continue
        hits, error, used = [], [], set()
        for j in np.flatnonzero(inside):
            distance = np.linalg.norm(features.xy - pixels[j], axis=-1)
            nearby = np.flatnonzero(distance <= 6.0)
            if not len(nearby):
                continue
            difference = np.linalg.norm(
                features.descriptors[nearby] - descriptors[source[j]], axis=-1
            )
            valid = difference <= 0.46
            if not valid.any():
                continue
            weights = np.where(valid, difference + 0.035 * distance[nearby], np.inf)
            position = nearby[weights.argmin()]
            if position in used:
                continue
            used.add(position)
            error.append(float(distance[position]))
            hits.append(int(j))
        if len(hits) >= 5 and np.median(error) <= 3.0:
            scores.append(
                {
                    "frame": int(i),
                    "inliers": len(hits),
                    "median_pixel_error": float(np.median(error)),
                    "landmarks": hits,
                }
            )
            heldout_hits.update(hits)
    if len(scores) < 2 or len(heldout_hits) < max(6, 0.45 * len(source)):
        return None
    return {
        "views": scores,
        "landmarks_seen": len(heldout_hits),
        "median_pixel_error": float(np.median([row["median_pixel_error"] for row in scores])),
    }
