"""Rank color transfers using the error recovered on reserved training views."""

import cv2
import numpy as np

from .texture_prior import local_jacobian, masked_blur


def footprint_filter(image, source, target):
    """Approximate source-to-target pixel integration in canonical coordinates."""
    source_inverse, target_inverse = np.linalg.inv(source), np.linalg.inv(target)
    covariance = (target_inverse @ target_inverse.T - source_inverse @ source_inverse.T) / 6
    values, vectors = np.linalg.eigh(covariance)
    covariance = (vectors * values.clip(0)) @ vectors.T
    pad = min(24, image.shape[0] // 2)
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    fy, fx = np.meshgrid(
        np.fft.fftfreq(padded.shape[0]), np.fft.fftfreq(padded.shape[1]), indexing="ij"
    )
    frequency = np.stack([fx, fy], axis=-1)
    kernel = np.exp(-2 * np.pi**2 * np.sum((frequency @ covariance) * frequency, axis=-1))
    result = np.fft.ifft2(np.fft.fft2(padded, axes=(0, 1)) * kernel[..., None], axes=(0, 1)).real
    return result[pad:-pad, pad:-pad].astype(np.float32)


def blend_gains(gram, target, allow_donor):
    """Solve for a convex blend of baseline, receiver photo, and donor photo."""
    edges = [(np.zeros(2), np.array([1.0, 0.0]))]
    if allow_donor:
        edges.extend(
            [(np.zeros(2), np.array([0.0, 1.0])), (np.array([1.0, 0.0]), np.array([-1.0, 1.0]))]
        )
    feasible = []
    for origin, direction in edges:
        step = (
            direction @ (target - gram @ origin) / max(float(direction @ gram @ direction), 1e-12)
        )
        feasible.append(origin + np.clip(step, 0, 1) * direction)
    if allow_donor:
        free = np.linalg.lstsq(gram, target, rcond=None)[0]
        if (free >= 0).all() and free.sum() <= 1:
            feasible.append(free)
    return min(feasible, key=lambda a: float(a @ gram @ a - 2 * target @ a))


def blend_probes(probes):
    """Measure the added donor signal on cameras excluded from blend calibration."""
    if len(probes) < 6:
        return None
    base, gram, linear = zip(*probes)
    gram, linear = np.asarray(gram), np.asarray(linear)
    energy = float(sum(base))
    if energy <= 0:
        return None
    first = np.arange(len(probes)) // 2 % 2 == 0
    result = {}
    for name, allow_donor in (("receiver", False), ("shared", True)):
        reduction = 0.0
        for fold in (first, ~first):
            gain = blend_gains(gram[~fold].sum(0), linear[~fold].sum(0), allow_donor)
            reduction += float(2 * linear[fold].sum(0) @ gain - gain @ gram[fold].sum(0) @ gain)
        result[name] = {
            "error_reduction": reduction / energy,
            "weights": blend_gains(gram.sum(0), linear.sum(0), allow_donor).tolist(),
        }
    return result


def projected_photo(image, visible, source_j, target_j, baseline, baseline_visible, support):
    # Fill invalid observations before matching footprints. Their locations
    # are excluded from both calibration and the final bake loss.
    filled = np.where(visible[..., None], image, masked_blur(image, visible, 4))
    predicted = footprint_filter(filled, source_j, target_j)
    lighting = masked_blur(baseline, baseline_visible, 6) / np.maximum(
        masked_blur(predicted, support, 6), 0.03
    )
    return (predicted * lighting.clip(0.5, 2.0)).clip(0, 1)


def native_chart_guides(observations, candidate):
    """Predict the receiver's error using receiver and aligned donor photographs."""
    intrinsics, poses = observations["intrinsics"], observations["poses"]
    m = candidate["metadata"]
    pair, recv, source = m["pair"], m["receiving_side"], m["donor_side"]
    best, donor_view = m["receiver_view"], m["donor_view"]
    n = candidate["target"].shape[0]

    def chart(key, index, side, mode=cv2.INTER_LINEAR):
        data = observations[key][index, pair, side]
        return cv2.resize(data.astype(np.float32), (n, n), interpolation=mode)

    ref = chart("images", best, recv)
    ref_visible = chart("visible", best, recv, cv2.INTER_NEAREST) > 0.99
    source_photo = chart("images", donor_view, source)
    source_visible = chart("visible", donor_view, source, cv2.INTER_NEAREST) > 0.99
    source_j = local_jacobian(candidate["donor_world"], intrinsics[donor_view], poses[donor_view])
    ref_j = candidate["receiver_matrices"][best]
    warp = np.asarray(m["alignment"], np.float32)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    aligned = cv2.warpAffine(source_photo, warp, (n, n), flags=flags)
    mask = cv2.warpAffine(source_visible.astype(np.float32), warp, (n, n), flags=flags) > 0.999
    models = {
        "receiver_photo": (ref, ref_visible, ref_j),
        "masked_registration": (aligned, mask, source_j),
    }
    common = ref_visible & mask & candidate["canonical_support"]
    common[:6] = common[-6:] = common[:, :6] = common[:, -6:] = False
    guides = {}
    exclusion = m.get("receiver_fused_views", [best])
    for index in candidate["views"]:
        visible = chart("visible", index, recv, cv2.INTER_NEAREST) > 0.99
        support = common & visible
        if any(abs(index - other) <= 2 for other in exclusion):
            continue
        if support.sum() < max(128, n * n * 0.18):
            continue
        true = chart("images", index, recv)
        baseline = chart("renders", index, recv)
        target_j = candidate["receiver_matrices"][index]
        derivatives = {
            name: projected_photo(image, mask, matrix, target_j, baseline, visible, support)
            - baseline
            for name, (image, mask, matrix) in models.items()
        }
        guides[index] = {
            "support": support,
            "baseline": baseline,
            "error": true - baseline,
            "derivatives": derivatives,
        }
    return guides


def chart_blend_probes(guides):
    probes = []
    for guide in guides.values():
        mask = guide["support"]
        error = guide["error"][mask].reshape(-1)
        responses = np.stack(
            [
                guide["derivatives"][model][mask].reshape(-1)
                for model in ("receiver_photo", "masked_registration")
            ]
        ).astype(np.float64)
        probes.append((float(error @ error), responses @ responses.T, responses @ error))
    return blend_probes(probes)


def rank_color_donors(observations, candidates):
    ranked = []
    for candidate in candidates:
        metadata = candidate["metadata"]
        if metadata["common_detail_correlation"] < 0.7:
            continue
        scores = chart_blend_probes(native_chart_guides(observations, candidate))
        if scores is not None:
            improvement = (
                scores["shared"]["error_reduction"] - scores["receiver"]["error_reduction"]
            )
            if improvement > 0.004:
                ranked.append((improvement, candidate))
    ranked.sort(key=lambda row: -row[0])
    by_pair, priority = {}, {}
    for improvement, candidate in ranked:
        metadata = candidate["metadata"]
        pair, side = metadata["pair"], metadata["receiving_side"]
        by_pair.setdefault(pair, candidate)
        priority.setdefault((pair, side), improvement)
    return list(by_pair.values()), priority
