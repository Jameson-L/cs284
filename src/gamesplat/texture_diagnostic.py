"""Measure donor signal on cached training charts before fitting Gaussians."""

import cv2
import numpy as np

from .texel_texture import reconstruct_texels
from .texture_prior import (
    align_translation,
    build_prior_candidates,
    local_jacobian,
    masked_blur,
    registration_support_mask,
)


def footprint_filter(image, source, target):
    """Approximate source-to-target pixel integration in canonical coordinates."""
    source_inverse, target_inverse = np.linalg.inv(source), np.linalg.inv(target)
    covariance = (target_inverse@target_inverse.T-source_inverse@source_inverse.T)/6
    values, vectors = np.linalg.eigh(covariance)
    covariance = (vectors*values.clip(0))@vectors.T
    pad = min(24, image.shape[0]//2)
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    fy, fx = np.meshgrid(np.fft.fftfreq(padded.shape[0]), np.fft.fftfreq(padded.shape[1]), indexing="ij")
    frequency = np.stack([fx, fy], axis=-1)
    kernel = np.exp(-2*np.pi**2*np.sum((frequency@covariance)*frequency, axis=-1))
    result = np.fft.ifft2(np.fft.fft2(padded, axes=(0, 1))*kernel[..., None], axes=(0, 1)).real
    return result[pad:-pad, pad:-pad].astype(np.float32)


def probe_summary(rows):
    """Fit one nonnegative blend weight on half the probe views and score the rest."""
    if len(rows) < 4:
        return None
    rows = np.asarray(rows, dtype=np.float64)
    baseline = float(rows[:, 0].sum())
    if baseline <= 0:
        return None
    reduction, gains = 0., []
    first = np.arange(len(rows))//2 % 2 == 0
    for fold in (first, ~first):
        _, cross, norm = rows[~fold].sum(0)
        gain = float(np.clip(cross/max(norm, 1e-12), 0, 1))
        _, cross, norm = rows[fold].sum(0)
        reduction += 2*gain*cross-gain*gain*norm
        gains.append(gain)
    cross, norm = rows[:, 1], rows[:, 2]
    oracle_gain = np.clip(cross/np.maximum(norm, 1e-12), 0, 1)
    oracle = (2*oracle_gain*cross-oracle_gain**2*norm).sum()
    return {"views": len(rows), "cross_view_error_reduction": float(reduction/baseline),
            "per_view_oracle_error_reduction": float(oracle/baseline), "fitted_gains": gains}


def blend_gains(gram, target, allow_donor):
    """Solve for a convex blend of baseline, receiver photo, and donor photo."""
    edges = [(np.zeros(2), np.array([1., 0.]))]
    if allow_donor:
        edges.extend([(np.zeros(2), np.array([0., 1.])),
                      (np.array([1., 0.]), np.array([-1., 1.]))])
    feasible = []
    for origin, direction in edges:
        step = direction@(target-gram@origin)/max(float(direction@gram@direction), 1e-12)
        feasible.append(origin+np.clip(step, 0, 1)*direction)
    if allow_donor:
        free = np.linalg.lstsq(gram, target, rcond=None)[0]
        if (free >= 0).all() and free.sum() <= 1:
            feasible.append(free)
    return min(feasible, key=lambda a: float(a@gram@a-2*target@a))


def blend_probes(probes):
    """Measure the added donor signal on cameras excluded from blend calibration."""
    if len(probes) < 6:
        return None
    base, gram, linear = zip(*probes)
    gram, linear = np.asarray(gram), np.asarray(linear)
    energy = float(sum(base))
    if energy <= 0:
        return None
    first = np.arange(len(probes))//2 % 2 == 0
    result = {}
    for name, allow_donor in (("receiver", False), ("shared", True)):
        reduction = 0.
        for fold in (first, ~first):
            gain = blend_gains(gram[~fold].sum(0), linear[~fold].sum(0), allow_donor)
            reduction += float(2*linear[fold].sum(0)@gain-gain@gram[fold].sum(0)@gain)
        result[name] = {"error_reduction": reduction/energy,
                        "weights": blend_gains(gram.sum(0), linear.sum(0), allow_donor).tolist()}
    return result


def projected_photo(image, visible, source_j, target_j, baseline, baseline_visible, support):
    # Fill invalid observations before matching footprints. Their locations
    # are excluded from both calibration and the final bake loss.
    filled = np.where(visible[..., None], image, masked_blur(image, visible, 4))
    predicted = footprint_filter(filled, source_j, target_j)
    lighting = masked_blur(baseline, baseline_visible, 6)/np.maximum(masked_blur(predicted, support, 6), .03)
    return (predicted*lighting.clip(.5, 2.)).clip(0, 1)


def native_chart_guides(observations, candidate, *, old_warp=None, texel_model=False, guide_lattice=None):
    """Image-space corrections for training cameras with a shared chart interior."""
    intrinsics, poses = observations["intrinsics"], observations["poses"]
    m = candidate["metadata"]
    pair, recv, source = m["pair"], m["receiving_side"], m["donor_side"]
    best, donor_view = m["receiver_view"], m["donor_view"]
    n = candidate["target"].shape[0]

    def chart(key, index, side, mode=cv2.INTER_LINEAR):
        data = observations[key][index, pair, side]
        return cv2.resize(data.astype(np.float32), (n, n), interpolation=mode)

    ref = chart("images", best, recv)
    ref_visible = chart("visible", best, recv, cv2.INTER_NEAREST) > .99
    source_photo = chart("images", donor_view, source)
    source_visible = chart("visible", donor_view, source, cv2.INTER_NEAREST) > .99
    source_j = local_jacobian(candidate["donor_world"], intrinsics[donor_view], poses[donor_view])
    ref_j = candidate["receiver_matrices"][best]
    texel_metadata = None
    if texel_model:
        receiver_texels = reconstruct_texels(ref, ref_visible)
        donor_texels = reconstruct_texels(source_photo, source_visible)
        if receiver_texels is None or donor_texels is None:
            return {}, {"texel_lattice": None}
        ref, ref_mask, receiver_lattice = receiver_texels
        source_photo, source_mask, donor_lattice = donor_texels
        ref_visible &= ref_mask
        source_visible &= source_mask
        # The recovered palette is integrated over one canonical chart pixel.
        ref_j = source_j = np.eye(2)*np.sqrt(2.)
        texel_metadata = {"receiver": receiver_lattice, "donor": donor_lattice}
    warp = np.asarray(m["alignment"], np.float32)
    warps = {"masked_registration": warp}
    if old_warp is not None:
        warps["original_registration"] = np.asarray(old_warp, np.float32)
    models = {"receiver_photo": (ref, ref_visible, ref_j)}
    for name, warp in warps.items():
        aligned = cv2.warpAffine(source_photo, warp, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        mask = cv2.warpAffine(source_visible.astype(np.float32), warp, (n, n),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > .999
        models[name] = aligned, mask, source_j
    if guide_lattice is not None:
        axes = None
        if guide_lattice == "donor":
            detected = reconstruct_texels(source_photo, source_visible)
            if detected is None:
                return {}, {"texel_lattice": None}
            donor_grid = detected[2]
            shift_yx = np.asarray(m["alignment"])[:, 2][::-1]
            axes = [(pitch, (phase-shift) % pitch, confidence)
                    for pitch, phase, shift, confidence in
                    zip(donor_grid["pitch"], donor_grid["phase"], shift_yx, donor_grid["coherence"])]
        projected = reconstruct_texels(ref, ref_visible, axes=axes)
        if projected is None:
            return {}, {"texel_lattice": None}
        image, support, texel_metadata = projected
        models["masked_registration"] = image, support & ref_visible, np.eye(2)*np.sqrt(2.)
    common = ref_visible & candidate["canonical_support"]
    for _, mask, _ in models.values():
        common &= mask
    common[:6] = common[-6:] = common[:, :6] = common[:, -6:] = False
    guides = {}
    probe_views = []
    exclusion = m.get("receiver_fused_views", [best])
    for index in candidate["views"]:
        visible = chart("visible", index, recv, cv2.INTER_NEAREST) > .99
        support = common & visible
        if any(abs(index-other) <= 2 for other in exclusion):
            continue
        probe_views.append(float(support.mean()))
        if support.sum() < max(128, n*n*.18):
            continue
        true = chart("images", index, recv)
        baseline = chart("renders", index, recv)
        target_j = candidate["receiver_matrices"][index]
        derivatives = {name: projected_photo(image, mask, matrix, target_j, baseline, visible, support)-baseline
                       for name, (image, mask, matrix) in models.items()}
        guides[index] = {"support": support, "baseline": baseline, "error": true-baseline,
                         "derivatives": derivatives}
    return guides, {"common_support": float(common.mean()), "after_reference_exclusion": len(probe_views),
                    "max_probe_support": max(probe_views, default=0.), "texel_lattice": texel_metadata}


def chart_blend_probes(guides):
    probes = []
    for guide in guides.values():
        mask = guide["support"]
        error = guide["error"][mask].reshape(-1)
        responses = np.stack([guide["derivatives"][model][mask].reshape(-1)
                              for model in ("receiver_photo", "masked_registration")]).astype(np.float64)
        probes.append((float(error@error), responses@responses.T, responses@error))
    return blend_probes(probes)


def common_guide_support(first, second):
    """Compare or fit two guide models on exactly the same chart samples."""
    a, b = {}, {}
    for index in sorted(first.keys() & second.keys()):
        one, two = first[index], second[index]
        support = one["support"] & two["support"]
        if support.sum() >= 128:
            a[index] = {**one, "support": support}
            b[index] = {**two, "support": support}
    return a, b


def normal_shift_derivatives(world, cameras):
    """Chart displacement induced by lifting the surface along its normal."""
    center = world.mean((0, 1))
    u, v = world[0, -1]-world[0, 0], world[-1, 0]-world[0, 0]
    normal = np.cross(u, v)
    normal /= np.linalg.norm(normal)
    extent = min(np.linalg.norm(u), np.linalg.norm(v))
    direction = cameras-center
    distances = -direction@normal
    tangent = direction@np.linalg.pinv(np.stack([u, v], -1)).T
    return tangent/np.where(abs(distances) > 1e-8, distances, np.nan)[:, None]*extent*(len(world)-1)


def fit_normal_shift(derivatives, shifts):
    """Check the one-parameter parallax explanation on withheld training views."""
    if len(shifts) < 6:
        return None
    folds = np.arange(len(shifts))//2 % 2 == 0

    def estimate(x, y):
        offset = np.sum(x*y)/max(np.sum(x*x), 1e-12)
        for _ in range(4):
            residual = np.linalg.norm(y-x*offset, axis=1)
            weight = np.minimum(1., .45/np.maximum(residual, 1e-8))[:, None]
            offset = np.sum(x*y*weight)/max(np.sum(x*x*weight), 1e-12)
        return float(offset)

    after = 0.
    for held in (folds, ~folds):
        offset = estimate(derivatives[~held], shifts[~held])
        after += np.square(shifts[held]-offset*derivatives[held]).sum()
    before = np.square(shifts).sum()
    return {"views": len(shifts), "normal_offset_fraction": estimate(derivatives, shifts),
            "shift_rms_texels": float(np.sqrt(before/len(shifts))),
            "cross_view_shift_error_reduction": float(1-after/before) if before > 1e-12 else 0.}


def diagnose_parallax(observations, candidate):
    m = candidate["metadata"]
    world = candidate["world"]
    size = world.shape[1], world.shape[0]
    pair, side, reference = m["pair"], m["receiving_side"], m["receiver_view"]
    derivatives = normal_shift_derivatives(world, observations["poses"][:, :3, 3])
    scale = np.linalg.svd(candidate["receiver_matrices"], compute_uv=False)[:, -1]
    results = {}

    def mask(index):
        return cv2.resize(observations["visible"][index, pair, side].astype(np.uint8), size,
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    reference_mask = mask(reference)
    for name in ("images", "renders"):
        indices, shifts = [], []
        ref = cv2.resize(observations[name][reference, pair, side], size)
        for index in candidate["views"]:
            if abs(index-reference) <= 2 or not np.isfinite(derivatives[index]).all():
                continue
            visible = mask(index)
            support = registration_support_mask(reference_mask, visible, 2)
            if support.mean() < .25:
                continue
            sigma = np.clip(.35/max(min(scale[reference], scale[index]), .1), .5, 2.)
            moving = cv2.resize(observations[name][index, pair, side], size)
            _, matrix = align_translation(masked_blur(ref, reference_mask, sigma),
                                          masked_blur(moving, visible, sigma), support, maximum_shift=2.)
            shifts.append(matrix[:, 2])
            indices.append(index)
        if indices:
            results[name] = fit_normal_shift(derivatives[indices]-derivatives[reference], np.asarray(shifts))
    return results


def diagnose_donors(observations, detail_donor_ratio=1.5, *, old_candidates=()):
    """Use training photos only, with the baseline and the best receiver photo as controls."""
    candidates, diagnostics = build_prior_candidates(
        observations, whole_chart=True, fuse_views=True, detail_donor_ratio=detail_donor_ratio,
    )
    old_warps = {(row["pair"], row.get("receiving_side")): row["alignment"]
                 for row in old_candidates if "alignment" in row and "rejected" not in row}
    reports = []
    for candidate in candidates:
        m = candidate["metadata"]
        old = old_warps.get((m["pair"], m["receiving_side"]), m["alignment"])
        guides, coverage = native_chart_guides(observations, candidate, old_warp=old)
        lattice_guides, lattice_coverage = native_chart_guides(observations, candidate, texel_model=True)
        inherited, grid = native_chart_guides(observations, candidate, guide_lattice="donor")
        own_grid, _ = native_chart_guides(observations, candidate, guide_lattice="receiver")
        donor_grid, receiver_grid = common_guide_support(inherited, own_grid)
        comparable_raw, comparable_lattice = common_guide_support(guides, lattice_guides)
        scores = {}
        total_error, pixel_count = 0., 0
        for guide in guides.values():
            mask = guide["support"]
            error = guide["error"][mask]
            energy = float(np.square(error).sum())
            total_error += energy
            pixel_count += error.size
            for name, delta in guide["derivatives"].items():
                d = delta[mask]
                scores.setdefault(name, []).append((energy, float((error*d).sum()), float(np.square(d).sum())))
        reports.append({"pair": m["pair"], "receiving_side": m["receiving_side"],
                        "donor_ratio": m["donor_resolution"]/m["receiver_resolution"],
                        "donor_band_rms": m["detail_std"], "baseline_chart_mse": total_error/max(pixel_count, 1),
                        "eligible_views": len(candidate["views"]), **coverage,
                        "original_shift": np.asarray(old)[:, 2].tolist(),
                        "masked_shift": np.asarray(m["alignment"])[:, 2].tolist(),
                        "scores": {name: probe_summary(rows) for name, rows in scores.items()},
                        "joint_blend": chart_blend_probes(guides),
                        "texel_lattice": lattice_coverage["texel_lattice"],
                        "texel_blend": chart_blend_probes(dict(sorted(comparable_lattice.items()))),
                        "sampled_blend_on_texel_support": chart_blend_probes(dict(sorted(comparable_raw.items()))),
                        "inherited_lattice": grid["texel_lattice"],
                        "inherited_blend": chart_blend_probes(inherited),
                        "receiver_parallax": diagnose_parallax(observations, candidate),
                        "matched_lattice_blends": {"donor_grid": chart_blend_probes(donor_grid),
                                                   "receiver_grid": chart_blend_probes(receiver_grid)}})
    return {"candidates": reports, "match_diagnostics": diagnostics,
            "split": "training-only chart probes", "minimum_donor_ratio": detail_donor_ratio}
