"""Classical texture-detail registration, confidence and frequency decomposition."""

import cv2
import numpy as np


def pixel_project(points, intrinsics, pose):
    """OpenCV array coordinates, accounting for gsplat's j+0.5 pixel centers."""
    fx, fy, cx, cy = intrinsics
    local = (points-pose[:3, 3]) @ pose[:3, :3]
    depth = -local[..., 2]
    safe = np.maximum(depth, 1e-8)
    xy = np.stack([fx*local[..., 0]/safe+cx-.5,
                    -fy*local[..., 1]/safe+cy-.5], -1)
    return xy, depth


def pixel_intersect(pixels, intrinsics, pose, plane):
    fx, fy, cx, cy = intrinsics
    x, y = np.moveaxis(pixels+.5, -1, 0)
    rays = np.stack([(x-cx)/fx, -(y-cy)/fy, -np.ones_like(x)], -1) @ pose[:3, :3].T
    denominator = rays @ plane["normal"]
    safe = np.where(np.abs(denominator) > 1e-8, denominator, np.nan)
    depth = ((plane["center"]-pose[:3, 3]) @ plane["normal"])/safe
    return pose[:3, 3]+rays*depth[..., None], depth


def sample_at(image, xy):
    if xy.size == 0:
        return np.empty(xy.shape[:-1]+image.shape[2:], dtype=image.dtype)
    flat = xy.reshape(-1, 1, 2).astype(np.float32)
    # OpenCV remap rejects either output dimension >= SHRT_MAX. Chunking
    # supports whole-plane atlases as well as arbitrary point-array shapes.
    values = np.concatenate([cv2.remap(image, block[..., 0], block[..., 1], cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT)
                             for block in np.array_split(flat, max(1, (len(flat)+15999)//16000))])
    return values.reshape(xy.shape[:-1]+image.shape[2:])


def pixel_visible(points, intrinsics, pose, depth, alpha, valid, tolerance=.05,
                   absolute_tolerance=None, plane=None):
    xy, z = pixel_project(points, intrinsics, pose)
    h, w = depth.shape
    inside = ((xy[..., 0] >= 1) & (xy[..., 0] < w-2)
              & (xy[..., 1] >= 1) & (xy[..., 1] < h-2) & (z > 0))
    allowed = tolerance*np.maximum(z, 1e-8)
    if absolute_tolerance is not None:
        extra = absolute_tolerance if plane is None else plane_depth_allowance(z, pose, plane, absolute_tolerance)
        allowed = np.minimum(allowed, extra)
    visible = (inside & (sample_at(valid, xy) > .999) & (sample_at(alpha, xy) > .85)
               & (np.abs(sample_at(depth, xy)-z) < allowed))
    return xy, visible


def plane_depth_allowance(depth, pose, plane, normal_tolerance):
    """Convert surface-normal uncertainty to ray-depth tolerance at any angle."""
    distance = abs((plane["center"]-pose[:3, 3])@plane["normal"])
    return normal_tolerance*np.abs(depth)/max(distance, 1e-8)


def correlation(a, b, support):
    a, b = a[support].ravel().astype(np.float64), b[support].ravel().astype(np.float64)
    if len(a) < 32:
        return 0.0
    a, b = a-a.mean(), b-b.mean()
    return float(a @ b/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-12))


def detail_correlation(a, b, support, sigma=2.0):
    a = cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(b.astype(np.float32), cv2.COLOR_RGB2GRAY)
    a -= cv2.GaussianBlur(a, (0, 0), sigma)
    b -= cv2.GaussianBlur(b, (0, 0), sigma)
    support = cv2.erode(support.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return correlation(a, b, support)


def masked_blur(image, support, sigma):
    weight = support.astype(np.float32)
    numerator = cv2.GaussianBlur(image*weight[..., None], (0, 0), sigma)
    denominator = cv2.GaussianBlur(weight, (0, 0), sigma)
    return numerator/np.maximum(denominator[..., None], 1e-8)


def registration_interior(support, displacement):
    """Keep a common interior visible during registration's entire search."""
    margin = int(np.ceil(displacement))+2
    kernel = np.ones((2*margin+1, 2*margin+1), np.uint8)
    return cv2.erode(support.astype(np.uint8), kernel,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def registration_support_mask(receiver_mask, donor_mask, maximum_shift):
    overlap = receiver_mask & donor_mask
    interior = registration_interior(overlap, maximum_shift)
    if interior.mean() >= .25:
        return interior
    # Depth visibility can contain isolated holes. Retain the visible samples
    # and use mask-normalized blur instead of expanding each hole by the full shift.
    return overlap & registration_interior(np.ones_like(overlap), maximum_shift)


def align_translation(reference, image, support, maximum_shift=4):
    """Refine a geometric chart warp using observed, mean-free texture detail."""
    def detail(im):
        gray = cv2.cvtColor(im.astype(np.float32), cv2.COLOR_RGB2GRAY)
        return gray-cv2.GaussianBlur(gray, (0, 0), 3)

    transform = np.eye(2, 3, dtype=np.float32)
    mask = (support.astype(np.uint8)*255)
    a, b = detail(reference), detail(image)
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)*support
    shift, response = cv2.phaseCorrelate(a*window, b*window)
    if response > .1 and np.linalg.norm(shift) <= maximum_shift:
        transform[:, 2] = shift
    initial = transform.copy()
    try:
        _, transform = cv2.findTransformECC(a, b, transform,
                                           cv2.MOTION_TRANSLATION,
                                           (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-5),
                                           mask, 3)
    except cv2.error:
        transform = initial
    if not np.isfinite(transform).all() or np.linalg.norm(transform[:, 2]) > maximum_shift:
        transform = initial
    aligned = cv2.warpAffine(image, transform, (image.shape[1], image.shape[0]),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT101)
    return aligned, transform


def align_affine(reference, image, support, maximum_displacement=8):
    """Small image-space correction; no corresponding 3D geometry is assumed."""
    fallback, initial = align_translation(reference, image, support, maximum_shift=5)
    def detail(value):
        gray = cv2.cvtColor(value.astype(np.float32), cv2.COLOR_RGB2GRAY)
        return gray-cv2.GaussianBlur(gray, (0, 0), 3)

    try:
        _, transform = cv2.findTransformECC(detail(reference), detail(image), initial.copy(),
                         cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-6),
                         support.astype(np.uint8)*255, 3)
    except cv2.error:
        return fallback, initial, False
    singular = np.linalg.svd(transform[:, :2], compute_uv=False)
    h, w = support.shape
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    moved = corners@transform[:, :2].T+transform[:, 2]
    if (np.linalg.det(transform[:, :2]) <= 0 or singular.min() < .8 or singular.max() > 1.2
            or np.linalg.norm(moved-corners, axis=-1).max() > maximum_displacement):
        return fallback, initial, False
    aligned = cv2.warpAffine(image, transform, (w, h),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT101)
    return aligned, transform, True


def detail_prior(receiver, donor, receiver_resolution, donor_resolution, strength=1.0,
                 sigma=3.0):
    """Preserve observed low frequencies; borrow only confidence-gated detail.

    Resolutions are screen pixels per canonical chart sample, estimated using all
    training views. Equal/better receiver resolution abstains exactly.
    """
    confidence = max(0.0, 1-(receiver_resolution/max(donor_resolution, 1e-8))**2)
    weight = min(1.0, max(0.0, strength*confidence))
    low_receiver = cv2.GaussianBlur(receiver, (0, 0), sigma)
    low_donor = cv2.GaussianBlur(donor, (0, 0), sigma)
    gain = np.clip(low_receiver/np.maximum(low_donor, .03), .4, 2.5)
    donor_detail = (donor-low_donor)*gain
    difference = donor_detail-(receiver-low_receiver)
    # Remove low-frequency leakage introduced by the spatial gain field.
    difference -= cv2.GaussianBlur(difference, (0, 0), sigma)
    return receiver + weight*difference, weight


def frequency_confidence(jacobians, size):
    """Best training-view Nyquist support for each direction in a UV chart.

    J maps chart sample displacements to screen pixels. J^-T maps a chart
    frequency to screen frequency; a direction observed in ANY good training
    view retains its data confidence. No RGB or held-out views enter this test.
    """
    frequency = np.fft.fftfreq(size)
    fy, fx = np.meshgrid(frequency, frequency, indexing="ij")
    vectors = np.stack([fx, fy], -1)
    confidence = np.zeros((size, size), np.float32)
    for matrix in jacobians:
        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-8:
            continue
        screen = vectors @ np.linalg.inv(matrix)
        radius = np.abs(screen).max(-1)
        transition = np.clip((radius-.4)/.2, 0, 1)
        confidence = np.maximum(confidence, 1-transition**2*(3-2*transition))
    return confidence


def spectral_prior(receiver, donor, receiver_jacobians, donor_jacobians, strength=1.0):
    """Add only frequencies better supported by a repeated donor instance."""
    size = receiver.shape[0]
    receive = frequency_confidence(receiver_jacobians, size)
    donate = frequency_confidence(donor_jacobians, size)
    band = np.maximum(donate-receive, 0).astype(np.float32)
    sigma = 5.0
    low_receiver = cv2.GaussianBlur(receiver, (0, 0), sigma)
    low_donor = cv2.GaussianBlur(donor, (0, 0), sigma)
    gain = np.clip(low_receiver/np.maximum(low_donor, .03), .4, 2.5)
    difference = (donor-low_donor)*gain-(receiver-low_receiver)
    delta = np.fft.ifft2(np.fft.fft2(difference, axes=(0, 1))*band[..., None], axes=(0, 1)).real
    return (receiver+strength*delta).astype(np.float32), band


def largest_supported_square(mask):
    """Largest all-valid texture interior, excluding unsupported corners/edges."""
    h, w = mask.shape
    counts = np.zeros((h+1, w+1), np.int32)
    best = (0, 0, 0)
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                n = 1+min(counts[y, x], counts[y+1, x], counts[y, x+1])
                counts[y+1, x+1] = n
                if n > best[2]:
                    best = (x-n+1, y-n+1, int(n))
    return best


def local_jacobian(world, k, pose):
    xy, _ = pixel_project(world, k, pose)
    dx = (xy[1:-1, 2:]-xy[1:-1, :-2])/2
    dy = (xy[2:, 1:-1]-xy[:-2, 1:-1])/2
    return np.median(np.stack([dx, dy], -1).reshape(-1, 2, 2), axis=0)


def model_error_confidence(receiver_error, donor_error, donor_support, support):
    """Trust frequencies reproduced better on the donor's fitted surface.

    Observation density alone does not measure Gaussian representation error.
    Source and destination residuals use their own original training renders.
    """
    n = receiver_error.shape[0]
    window = np.outer(np.hanning(n), np.hanning(n))*support
    powers = []
    for residual in (receiver_error, donor_error):
        spectrum = np.fft.fft2(residual*window[..., None], axes=(0, 1))
        power = (abs(spectrum)**2).sum(-1)
        for axis in (0, 1):
            power = .5*power+.25*(np.roll(power, 1, axis)+np.roll(power, -1, axis))
        powers.append(power)
    receiving, source = powers
    confidence = np.clip((receiving-source)/np.maximum(receiving+source, 1e-8), 0, 1)
    confidence[confidence < 1e-7] = 0
    y, x = np.meshgrid(np.fft.fftfreq(n)*n, np.fft.fftfreq(n)*n, indexing="ij")
    confidence[np.hypot(x, y) < 2] = 0  # Keep overall illumination receiver-specific.
    return (confidence*donor_support).astype(np.float32)


def frequency_fuse(images, confidences, reference=0, window=None):
    """Fuse registered observations only in their reliably sampled directions."""
    images = np.asarray(images, np.float32)
    n = images.shape[1]
    window = np.ones((n, n), np.float32) if window is None else window
    weights = np.asarray(confidences, np.float32)**4
    spectra = np.fft.fft2(images*window[None, ..., None], axes=(1, 2))
    denominator = weights.sum(0)
    fused = (spectra*weights[..., None]).sum(0)/np.maximum(denominator[..., None], 1e-8)
    fused = np.where((denominator > 1e-6)[..., None], fused, spectra[reference])
    spatial = np.fft.ifft2(fused, axes=(0, 1)).real
    safe = window > .05
    result = images[reference].copy()
    result[safe] = spatial[safe]/window[safe, None]
    return result.astype(np.float32)


def fuse_chart_views(images, matrices, masks, eligible, reference, maximum_views=12):
    """Training-only registration/fusion of one physical patch, before sharing."""
    n = images.shape[1]
    confidence = [frequency_confidence([m], n) for m in matrices]
    ordered = sorted(eligible, key=lambda i: float(confidence[i].mean()), reverse=True)
    accepted, values, support = [reference], [images[reference]], [confidence[reference]]
    interior = np.zeros((n, n), bool); interior[5:-5, 5:-5] = True
    ref_scale = np.linalg.svd(matrices[reference], compute_uv=False)[-1]
    for index in ordered:
        if index == reference:
            continue
        common = masks[reference] & masks[index] & interior
        if common.sum()/max(interior.sum(), 1) < .95:
            continue
        scale = np.linalg.svd(matrices[index], compute_uv=False)[-1]
        sigma = max(.6, .5/max(min(ref_scale, scale), .08))
        a = cv2.GaussianBlur(images[reference], (0, 0), sigma)
        b = cv2.GaussianBlur(images[index], (0, 0), sigma)
        _, shift = align_translation(a, b, common, maximum_shift=3)
        aligned = cv2.warpAffine(images[index], shift, (n, n),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REFLECT101)
        b = cv2.GaussianBlur(aligned, (0, 0), sigma)
        if correlation(a, b, common) < .9:
            continue
        gain = np.clip(a[common].mean(0)/np.maximum(b[common].mean(0), .03), .8, 1.25)
        accepted.append(index); values.append(aligned*gain); support.append(confidence[index])
        if len(accepted) >= maximum_views:
            break
    window = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    return frequency_fuse(values, support, window=window), accepted


def build_prior_candidates(observations, minimum_square=24, chart_size=64, maximum_tiles=1,
                            fuse_views=False, alignment_mode="translation", whole_chart=False,
                            require_donor_consensus=False, minimum_donor_correlation=.85,
                            weight_donor_coherence=False, confidence_mode="visibility",
                            equal_resolution_consensus=False, detail_donor_ratio=1.5):
    """Pure CPU, training-only preparation of globally confidence-gated priors."""
    images, visible = observations["images"], observations["visible"]
    world = observations["world"]
    all_k, all_pose = observations["intrinsics"], observations["poses"]
    base = observations["base_support"]
    if confidence_mode not in ("visibility", "model_error"):
        raise ValueError("Unknown reconstruction confidence mode")
    if confidence_mode == "model_error" and fuse_views:
        raise ValueError("Model-error confidence requires matched single-view image/render residuals")
    candidates, diagnostics = [], []
    regions = []
    for pair in range(world.shape[0]):
        available = base[pair].copy()
        if whole_chart:
            if available.mean() < .95:
                diagnostics.append({"pair": pair, "rejected": "incomplete_whole_material_support"})
            else:
                regions.append((pair, 0, 0, 0, available.shape[0]))
            continue
        for tile in range(maximum_tiles):
            x, y, size = largest_supported_square(available)
            if size < minimum_square:
                if tile == 0:
                    diagnostics.append({"pair": pair, "rejected": "no_large_texture_interior", "square": size})
                break
            regions.append((pair, tile, x, y, size))
            available[y:y+size, x:x+size] = False
    for pair, tile, x, y, size in regions:
        texture, support, points, matrices, eligible, best = [], [], [], [], [], []
        for side in range(2):
            points.append(cv2.resize(world[pair, side, y:y+size, x:x+size],
                                      (chart_size, chart_size), interpolation=cv2.INTER_LINEAR))
            support.append(np.asarray([cv2.resize(v[pair, side, y:y+size, x:x+size].astype(np.uint8),
                                                   (chart_size, chart_size), interpolation=cv2.INTER_NEAREST)
                                       > 0 for v in visible]))
            matrices.append(np.asarray([local_jacobian(points[-1], k, pose)
                                         for k, pose in zip(all_k, all_pose)]))
            coverage = support[-1].mean((1, 2))
            valid = coverage >= .7
            eligible.append(np.flatnonzero(valid))
            score = np.where(valid, np.linalg.svd(matrices[-1], compute_uv=False)[:, -1], 0)
            best.append(int(score.argmax()))
        if not all(len(ids) for ids in eligible):
            diagnostics.append({"pair": pair, "rejected": "no_well_visible_training_views"})
            continue
        resolutions = [float(np.linalg.svd(matrices[s][best[s]], compute_uv=False)[-1]) for s in range(2)]
        if (confidence_mode == "visibility" and not equal_resolution_consensus
                and max(resolutions) < detail_donor_ratio*min(resolutions)):
            diagnostics.append({"pair": pair, "rejected": "no_global_donor_resolution_advantage",
                                "side_resolutions": resolutions})
            continue
        confidence = [frequency_confidence(matrices[s][eligible[s]], chart_size) for s in range(2)]
        fused, used = [], []
        for side in range(2):
            texture.append(np.asarray([cv2.resize(im[pair, side, y:y+size, x:x+size],
                                                   (chart_size, chart_size)) for im in images]))
            if fuse_views:
                value, ids = fuse_chart_views(texture[side], matrices[side], support[side], eligible[side], best[side])
            else:
                value, ids = texture[side][best[side]], [best[side]]
            fused.append(value); used.append(ids)
        for receiving in range(2):
            donor = 1-receiving
            r_scale, d_scale = resolutions[receiving], resolutions[donor]
            donation = frequency_confidence(matrices[donor][used[donor]], chart_size) if fuse_views else confidence[donor]
            if confidence_mode == "model_error":
                donation = frequency_confidence(matrices[donor][[best[donor]]], chart_size)
            band = (donation.copy() if confidence_mode == "model_error" else
                    np.maximum(donation-confidence[receiving], 0)
                    if d_scale >= detail_donor_ratio*r_scale else np.zeros_like(donation)).astype(np.float32)
            info = float(band.mean())
            evidence_mode = "detail_transfer"
            if info < .005:
                if not equal_resolution_consensus:
                    diagnostics.append({"pair": pair, "tile": tile, "receiving_side": receiving,
                                        "rejected": "no_global_donor_frequency_advantage", "band_fraction": info})
                    continue
                band = np.minimum(donation, confidence[receiving]).astype(np.float32)
                info = float(band.mean())
                evidence_mode = "equal_resolution_consensus"
            receiver = fused[receiving].copy()
            donated = fused[donor]
            common_sigma = max(.5, .5/max(min(r_scale, d_scale), .1))
            receiver_mask = support[receiving][best[receiving]]
            donor_mask = support[donor][best[donor]]
            registration_support = registration_support_mask(receiver_mask, donor_mask, 5)
            if registration_support.sum() < max(128, chart_size**2*.25):
                diagnostics.append({"pair": pair, "tile": tile, "receiving_side": receiving,
                                    "rejected": "insufficient_registration_overlap"})
                continue
            reference = masked_blur(receiver, receiver_mask, common_sigma)
            source = masked_blur(donated, donor_mask, common_sigma)
            affine_accepted = False
            if alignment_mode == "affine":
                _, shift, affine_accepted = align_affine(reference, source, registration_support)
            elif alignment_mode == "translation":
                _, shift = align_translation(reference, source, registration_support, maximum_shift=5)
            else:
                raise ValueError("Unknown texture registration model")
            donated = cv2.warpAffine(donated, shift, (chart_size, chart_size),
                                      flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REFLECT101)
            source_support = cv2.warpAffine(donor_mask.astype(np.float32), shift, (chart_size, chart_size),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT) > .999
            if alignment_mode == "affine":
                donor_indices = [best[donor]] if confidence_mode == "model_error" else (used[donor] if fuse_views else eligible[donor])
                donation = frequency_confidence(matrices[donor][donor_indices]@shift[:, :2], chart_size)
                band = (donation.copy() if confidence_mode == "model_error" else
                        np.maximum(donation-confidence[receiving], 0)
                        if d_scale >= detail_donor_ratio*r_scale else np.zeros_like(donation)).astype(np.float32)
                info = float(band.mean())
                if info < .005:
                    if not equal_resolution_consensus:
                        continue
                    band = np.minimum(donation, confidence[receiving]).astype(np.float32)
                    info = float(band.mean())
                    evidence_mode = "equal_resolution_consensus"
            low_r = masked_blur(receiver, receiver_mask, 6)
            low_d = masked_blur(donated, source_support, 6)
            gain = np.clip(low_r/np.maximum(low_d, .03), .4, 2.5)
            normalized = donated*gain
            transfer_support = source_support & receiver_mask
            for image in (receiver, normalized):
                # Do not ring around a hole when verifying or decomposing detail.
                image[~transfer_support] = masked_blur(image, transfer_support, 4)[~transfer_support]
            common = np.minimum(donation, confidence[receiving]) if alignment_mode == "affine" else np.minimum(confidence[0], confidence[1])
            common_images = [np.fft.ifft2(np.fft.fft2(a, axes=(0, 1))*common[..., None],
                                          axes=(0, 1)).real.astype(np.float32)
                             for a in (receiver, normalized)]
            interior = np.zeros((chart_size, chart_size), bool); interior[4:-4, 4:-4] = True
            canonical_support = cv2.resize(base[pair, y:y+size, x:x+size].astype(np.uint8),
                                  (chart_size, chart_size), interpolation=cv2.INTER_NEAREST) > 0
            if whole_chart:
                interior &= cv2.erode(canonical_support.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            interior &= transfer_support
            score = correlation(*common_images, interior)
            detail = detail_correlation(*common_images, interior)
            row = {"pair": pair, "tile": tile, "receiving_side": receiving, "donor_side": donor,
                   "crop": [int(x), int(y), int(size)], "band_fraction": info,
                   "receiver_view": best[receiving], "donor_view": best[donor],
                   "receiver_resolution": r_scale, "donor_resolution": d_scale,
                   "common_correlation": score, "common_detail_correlation": detail,
                   "alignment": shift.tolist(), "evidence_mode": evidence_mode}
            if fuse_views:
                row.update(donor_fused_views=[int(i) for i in used[donor]],
                           receiver_fused_views=[int(i) for i in used[receiving]])
            if alignment_mode == "affine":
                row.update(alignment_mode=alignment_mode, affine_accepted=affine_accepted,
                           warp_metric_error=float(np.linalg.norm(shift[:, :2]-np.eye(2))))
            if score < .85 or detail < .6:
                row["rejected"] = "resolved_texture_disagreement"
                diagnostics.append(row)
                continue
            if confidence_mode == "model_error":
                rendered = [cv2.resize(observations["renders"][best[side], pair, side, y:y+size, x:x+size],
                                        (chart_size, chart_size)) for side in range(2)]
                source_render = cv2.warpAffine(rendered[donor], shift, (chart_size, chart_size),
                                      flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT101)
                receiver_error = receiver-rendered[receiving]
                donor_error = normalized-source_render*gain
                band = model_error_confidence(receiver_error, donor_error, donation, canonical_support)
                info = float(band.mean())
                row.update(confidence_mode=confidence_mode, band_fraction=info,
                           receiver_model_mse=float((receiver_error[interior]**2).mean()),
                           donor_model_mse=float((donor_error[interior]**2).mean()))
                if info < .005:
                    row["rejected"] = "no_donor_reconstruction_advantage"
                    diagnostics.append(row); continue
            spectrum = np.fft.fft2(normalized, axes=(0, 1))
            added = np.fft.ifft2(spectrum*band[..., None], axes=(0, 1)).real
            row["detail_std"] = float(added.std())
            if added.std() < .001:
                row["rejected"] = "no_reliable_missing_detail"
                diagnostics.append(row)
                continue
            candidates.append({"metadata": row, "world": points[receiving],
                               "donor_world": points[donor],
                               "canonical_support": canonical_support, "transfer_support": transfer_support,
                               "target": normalized.astype(np.float32), "band": band, "donor_confidence": donation,
                               "receiver": receiver, "donor": donated,
                               "views": eligible[receiving].tolist(),
                               "source_support": support[receiving],
                               "receiver_matrices": matrices[receiving]})
            diagnostics.append(row)
    if require_donor_consensus:
        candidates, consensus_diagnostics = independent_donor_consensus(
            candidates, minimum_correlation=minimum_donor_correlation, weight_coherence=weight_donor_coherence)
        diagnostics.extend(consensus_diagnostics)
    return candidates, diagnostics


def independent_donor_consensus(candidates, minimum_correlation=.85, weight_coherence=False):
    """Accept matching predictions from spatially distinct physical donors."""
    from gamesplat.periodic_textures import donor_agreement, donor_frequency_agreement

    groups = {}
    for candidate in candidates:
        points = candidate["world"]
        key = np.round(points[[0, 0, -1, -1], [0, -1, -1, 0]], 6).tobytes()
        groups.setdefault(key, []).append(candidate)
    accepted, diagnostics = [], []
    for group in groups.values():
        group.sort(key=lambda c: c["metadata"]["donor_resolution"], reverse=True)
        distinct = []
        for candidate in group:
            donor = candidate["donor_world"]
            extent = max(np.linalg.norm(donor[0, -1]-donor[0, 0]),
                         np.linalg.norm(donor[-1, 0]-donor[0, 0]))
            if any(np.linalg.norm(donor.mean((0, 1))-other["donor_world"].mean((0, 1))) < .5*extent
                   for other in distinct):
                continue
            distinct.append(candidate)
        if len(distinct) < 2:
            diagnostics.append({"pair": group[0]["metadata"]["pair"], "rejected": "no_independent_material_donor"})
            continue
        first, second = distinct[:2]
        band = np.minimum(first["band"], second["band"])
        support = first["canonical_support"] & second["canonical_support"]
        a = first["donor"]/max(float(first["donor"].mean()), .03)
        b = second["donor"]/max(float(second["donor"].mean()), .03)
        agreement = donor_agreement(a, b, band, support)
        if (band.mean() < .005 or agreement["correlation"] < minimum_correlation or agreement["local_quartile"] < .5
                or agreement["active_regions"] < 4 or agreement["detail_std"] < .002):
            diagnostics.append({"pair": first["metadata"]["pair"], "rejected": "observed_donors_disagree", **agreement})
            continue
        confidence_mean = 1.
        if weight_coherence:
            coherence = donor_frequency_agreement(first["target"], second["target"], support)
            confidence_mean = float((band*coherence).sum()/max(band.sum(), 1e-8))
            band = band*coherence
            if band.mean() < .005:
                diagnostics.append({"pair": first["metadata"]["pair"], "rejected": "no_consistent_donor_frequency_band"})
                continue
        result = dict(first, target=(first["target"]+second["target"])/2, band=band,
                      canonical_support=support)
        result["metadata"] = dict(first["metadata"], consensus_pairs=[c["metadata"]["pair"] for c in distinct[:2]],
                                   independent_donors=2, donor_consensus=agreement,
                                   donor_confidence_mean=confidence_mean, coherence_weighted=weight_coherence,
                                   effective_band_fraction=float(band.mean()))
        accepted.append(result)
    return accepted, diagnostics
