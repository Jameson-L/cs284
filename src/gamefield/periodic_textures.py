"""Whole material-period analysis in automatically aligned planar atlases."""

import cv2
import numpy as np

from gamefield.texture_prior import correlation, frequency_confidence, sample_at


def atlas_normal(atlas):
    world = atlas["world"]
    n = np.cross(world[0, -1]-world[0, 0], world[-1, 0]-world[0, 0])
    return n/np.linalg.norm(n)


def rectify_material_axes(atlas, directions):
    """Align to another orthogonal scene plane, without naming a world up axis."""
    world = atlas["world"]
    origin = world[0, 0].astype(np.float64)
    du = (world[0, -1]-origin)/(world.shape[1]-1)
    dv = (world[-1, 0]-origin)/(world.shape[0]-1)
    normal = np.cross(du, dv); normal /= np.linalg.norm(normal)
    axes = np.asarray(directions, np.float64)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    error = np.abs(axes@normal)
    direction = axes[error.argmin()]
    if error.min() > .15:
        raise ValueError("No independently supported orthogonal material axis")
    u = direction-normal*(direction@normal); u /= np.linalg.norm(u)
    basis = np.stack([u, np.cross(normal, u)], -1)
    step = (np.linalg.norm(du)+np.linalg.norm(dv))/2
    corners = world[[0, 0, -1, -1], [0, -1, -1, 0]]
    uv = (corners-origin)@basis/step
    lo, hi = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int)
    y, x = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    points = origin+np.stack([x, y], -1)@basis.T*step
    old = (points-origin)@np.linalg.pinv(np.stack([du, dv], -1)).T
    valid = sample_at(atlas["mask"].astype(np.float32), old) > .999
    quality = sample_at(atlas["quality"], old)
    valid &= quality > .08
    return {"world": points.astype(np.float32), "rgb": sample_at(atlas["rgb"], old),
            "quality": quality, "mask": valid, "orthogonality_error": float(error.min())}


def material_periods(image, support, axis, minimum=12, maximum=None):
    """Masked band-pass autocorrelation; return physical repeat candidates.

    Complete periods, rather than arbitrary tiny edge crops, can provide evidence
    of material identity. A peak alone does not certify that identity.
    """
    gray = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
    detail = cv2.GaussianBlur(gray, (0, 0), 1)-cv2.GaussianBlur(gray, (0, 0), 6)
    mask = cv2.erode(support.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if axis == 0:
        detail, mask = detail.T, mask.T
    elif axis != 1:
        raise ValueError("Material periodicity uses one of two atlas axes")
    maximum = min(detail.shape[1]//2, 320) if maximum is None else min(maximum, detail.shape[1]-1)
    scores = []
    for shift in range(minimum-1, maximum+2):
        if shift >= detail.shape[1]:
            break
        valid = mask[:, :-shift] & mask[:, shift:]
        a, b = detail[:, :-shift][valid], detail[:, shift:][valid]
        if len(a) < 512:
            scores.append(0.)
            continue
        a, b = a-a.mean(), b-b.mean()
        scores.append(float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-12)))
    peaks = []
    for i in range(1, len(scores)-1):
        if scores[i] < .45 or scores[i] <= scores[i-1] or scores[i] < scores[i+1]:
            continue
        denominator = scores[i-1]-2*scores[i]+scores[i+1]
        subpixel = .5*(scores[i-1]-scores[i+1])/denominator if abs(denominator) > 1e-10 else 0
        peaks.append({"period": float(minimum-1+i+np.clip(subpixel, -.5, .5)), "correlation": scores[i]})
    peaks.sort(key=lambda p: p["correlation"], reverse=True)
    return peaks, {"minimum": minimum-1, "scores": scores}


def shared_scene_period(atlases, period_reports, tolerance=.03):
    """Infer a common small repeat size from independent plane-axis evidence."""
    evidence = []
    for identifier, atlas in atlases.items():
        world = atlas["world"]
        step = np.linalg.norm(world[0, -1]-world[0, 0])/(world.shape[1]-1)
        for axis in (0, 1):
            for peak in period_reports[str(identifier)]["periods"][f"resolved-{axis}"]["peaks"]:
                if peak["correlation"] >= .65:
                    evidence.append((float(peak["period"]*step), identifier, axis, peak["correlation"]))
    hypotheses = []
    for period, _, _, _ in evidence:
        votes = {}
        for value, plane, axis, confidence in evidence:
            if abs(value/period-1) <= tolerance:
                key = plane, axis
                if key not in votes or confidence > votes[key][1]:
                    votes[key] = value, confidence
        if len(votes) < 3 or len({p for p, _ in votes}) < 2:
            continue
        strength = sum(v[1] for v in votes.values())
        hypotheses.append({"period": sum(v[0]*v[1] for v in votes.values())/strength,
                           "strength": strength, "axes": len(votes)})
    if not hypotheses:
        return None, []
    strongest = max(h["strength"] for h in hypotheses)
    selected = min(h["period"] for h in hypotheses if h["strength"] >= .8*strongest)
    return float(selected), hypotheses


def donor_agreement(a, b, band, support=None):
    """Require distributed agreement in detail the receiver cannot resolve."""
    n = a.shape[0]
    y, x = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    polynomial = np.stack([np.ones_like(x), x, y, x*x, y*y, x*y], -1).reshape(-1, 6)
    basis = np.linalg.qr(polynomial)[0]
    window = np.outer(np.hanning(n), np.hanning(n))
    if support is not None:
        window *= support
    details = []
    for image in (a, b):
        flat = image.reshape(-1, 3)
        residual = (flat-basis@(basis.T@flat)).reshape(n, n, 3)
        filtered = np.fft.ifft2(np.fft.fft2(residual*window[..., None], axes=(0, 1))
                                *np.sqrt(band[..., None]), axes=(0, 1)).real
        details.append(filtered.astype(np.float32))
    local = []
    for yy in range(0, n, n//4):
        for xx in range(0, n, n//4):
            patch = [im[yy:yy+n//4, xx:xx+n//4] for im in details]
            if min(p.std() for p in patch) < .002:
                continue
            local.append(correlation(*patch, np.ones(patch[0].shape[:2], bool)))
    return {"correlation": correlation(*details, np.ones((n, n), bool)),
            "local_quartile": float(np.quantile(local, .25)) if local else 0.,
            "active_regions": len(local), "detail_std": float(min(d.std() for d in details))}


def donor_frequency_agreement(a, b, support):
    """Estimate shared signal / total power from two independent donors.

    Independent observation noise contributes to auto-power but not cross-power.
    Negative cross-power abstains; equal aligned detail receives unit weight.
    """
    n = a.shape[0]
    y, x = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    polynomial = np.stack([np.ones_like(x), x, y, x*x, y*y, x*y], -1).reshape(-1, 6)
    basis = np.linalg.qr(polynomial)[0]
    window = np.outer(np.hanning(n), np.hanning(n))*support
    spectra = []
    for image in (a, b):
        flat = image.reshape(-1, 3)
        residual = (flat-basis@(basis.T@flat)).reshape(n, n, 3)
        spectra.append(np.fft.fft2(residual*window[..., None], axes=(0, 1)))
    first, second = spectra
    cross = (first*second.conj()).real.sum(-1)
    total = .5*(abs(first)**2+abs(second)**2).sum(-1)

    def smooth(value):
        for axis in (0, 1):
            value = .5*value+.25*(np.roll(value, 1, axis)+np.roll(value, -1, axis))
        return value

    return np.clip(smooth(cross)/np.maximum(smooth(total), 1e-12), 0, 1).astype(np.float32)


def periodic_tiles(atlas, periods, phase, size=64):
    """Sample complete periods at a shared phase; no manually chosen tiles."""
    px, py = periods
    height, width = atlas["mask"].shape
    origin = atlas["world"][0, 0]
    du = (atlas["world"][0, -1]-origin)/(width-1)
    dv = (atlas["world"][-1, 0]-origin)/(height-1)
    tiles = []
    for y in np.arange(phase[1]*py, height-py, py):
        for x in np.arange(phase[0]*px, width-px, px):
            yy, xx = np.meshgrid(y+(np.arange(size)+.5)*py/size-.5,
                                  x+(np.arange(size)+.5)*px/size-.5, indexing="ij")
            xy = np.stack([xx, yy], -1).astype(np.float32)
            valid = sample_at(atlas["mask"].astype(np.float32), xy) > .999
            if valid.mean() < .98:
                continue
            rgb = sample_at(atlas["rgb"], xy)
            if rgb.std() < .015:
                continue
            q = float(np.quantile(sample_at(atlas["quality"], xy)[valid], .25))*min(px, py)/size
            world = origin+xx[..., None]*du+yy[..., None]*dv
            tiles.append({"rgb": rgb, "world": world.astype(np.float32), "resolution": q,
                          "origin": [float(x), float(y)], "support": valid})
    return tiles


def whole_material_proposals(atlas, periods, phase_steps=4):
    """Two distinct donors must predict the same missing detail, unambiguously."""
    best = {"score": -1., "pairs": [], "tiles": [], "diagnostics": []}
    size = 64
    rotations = range(4) if abs(periods[0]/periods[1]-1) < .05 else (0, 2)
    for phase_y in np.arange(phase_steps)/phase_steps:
        for phase_x in np.arange(phase_steps)/phase_steps:
            tiles = periodic_tiles(atlas, periods, [phase_x, phase_y], size)
            normalized = [t["rgb"]/max(float(t["rgb"].mean()), .03) for t in tiles]
            confidence = [frequency_confidence([np.eye(2)*t["resolution"]], size) for t in tiles]
            interior = np.zeros((size, size), bool); interior[5:-5, 5:-5] = True
            pairs, diagnostics = [], []
            for receiver, tile in enumerate(tiles):
                q = tile["resolution"]
                matches = []
                sigma = .5/max(q, .08)
                a = cv2.GaussianBlur(normalized[receiver], (0, 0), sigma)
                for donor, other in enumerate(tiles):
                    if donor == receiver or other["resolution"] < max(.5, 1.5*q):
                        continue
                    best_match = None
                    for rotation in rotations:
                        image = np.rot90(normalized[donor], rotation)
                        b = cv2.GaussianBlur(image, (0, 0), sigma)
                        coarse = correlation(a, b, interior)
                        if best_match is None or coarse > best_match["score"]:
                            best_match = {"donor": donor, "rotation": rotation, "score": coarse, "image": image}
                    if best_match["score"] >= .9:
                        matches.append(best_match)
                matches.sort(key=lambda p: p["score"], reverse=True)
                row = {"receiver": receiver, "resolution": q, "matching_donors": len(matches)}
                if len(matches) < 2:
                    row["rejected"] = "not_two_identifiable_donors"
                    diagnostics.append(row); continue
                first, second = matches[:2]
                band = np.maximum(np.minimum(confidence[first["donor"]], confidence[second["donor"]])-confidence[receiver], 0)
                agreement = donor_agreement(first["image"], second["image"], band)
                row.update(agreement)
                if (band.mean() < .005 or agreement["correlation"] < .85 or agreement["local_quartile"] < .5
                        or agreement["active_regions"] < 4 or agreement["detail_std"] < .002):
                    row["rejected"] = "donors_disagree_on_missing_detail"
                    diagnostics.append(row); continue
                ambiguous = False
                for alternative in matches[2:]:
                    if alternative["score"] < first["score"]-.025:
                        break
                    common_band = np.maximum(np.minimum(confidence[first["donor"]], confidence[alternative["donor"]])-confidence[receiver], 0)
                    check = donor_agreement(first["image"], alternative["image"], common_band)
                    if check["correlation"] < .8 or check["local_quartile"] < .4:
                        ambiguous = True; break
                if ambiguous:
                    row["rejected"] = "ambiguous_material_identity"
                    diagnostics.append(row); continue
                pair = {"receiver": receiver, "donors": [m["donor"] for m in (first, second)],
                        "rotations": [int(m["rotation"]) for m in (first, second)],
                        "score": float(first["score"]), "agreement": agreement,
                        "band_fraction": float(band.mean())}
                pairs.append(pair); diagnostics.append(row)
            score = sum(p["band_fraction"]*p["agreement"]["detail_std"] for p in pairs)
            if (score, len(tiles)) > (best["score"], len(best["tiles"])):
                best = {"score": score, "pairs": pairs, "tiles": tiles, "diagnostics": diagnostics,
                        "phase": [float(phase_x), float(phase_y)]}
    return best


def material_disjoint(a, b):
    """Reject another phase crop of the same physical surface as evidence."""
    wa, wb = a["world"], b["world"]
    u, v = wa[0, -1]-wa[0, 0], wa[-1, 0]-wa[0, 0]
    normal = np.cross(u, v); normal /= np.linalg.norm(normal)
    other_normal = np.cross(wb[0, -1]-wb[0, 0], wb[-1, 0]-wb[0, 0])
    other_normal /= np.linalg.norm(other_normal)
    if abs(normal@other_normal) < .98:
        return True
    offset = wb.mean((0, 1))-wa.mean((0, 1))
    if abs(offset@normal) > .1*max(np.linalg.norm(u), np.linalg.norm(v)):
        return True
    basis = np.stack([u, v], -1)
    corners = lambda w: w[[0, 0, -1, -1], [0, -1, -1, 0]]
    quads = [np.float32((corners(w)-wa[0, 0])@np.linalg.pinv(basis).T) for w in (wa, wb)]
    overlap, _ = cv2.intersectConvexConvex(*quads)
    return overlap < .02*min(abs(cv2.contourArea(q)) for q in quads)


def match_material_bank(tiles, maximum_receivers=24):
    """Search material instances across planes and phase hypotheses, train only."""
    if not tiles:
        return [], []
    size = tiles[0]["rgb"].shape[0]
    images = [t["rgb"]/max(float(t["rgb"].mean()), .03) for t in tiles]
    confidence = [frequency_confidence([np.eye(2)*t["resolution"]], size) for t in tiles]
    interior = np.zeros((size, size), bool); interior[5:-5, 5:-5] = True
    pairs, diagnostics = [], []
    for receiver, tile in enumerate(tiles):
        q = tile["resolution"]
        eligible = [d for d, donor in enumerate(tiles) if donor["resolution"] >= max(.5, 1.5*q)
                    and material_disjoint(tile, donor)]
        if len(eligible) < 2:
            continue
        sigma = .5/max(q, .08)
        a = cv2.GaussianBlur(images[receiver], (0, 0), sigma)
        # Rank using compact descriptors, then verify full canonical images.
        descriptor = cv2.resize(a[5:-5, 5:-5], (16, 16)).ravel()
        descriptor -= descriptor.mean(); descriptor /= max(np.linalg.norm(descriptor), 1e-8)
        vectors, identifiers = [], []
        for donor in eligible:
            b = cv2.GaussianBlur(images[donor], (0, 0), sigma)
            for rotation in range(4):
                value = cv2.resize(np.rot90(b, rotation)[5:-5, 5:-5], (16, 16)).ravel()
                value -= value.mean(); value /= max(np.linalg.norm(value), 1e-8)
                vectors.append(value); identifiers.append((donor, rotation))
        scores = np.asarray(vectors)@descriptor
        matches, used = [], set()
        for index in np.argsort(scores)[::-1]:
            if scores[index] < .9:
                break
            donor, rotation = identifiers[index]
            if donor in used:
                continue
            image = np.rot90(images[donor], rotation)
            score = correlation(a, cv2.GaussianBlur(image, (0, 0), sigma), interior)
            if score < .9:
                continue
            used.add(donor)
            matches.append({"donor": donor, "rotation": rotation, "score": score, "image": image})
        matches.sort(key=lambda m: -m["score"])
        if len(matches) < 2:
            continue
        first = matches[0]
        alternatives = [m for m in matches[1:] if material_disjoint(tiles[first["donor"]], tiles[m["donor"]])]
        if not alternatives:
            continue
        second = alternatives[0]
        band = np.maximum(np.minimum(confidence[first["donor"]], confidence[second["donor"]])-confidence[receiver], 0)
        support = tile["support"] & np.rot90(tiles[first["donor"]]["support"], first["rotation"])
        support &= np.rot90(tiles[second["donor"]]["support"], second["rotation"])
        agreement = donor_agreement(first["image"], second["image"], band, support)
        row = {"receiver": receiver, "donors": [m["donor"] for m in (first, second)],
               "rotations": [m["rotation"] for m in (first, second)], "agreement": agreement,
               "band_fraction": float(band.mean()), "score": float(first["score"])}
        if (band.mean() < .005 or agreement["correlation"] < .85 or agreement["local_quartile"] < .5
                or agreement["active_regions"] < 4 or agreement["detail_std"] < .002):
            diagnostics.append(dict(row, rejected="whole_donors_disagree")); continue
        ambiguous = False
        for alternative in alternatives[1:]:
            if alternative["score"] < first["score"]-.025:
                break
            if not material_disjoint(tiles[second["donor"]], tiles[alternative["donor"]]):
                continue
            check_band = np.maximum(np.minimum(confidence[first["donor"]], confidence[alternative["donor"]])-confidence[receiver], 0)
            check = donor_agreement(first["image"], alternative["image"], check_band, support)
            if check["correlation"] < .8 or check["local_quartile"] < .4:
                ambiguous = True; break
        if ambiguous:
            diagnostics.append(dict(row, rejected="ambiguous_material_identity")); continue
        pairs.append(row)
    pairs.sort(key=lambda p: -p["band_fraction"]*p["agreement"]["detail_std"])
    selected = []
    for pair in pairs:
        if any(not material_disjoint(tiles[pair["receiver"]], tiles[p["receiver"]]) for p in selected):
            continue
        selected.append(pair)
        if len(selected) >= maximum_receivers:
            break
    return selected, diagnostics


def discover_cached_materials(cache, output, phase_steps=4, period_tolerance=.03, maximum_receivers=24):
    """Run whole-pattern discovery on every cached plane, without chosen tiles."""
    from pathlib import Path

    from gamefield.io import write_json
    from gamefield.texture import NoTextureCandidates

    cache, output = Path(cache), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    atlases = {int(p.stem.split("-")[-1]): dict(np.load(p)) for p in sorted(cache.glob("atlas-*.npz"))}
    if len(atlases) < 2:
        raise NoTextureCandidates("Need independent scene planes to infer a material coordinate frame")
    normals = np.asarray([atlas_normal(a) for a in atlases.values()])
    aligned, reports, diagnostics = {}, {}, []
    for identifier, atlas in atlases.items():
        try:
            rectified = rectify_material_axes(atlas, normals.copy())
        except ValueError as error:
            diagnostics.append({"plane": identifier, "rejected": str(error)})
            continue
        aligned[identifier] = rectified
        reports[str(identifier)] = {"shape": list(rectified["mask"].shape), "periods": {}}
        for axis in (0, 1):
            resolved = rectified["mask"] & (rectified["quality"] >= .5)
            peaks, _ = material_periods(rectified["rgb"], resolved, axis)
            reports[str(identifier)]["periods"][f"resolved-{axis}"] = {"peaks": peaks}
        print(f"Material periods: plane {identifier}", flush=True)
    period, hypotheses = shared_scene_period(aligned, reports, tolerance=period_tolerance)
    write_json(output/"periods.json", {"planes": reports, "period": period, "hypotheses": hypotheses})
    periods = []
    for hypothesis in sorted(hypotheses, key=lambda h: h["period"]):
        if not any(abs(hypothesis["period"]/p-1) < period_tolerance for p in periods):
            periods.append(hypothesis["period"])
    proposals, predictions = {}, []
    for period in periods:
        tiles = []
        for identifier, atlas in aligned.items():
            world = atlas["world"]
            step = np.linalg.norm(world[0, -1]-world[0, 0])/(world.shape[1]-1)
            for phase_y in np.arange(phase_steps)/phase_steps:
                for phase_x in np.arange(phase_steps)/phase_steps:
                    sampled = periodic_tiles(atlas, [period/step]*2, [phase_x, phase_y])
                    tiles.extend(dict(t, plane=identifier, phase=[float(phase_x), float(phase_y)]) for t in sampled)
        pairs, rejected = match_material_bank(tiles, maximum_receivers=maximum_receivers)
        proposals[str(period)] = {"tiles": len(tiles), "pairs": pairs, "diagnostics": rejected}
        for pair in pairs:
            selected = [tiles[d] for d in pair["donors"]]
            predictions.append({"pair": pair, "receiver": tiles[pair["receiver"]],
                                "donors": selected, "period": period})
        print(f"Cross-plane material period {period:.6f}: {len(tiles)} tiles, {len(pairs)} receivers", flush=True)
    predictions.sort(key=lambda p: -p["pair"]["band_fraction"]*p["pair"]["agreement"]["detail_std"])
    selected, records = [], []
    for prediction in predictions:
        receiver, donors, pair = prediction["receiver"], prediction["donors"], prediction["pair"]
        if any(not material_disjoint(receiver, previous["receiver"]) for previous in selected):
            continue
        support = receiver["support"].copy()
        world = []
        for donor, rotation in zip(donors, pair["rotations"]):
            world.append(np.rot90(donor["world"], rotation, axes=(0, 1)))
            support &= np.rot90(donor["support"], rotation)
        filename = f"receiver-{len(selected):02d}-support.png"
        cv2.imwrite(str(output/filename), support.astype(np.uint8)*255)
        for donor, grid in zip(donors, world):
            grids = np.asarray([grid, receiver["world"]])
            records.append({"id": len(records), "train_index": None, "kind": "whole_material_consensus",
                            "proposal": dict(pair, plane=receiver["plane"], donor_plane=donor["plane"],
                                             phase=receiver["phase"], period=prediction["period"]),
                            "world_quads": grids[:, [0, 0, -1, -1], [0, -1, -1, 0]].tolist(),
                            "support_file": filename})
        selected.append(prediction)
        if len(selected) >= maximum_receivers:
            break
    write_json(output/"surface_matches.json", {
        "verified": records, "diagnostics": diagnostics, "hypotheses": proposals,
        "protocol": "All cached training-only planes and supported periods; phase-bank matching across planes; "
                    "two spatially distinct donors; full-view visibility and consensus still require observation audit."})
    return {"output": str(output), "periods": periods, "records": len(records)}
