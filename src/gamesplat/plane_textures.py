"""Classical planar rectification and dense repeated-patch retrieval."""

import cv2
import numpy as np


def dominant_planes(cloud, maximum=8, trials=512, relative_tolerance=.002):
    cloud = np.asarray(cloud, np.float64)
    cloud = cloud[np.isfinite(cloud).all(1)]
    if len(cloud) < 150:
        return []
    center = np.median(cloud, axis=0)
    extent = np.quantile(np.linalg.norm(cloud-center, axis=1), .9)
    tolerance = extent*relative_tolerance
    remaining = cloud.copy()
    rng = np.random.default_rng(42)
    planes = []
    for _ in range(maximum):
        if len(remaining) < 150:
            break
        subset = remaining[rng.choice(len(remaining), min(len(remaining), 6000), replace=False)]
        best = np.zeros(len(subset), bool)
        for _ in range(trials):
            a, b, c = subset[rng.choice(len(subset), 3, replace=False)]
            n = np.cross(b-a, c-a)
            if np.linalg.norm(n) < 1e-8:
                continue
            n /= np.linalg.norm(n)
            inside = np.abs((subset-a)@n) < tolerance
            if inside.sum() > best.sum():
                best = inside
        if best.sum() < 120:
            break
        c = subset[best].mean(0)
        _, s, axes = np.linalg.svd(subset[best]-c, full_matrices=False)
        if s[1] < .1*s[0]:
            break
        n = axes[-1]
        inside = np.abs((remaining-c)@n) < tolerance
        points = remaining[inside]
        planes.append({"center": c, "normal": n, "basis": axes[:2].T,
                       "points": points, "tolerance": tolerance})
        remaining = remaining[~inside]
    return planes


def planar_grid(plane, maximum_size=896):
    uv = (plane["points"]-plane["center"])@plane["basis"]
    lo, hi = np.quantile(uv, [.005, .995], axis=0)
    step = max(hi-lo)/(maximum_size-1)
    width, height = np.maximum(2, np.ceil((hi-lo)/step).astype(int)+1)
    y, x = np.mgrid[:height, :width]
    world = plane["center"]+(lo+np.stack([x, y], -1)*step)@plane["basis"].T
    hull = cv2.convexHull(((uv-lo)/step).astype(np.float32))
    support = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(support, np.round(hull).astype(np.int32), 1)
    return world.astype(np.float32), support > 0


def repeated_atlas_patches(image, support, resolution, sizes=(32, 48, 64), maximum=64):
    """Match disjoint equal-metric patches; geometry fixes scale and orientation."""
    proposals = []
    height, width = support.shape
    atlas_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    for size in sizes:
        patches, locations, qualities = [], [], []
        stride = max(8, size//3)
        for y in range(0, height-size+1, stride):
            for x in range(0, width-size+1, stride):
                mask = support[y:y+size, x:x+size]
                if mask.mean() < .98:
                    continue
                patch = cv2.resize(image[y:y+size, x:x+size], (24, 24), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
                high = gray-cv2.GaussianBlur(gray, (0, 0), 1.2)
                if high.std() < .012:
                    continue
                values = np.concatenate([(gray-gray.mean()).ravel(), 2*high.ravel()])
                values /= max(np.linalg.norm(values), 1e-8)
                patches.append(values)
                locations.append((x, y))
                qualities.append(float(np.quantile(resolution[y:y+size, x:x+size], .25)))
        if len(patches) < 2:
            continue
        features = np.asarray(patches, np.float32)
        similarity = features@features.T
        locations, qualities = np.asarray(locations), np.asarray(qualities)
        for receiver in range(len(patches)):
            distance = np.abs(locations-locations[receiver]).max(-1)
            eligible = (distance >= size) & (qualities > 1.3*qualities[receiver])
            scores = np.where(eligible, similarity[receiver], -1)
            rx, ry = locations[receiver]
            template = atlas_gray[ry:ry+size, rx:rx+size]
            for donor in np.argsort(scores)[-8:][::-1]:
                if scores[donor] < .45:
                    break
                # Grid phases almost never coincide with the game's texture
                # period. Refine translation at full atlas pixel resolution.
                dx, dy = locations[donor]
                x0, y0 = max(0, dx-stride), max(0, dy-stride)
                x1, y1 = min(width, dx+size+stride), min(height, dy+size+stride)
                search = atlas_gray[y0:y1, x0:x1]
                matching = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, position = cv2.minMaxLoc(matching)
                dx, dy = x0+position[0], y0+position[1]
                if score < .9 or max(abs(dx-rx), abs(dy-ry)) < size:
                    continue
                if support[dy:dy+size, dx:dx+size].mean() < .98:
                    continue
                quality = float(np.quantile(resolution[dy:dy+size, dx:dx+size], .25))
                if quality < 1.3*qualities[receiver]:
                    continue
                proposals.append({"donor_xy": [int(dx), int(dy)],
                                  "receiver_xy": locations[receiver].tolist(), "size": size,
                                  "correlation": score,
                                  "resolution_ratio": float(quality/max(qualities[receiver], 1e-8))})
                break
    proposals.sort(key=lambda r: r["correlation"]*np.log2(r["resolution_ratio"]), reverse=True)
    result = []
    for p in proposals:
        if any(np.linalg.norm(np.asarray(p["receiver_xy"])-r["receiver_xy"]) < .5*min(p["size"], r["size"])
               for r in result):
            continue
        result.append(p)
        if len(result) >= maximum:
            break
    return result
