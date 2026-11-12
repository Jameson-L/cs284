"""Planar texture-template proposals that do not require SIFT on a far instance."""

import cv2
import numpy as np


def ordered_quad(points):
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(0)
    angle = np.arctan2(points[:, 1]-center[1], points[:, 0]-center[0])
    points = points[np.argsort(angle)]
    return np.roll(points, -int(np.argmin(points.sum(1))), axis=0)


def quad_patch(image, quad, size=64, expansion=1.25):
    destination = np.float32([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]])
    transform = cv2.getPerspectiveTransform(ordered_quad(quad), destination)
    pad = (expansion-1)*(size-1)/2
    expanded = np.float32([[-pad, -pad], [size-1+pad, -pad],
                           [size-1+pad, size-1+pad], [-pad, size-1+pad]])
    source = cv2.perspectiveTransform(expanded[None], np.linalg.inv(transform))[0]
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(image, matrix, (size, size)), source


def discover_quads(image, valid, minimum_area=64, maximum_quads=120):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    proposed = []
    for low, high in ((20, 60), (40, 120), (70, 180)):
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .6), low, high)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            if perimeter < 30:
                continue
            for epsilon in (.015, .025, .04):
                polygon = cv2.approxPolyDP(contour, epsilon*perimeter, True)
                if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                    continue
                quad = ordered_quad(polygon)
                area = cv2.contourArea(quad)
                sides = np.linalg.norm(quad-np.roll(quad, 1, axis=0), axis=1)
                if not minimum_area < area < .2*image.shape[0]*image.shape[1]:
                    continue
                if sides.min() < 6 or sides.max()/sides.min() > 6:
                    continue
                patch, expanded = quad_patch(image, quad)
                mask, _ = quad_patch(valid, quad)
                if (mask > 254).mean() < .98:
                    continue
                if cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std() < 8:
                    continue
                proposed.append({"quad": quad, "expanded": expanded, "area": area, "patch": patch})
                break
    # Suppress the same edge detected by several thresholds/contour directions.
    proposed.sort(key=lambda x: -x["area"])
    result = []
    for proposal in proposed:
        duplicate = False
        for existing in result:
            if np.linalg.norm(proposal["quad"].mean(0)-existing["quad"].mean(0)) > 10:
                continue
            intersection, _ = cv2.intersectConvexConvex(proposal["quad"], existing["quad"])
            if intersection/max(proposal["area"], existing["area"]) > .8:
                duplicate = True
                break
        if not duplicate:
            result.append(proposal)
        if len(result) >= maximum_quads:
            break
    return result


def repeated_quads(quads, minimum_correlation=.92):
    pairs = []
    for receiver, target in enumerate(quads):
        best = None
        for donor, source in enumerate(quads):
            ratio = source["area"]/target["area"]
            if ratio < 1.5:
                continue
            overlap, _ = cv2.intersectConvexConvex(source["expanded"], target["expanded"])
            if overlap > .02*target["area"]:
                continue
            # Compare in the weak observation's supported bandwidth, not at the
            # close observation's fine resolution. Keep original RGB for priors.
            common = min(24, max(8, int(np.sqrt(target["area"])*.75)))
            a = cv2.resize(source["patch"], (common, common), interpolation=cv2.INTER_AREA).astype(float)
            b = cv2.resize(target["patch"], (common, common), interpolation=cv2.INTER_AREA).astype(float)
            color_a, color_b = a.mean((0, 1)), b.mean((0, 1))
            if color_a @ color_b/max(np.linalg.norm(color_a)*np.linalg.norm(color_b), 1e-8) < .98:
                continue
            for rotation in range(4):
                shifted = np.rot90(a, rotation)
                x = shifted-shifted.mean((0, 1), keepdims=True)
                y = b-b.mean((0, 1), keepdims=True)
                score = float((x*y).sum()/max(np.linalg.norm(x)*np.linalg.norm(y), 1e-8))
                if score >= minimum_correlation and (best is None or score > best["correlation"]):
                    best = {"donor": donor, "receiver": receiver, "rotation": rotation,
                            "correlation": score, "area_ratio": ratio}
        if best is not None:
            pairs.append(best)
    return sorted(pairs, key=lambda p: -p["correlation"])


def translated_instance(source_world, target_pixels, intrinsics, pose):
    """Known-orientation planar instance translation from weak image corners.

    Unlike triangulating different instances together, this retains their
    separation and uses the repeated template's metric shape as a prior.
    """
    fx, fy, cx, cy = intrinsics
    source_camera = (source_world-pose[:3, 3]) @ pose[:3, :3]
    source_camera = source_camera*np.array([1., -1., -1.])
    shape = source_camera-source_camera.mean(0)
    uv = (target_pixels+.5-[cx, cy])/[fx, fy]
    equations, right = [], []
    for point, (u, v) in zip(shape, uv):
        equations.extend([[1, 0, -u], [0, 1, -v]])
        right.extend([u*point[2]-point[0], v*point[2]-point[1]])
    translation = np.linalg.lstsq(np.asarray(equations), np.asarray(right), rcond=None)[0]
    target_camera = shape+translation
    if (target_camera[:, 2] <= 0).any():
        return None
    projected = np.stack([fx*target_camera[:, 0]/target_camera[:, 2]+cx-.5,
                           fy*target_camera[:, 1]/target_camera[:, 2]+cy-.5], -1)
    error = float(np.sqrt(np.mean((projected-target_pixels)**2)))
    target_world = (target_camera*np.array([1., -1., -1.])) @ pose[:3, :3].T+pose[:3, 3]
    return target_world, error


def rectangle_plane(quad, intrinsics, pose, depth):
    """Metric rectification of an image rectangle, with baseline depth scale."""
    from gamesplat.texture_prior import pixel_intersect, sample_at

    fx, fy, cx, cy = intrinsics
    points = np.c_[quad+.5, np.ones(4)]
    edges = np.cross(points, np.roll(points, -1, axis=0))
    vanishing = [np.cross(edges[0], edges[2]), np.cross(edges[1], edges[3])]
    inverse = np.linalg.inv(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]))
    directions = [inverse @ p for p in vanishing]
    directions = [v/max(np.linalg.norm(v), 1e-12) for v in directions]
    if abs(directions[0] @ directions[1]) > .25:
        return None
    normal_camera = np.cross(*directions)
    normal_camera /= max(np.linalg.norm(normal_camera), 1e-12)
    center = quad.mean(0)
    z = float(sample_at(depth, center[None])[0])
    if not np.isfinite(z) or z <= 0 or abs(normal_camera[2]) < .15:
        return None
    center_camera = np.array([(center[0]+.5-cx)/fx, (center[1]+.5-cy)/fy, 1])*z
    normal = pose[:3, :3] @ (normal_camera*np.array([1., -1., -1.]))
    world_center = pose[:3, :3] @ (center_camera*np.array([1., -1., -1.]))+pose[:3, 3]
    plane = {"center": world_center, "normal": normal, "source": "rectangle_vanishing_directions"}
    corners, depths = pixel_intersect(quad, intrinsics, pose, plane)
    if not np.isfinite(corners).all() or (depths <= 0).any():
        return None
    plane["extent"] = float(np.linalg.norm(corners-world_center, axis=1).max())
    plane["tolerance"] = .05*plane["extent"]
    return plane
