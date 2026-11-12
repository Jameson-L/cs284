"""Conservative global screen-space HUD proposals and manual polygons.

All masks use 255=valid scene, 0=ignore. RGB images are never blacked out.
"""

import itertools
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .config import MaskConfig
from .io import read_rgb, save_image, write_json

_POLICY_ROOT = "mask_policies"


def _policy_dir(dataset: Path, name: str) -> Path:
    if not name or "/" in name or "\\" in name:
        raise ValueError("Mask policy name must be a simple directory name")
    return dataset / _POLICY_ROOT / name


def _single_mask(path: Path, label: str) -> np.ndarray:
    masks = sorted(path.glob("*.png"))
    if not masks:
        raise ValueError(f"Missing {label}")
    mask = cv2.imread(str(masks[0]), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read {label}: {masks[0]}")
    return mask


def save_mask_policy(dataset: Path, name: str, *, report: dict | None = None) -> dict:
    """Snapshot the one global screen-space mask used for every extracted frame."""
    root = _policy_dir(dataset, name)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    training = _single_mask(dataset / "masks", "training masks")
    colmap = _single_mask(dataset / "colmap_masks", "COLMAP masks")
    if training.shape != colmap.shape:
        raise ValueError("Training and COLMAP masks have different dimensions")
    save_image(root / "training_mask.png", training)
    save_image(root / "colmap_mask.png", colmap)
    for asset in ("candidates.png", "foreground_patch.png"):
        source = dataset / asset
        if source.is_file():
            shutil.copy2(source, root / asset)
    if report is None:
        report = json.loads((dataset / "mask_report.json").read_text())
    write_json(root / "report.json", report)
    return {"name": name, "shape": list(training.shape), "directory": str(root)}


def apply_mask_policy(dataset: Path, name: str) -> dict:
    """Apply a previously detected global mask without examining current frames."""
    root = _policy_dir(dataset, name)
    training = cv2.imread(str(root / "training_mask.png"), cv2.IMREAD_GRAYSCALE)
    colmap = cv2.imread(str(root / "colmap_mask.png"), cv2.IMREAD_GRAYSCALE)
    report_path = root / "report.json"
    if training is None or colmap is None or not report_path.is_file():
        raise ValueError(f"Incomplete saved mask policy: {name}")
    if training.shape != colmap.shape:
        raise ValueError(f"Saved mask policy has inconsistent dimensions: {name}")
    images = sorted((dataset / "images").glob("*.png"))
    if len(images) < 3:
        raise ValueError("Extract frames before applying a mask policy")
    for image in images:
        if read_rgb(image).shape[:2] != training.shape:
            raise ValueError(
                f"Saved mask policy {name} has shape {training.shape}, but {image.name} differs"
            )
    for directory in (dataset / "masks", dataset / "colmap_masks", dataset / "previews"):
        shutil.rmtree(directory, ignore_errors=True)
    for image in images:
        save_image(dataset / "masks" / image.name, training)
        # COLMAP appends .png to the input filename when looking up masks.
        save_image(dataset / "colmap_masks" / (image.name + ".png"), colmap)
    for asset in ("candidates.png", "foreground_patch.png"):
        source = root / asset
        destination = dataset / asset
        if source.is_file():
            shutil.copy2(source, destination)
        else:
            destination.unlink(missing_ok=True)
    report = json.loads(report_path.read_text())
    report.update(
        {
            "frames": len(images),
            "mean_mask_fraction": float((training == 0).mean()),
            "max_mask_fraction": float((training == 0).mean()),
            "mean_colmap_mask_fraction": float((colmap == 0).mean()),
            "max_colmap_mask_fraction": float((colmap == 0).mean()),
            "mask_policy": name,
            "mask_detection": "reused_broad_policy",
        }
    )
    write_json(dataset / "mask_report.json", report)
    return report


def save_refined_mask_policy(dataset: Path, name: str, refinement_dir: Path) -> dict:
    """Turn dense HUD disagreement evidence into a final global SfM mask policy."""
    initial = _policy_dir(dataset, "initial")
    initial_training = cv2.imread(str(initial / "training_mask.png"), cv2.IMREAD_GRAYSCALE)
    refined = _single_mask(refinement_dir / "refined_masks", "refined training masks")
    report_path = refinement_dir / "disagreement_report.json"
    if initial_training is None or not report_path.is_file():
        raise ValueError("HUD refinement did not produce the assets required for a refined mask policy")
    if initial_training.shape != refined.shape:
        raise ValueError("HUD refinement mask dimensions differ from the broad mask policy")
    initial_report = json.loads((initial / "report.json").read_text())
    refinement_report = json.loads(report_path.read_text())
    report = {
        **initial_report,
        "candidate_refinement": False,
        "candidate_policy": "refined_hard",
        "candidate_fraction": refinement_report["final_candidate_fraction"],
        "hud_refinement": refinement_report,
    }
    root = _policy_dir(dataset, name)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    save_image(root / "training_mask.png", refined)
    # After refinement, only confirmed HUD remains excluded, so SfM and
    # final training use the identical policy.
    save_image(root / "colmap_mask.png", refined)
    foreground = initial / "foreground_patch.png"
    if foreground.is_file():
        shutil.copy2(foreground, root / "foreground_patch.png")
    write_json(root / "report.json", report)
    return {"name": name, "shape": list(refined.shape), "report": report}


def propose_common_pixels(images: list[Path], cfg: MaskConfig) -> tuple[np.ndarray, dict]:
    """Exclude screen coordinates whose RGB range is small across all frames."""
    first = read_rgb(images[0])
    low, high = first.copy(), first.copy()
    for path in images[1:]:
        frame = read_rgb(path)
        if frame.shape != first.shape:
            raise ValueError("All frames must have the same resolution")
        np.minimum(low, frame, out=low)
        np.maximum(high, frame, out=high)
    common = (high.astype(np.int16) - low.astype(np.int16)).max(axis=-1) <= (
        cfg.temporal_std_threshold * 255
    )
    return (~common).astype(np.uint8) * 255, {
        "warnings": ["Common pixels can include static scene geometry; inspect masks."],
        "sample_count": len(images),
    }


def propose_hud(images: list[Path], cfg: MaskConfig) -> tuple[np.ndarray, dict]:
    mask, _, report = propose_hud_candidates(images, cfg)
    return mask, report


def propose_hud_candidates(
    images: list[Path], cfg: MaskConfig
) -> tuple[np.ndarray, np.ndarray, dict]:
    first = read_rgb(images[0])
    height, width = first.shape[:2]
    aw = min(cfg.analysis_width, width)
    ah = max(1, round(height * aw / width))
    indices = np.unique(
        np.linspace(0, len(images) - 1, min(cfg.sample_count, len(images))).astype(int)
    )
    samples = []
    edges = np.zeros((ah, aw), np.float32)
    for i in indices:
        rgb = read_rgb(images[i])
        if rgb.shape != first.shape:
            raise ValueError("All frames must have the same resolution")
        small = cv2.resize(rgb, (aw, ah), interpolation=cv2.INTER_AREA)
        samples.append(small.astype(np.float32) / 255)
        edges += cv2.Canny(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 60, 140) / 255
    stack = np.stack(samples)
    std = np.std(stack, axis=0).mean(axis=-1)
    persistent = edges / len(samples) >= cfg.edge_persistence
    stable = std <= cfg.temporal_std_threshold
    yy, xx = np.mgrid[:ah, :aw]
    x, y = (xx + 0.5) / aw, (yy + 0.5) / ah
    b = cfg.border_fraction
    prior = (x < b) | (x > 1 - b) | (y < b) | (y > 1 - b)
    center = ((x - 0.5) ** 2 + (y - 0.5) ** 2) < cfg.center_radius**2
    if cfg.detect_center:
        prior |= center
    # A static shot has no evidence for separating HUD from world geometry.
    motion_score = float(np.median(std))
    warnings = []
    candidate = np.zeros((ah, aw), np.uint8)
    uncertain = np.zeros((ah, aw), np.uint8)
    if motion_score <= cfg.temporal_std_threshold * 1.5:
        warnings.append(
            "Low temporal variation: automatic HUD detection disabled; use manual masks."
        )
    else:
        candidate = (persistent & stable & prior).astype(np.uint8)
        uncertain = ((edges / len(samples) >= cfg.candidate_edge_persistence) & prior).astype(
            np.uint8
        )

        def filter_regions(binary, grow: bool):
            if grow:
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            filtered = np.zeros_like(binary)
            for label in range(1, count):
                area = stats[label, cv2.CC_STAT_AREA]
                if 3 <= area <= ah * aw * 0.08:
                    filtered[labels == label] = 1
            return filtered

        # Initial exclusions use only their measured pixels. Morphological
        # growth is reserved for the lower-confidence candidate safety margin.
        candidate = filter_regions(candidate, grow=False)
        uncertain = filter_regions(uncertain, grow=True)
    invalid = cv2.resize(candidate, (width, height), interpolation=cv2.INTER_NEAREST)
    uncertain = cv2.resize(uncertain, (width, height), interpolation=cv2.INTER_NEAREST)
    if cfg.candidate_dilation_pixels:
        k = 2 * cfg.candidate_dilation_pixels + 1
        uncertain = cv2.dilate(uncertain, np.ones((k, k), np.uint8))
    # Initial exclusions are already handled by the original masks.
    uncertain[invalid != 0] = 0
    return (1 - invalid) * 255, uncertain * 255, {
        "motion_score": motion_score,
        "warnings": warnings,
        "sample_count": len(indices),
    }


def _patch_features(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Color and locally normalized texture descriptors for patch matching."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255
    color = cv2.GaussianBlur(lab, (0, 0), 1.2)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    local_mean = cv2.boxFilter(gray, -1, (15, 15))
    local_std = np.sqrt(cv2.boxFilter((gray - local_mean) ** 2, -1, (15, 15)) + 1e-4)
    normalized = (gray - local_mean) / local_std
    gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
    return color, np.stack((normalized, gx, gy), axis=-1)


def _translate(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    result = np.full_like(image, 10)
    source_y = slice(max(0, -dy), min(image.shape[0], image.shape[0] - dy))
    source_x = slice(max(0, -dx), min(image.shape[1], image.shape[1] - dx))
    target_y = slice(max(0, dy), min(image.shape[0], image.shape[0] + dy))
    target_x = slice(max(0, dx), min(image.shape[1], image.shape[1] + dx))
    result[target_y, target_x] = image[source_y, source_x]
    return result


def _patch_match(
    first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray], radius: int, patch: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each patch's best local-shift error, margin, and displacement."""
    best = np.full(first[0].shape[:2], np.inf, np.float32)
    runner_up = np.full_like(best, np.inf)
    best_dx = np.zeros_like(best)
    best_dy = np.zeros_like(best)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            color_error = np.abs(first[0] - _translate(second[0], dx, dy)).mean(axis=-1)
            texture_error = np.abs(first[1] - _translate(second[1], dx, dy)).mean(axis=-1)
            error = cv2.boxFilter(0.65 * color_error + 0.35 * texture_error, -1, (patch, patch))
            better = error < best
            runner_up = np.where(better, best, np.minimum(runner_up, error))
            best_dx = np.where(better, dx, best_dx)
            best_dy = np.where(better, dy, best_dy)
            best = np.minimum(best, error)
    margin = (runner_up - best) / np.maximum(runner_up, 1e-5)
    return best, margin, np.hypot(best_dx, best_dy)


def propose_patch_foreground(
    images: list[Path], cfg: MaskConfig
) -> tuple[np.ndarray, dict]:
    """Propose a moving camera-attached foreground mask from local patch shifts.

    The matcher sees the entire image, including existing HUD candidates and
    initial exclusions. Its result is unioned with those independent masks
    later. Sparse samples are unioned into one global foreground proposal.
    """
    first = read_rgb(images[0])
    height, width = first.shape[:2]
    if len(images) < 3:
        raise ValueError("Patch foreground proposal needs at least three extracted frames")
    analysis_width = min(cfg.foreground_analysis_width, width)
    analysis_height = max(1, round(height * analysis_width / width))
    sample_indices = np.unique(
        np.linspace(0, len(images) - 1, min(cfg.foreground_sample_count, len(images))).astype(int)
    )
    samples = []
    for index in sample_indices:
        image = read_rgb(images[index])
        if image.shape[:2] != (height, width):
            raise ValueError(f"Frame dimensions changed: {images[index]}")
        samples.append(cv2.resize(image, (analysis_width, analysis_height), interpolation=cv2.INTER_AREA))

    features = [_patch_features(image) for image in samples]
    scores = [np.zeros((analysis_height, analysis_width), np.float32) for _ in samples]
    support = [np.zeros((analysis_height, analysis_width), np.float32) for _ in samples]
    for index, (first, second) in enumerate(itertools.pairwise(features)):
        error, margin, displacement = _patch_match(
            first, second, cfg.foreground_shift_radius, cfg.foreground_patch_size
        )
        similarity = np.exp(-error / 0.19)
        proximity = np.clip(
            (cfg.foreground_shift_radius - displacement) / cfg.foreground_shift_radius, 0, 1
        )
        # Stationary patches are ambiguous: they may be fixed HUD or a static
        # world seen without camera motion. Require a nonzero local shift.
        moving = displacement >= cfg.foreground_min_motion_pixels
        score = similarity * proximity * (0.45 + 0.55 * np.clip(margin / 0.12, 0, 1)) * moving
        scores[index] += score
        scores[index + 1] += score
        support[index] += 1
        support[index + 1] += 1

    sample_masks = []
    for sample_index, score, count in zip(sample_indices, scores, support):
        normalized = score / np.maximum(count, 1)
        threshold = max(
            cfg.foreground_minimum_score,
            float(np.quantile(normalized, cfg.foreground_score_quantile)),
        )
        mask = (normalized >= threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        sample_masks.append(mask)

    # All masks in the pipeline are global. Union patch-level evidence, then
    # hull each sufficiently large component independently before dilation.
    # This reconnects patch-level texture islands without bridging components.
    global_mask = np.any(np.stack(sample_masks), axis=0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(global_mask, 8)
    filled = np.zeros_like(global_mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < cfg.foreground_component_min_area:
            continue
        component = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if len(contour) >= 3:
                cv2.fillConvexPoly(filled, cv2.convexHull(contour), 1)
    dilation_width = 2 * cfg.foreground_dilation_pixels + 1
    global_mask = cv2.dilate(filled, np.ones((dilation_width, dilation_width), np.uint8))
    foreground = cv2.resize(global_mask, (width, height), interpolation=cv2.INTER_NEAREST) * 255
    coverage = [float(mask.mean()) for mask in sample_masks]
    return foreground, {
        "enabled": True,
        "sample_count": len(sample_indices),
        "analysis_width": analysis_width,
        "mean_sample_foreground_fraction": float(np.mean(coverage)),
        "max_sample_foreground_fraction": max(coverage),
        "global_foreground_fraction": float((foreground != 0).mean()),
    }


def apply_polygons(mask: np.ndarray, specification: dict) -> np.ndarray:
    """Restore include polygons first, then apply exclusions (exclusions win)."""
    if not isinstance(specification, dict) or set(specification) - {"include", "exclude"}:
        raise ValueError("Manual JSON accepts only include and exclude polygon lists")
    result = mask.copy()
    h, w = result.shape
    for key, value in (("include", 255), ("exclude", 0)):
        for polygon in specification.get(key, []):
            points = np.asarray(polygon, dtype=float)
            if (
                points.ndim != 2
                or points.shape[1] != 2
                or len(points) < 3
                or not np.isfinite(points).all()
                or (points < 0).any()
                or (points > 1).any()
            ):
                raise ValueError("Polygons need >=3 finite [x,y] vertices normalized to [0,1]")
            points = np.rint(points * [w - 1, h - 1]).astype(np.int32)
            cv2.fillPoly(result, [points], value)
    return result


def build_masks(
    dataset: Path, cfg: MaskConfig, manual: Path | None = None, candidate_refinement: bool = False
) -> dict:
    if (dataset / "transforms.json").exists() or (dataset / "colmap").exists():
        raise ValueError("Masks affect SfM: use a new dataset before changing reconstructed masks")
    images = sorted((dataset / "images").glob("*.png"))
    if len(images) < 3:
        raise ValueError("Extract frames first")
    if cfg.mode == "manual" and manual is None:
        raise ValueError("Manual mode requires --manual")
    if cfg.mode == "none" and manual:
        raise ValueError("Mask mode none cannot be combined with manual input")
    # A failed rebuild must not leave a success marker for partially rewritten masks.
    (dataset / "mask_report.json").unlink(missing_ok=True)
    shape = read_rgb(images[0]).shape[:2]
    uncertain = None
    if cfg.mode == "auto":
        mask, uncertain, report = propose_hud_candidates(images, cfg)
    elif cfg.mode == "common":
        mask, report = propose_common_pixels(images, cfg)
    else:
        mask, report = np.full(shape, 255, np.uint8), {"warnings": []}
    if manual:
        specification = json.loads(manual.read_text())
        mask = apply_polygons(mask, specification)
        if uncertain is not None:
            # Explicitly restored regions must remain available for final training.
            protected = apply_polygons(np.zeros(shape, np.uint8), {"include": specification.get("include", [])})
            uncertain[protected != 0] = 0
    foreground = None
    foreground_report = None
    if cfg.mode == "auto":
        foreground, foreground_report = propose_patch_foreground(images, cfg)
    candidates = uncertain.copy() if uncertain is not None else np.zeros(shape, np.uint8)
    training_mask = mask.copy()
    if foreground is not None:
        # Patch support is spatially aggregated before this point, so a global
        # screen-pixel disagreement vote cannot reliably test it. Keep it hard
        # throughout, including the preliminary run.
        training_mask[foreground != 0] = 0
    if not candidate_refinement:
        # Default auto masking trusts all three automatic sources. The optional
        # disagreement workflow is the only mode that defers candidate pixels.
        training_mask[candidates != 0] = 0
    # First-pass COLMAP always sees the full global union.
    colmap_mask = training_mask.copy()
    colmap_mask[candidates != 0] = 0
    coverage = []
    colmap_coverage = []
    preview_indices = set(np.linspace(0, len(images) - 1, min(8, len(images))).astype(int))
    for i, path in enumerate(images):
        if read_rgb(path).shape[:2] != shape:
            raise ValueError(f"Frame dimensions changed: {path}")
        fraction = float((training_mask == 0).mean())
        if fraction > cfg.max_mask_fraction:
            raise ValueError(
                f"Mask for {path.name} removes {fraction:.1%}; inspect it or explicitly "
                "raise mask.max_mask_fraction"
            )
        coverage.append(fraction)
        save_image(dataset / "masks" / path.name, training_mask)
        colmap_fraction = float((colmap_mask == 0).mean())
        if colmap_fraction > cfg.max_mask_fraction:
            raise ValueError(
                f"COLMAP mask for {path.name} removes {colmap_fraction:.1%}; inspect it or explicitly "
                "raise mask.max_mask_fraction"
            )
        colmap_coverage.append(colmap_fraction)
        save_image(dataset / "colmap_masks" / (path.name + ".png"), colmap_mask)
        if i in preview_indices:
            rgb = read_rgb(path)
            if uncertain is not None:
                rgb[uncertain != 0] = (
                    rgb[uncertain != 0] * 0.5 + np.array([0, 210, 255]) * 0.5
                ).astype(np.uint8)
            rgb[training_mask == 0] = (rgb[training_mask == 0] * 0.4 + np.array([255, 0, 80]) * 0.6).astype(
                np.uint8
            )
            if foreground is not None:
                dynamic = foreground != 0
                rgb[dynamic] = (rgb[dynamic] * 0.45 + np.array([255, 220, 0]) * 0.55).astype(
                    np.uint8
                )
            save_image(dataset / "previews" / path.name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    report.update(
        {
            "mode": cfg.mode,
            "frames": len(images),
            "manual_polygons": bool(manual),
            "candidate_refinement": candidate_refinement,
            "candidate_policy": "refine" if candidate_refinement else "hard",
            "mean_mask_fraction": float(np.mean(coverage)),
            "max_mask_fraction": max(coverage),
            "mean_colmap_mask_fraction": float(np.mean(colmap_coverage)),
            "max_colmap_mask_fraction": max(colmap_coverage),
            "convention": "255=valid, 0=ignore",
        }
    )
    if uncertain is not None or foreground is not None:
        save_image(dataset / "candidates.png", candidates)
        report["candidate_fraction"] = float((candidates != 0).mean())
    if foreground_report is not None:
        if foreground is not None:
            save_image(dataset / "foreground_patch.png", foreground)
        report["foreground_patch"] = foreground_report
    write_json(dataset / "mask_report.json", report)
    for warning in report["warnings"]:
        print("WARNING:", warning)
    return report
