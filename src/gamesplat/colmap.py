"""COLMAP CLI orchestration and an explicit, tested OpenCV -> OpenGL conversion."""

import copy
import itertools
import json
import shutil
from pathlib import Path

import numpy as np

from .config import Config, SfMConfig
from .frames import extract_frames
from .io import run, write_json
from .masks import apply_mask_policy


def camera_to_world(qvec, tvec) -> np.ndarray:
    q = np.asarray(qvec, dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid COLMAP quaternion")
    w, x, y, z = q / norm
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    c2w = np.eye(4)
    c2w[:3, :3] = rotation.T
    c2w[:3, 3] = -rotation.T @ np.asarray(tvec)
    c2w[:3, 1:3] *= -1
    return c2w


def read_images(path: Path) -> list[dict]:
    images = []
    with path.open() as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split(maxsplit=9)
            if len(parts) != 10:
                raise ValueError(f"Invalid COLMAP image record: {line}")
            images.append(
                {
                    "id": int(parts[0]),
                    "q": list(map(float, parts[1:5])),
                    "t": list(map(float, parts[5:8])),
                    "camera": int(parts[8]),
                    "name": parts[9],
                }
            )
            # Mandatory second line can be EMPTY (zero observations).
            if stream.readline() == "":
                raise ValueError("Truncated COLMAP image observation record")
    return sorted(images, key=lambda item: item["name"])


def read_cameras(path: Path) -> dict:
    cameras = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cid, model, width, height, *params = line.split()
        params = list(map(float, params))
        if model == "SIMPLE_PINHOLE":
            fx, cx, cy = params
            fy = fx
        elif model == "PINHOLE":
            fx, fy, cx, cy = params
        else:
            raise ValueError(f"Only undistorted pinhole game cameras are supported, got {model}")
        cameras[int(cid)] = {
            "fl_x": fx,
            "fl_y": fy,
            "cx": cx,
            "cy": cy,
            "w": int(width),
            "h": int(height),
        }
    return cameras


def export_dataset(
    model: Path,
    dataset: Path,
    cfg: SfMConfig,
    *,
    enforce_quality_gate: bool = True,
    selected_images: list[dict] | None = None,
) -> dict:
    all_images = read_images(model / "images.txt")
    images = selected_images if selected_images is not None else all_images
    all_registered = {im["name"] for im in all_images}
    selected_registered = {im["name"] for im in images}
    if not selected_registered <= all_registered:
        raise ValueError("Selected images do not belong to the COLMAP model")
    cameras = read_cameras(model / "cameras.txt")
    available = {p.name for p in (dataset / "images").glob("*.png")}
    fraction = len(images) / max(1, len(available))
    report = {
        "extracted_images": len(available),
        "registered_images": len(all_images),
        "registered_fraction": len(all_images) / max(1, len(available)),
        "selected_images": len(images),
        "selected_fraction": fraction,
        "unregistered": sorted(available - all_registered),
        "model": model.name,
    }
    write_json(dataset / "sfm_report.json", report)
    if enforce_quality_gate and (
        len(images) < cfg.min_registered_images or fraction < cfg.min_registered_fraction
    ):
        raise ValueError(
            f"Reconstruction quality gate failed: {len(images)} usable ({fraction:.1%}). "
            "Inspect SfM logs; capture more parallax/overlap or correct HUD masks."
        )
    frames = []
    split = {"train": [], "val": [], "test": []}
    train_ids = set()
    for index, im in enumerate(images):
        name = im["name"]
        if Path(name).name != name or name not in available:
            raise ValueError(f"Unexpected image in model: {name}")
        if not (dataset / "masks" / name).is_file():
            raise ValueError(f"Missing training mask for {name}")
        group = (
            "val"
            if index % cfg.holdout_every == 0
            else "test"
            if index % cfg.holdout_every == cfg.holdout_every // 2
            else "train"
        )
        split[group].append(f"images/{name}")
        if group == "train":
            train_ids.add(im["id"])
        frames.append(
            {
                "file_path": f"images/{name}",
                "mask_path": f"masks/{name}",
                "transform_matrix": camera_to_world(im["q"], im["t"]).tolist(),
                **cameras[im["camera"]],
            }
        )
    if any(not values for values in split.values()):
        raise ValueError("Not enough registered frames for disjoint train/val/test splits")
    centers = np.array([frame["transform_matrix"] for frame in frames])[:, :3, 3]
    if np.max(np.linalg.norm(centers - centers.mean(axis=0), axis=1)) < 1e-8:
        raise ValueError("Camera centers coincide; translation/parallax is needed")
    points, errors = [], []
    for line in (model / "points3D.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        track = set(map(int, parts[8::2]))
        # Avoid seeding splats with points observed exclusively in held-out views.
        if len(track & train_ids) < 2:
            continue
        # COLMAP RGB averages can contain held-out pixels. Initialize appearance
        # neutrally, while retaining points observed by two training cameras.
        points.append(parts[1:4] + ["128", "128", "128"])
        errors.append(float(parts[7]))
    if len(points) < 4:
        raise ValueError("Too few sparse points observed by >=2 training cameras")
    header = (
        f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    (dataset / "points3D.ply").write_text(header + "\n".join(" ".join(p) for p in points) + "\n")
    transforms = {
        "camera_model": "OPENCV",
        "k1": 0,
        "k2": 0,
        "p1": 0,
        "p2": 0,
        "orientation_override": "none",
        "ply_file_path": "points3D.ply",
        "applied_transform": np.eye(4)[:3].tolist(),
        "frames": frames,
        **{f"{key}_filenames": value for key, value in split.items()},
    }
    write_json(dataset / "transforms.json", transforms)
    report.update(
        {
            "seed_points": len(points),
            "seed_color": "neutral gray; no COLMAP RGB initialization",
            "mean_reprojection_error": float(np.mean(errors)),
            "splits": {key: len(value) for key, value in split.items()},
            "evaluation_protocol": "Transductive SfM on all frames; disjoint appearance splits. "
            "Periodic temporal holdouts are interpolation tests, not unseen-scene generalization.",
        }
    )
    write_json(dataset / "sfm_report.json", report)
    return report


def _reconstruct_once(
    dataset: Path,
    cfg: SfMConfig,
    *,
    root_name: str = "colmap",
    enforce_quality_gate: bool = True,
    selection_max_rotation_deg: float | None = None,
    retain_smooth_segment: bool = False,
) -> dict:
    dataset = dataset.resolve()
    if not shutil.which("colmap"):
        raise RuntimeError("COLMAP executable missing; run this stage on Modal")
    if not (dataset / "mask_report.json").exists():
        raise ValueError("Build and inspect masks before SfM")
    root = dataset / root_name
    if root.exists():
        # A detached Modal invocation can be preempted during feature matching
        # or mapping.  No exported transforms means the directory is incomplete
        # and must not be reused as a valid SfM result.
        if (dataset / "transforms.json").exists():
            raise FileExistsError(
                "COLMAP reconstruction already completed; use a fresh scene/dataset"
            )
        shutil.rmtree(root)
    root.mkdir()
    sparse = root / "sparse"
    sparse.mkdir()
    db = str(root / "database.db")
    log = dataset / "logs" / f"{root_name}.log"
    # Ubuntu 22.04 COLMAP 3.7 CLI, CPU SIFT for a reliable headless build.
    run(
        [
            "colmap",
            "feature_extractor",
            "--database_path",
            db,
            "--image_path",
            str(dataset / "images"),
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            "SIMPLE_PINHOLE",
            "--ImageReader.mask_path",
            str(dataset / "colmap_masks"),
            "--ImageReader.default_focal_length_factor",
            str(cfg.focal_length_factor),
            "--SiftExtraction.use_gpu",
            "0",
        ],
        log,
    )
    match = [
        "colmap",
        f"{cfg.matcher}_matcher",
        "--database_path",
        db,
        "--SiftMatching.use_gpu",
        "0",
        "--SiftMatching.max_ratio",
        str(cfg.sift_matching_max_ratio),
        "--SiftMatching.guided_matching",
        "1" if cfg.guided_matching else "0",
    ]
    if cfg.matcher == "sequential":
        match += ["--SequentialMatching.overlap", str(cfg.overlap)]
    run(match, log)
    run(
        [
            "colmap",
            "mapper",
            "--database_path",
            db,
            "--image_path",
            str(dataset / "images"),
            "--output_path",
            str(sparse),
            # Gameplay frames share a fixed virtual camera/FOV. Do not let
            # bundle adjustment trade incorrect geometry or poses for a
            # changing focal length.
            "--Mapper.ba_refine_focal_length",
            "0",
            "--Mapper.ba_refine_principal_point",
            "0",
            "--Mapper.ba_refine_extra_params",
            "0",
        ],
        log,
    )
    candidates = []
    for model in sorted(sparse.iterdir()):
        if not model.is_dir() or not (model / "images.bin").exists():
            continue
        text_dir = root / f"text_{model.name}"
        text_dir.mkdir()
        run(
            [
                "colmap",
                "model_converter",
                "--input_path",
                str(model),
                "--output_path",
                str(text_dir),
                "--output_type",
                "TXT",
            ],
            log,
        )
        candidates.append((len(read_images(text_dir / "images.txt")), text_dir))
    if not candidates:
        raise RuntimeError(f"COLMAP produced no model. Inspect {log}; avoid pure camera rotation.")
    selection = None
    if selection_max_rotation_deg is None:
        _, best = max(candidates, key=lambda pair: pair[0])
    else:
        best, selection = select_best_pose_component(candidates, selection_max_rotation_deg)
    selected_images = None
    if selection is not None and retain_smooth_segment:
        all_images = read_images(best / "images.txt")
        transforms = {
            "frames": [
                {"transform_matrix": camera_to_world(image["q"], image["t"]).tolist()}
                for image in all_images
            ]
        }
        start, end, _ = select_smooth_pose_segment(transforms, selection_max_rotation_deg)
        selected_images = all_images[start:end]
        selection.update(
            training_start_file=selected_images[0]["name"],
            training_end_file=selected_images[-1]["name"],
            training_frames=len(selected_images),
            discarded_registered_images=len(all_images) - len(selected_images),
        )
    report = export_dataset(
        best,
        dataset,
        cfg,
        enforce_quality_gate=enforce_quality_gate,
        selected_images=selected_images,
    )
    report["components"] = [{"registered_images": n, "model": p.name} for n, p in candidates]
    if selection is not None:
        report["pose_component_selection"] = selection
    write_json(dataset / "sfm_report.json", report)
    return report


def _relative_rotation_degrees(first: np.ndarray, second: np.ndarray) -> float:
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = np.clip((np.trace(relative) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(cosine)))


def select_smooth_pose_segment(
    transforms: dict, max_rotation_deg: float
) -> tuple[int, int, list[float]]:
    """Return the longest temporal run without an adjacent pose-angle jump."""
    frames = transforms.get("frames", [])
    if len(frames) < 3:
        raise ValueError("Need at least three posed frames to select a smooth temporal segment")
    matrices = [np.asarray(frame["transform_matrix"], dtype=float) for frame in frames]
    angles = [_relative_rotation_degrees(a, b) for a, b in itertools.pairwise(matrices)]
    starts = [0]
    for index, angle in enumerate(angles, start=1):
        if angle > max_rotation_deg:
            starts.append(index)
    ends = starts[1:] + [len(frames)]
    start, end = max(zip(starts, ends), key=lambda pair: pair[1] - pair[0])
    if end - start < 3:
        raise ValueError(
            "No smooth pose segment with at least three frames; increase the angle cap or recapture"
        )
    return start, end, angles


def select_best_pose_component(
    candidates: list[tuple[int, Path]], max_rotation_deg: float
) -> tuple[Path, dict]:
    """Choose the component containing the longest temporally smooth pose run."""
    scored = []
    for registered_images, model in candidates:
        images = read_images(model / "images.txt")
        transforms = {
            "frames": [
                {"transform_matrix": camera_to_world(image["q"], image["t"]).tolist()}
                for image in images
            ]
        }
        try:
            start, end, angles = select_smooth_pose_segment(transforms, max_rotation_deg)
        except ValueError:
            continue
        scored.append(
            (
                end - start,
                registered_images,
                model,
                {
                    "model": model.name,
                    "registered_images": registered_images,
                    "smooth_track_frames": end - start,
                    "start_file": images[start]["name"],
                    "end_file": images[end - 1]["name"],
                    "max_pose_rotation_deg": max_rotation_deg,
                    "rotation_degrees": angles,
                },
            )
        )
    if not scored:
        raise ValueError("No connected component contains a smooth pose track with three frames")
    _, _, model, selection = max(scored, key=lambda item: (item[0], item[1]))
    return model, selection


def _source_frame_times(dataset: Path) -> dict[str, float]:
    report = json.loads((dataset / "frames.json").read_text())
    return {entry["file"]: float(entry["seconds"]) for entry in report["frames"]}


def _clear_extracted_dataset(dataset: Path) -> None:
    for name in (
        "images",
        "masks",
        "colmap_masks",
        "previews",
        "colmap",
        "coarse_colmap",
    ):
        shutil.rmtree(dataset / name, ignore_errors=True)
    for name in (
        "frames.json",
        "mask_report.json",
        "candidates.png",
        "foreground_patch.png",
        "transforms.json",
        "points3D.ply",
        "sfm_report.json",
    ):
        (dataset / name).unlink(missing_ok=True)


def _refine_from_pose_track(dataset: Path, cfg: Config, mask_policy: str) -> dict:
    """Re-extract the longest smooth coarse track at 2.5x its sampling rate."""
    cap = cfg.sfm.max_pose_rotation_deg
    assert cap is not None
    coarse_transforms = json.loads((dataset / "transforms.json").read_text())
    start, end, angles = select_smooth_pose_segment(coarse_transforms, cap)
    frames = coarse_transforms["frames"]
    seconds = _source_frame_times(dataset)
    first_name = Path(frames[start]["file_path"]).name
    last_name = Path(frames[end - 1]["file_path"]).name
    start_seconds, last_seconds = seconds[first_name], seconds[last_name]
    duration = last_seconds - start_seconds + 1 / cfg.extract.fps
    dense_fps = min(cfg.extract.fps * 2.5, cfg.extract.max_frames / duration)
    if dense_fps <= cfg.extract.fps:
        raise ValueError(
            "Selected smooth track is too long for a denser pass under extract.max_frames; "
            "raise the cap or reduce the angle cap"
        )
    source = next(dataset.glob("source_video.*"), None)
    if source is None:
        raise ValueError("Missing preserved source video for pose-track refinement")
    write_json(dataset / "coarse_transforms.json", coarse_transforms)
    write_json(
        dataset / "coarse_sfm_report.json", json.loads((dataset / "sfm_report.json").read_text())
    )
    _clear_extracted_dataset(dataset)
    dense_cfg = copy.deepcopy(cfg)
    dense_cfg.extract.fps = dense_fps
    dense_cfg.extract.start_seconds = start_seconds
    dense_cfg.extract.duration_seconds = duration
    extract_frames(source, dataset, dense_cfg.extract)
    # Dense frames are a non-representative temporal subset.  Reuse the broad
    # screen-space policy exactly; never re-run automatic mask detection here.
    apply_mask_policy(dataset, mask_policy)
    refinement = {
        "enabled": True,
        "max_pose_rotation_deg": cap,
        "coarse_segment": {
            "start_file": first_name,
            "end_file": last_name,
            "start_seconds": start_seconds,
            "duration_seconds": duration,
            "coarse_frames": end - start,
        },
        "dense_fps": dense_fps,
        "coarse_rotation_degrees": angles,
    }
    write_json(dataset / "trajectory_refinement.json", refinement)
    return refinement


def _restore_broad_frames(dataset: Path, cfg: Config, mask_policy: str) -> None:
    """Recover the original broad sample before a refined SfM pass."""
    source = next(dataset.glob("source_video.*"), None)
    if source is None:
        raise ValueError("Missing preserved source video for pose-track refinement")
    _clear_extracted_dataset(dataset)
    for name in ("coarse_transforms.json", "coarse_sfm_report.json", "trajectory_refinement.json"):
        (dataset / name).unlink(missing_ok=True)
    extract_frames(source, dataset, cfg.extract)
    apply_mask_policy(dataset, mask_policy)


def _record_sfm_pass(dataset: Path, phase: str, scope: str, mask_policy: str, report: dict) -> None:
    path = dataset / "sfm_passes.json"
    history = json.loads(path.read_text()) if path.is_file() else {"passes": []}
    history["passes"].append(
        {
            "phase": phase,
            "scope": scope,
            "registered_images": report["registered_images"],
            "selected_images": report["selected_images"],
            "mask_policy": mask_policy,
        }
    )
    write_json(path, history)


def reconstruct(
    dataset: Path,
    cfg: Config,
    *,
    mask_policy: str = "initial",
    restart_from_broad: bool = False,
) -> dict:
    """Run broad/dense SfM with one already-detected global mask policy."""
    dataset = dataset.resolve()
    phase = "refined" if mask_policy != "initial" else "initial"
    if restart_from_broad:
        if cfg.sfm.max_pose_rotation_deg is None:
            # The broad sample has never been replaced, but its masks must be.
            raise ValueError("Dense-free reconstruction does not re-extract broad frames")
        _restore_broad_frames(dataset, cfg, mask_policy)
    if cfg.sfm.max_pose_rotation_deg is None:
        report = _reconstruct_once(dataset, cfg.sfm)
        _record_sfm_pass(dataset, phase, "broad", mask_policy, report)
        return report
    coarse_report = _reconstruct_once(
        dataset,
        cfg.sfm,
        root_name="coarse_colmap",
        enforce_quality_gate=False,
        selection_max_rotation_deg=cfg.sfm.max_pose_rotation_deg,
    )
    _record_sfm_pass(dataset, phase, "broad", mask_policy, coarse_report)
    refinement = _refine_from_pose_track(dataset, cfg, mask_policy)
    report = _reconstruct_once(
        dataset,
        cfg.sfm,
        selection_max_rotation_deg=cfg.sfm.max_pose_rotation_deg,
        retain_smooth_segment=True,
    )
    report["trajectory_refinement"] = {
        **refinement,
        "coarse_registered_images": coarse_report["registered_images"],
    }
    write_json(dataset / "sfm_report.json", report)
    _record_sfm_pass(dataset, phase, "dense", mask_policy, report)
    return report


def reconstruct_refined(dataset: Path, cfg: Config) -> dict:
    """Re-run SfM after GPU HUD refinement has produced the final mask policy."""
    marker = dataset / "hud_refinement.json"
    if not marker.is_file():
        raise ValueError("Run HUD refinement before rebuilding COLMAP with refined masks")
    if cfg.sfm.max_pose_rotation_deg is None:
        # Do not re-extract the broad stream: replace only its mask and SfM output.
        for name in ("colmap", "coarse_colmap"):
            shutil.rmtree(dataset / name, ignore_errors=True)
        for name in ("transforms.json", "points3D.ply", "sfm_report.json"):
            (dataset / name).unlink(missing_ok=True)
        apply_mask_policy(dataset, "hud_refined")
        report = reconstruct(dataset, cfg, mask_policy="hud_refined")
    else:
        report = reconstruct(dataset, cfg, mask_policy="hud_refined", restart_from_broad=True)
    state = json.loads(marker.read_text())
    state["status"] = "sfm_rebuilt"
    write_json(marker, state)
    return report
