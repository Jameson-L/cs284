"""Discover and verify repeated 3D regions using only calibrated training images."""

import copy
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from ..colmap import image_path
from .matching import repeat_hypotheses, verify_in_reserved_frames
from .tracks import (
    camera_stations,
    extract,
    pack_tracks,
    track_features,
    view_graph,
)

MAX_DISCOVERY_FRAMES = 700


def discover_rgb_repeats(data, splits, *, seed, reserve_shift=0):
    # Seed OpenCV's FLANN matching on this thread.
    cv2.setRNGSeed(seed % (2**31))
    dataset = data.dataset_path
    parser = copy.deepcopy(data.config.pipeline.datamanager.dataparser)
    parser.data = dataset
    parser.load_3D_points = False
    training = parser.setup().get_dataparser_outputs(split="train")
    cameras = training.cameras
    files = training.image_filenames
    camera_settings = np.column_stack(
        [getattr(cameras, key).numpy() for key in ("fx", "fy", "cx", "cy")]
    )
    intrinsics = np.repeat(np.eye(3)[None], len(files), axis=0)
    intrinsics[:, 0, 0], intrinsics[:, 1, 1], intrinsics[:, 0, 2], intrinsics[:, 1, 2] = (
        camera_settings.T
    )
    poses = cameras.camera_to_worlds.numpy().astype(np.float64)
    poses[:, :, 1:3] *= -1
    distortion = cameras.distortion_params
    if distortion is not None and distortion.abs().max().item() > 1e-8:
        raise ValueError("3D repeat discovery requires undistorted perspective images")
    widths = cameras.width.reshape(-1).numpy()
    heights = cameras.height.reshape(-1).numpy()
    names = [image_path(dataset, path) for path in files]
    training_paths = set(names)
    if "train" in splits and training_paths != splits["train"]:
        raise ValueError("Training camera names disagree with the declared split")
    if any(not training_paths.isdisjoint(splits.get(split, ())) for split in ("val", "test")):
        raise ValueError(
            "Repeat discovery requires training images disjoint from evaluation splits"
        )
    stations = camera_stations(poses)
    station_count = int(stations.max()) + 1
    reserved = (np.arange(2, station_count, 5) + reserve_shift) % station_count
    development_frames = np.flatnonzero(np.isin(stations, reserved))
    available = np.setdiff1d(np.arange(len(files)), development_frames)
    groups = [available[stations[available] == i] for i in np.unique(stations[available])]
    if len(available) <= MAX_DISCOVERY_FRAMES:
        discovery_frames = available
    else:
        if len(groups) > MAX_DISCOVERY_FRAMES:
            sampled = np.linspace(0, len(groups) - 1, MAX_DISCOVERY_FRAMES).round().astype(int)
            groups = [groups[i] for i in sampled]
        per_station = max(1, MAX_DISCOVERY_FRAMES // len(groups))
        discovery_frames = np.concatenate(
            [
                group[
                    np.linspace(0, len(group) - 1, min(per_station, len(group))).round().astype(int)
                ]
                for group in groups
            ]
        )
    if len(discovery_frames) < 3 or not len(development_frames):
        return {}, []
    graph = view_graph(poses[discovery_frames], stations[discovery_frames])
    graph_edges = sum(map(len, graph))
    print(
        f"Found {len(groups)} discovery camera positions, {len(discovery_frames)} frames and "
        f"{graph_edges} overlapping-view edges",
        flush=True,
    )

    def read_features(i, *, nfeatures, resize):
        gray = cv2.imread(str(files[i]), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (heights[i], widths[i]):
            raise ValueError(
                f"Training image size differs from calibrated camera in {names[i]}"
            )
        mask = None
        mask_path = training.mask_filenames[i] if training.mask_filenames is not None else None
        if mask_path is not None:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != gray.shape:
                raise ValueError("Training mask dimensions disagree with the source image")
            mask = (mask > 127).astype(np.uint8) * 255
        scale = min(1.0, 1100 / gray.shape[1]) if resize else 1.0
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if mask is not None:
                mask = cv2.resize(mask, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        points = extract(gray, cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.018), mask)
        points.xy /= scale
        return points

    def discovery_features(i):
        return read_features(i, nfeatures=1700, resize=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        features = list(pool.map(discovery_features, discovery_frames))
    print(f"Extracted RGB features from {len(features)} discovery frames", flush=True)
    tracks = track_features(
        features,
        poses[discovery_frames],
        intrinsics[discovery_frames],
        graph,
        max_distance=max(2.0, np.median(widths) / 620),
    )
    del features
    landmark_count = len(tracks)
    arrays = pack_tracks(tracks, discovery_frames)
    del tracks
    arrays.update(
        training_names=np.asarray(names),
        poses=poses,
        intrinsics=intrinsics,
        development_frames=development_frames,
        widths=widths,
        heights=heights,
        camera_stations=stations,
    )
    if not landmark_count:
        return arrays, []

    @lru_cache(maxsize=160)
    def reserved_features(i):
        return read_features(i, nfeatures=2400, resize=False)

    cv2.setRNGSeed(seed % (2**31))
    proposals = list(repeat_hypotheses(arrays, seed=seed))
    print(
        f"{len(proposals)} distinct 3D repeat candidates from {landmark_count} landmarks", flush=True
    )
    candidates = []
    for index, item in enumerate(proposals):
        verified = verify_in_reserved_frames(arrays, item, reserved_features)
        if verified is None:
            continue
        result = {**item, "candidate_index": index, "reserved_verification": verified}
        print(
            f"Verified candidate {index}: {len(item['source_ids'])} matched landmarks, "
            f"{len(verified['views'])} extra views, {verified['median_pixel_error']:.2f}px reprojection error, "
            f"{item['donor_sampling_ratio']:.2f}x sampling",
            flush=True,
        )
        candidates.append(result)
        if len(candidates) >= 90:
            break
    return arrays, candidates
