"""Render preliminary checkpoints and derive a screen-space disagreement mask."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from gamefield.io import read_rgb, save_image, write_json


def persistent_disagreement(checkpoint_votes, threshold_fraction):
    """Require a screen pixel to exceed the frame vote threshold at every checkpoint."""
    if len(checkpoint_votes) < 2:
        raise ValueError("At least two preliminary checkpoints are required")
    return np.logical_and.reduce([vote >= threshold_fraction for vote in checkpoint_votes])


def candidate_disagreement(checkpoint_votes, candidate, fraction):
    """Keep newly confirmed disagreement pixels within the global candidate mask."""
    persistent = persistent_disagreement(checkpoint_votes, fraction)
    if candidate.shape != persistent.shape:
        raise ValueError("Candidate mask does not match render dimensions")
    return persistent & candidate


def write_refined_masks(destination, invalid, max_fraction, closing_pixels):
    """Write refined training masks and clean up their complete exclusion union."""
    transforms_path = destination / "transforms.json"
    transforms = json.loads(transforms_path.read_text())
    train_paths = set(transforms["train_filenames"])
    for frame in transforms["frames"]:
        if frame["file_path"] not in train_paths:
            continue
        mask_path = destination / frame["mask_path"]
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != invalid.shape:
            raise ValueError(f"Missing or mismatched mask for {frame['file_path']}")
        # Closing deliberately runs after uniting every source of exclusion:
        # initial HUD/foreground masks already in mask plus newly confirmed
        # disagreement pixels. It can therefore fill seams between sources,
        # rather than being constrained to the candidate disagreement alone.
        final_invalid = (mask == 0) | invalid
        if closing_pixels:
            width = 2 * closing_pixels + 1
            final_invalid = cv2.morphologyEx(
                final_invalid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((width, width), np.uint8)
            ).astype(bool)
        mask[final_invalid] = 0
        if float((mask == 0).mean()) > max_fraction:
            raise ValueError(f"Refined mask exceeds max_mask_fraction: {frame['file_path']}")
        frame["mask_path"] = f"refined_masks/{Path(frame['file_path']).name}"
        save_image(destination / frame["mask_path"], mask)
    write_json(transforms_path, transforms)


def refine(dataset, destination, config_path, threshold, frame_fraction, max_fraction,
           checkpoint_count=2, min_frames=3, closing_pixels=2):
    import torch
    from nerfstudio.utils.eval_utils import eval_setup

    config_path = Path(config_path)
    # Checkpoints are emitted every 2,000 steps and at completion.
    checkpoint_dir = config_path.parent / "nerfstudio_models"
    checkpoints = sorted(checkpoint_dir.glob("step-*.ckpt"))
    if checkpoint_count < 2 or len(checkpoints) < checkpoint_count:
        raise ValueError("Preliminary training did not produce enough checkpoints")
    checkpoints = checkpoints[-checkpoint_count:]
    candidate_path = dataset / "candidates.png"
    candidate_image = cv2.imread(str(candidate_path), cv2.IMREAD_GRAYSCALE)
    if candidate_image is None:
        raise ValueError("Missing candidate mask; prepare a new dataset before SfM")
    candidates = candidate_image >= 128
    mask_report = json.loads((dataset / "mask_report.json").read_text())
    if not mask_report.get("candidate_refinement"):
        raise ValueError("Dataset was not prepared with disagreement refinement enabled")
    votes = []
    metadata = []
    for checkpoint in checkpoints:
        step = int(checkpoint.stem.split("-")[-1])

        def set_step(config, step=step):
            config.load_step = step
            return config

        _, pipeline, _, _ = eval_setup(config_path, test_mode="val", update_config_callback=set_step)
        manager = pipeline.datamanager
        filenames = manager.train_dataset.image_filenames
        _ = manager.cached_train  # Initializes the undistorted training cameras.
        errors = None
        valid_count = None
        with torch.no_grad():
            for index, filename in enumerate(filenames):
                camera = manager.train_cameras[index : index + 1].to(pipeline.device)
                rendered = pipeline.model.get_outputs(camera)["rgb"].cpu().numpy()
                original = read_rgb(Path(filename)).astype(np.float32) / 255.0
                if rendered.shape != original.shape:
                    raise ValueError(f"Render dimensions do not match {filename}")
                valid = cv2.imread(str(dataset / "masks" / Path(filename).name), cv2.IMREAD_GRAYSCALE)
                if valid is None or valid.shape != original.shape[:2]:
                    raise ValueError(f"Missing or mismatched mask for {filename}")
                valid = valid >= 128
                error = np.abs(rendered - original).mean(axis=-1)
                if errors is None:
                    errors = np.zeros(error.shape, np.uint32)
                    valid_count = np.zeros(error.shape, np.uint32)
                errors += ((error > threshold) & valid).astype(np.uint32)
                valid_count += valid.astype(np.uint32)
        vote = np.divide(errors, valid_count, out=np.zeros_like(errors, dtype=np.float32),
                         where=valid_count >= min_frames)
        votes.append(vote)
        metadata.append({"step": step, "frames": len(filenames)})
        del pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    confirmed = candidate_disagreement(votes, candidates, frame_fraction)
    observed = valid_count >= min_frames
    confirmed &= observed
    # A short dense segment must not silently declare an unevaluated global
    # candidate to be scene content.  Preserve those pixels as conservative
    # exclusions until a broad pass can establish otherwise.
    unresolved = candidates & ~observed
    invalid = confirmed | unresolved
    if float(invalid.mean()) > max_fraction:
        raise ValueError("Disagreement mask exceeds max_mask_fraction; inspect threshold")
    if destination.exists():
        raise FileExistsError(f"Refined dataset already exists: {destination}")
    shutil.copytree(dataset, destination, ignore=shutil.ignore_patterns("colmap"))
    write_refined_masks(destination, invalid, max_fraction, closing_pixels)
    save_image(destination / "disagreement_mask.png", (~invalid).astype(np.uint8) * 255)
    for index, vote in enumerate(votes):
        save_image(destination / f"disagreement_vote_{index}.png", np.rint(vote * 255).astype(np.uint8))
    report = {"checkpoints": metadata, "threshold": threshold, "frame_fraction": frame_fraction,
              "min_frames": min_frames, "closing_pixels": closing_pixels,
              "candidate_fraction": float(candidates.mean()),
              "confirmed_candidate_fraction": float(confirmed.mean()),
              "unresolved_candidate_fraction": float(unresolved.mean()),
              "final_candidate_fraction": float(invalid.mean()),
              "cleanup_scope": "global_final_training_mask", "evaluation_masks": "unchanged"}
    write_json(destination / "disagreement_report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("threshold", type=float)
    parser.add_argument("frame_fraction", type=float)
    parser.add_argument("max_fraction", type=float)
    parser.add_argument("checkpoint_count", type=int)
    parser.add_argument("min_frames", type=int)
    parser.add_argument("closing_pixels", type=int)
    args = parser.parse_args()
    refine(args.dataset, args.destination, args.config, args.threshold, args.frame_fraction,
           args.max_fraction, args.checkpoint_count, args.min_frames, args.closing_pixels)
