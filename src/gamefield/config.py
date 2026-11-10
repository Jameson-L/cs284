"""Small, strict configuration schema shared by local and cloud entry points."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class ExtractConfig:
    fps: float = 6.0
    max_frames: int = 300
    max_width: int = 1280
    start_seconds: float = 0.0
    duration_seconds: float | None = None
    min_blur_score: float = 0.0
    min_frame_difference: float = 0.0


@dataclass
class MaskConfig:
    mode: str = "auto"
    sample_count: int = 48
    analysis_width: int = 640
    temporal_std_threshold: float = 0.025
    edge_persistence: float = 0.8
    candidate_edge_persistence: float = 0.5
    candidate_dilation_pixels: int = 12
    border_fraction: float = 0.25
    detect_center: bool = True
    center_radius: float = 0.035
    max_mask_fraction: float = 0.45
    # Camera-attached foreground proposal. Auto mode matches small patches
    # across sparse frames and is intended for first-person arms.
    foreground_sample_count: int = 32
    foreground_analysis_width: int = 256
    foreground_shift_radius: int = 14
    foreground_patch_size: int = 13
    foreground_min_motion_pixels: float = 1.0
    foreground_score_quantile: float = 0.78
    foreground_minimum_score: float = 0.22
    foreground_dilation_pixels: int = 4
    foreground_component_min_area: int = 24


@dataclass
class SfMConfig:
    matcher: str = "sequential"
    overlap: int = 15
    focal_length_factor: float = 1.2
    # The Minecraft sweep found this conservative SIFT setting substantially
    # reduced pose discontinuities while preserving registration coverage.
    sift_matching_max_ratio: float = 0.75
    guided_matching: bool = True
    min_registered_fraction: float = 0.5
    min_registered_images: int = 12
    holdout_every: int = 8
    # Disabled by default. When set, run a coarse pose pass, retain the longest
    # temporally smooth subtrack, and re-run SfM on that interval more densely.
    max_pose_rotation_deg: float | None = None


@dataclass
class TrainConfig:
    method: str = "splatfacto"
    iterations: int = 30000
    seed: int = 42
    edge_weight: float = 0.15
    flat_weight: float = 0.02
    edge_boost: float = 2.0
    flat_threshold: float = 0.025
    sh_degree: int = 3
    refine_poses: bool = True
    disagreement_refinement: bool = False
    preliminary_iterations: int = 5000
    disagreement_threshold: float = 0.15
    disagreement_frame_fraction: float = 0.6
    disagreement_checkpoints: int = 2
    disagreement_min_frames: int = 3
    disagreement_closing_pixels: int = 2
    keep_checkpoints: bool = False


@dataclass
class Config:
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    sfm: SfMConfig = field(default_factory=SfMConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self):
        e, m, s, t = self.extract, self.mask, self.sfm, self.train
        if e.fps <= 0 or e.max_frames < 3 or e.max_width < 32 or e.start_seconds < 0:
            raise ValueError("Invalid extraction rate, frame count, size, or start time")
        if e.duration_seconds is not None and e.duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")
        if e.min_blur_score < 0 or not 0 <= e.min_frame_difference <= 1:
            raise ValueError("Invalid extraction filter thresholds")
        if m.mode not in {"auto", "common", "manual", "none"}:
            raise ValueError("mask.mode must be auto, common, manual, or none")
        if m.sample_count < 3 or m.analysis_width < 32 or m.candidate_dilation_pixels < 0:
            raise ValueError("Invalid mask sampling/size/dilation")
        if not 0 < m.max_mask_fraction < 1 or not 0 < m.edge_persistence <= 1:
            raise ValueError("Invalid mask fraction or persistence")
        if not 0 < m.candidate_edge_persistence <= 1:
            raise ValueError("candidate_edge_persistence must be in (0, 1]")
        if not 0 <= m.border_fraction <= 0.5 or not 0 <= m.temporal_std_threshold <= 1:
            raise ValueError("Invalid mask thresholds")
        if not 0 < m.center_radius <= 0.5:
            raise ValueError("center_radius must be in (0, 0.5]")
        if (
            m.foreground_sample_count < 3
            or m.foreground_analysis_width < 32
            or m.foreground_shift_radius < 1
            or m.foreground_patch_size < 3
            or m.foreground_patch_size % 2 == 0
            or m.foreground_min_motion_pixels < 0
            or m.foreground_dilation_pixels < 0
            or m.foreground_component_min_area < 1
        ):
            raise ValueError("Invalid foreground patch sampling, size, or morphology settings")
        if not 0 < m.foreground_score_quantile <= 1 or not 0 <= m.foreground_minimum_score <= 1:
            raise ValueError("Invalid foreground patch score thresholds")
        if s.matcher not in {"sequential", "exhaustive"} or s.overlap < 1:
            raise ValueError("Invalid matcher or overlap")
        if s.holdout_every < 3 or s.min_registered_images < 3:
            raise ValueError("Need holdout_every >= 3 and min_registered_images >= 3")
        if not 0 < s.min_registered_fraction <= 1 or s.focal_length_factor <= 0:
            raise ValueError("Invalid SfM quality threshold/focal length factor")
        if not 0 < s.sift_matching_max_ratio <= 1:
            raise ValueError("sift_matching_max_ratio must be in (0, 1]")
        if not isinstance(s.guided_matching, bool):
            raise TypeError("guided_matching must be true or false")
        if s.max_pose_rotation_deg is not None and not 0 < s.max_pose_rotation_deg < 180:
            raise ValueError("max_pose_rotation_deg must be between 0 and 180 when set")
        if t.method not in {"splatfacto", "game-splat", "game-splat-baseline"}:
            raise ValueError("Unknown training method")
        if t.iterations < 1 or t.seed < 0 or not 0 <= t.sh_degree <= 3:
            raise ValueError("Invalid iteration count, seed, or SH degree")
        if min(t.edge_weight, t.flat_weight, t.edge_boost, t.flat_threshold) < 0:
            raise ValueError("Loss weights and thresholds must be nonnegative")
        if not isinstance(t.refine_poses, bool):
            raise TypeError("refine_poses must be true or false")
        if not isinstance(t.disagreement_refinement, bool) or not isinstance(t.keep_checkpoints, bool):
            raise TypeError("disagreement_refinement and keep_checkpoints must be true or false")
        if t.disagreement_refinement and m.mode != "auto":
            raise ValueError("disagreement_refinement requires mask.mode: auto")
        if t.preliminary_iterations < 2002:
            raise ValueError("preliminary_iterations must be at least 2002")
        if not 0 < t.disagreement_threshold <= 1 or not 0 < t.disagreement_frame_fraction <= 1:
            raise ValueError("Invalid disagreement refinement thresholds")
        if (t.disagreement_checkpoints < 2 or t.disagreement_min_frames < 1
                or t.disagreement_closing_pixels < 0):
            raise ValueError("Invalid disagreement checkpoint, support, or closing settings")
        if t.disagreement_refinement and t.disagreement_checkpoints > (t.preliminary_iterations - 2) // 2000 + 1:
            raise ValueError("preliminary_iterations are too short for the requested checkpoints")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path: Path | None = None) -> Config:
    raw = yaml.safe_load(path.read_text()) if path else {}
    return config_from_dict(raw or {})


def config_from_dict(raw: dict) -> Config:
    classes = {"extract": ExtractConfig, "mask": MaskConfig, "sfm": SfMConfig, "train": TrainConfig}
    if not isinstance(raw, dict) or set(raw) - classes.keys():
        raise ValueError("Configuration must be a mapping with extract, mask, sfm, train sections")
    return Config(**{key: classes[key](**value) for key, value in raw.items()}).validate()
