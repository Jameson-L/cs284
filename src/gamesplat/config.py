"""Strict configuration for baseline splatting and texture refinement."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


REPEAT_METHODS = ("donor_initialization", "donor_overlay", "donor_photo_overlay", "donor_replacement")
UNION_METHODS = ("shared_union", "independent_union")
UNION_ABLATIONS = (*UNION_METHODS, "matched_donor_template")
TEXTURE_METHODS = (
    "independent_template", "shared_material", "shared_template", "shared_color",
    "donor_projected_delta", "donor_layout_residual",
    *REPEAT_METHODS, *UNION_METHODS,
)
TEXTURE_CONTROLS = ("donor_projected_fit", "receiver_color_fit",
                    "shifted_layout_residual", "receiver_layout_residual",
                    "matched_donor_template")


@dataclass
class TrainConfig:
    """Fixed-pose Splatfacto initialization for an already calibrated dataset."""

    iterations: int = 30000
    seed: int = 42
    keep_checkpoints: bool = False

    def validate(self):
        if not isinstance(self.iterations, int) or self.iterations < 1:
            raise ValueError("train.iterations must be a positive integer")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("train.seed must be a non-negative integer")
        if not isinstance(self.keep_checkpoints, bool):
            raise TypeError("train.keep_checkpoints must be true or false")
        return self


@dataclass
class TextureConfig:
    """Repeated-material and 3D repeat refinement."""

    method: str = "shared_material"
    compare_methods: list[str] = field(default_factory=list)
    maximum_matches: int = 32
    proposal_neighbors: int = 4
    proposal_priority: str = "similarity"
    layout_fit_screen: bool = False
    atlas_frames: int = 32
    maximum_planes: int = 8
    atlas_size: int = 896
    period_phase_steps: int = 4
    period_tolerance: float = .03
    chart_size: int = 96
    ownership_views: int = 4
    ownership_candidates: int = 4
    minimum_ownership: float = .95
    minimum_seen_views: int = 2
    minimum_primitives: int = 32
    maximum_template_gaussians: int = 4096
    local_depth_tolerance: float = .1
    maximum_gaussian_size: float = .3
    minimum_opacity: float = .03
    maximum_instance_rotation: float = 15.
    detail_donor_ratio: float = 1.5
    repeat_maximum_frames: int = 700
    repeat_warmup_steps: int = 0
    repeat_continuation_steps: int = 2000
    on_no_match: str = "skip"
    iterations: int = 2000
    warmup: int = 200
    seed: int = 46
    decay: bool = True
    final_lr_factor: float = .1
    unfreeze_ramp: int = 50
    color_lr: float = .002
    harmonic_lr: float = .0002
    geometry_lr: float = .003
    opacity_lr: float = .003
    pose_lr: float = .01
    lighting_lr: float = .005
    pose_translation_limit: float = .1
    pose_rotation_limit: float = 5.
    tangent_offset_limit: float = .5
    normal_offset_limit: float = .1
    scale_limit: float = 1.5
    rotation_limit: float = 15.
    opacity_limit: float = 4.
    light_gain_limit: float = .3
    light_bias_limit: float = .1
    geometry_regularization: float = .0001
    color_regularization: float = .00001
    lighting_regularization: float = .0001

    def validate(self):
        import math

        methods = [self.method, *self.compare_methods]
        if (self.method not in TEXTURE_METHODS
                or any(method not in TEXTURE_METHODS + TEXTURE_CONTROLS for method in self.compare_methods)
                or len(set(methods)) != len(methods)):
            raise ValueError("Choose a supported texture method and distinct comparison methods")
        if set(methods).intersection(REPEAT_METHODS) and len(methods) != 1:
            raise ValueError("3D repeat methods include an ordinary continuation control")
        if self.on_no_match not in {"skip", "error"}:
            raise ValueError("texture.on_no_match must be skip or error")
        if self.proposal_priority not in {"similarity", "texture_error", "recoverable_error"}:
            raise ValueError("texture.proposal_priority must be similarity, texture_error or recoverable_error")
        integers = (
            "maximum_matches", "proposal_neighbors", "ownership_candidates", "atlas_frames",
            "maximum_planes", "atlas_size", "period_phase_steps",
            "chart_size", "ownership_views", "minimum_seen_views", "minimum_primitives",
            "maximum_template_gaussians", "iterations", "warmup", "seed", "unfreeze_ramp",
            "repeat_maximum_frames", "repeat_warmup_steps", "repeat_continuation_steps",
        )
        if any(not isinstance(getattr(self, key), int) or isinstance(getattr(self, key), bool)
               for key in integers):
            raise TypeError("Texture counts, steps and seed must be integers")
        if not (2 <= self.maximum_matches <= 32 and 2 <= self.atlas_frames <= 300
                and 1 <= self.proposal_neighbors <= 16 and 1 <= self.ownership_candidates <= 32
                and 2 <= self.maximum_planes <= 16 and 128 <= self.atlas_size <= 1024
                and 1 <= self.period_phase_steps <= 8 and 32 <= self.chart_size <= 128
                and 2 <= self.ownership_views <= 8 and 2 <= self.minimum_seen_views <= self.ownership_views
                and 4 <= self.minimum_primitives <= self.maximum_template_gaussians <= 16384
                and 200 <= self.iterations <= 3000 and 0 <= self.warmup < self.iterations
                and self.seed >= 0 and 0 <= self.unfreeze_ramp <= self.iterations):
            raise ValueError("Invalid texture sampling, ownership, primitive, or optimization limits")
        if (self.repeat_maximum_frames < 3 or self.repeat_warmup_steps < 0
                or self.repeat_continuation_steps < 1):
            raise ValueError("Invalid 3D repeat discovery or continuation settings")
        if self.repeat_warmup_steps and self.method != "donor_initialization":
            raise ValueError("Only donor_initialization uses repeat_warmup_steps")
        numeric = [value for value in asdict(self).values()
                   if isinstance(value, (float, int)) and not isinstance(value, bool)]
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Texture numeric settings must be finite")
        if not (0 < self.period_tolerance <= .15 and .5 <= self.minimum_ownership <= 1
                and 0 < self.minimum_opacity < 1 and 0 < self.final_lr_factor <= 1
                and 0 <= self.maximum_instance_rotation <= 15 and self.scale_limit >= 1
                and 1 <= self.detail_donor_ratio <= 4):
            raise ValueError("Invalid texture confidence or parameter bounds")
        positive = ("local_depth_tolerance", "maximum_gaussian_size", "scale_limit")
        nonnegative = (
            "color_lr", "harmonic_lr", "geometry_lr", "opacity_lr", "pose_lr", "lighting_lr",
            "pose_translation_limit", "pose_rotation_limit", "tangent_offset_limit", "normal_offset_limit",
            "rotation_limit", "opacity_limit", "light_gain_limit", "light_bias_limit",
            "geometry_regularization", "color_regularization", "lighting_regularization",
        )
        if any(getattr(self, key) <= 0 for key in positive) or any(getattr(self, key) < 0 for key in nonnegative):
            raise ValueError("Invalid texture bounds, learning rates, or regularization")
        if not isinstance(self.decay, bool) or not isinstance(self.layout_fit_screen, bool):
            raise TypeError("texture.decay and texture.layout_fit_screen must be true or false")
        if self.layout_fit_screen and (self.method != "donor_layout_residual"
                                       or set(self.compare_methods).intersection(TEXTURE_CONTROLS[:2])):
            raise ValueError("Layout screening requires a donor layout and compatible controls")
        return self


@dataclass
class Config:
    train: TrainConfig = field(default_factory=TrainConfig)
    texture: TextureConfig = field(default_factory=TextureConfig)

    def validate(self):
        self.train.validate()
        self.texture.validate()
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path: Path | None = None) -> Config:
    raw = yaml.safe_load(path.read_text()) if path else {}
    return config_from_dict(raw or {})


def config_from_dict(raw: dict) -> Config:
    classes = {"train": TrainConfig, "texture": TextureConfig}
    if not isinstance(raw, dict) or set(raw) - classes.keys():
        raise ValueError("Configuration must contain only train and texture sections")
    try:
        config = Config(**{key: classes[key](**value) for key, value in raw.items()})
    except TypeError as error:
        raise ValueError(f"Invalid configuration field: {error}") from error
    return config.validate()
