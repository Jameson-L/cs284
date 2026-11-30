"""Strict configuration for baseline splatting and texture refinement."""

from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path

import yaml

TRANSFER_STRENGTHS = (0.0625, 0.125, 0.25, 0.5, 1.0)


@dataclass
class TrainConfig:
    """Fixed-pose Splatfacto initialization for an already calibrated dataset."""

    iterations: int = 30000
    seed: int = 42

    def validate(self):
        if not isinstance(self.iterations, int) or self.iterations < 1:
            raise ValueError("train.iterations must be a positive integer")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("train.seed must be a non-negative integer")
        return self


@dataclass
class TextureConfig:
    """Refinement using repeated 3D regions found in calibrated training views."""

    methods: list[str] = field(default_factory=list)
    repeat_ranking: str = "match"
    seed: int = 46
    refinement_iterations: int = 2000
    freeze: bool = True
    guidance_weight: float = 0.0

    def validate(self):
        if not isinstance(self.methods, list) or any(method not in ("color", "donor", "union") for method in self.methods):
            raise ValueError("texture.methods must be a list containing color, donor, or union")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("texture.methods must not contain duplicates")
        if self.repeat_ranking not in ("match", "residual"):
            raise ValueError("texture.repeat_ranking must be match or residual")
        integers = ("seed", "refinement_iterations")
        if any(type(getattr(self, key)) is not int for key in integers):
            raise TypeError("Texture counts, steps and seed must be integers")
        if self.seed < 0:
            raise ValueError("texture.seed must be a non-negative integer")
        if self.refinement_iterations < 1:
            raise ValueError("Texture fitting iterations must be positive")
        if type(self.freeze) is not bool:
            raise TypeError("texture.freeze must be a boolean")
        if (type(self.guidance_weight) not in (int, float) or not isfinite(self.guidance_weight)
                or self.guidance_weight < 0):
            raise ValueError("texture.guidance_weight must be a finite non-negative number")
        if self.guidance_weight and (not self.freeze or not ({"color", "donor"} & set(self.methods))):
            raise ValueError("Positive guidance requires a frozen color or donor method")
        return self


@dataclass
class Config:
    train: TrainConfig = field(default_factory=TrainConfig)
    texture: TextureConfig | None = None

    def validate(self):
        self.train.validate()
        if self.texture is not None:
            self.texture.validate()
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path: Path | None = None) -> Config:
    raw = yaml.safe_load(path.read_text()) if path else {}
    return config_from_dict(raw or {})


def config_from_dict(raw: dict) -> Config:
    if not isinstance(raw, dict) or set(raw) - {"train", "texture"}:
        raise ValueError("Configuration must contain only train and texture sections")
    texture = raw.get("texture")
    if isinstance(texture, dict):
        # Old texture YAMLs limited feature tracking to a subset of frames.
        texture = {key: value for key, value in texture.items() if key != "repeat_maximum_frames"}
    try:
        config = Config(train=TrainConfig(**raw.get("train", {})),
                        texture=TextureConfig(**texture) if texture is not None else None)
    except TypeError as error:
        raise ValueError(f"Invalid configuration field: {error}") from error
    return config.validate()
