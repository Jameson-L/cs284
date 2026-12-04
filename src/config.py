"""Strict configuration for baseline splatting and texture refinement."""

from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path

import yaml

DEFAULT_SEED = 42
RASTERIZE_MODES = ("classic", "antialiased")


@dataclass
class TrainConfig:
    """Fixed-pose Splatfacto initialization for an already calibrated dataset."""

    iterations: int = 30000
    seed: int = DEFAULT_SEED
    surface_init: bool = False
    rasterize_mode: str = "classic"

    def validate(self):
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("train.iterations must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("train.seed must be a non-negative integer")
        if type(self.surface_init) is not bool:
            raise ValueError("train.surface_init must be true or false")
        if self.rasterize_mode not in RASTERIZE_MODES:
            raise ValueError("train.rasterize_mode must be classic or antialiased")
        return self


@dataclass
class TextureConfig:
    """Refinement using repeated 3D regions found in calibrated training views."""

    methods: list[str] = field(default_factory=list)
    seed: int = DEFAULT_SEED
    iterations: int = 2000
    guidance_weight: float = 0.0

    def validate(self):
        if not isinstance(self.methods, list) or any(method not in ("color", "donor", "union") for method in self.methods):
            raise ValueError("texture.methods must be a list containing color, donor, or union")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("texture.methods must not contain duplicates")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("texture.seed must be a non-negative integer")
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("texture.iterations must be a positive integer")
        if (type(self.guidance_weight) not in (int, float) or not isfinite(self.guidance_weight)
                or self.guidance_weight < 0):
            raise ValueError("texture.guidance_weight must be a finite non-negative number")
        if self.guidance_weight and not ({"color", "donor"} & set(self.methods)):
            raise ValueError("Positive guidance requires the color or donor method")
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


def load_config(path: Path) -> Config:
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    return config_from_dict({} if raw is None else raw)


def config_from_dict(raw: dict) -> Config:
    if not isinstance(raw, dict) or set(raw) - {"train", "texture"}:
        raise ValueError("Configuration must contain only train and texture sections")
    texture = raw.get("texture")
    try:
        config = Config(train=TrainConfig(**raw.get("train", {})),
                        texture=TextureConfig(**texture) if texture is not None else None)
    except TypeError as error:
        raise ValueError(f"Invalid configuration field: {error}") from error
    return config.validate()
