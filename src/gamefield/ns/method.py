"""Standalone registration: avoid importing method_configs during plugin discovery."""

from nerfstudio.cameras.camera_optimizers import CameraOptimizerConfig
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanagerConfig
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.plugins.types import MethodSpecification

from .model import GameSplatModelConfig


def specification(name: str, cel: bool) -> MethodSpecification:
    # Standard 3DGS learning rates; all other settings are matched across the ablation.
    rates = {
        "means": 1.6e-4,
        "features_dc": 0.0025,
        "features_rest": 0.000125,
        "opacities": 0.05,
        "scales": 0.005,
        "quats": 0.001,
    }
    optimizers = {
        key: {"optimizer": AdamOptimizerConfig(lr=lr, eps=1e-15), "scheduler": None}
        for key, lr in rates.items()
    }
    optimizers["means"]["scheduler"] = ExponentialDecaySchedulerConfig(
        lr_final=1.6e-6, max_steps=30000
    )
    optimizers["camera_opt"] = {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=5e-7, max_steps=30000, warmup_steps=1000, lr_pre_warmup=0
        ),
    }
    config = TrainerConfig(
        method_name=name,
        max_num_iterations=30000,
        mixed_precision=False,
        steps_per_save=2000,
        steps_per_eval_batch=0,
        steps_per_eval_image=500,
        steps_per_eval_all_images=5000,
        vis="tensorboard",
        pipeline=VanillaPipelineConfig(
            datamanager=FullImageDatamanagerConfig(
                dataparser=NerfstudioDataParserConfig(load_3D_points=True, downscale_factor=1),
                cache_images="cpu",
                cache_images_type="uint8",
            ),
            model=GameSplatModelConfig(
                edge_weight=0.15 if cel else 0.0,
                flat_weight=0.02 if cel else 0.0,
                edge_boost=2.0 if cel else 0.0,
                camera_optimizer=CameraOptimizerConfig(mode="SO3xR3"),
            ),
        ),
        optimizers=optimizers,
    )
    return MethodSpecification(
        config=config,
        description=(
            "Masked gameplay Gaussian splatting with experimental edge/flat-region losses"
            if cel
            else "Matched mask-aware Gaussian baseline without cel-shading loss terms"
        ),
    )


game_splat = specification("game-splat", True)
game_splat_baseline = specification("game-splat-baseline", False)
