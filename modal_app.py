"""Modal execution adapter for calibrated datasets and texture refinement."""

import json
from pathlib import Path

import modal

from gamesplat.config import config_from_dict, load_config
from gamesplat.pipeline import _require_colmap_dataset, run_workflow, safe_name, workflow_name

ROOT = Path(__file__).resolve().parent
MOUNT = Path("/data")
app = modal.App("gamesplat")
volume = modal.Volume.from_name("gamesplat-data", create_if_missing=True)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "build-essential", "clang", "libgl1", "libglib2.0-0", "libegl1", "libopengl0")
    .pip_install("pip<25", "setuptools<75", "wheel", "ninja")
    .run_commands("python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121")
    .pip_install_from_requirements(str(ROOT / "requirements-gpu.txt"))
    .env({"TORCH_CUDA_ARCH_LIST": "8.9", "MAX_JOBS": "4", "QT_QPA_PLATFORM": "offscreen",
          "TORCH_EXTENSIONS_DIR": "/data/cache/torch_extensions", "TORCH_HOME": "/data/cache/torch"})
    .add_local_dir(ROOT / "src", "/opt/gamesplat/src", copy=True, ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_file(ROOT / "pyproject.toml", "/opt/gamesplat/pyproject.toml", copy=True)
    .run_commands("python -m pip install --no-deps /opt/gamesplat", "python -m pip check")
)


@app.function(image=gpu_image, volumes={str(MOUNT): volume}, gpu="L4", cpu=8, memory=32768,
              timeout=14400, max_containers=1)
def workflow(scene: str, config: dict):
    import os

    import torch

    volume.reload()
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/torch_extensions/{major}.{minor}"
    cfg = config_from_dict(config)
    scene = safe_name(scene)
    dataset = MOUNT / "scenes" / scene
    run_dir = MOUNT / "runs" / scene / workflow_name(scene, cfg)
    try:
        return run_workflow(dataset, run_dir, cfg)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(action: str = "run", scene: str = "scene", config: str = "",
         dataset: str = "", gpu: str = ""):
    """Upload a calibrated dataset or run the configured workflow."""
    safe_name(scene)
    if action == "upload":
        if not dataset:
            raise ValueError("--dataset is required for upload")
        local = _require_colmap_dataset(Path(dataset))
        with volume.batch_upload(force=False) as batch:
            batch.put_directory(local, f"/scenes/{scene}")
        result = {"uploaded": f"/scenes/{scene}"}
    elif action == "run":
        if not config:
            raise ValueError("--config is required for run")
        cfg = load_config(Path(config))
        function = workflow.with_options(gpu=gpu) if gpu else workflow
        call = function.spawn(scene, cfg.to_dict())
        result = {"function_call_id": call.object_id, "scene": scene,
                  "run_id": workflow_name(scene, cfg), "status": "submitted"}
    else:
        raise ValueError("Choose --action upload or --action run")
    print(json.dumps(result, indent=2))
