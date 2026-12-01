"""Modal execution adapter for calibrated datasets and texture refinement."""

import json
from pathlib import Path

import modal

from gamesplat.config import config_from_dict, load_config
from gamesplat.pipeline import _require_colmap_dataset, run_workflow, safe_name
from gamesplat.texture import run_texture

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
def workflow(action: str, scene: str, run_id: str, config: dict, texture_output: str = ""):
    import os

    import torch

    volume.reload()
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/torch_extensions/{major}.{minor}"
    cfg = config_from_dict(config)
    dataset = MOUNT / "scenes" / safe_name(scene)
    run_dir = MOUNT / "runs" / safe_name(scene) / safe_name(run_id)
    try:
        if action == "texture":
            output = run_dir / "texture" / safe_name(texture_output) if texture_output else None
            return run_texture(run_dir, cfg.texture, output)
        return run_workflow(dataset, run_dir, cfg)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(action: str = "run", scene: str = "scene", run_id: str = "first", config: str = "",
         dataset: str = "", texture_output: str = "", gpu: str = ""):
    """Actions: upload, run, texture."""
    safe_name(scene)
    safe_name(run_id)
    if action == "upload":
        if not dataset:
            raise ValueError("--dataset is required for upload")
        local = _require_colmap_dataset(Path(dataset))
        with volume.batch_upload(force=False) as batch:
            batch.put_directory(local, f"/scenes/{scene}")
        result = {"uploaded": f"/scenes/{scene}"}
    elif action in {"run", "texture"}:
        cfg = load_config(Path(config) if config else None)
        if action == "texture" and (cfg.texture is None or not cfg.texture.methods):
            raise ValueError("Select at least one method in texture.methods")
        if texture_output:
            if action != "texture":
                raise ValueError("--texture-output is only valid for texture")
            safe_name(texture_output)
        function = workflow.with_options(gpu=gpu) if gpu else workflow
        call = function.spawn(action, scene, run_id, cfg.to_dict(), texture_output)
        result = {"function_call_id": call.object_id, "scene": scene, "run_id": run_id, "status": "submitted"}
    else:
        raise ValueError("Unknown action; use upload/run/texture")
    print(json.dumps(result, indent=2))
