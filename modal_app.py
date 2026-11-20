"""Modal execution adapter for calibrated datasets and texture refinement."""

from pathlib import Path

import modal

from gamesplat.config import config_from_dict, load_config
from gamesplat.pipeline import _require_colmap_dataset, run_workflow, safe_name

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
def texture_workflow(scene: str, run_id: str, config: dict):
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
        return run_workflow(dataset, run_dir, cfg)
    finally:
        volume.commit()


@app.function(image=gpu_image, volumes={str(MOUNT): volume}, gpu="L4", cpu=8, memory=32768,
              timeout=14400, max_containers=1)
def artifact(action: str, scene: str, run_id: str, camera_file: str = "", baseline: bool = False):
    import os
    import torch

    from gamesplat.pipeline import produce_artifact

    volume.reload()
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/torch_extensions/{major}.{minor}"
    run_dir = MOUNT / "runs" / safe_name(scene) / safe_name(run_id)
    try:
        return produce_artifact(action, run_dir, Path(camera_file) if camera_file else None, baseline=baseline)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(action: str, scene: str = "scene", run_id: str = "texture", config: str = "configs/default.yaml",
         dataset: str = "", camera_path: str = "", baseline: bool = False):
    """Actions: upload, run, evaluate, render, export."""
    safe_name(scene)
    safe_name(run_id)
    if baseline and action not in {"evaluate", "render", "export"}:
        raise ValueError("--baseline is only valid for evaluate, render, or export")
    if action == "upload":
        local = Path(dataset)
        _require_colmap_dataset(local)
        with volume.batch_upload(force=False) as batch:
            batch.put_directory(local, f"/scenes/{scene}")
        result = {"uploaded": f"/scenes/{scene}"}
    elif action == "run":
        cfg = load_config(Path(config))
        result = {"function_call_id": texture_workflow.spawn(scene, run_id, cfg.to_dict()).object_id,
                  "scene": scene, "run_id": run_id, "status": "submitted"}
    elif action in {"evaluate", "render", "export"}:
        remote_camera = ""
        if camera_path:
            if action != "render":
                raise ValueError("--camera-path is only valid for render")
            remote_camera = f"/uploads/{safe_name(run_id)}-camera.json"
            with volume.batch_upload() as batch:
                batch.put_file(Path(camera_path), remote_camera)
        call = artifact.spawn(action, scene, run_id, str(MOUNT) + remote_camera, baseline)
        result = {"function_call_id": call.object_id, "scene": scene, "run_id": run_id, "status": "submitted"}
    else:
        raise ValueError("Unknown action; use upload/run/evaluate/render/export")
    print(json.dumps(result, indent=2))
