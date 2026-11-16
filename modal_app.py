"""Modal execution adapter for calibrated datasets and texture refinement."""

import json
from pathlib import Path

import modal

from gamesplat.config import config_from_dict, load_config
from gamesplat.pipeline import execute_workflow, safe_name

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
def gpu_stage(action: str, scene: str, run_id: str, config: dict, camera_file: str = "", baseline: bool = False):
    import os
    import torch

    from gamesplat.pipeline import produce_artifact, train
    from gamesplat.texture import run_texture

    volume.reload()
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/torch_extensions/{major}.{minor}"
    cfg = config_from_dict(config)
    dataset = MOUNT / "scenes" / safe_name(scene)
    run_dir = MOUNT / "runs" / safe_name(scene) / safe_name(run_id)
    try:
        if action == "train":
            return train(dataset, run_dir, cfg)
        if action == "texture":
            return run_texture(run_dir, cfg)
        return produce_artifact(action, run_dir, Path(camera_file) if camera_file else None, baseline=baseline)
    finally:
        volume.commit()


@app.function(image=gpu_image, volumes={str(MOUNT): volume}, cpu=1, memory=1024,
              timeout=43200, max_containers=1)
def full_workflow(scene: str, run_id: str, config: dict):
    safe_name(scene)
    safe_name(run_id)
    config_from_dict(config)
    volume.reload()
    manifest_path = MOUNT / "workflows" / scene / f"{run_id}.json"
    run_dir = MOUNT / "runs" / scene / run_id
    completed = []
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("status") != "running":
            raise FileExistsError(f"Workflow output already exists: {manifest_path}")
        completed = previous.get("completed_stages", [])
    elif run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}")

    def save(state):
        volume.reload()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({**state, "scene": scene, "run_id": run_id}, indent=2) + "\n")
        volume.commit()

    result = execute_workflow([
        ("train", lambda: gpu_stage.remote("train", scene, run_id, config)),
        ("texture", lambda: gpu_stage.remote("texture", scene, run_id, config)),
    ], save, completed)
    return {**result, "scene": scene, "run_id": run_id, "manifest": str(manifest_path)}


@app.local_entrypoint()
def main(action: str, scene: str = "scene", run_id: str = "texture", config: str = "configs/default.yaml",
         dataset: str = "", camera_path: str = "", baseline: bool = False):
    """Actions: upload, run, train, texture, evaluate, render, export."""
    safe_name(scene)
    safe_name(run_id)
    cfg = load_config(Path(config))
    if baseline and action not in {"evaluate", "render", "export"}:
        raise ValueError("--baseline is only valid for evaluate, render, or export")
    if action == "upload":
        local = Path(dataset)
        if not (local / "transforms.json").is_file():
            raise ValueError("--dataset must contain a calibrated transforms.json")
        with volume.batch_upload(force=False) as batch:
            batch.put_directory(local, f"/scenes/{scene}")
        result = {"uploaded": f"/scenes/{scene}"}
    elif action == "run":
        result = {"function_call_id": full_workflow.spawn(scene, run_id, cfg.to_dict()).object_id,
                  "scene": scene, "run_id": run_id, "status": "submitted"}
    elif action in {"train", "texture", "evaluate", "render", "export"}:
        remote_camera = ""
        if camera_path:
            if action != "render":
                raise ValueError("--camera-path is only valid for render")
            remote_camera = f"/uploads/{safe_name(run_id)}-camera.json"
            with volume.batch_upload() as batch:
                batch.put_file(Path(camera_path), remote_camera)
        call = gpu_stage.spawn(action, scene, run_id, cfg.to_dict(), str(MOUNT) + remote_camera, baseline)
        result = {"function_call_id": call.object_id, "scene": scene, "run_id": run_id, "status": "submitted"}
    else:
        raise ValueError("Unknown action; use upload/run/train/texture/evaluate/render/export")
    print(json.dumps(result, indent=2))
