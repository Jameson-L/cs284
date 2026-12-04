"""Modal execution adapter for calibrated datasets and texture refinement."""

import json
import re
from pathlib import Path

import modal

from gamesplat.colmap import require_dataset
from gamesplat.config import config_from_dict, load_config
from gamesplat.pipeline import run_workflow, workflow_name

ROOT = Path(__file__).resolve().parent
MOUNT = Path("/data")
app = modal.App("gamesplat")
volume = modal.Volume.from_name("gamesplat-data", create_if_missing=True)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "build-essential", "clang", "libgl1", "libglib2.0-0", "libegl1", "libopengl0")
    .pip_install("pip<25", "wheel")
    .pip_install_from_pyproject(
        str(ROOT / "pyproject.toml"),
        optional_dependencies=["gpu"],
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .env({"TORCH_CUDA_ARCH_LIST": "8.9", "MAX_JOBS": "4", "QT_QPA_PLATFORM": "offscreen",
          "TORCH_EXTENSIONS_DIR": "/data/cache/torch_extensions", "TORCH_HOME": "/data/cache/torch"})
    .add_local_dir(ROOT / "src", "/opt/gamesplat/src", copy=True, ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_file(ROOT / "pyproject.toml", "/opt/gamesplat/pyproject.toml", copy=True)
    .run_commands("python -m pip install --no-deps /opt/gamesplat", "python -m pip check")
)


def _scene_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("Names must use 1-80 letters/digits/_/-, starting with a letter or digit")
    return name


def _use_compiled_kernels():
    """Reuse the gsplat CUDA build cached on the volume for this GPU architecture."""
    import os

    import torch

    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/torch_extensions/{major}.{minor}"


@app.function(image=gpu_image, volumes={str(MOUNT): volume}, gpu="L4", cpu=8, memory=32768,
              timeout=14400, max_containers=1)
def workflow(scene: str, config: dict):
    volume.reload()
    _use_compiled_kernels()
    cfg = config_from_dict(config)
    scene = _scene_name(scene)
    dataset = MOUNT / "scenes" / scene
    run_dir = MOUNT / "runs" / scene / workflow_name(scene, cfg)
    try:
        return run_workflow(dataset, run_dir, cfg)
    finally:
        volume.commit()


@app.function(image=gpu_image, volumes={str(MOUNT): volume}, gpu="L4", cpu=8, memory=32768,
              timeout=1800, max_containers=1)
def compare(scene: str, run_id: str, arms: list[str], frames: list[str], label: str):
    """Render held-out frames with several arms, as scoring does, plus a zoom on the edited area.

    Arms are texture outputs such as donor, donor_multi and donor_control, or "baseline".
    The zoom is centered where the first two arms differ most from the last arm.
    """
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageDraw

    from gamesplat.ply import read_gaussian_ply
    from gamesplat.texture.scene import TextureScene

    volume.reload()
    _use_compiled_kernels()
    for name in (run_id, label, *arms):
        if "/" in name or name.startswith("."):
            raise ValueError("Invalid run id, label or arm")
    run = MOUNT / "runs" / _scene_name(scene) / run_id
    config = run / "outputs" / "gamesplat" / "splatfacto" / "run" / "config.yml"
    data = TextureScene(MOUNT / "scenes" / scene, config, evaluation_split="test")
    names = [path.name for path in data.manager.eval_dataset.image_filenames]
    out = run / "compare" / label
    out.mkdir(parents=True, exist_ok=True)

    renders = {}
    for arm in arms:
        ply = run / "baseline" / "splat.ply" if arm == "baseline" else run / "texture" / arm / "splat.ply"
        values = read_gaussian_ply(ply)
        data.model.gauss_params = torch.nn.ParameterDict({
            key: torch.nn.Parameter(torch.as_tensor(value, device=data.device), requires_grad=False)
            for key, value in values.items()})
        for frame in frames:
            with torch.no_grad():
                rgb = data.model.get_outputs(data.camera(names.index(frame), "test"))["rgb"]
            renders[arm, frame] = rgb.clamp(0, 1).cpu().numpy()

    def u8(array):
        return (np.clip(array, 0, 1) * 255).round().astype(np.uint8)

    def strip(panels, path, scale=1):
        height, width = panels[0][1].shape[:2]
        canvas = Image.new("RGB", (width * scale * len(panels), height * scale + 30), "black")
        draw = ImageDraw.Draw(canvas)
        for i, (text, image) in enumerate(panels):
            tile = Image.fromarray(u8(image))
            if scale > 1:
                tile = tile.resize((width * scale, height * scale), Image.NEAREST)
            canvas.paste(tile, (width * scale * i, 30))
            draw.text((width * scale * i + 8, 8), text, fill="white")
        canvas.save(path)

    written = []
    for frame in frames:
        target = data.batch(names.index(frame), "test")[0].cpu().numpy()
        reference = renders[arms[-1], frame]
        change = sum(np.abs(renders[arm, frame] - reference).max(-1) for arm in arms[:2])
        change = cv2.GaussianBlur(change.astype(np.float32), (0, 0), 6)
        height, width = change.shape
        size = min(height, width) // 3
        y, x = np.unravel_index(int(change.argmax()), change.shape)
        y0 = int(np.clip(y - size // 2, 0, height - size))
        x0 = int(np.clip(x - size // 2, 0, width - size))
        crop = (slice(y0, y0 + size), slice(x0, x0 + size))

        def psnr(image, box=crop, photo=target):
            return -10 * np.log10(max(float(np.square(image[box] - photo[box]).mean()), 1e-10))

        stem = Path(frame).stem
        full = [("held-out photo", target)] + [(arm, renders[arm, frame]) for arm in arms]
        strip(full, out / f"{stem}_full.png")
        zoom = [("photo (zoom)", target[crop])] + [
            (f"{arm}  {psnr(renders[arm, frame]):.2f} dB", renders[arm, frame][crop]) for arm in arms
        ]
        strip(zoom, out / f"{stem}_zoom.png", scale=3 if size < 400 else 2)
        written.append({"frame": frame, "full": f"{stem}_full.png", "zoom": f"{stem}_zoom.png",
                        "crop_yx_size": [y0, x0, size],
                        "zoom_psnr": {arm: psnr(renders[arm, frame]) for arm in arms}})
    (out / "index.json").write_text(json.dumps(written, indent=2))
    volume.commit()
    return {"output": str(out.relative_to(MOUNT)), "files": written}


@app.local_entrypoint()
def main(action: str = "run", scene: str = "scene", config: str = "",
         dataset: str = "", gpu: str = "", run_id: str = "", method: str = "donor",
         arms: str = "", frames: str = "", label: str = ""):
    """Upload a calibrated dataset or run the configured workflow."""
    _scene_name(scene)
    if action == "upload":
        if not dataset:
            raise ValueError("--dataset is required for upload")
        local = require_dataset(Path(dataset))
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
    elif action == "compare":
        if not run_id or not frames:
            raise ValueError("--run-id and --frames are required for compare")
        arm_list = arms.split(",") if arms else [method, f"{method}_control"]
        result = compare.remote(scene, run_id, arm_list, frames.split(","), label or "-".join(arm_list))
    else:
        raise ValueError("Choose --action upload, run, or compare")
    print(json.dumps(result, indent=2))
