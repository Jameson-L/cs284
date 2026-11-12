"""Modal adapter. Importing this file does not authenticate or launch any jobs.

Run `modal run modal_app.py --help` for the local entry point. All persistent data
lives in the gamefield-data Volume. Keep a unique scene/run-id for each experiment.
"""

import json
from pathlib import Path

import modal

from gamefield.config import config_from_dict, load_config
from gamefield.pipeline import safe_name

ROOT = Path(__file__).resolve().parent
MOUNT = Path("/data")
app = modal.App("gamefield")
volume = modal.Volume.from_name("gamefield-data", create_if_missing=True)


def reload_volume_if_possible():
    """Refresh a Volume unless this warm container still owns open stage files."""
    try:
        volume.reload()
    except RuntimeError as exc:
        # Modal forbids reload while a reused container retains (for example)
        # torch/checkpoint file handles from the preceding GPU stage. Its
        # mounted view already includes that container's own committed writes.
        if "open files preventing the operation" not in str(exc):
            raise

cpu_image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install("colmap", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "numpy==1.26.4", "opencv-python-headless==4.10.0.84", "Pillow==11.1.0", "PyYAML==6.0.2"
    )
    .env({"QT_QPA_PLATFORM": "offscreen", "OMP_NUM_THREADS": "8"})
    .add_local_dir(ROOT / "src", "/opt/gamefield/src", copy=True,
                   ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_file(ROOT / "pyproject.toml", "/opt/gamefield/pyproject.toml", copy=True)
    .run_commands("python -m pip install --no-deps /opt/gamefield")
)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install(
        "git",
        "ffmpeg",
        "build-essential",
        "clang",
        "libgl1",
        "libglib2.0-0",
        "libegl1",
        "libopengl0",
    )
    .pip_install("pip<25", "setuptools<75", "wheel", "ninja")
    .run_commands(
        "python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install_from_requirements(str(ROOT / "requirements-gpu.txt"))
    .env(
        {
            "TORCH_CUDA_ARCH_LIST": "8.9",
            "MAX_JOBS": "4",
            "QT_QPA_PLATFORM": "offscreen",
            "TORCH_EXTENSIONS_DIR": "/data/cache/torch_extensions",
            "TORCH_HOME": "/data/cache/torch",
        }
    )
    .add_local_dir(ROOT / "src", "/opt/gamefield/src", copy=True,
                   ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_file(ROOT / "pyproject.toml", "/opt/gamefield/pyproject.toml", copy=True)
    .run_commands(
        "python -m pip install --no-deps /opt/gamefield",
        "python -m pip check",
        "ns-train splatfacto --help > /tmp/gamefield-method-help.txt",
    )
)


@app.function(
    image=cpu_image,
    volumes={str(MOUNT): volume},
    cpu=8,
    memory=32768,
    timeout=7200,
    max_containers=1,
)
def cpu_stage(
    action: str,
    scene: str,
    config: dict,
    upload_id: str = "",
    manual_name: str = "",
):
    from gamefield.colmap import reconstruct, reconstruct_refined
    from gamefield.pipeline import prepare

    reload_volume_if_possible()
    cfg = config_from_dict(config)
    dataset = MOUNT / "scenes" / safe_name(scene)
    try:
        if action == "prepare":
            inputs = MOUNT / "uploads" / safe_name(upload_id)
            spec = json.loads((inputs / "input.json").read_text())
            result = prepare(
                inputs / spec["video"],
                dataset,
                cfg,
                inputs / manual_name if manual_name else None,
            )
        elif action == "reconstruct":
            result = reconstruct(dataset, cfg)
        elif action == "reconstruct_refined":
            result = reconstruct_refined(dataset, cfg)
        else:
            raise ValueError(f"Unknown CPU action: {action}")
        return result
    finally:
        volume.commit()


@app.function(
    image=gpu_image,
    volumes={str(MOUNT): volume},
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=14400,
    max_containers=1,
)
def gpu_stage(action: str, scene: str, run_id: str, config: dict, camera_file: str = "", baseline: bool = False):
    import os

    import torch

    from gamefield.pipeline import produce_artifact, refine_hud, run_texture, train

    reload_volume_if_possible()
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/torch_extensions/{major}.{minor}"
    cfg = config_from_dict(config)
    dataset = MOUNT / "scenes" / safe_name(scene)
    run_dir = MOUNT / "runs" / safe_name(scene) / safe_name(run_id)
    try:
        if action == "train":
            return train(dataset, run_dir, cfg)
        if action == "hud_refine":
            return refine_hud(dataset, run_dir.with_name(run_dir.name + "-preliminary"), cfg)
        if action == "texture":
            return run_texture(run_dir, cfg)
        if action == "smoke":
            import subprocess

            import gsplat
            import torch

            assert torch.cuda.is_available(), "No CUDA device"
            # Compile and execute the real rasterizer before spending time on SfM/training.
            from gsplat.rendering import rasterization

            rgb, _, _ = rasterization(
                means=torch.tensor([[0.0, 0.0, 3.0]], device="cuda"),
                quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"),
                scales=torch.full((1, 3), 0.1, device="cuda"),
                opacities=torch.ones(1, device="cuda"),
                colors=torch.tensor([[1.0, 0.0, 0.0]], device="cuda"),
                viewmats=torch.eye(4, device="cuda")[None],
                Ks=torch.tensor(
                    [[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]], device="cuda"
                ),
                width=32,
                height=32,
            )
            assert torch.isfinite(rgb).all() and rgb.max() > 0
            subprocess.run(
                ["ns-train", "splatfacto", "--help"], check=True, stdout=subprocess.DEVNULL
            )
            return {
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(),
                "gsplat": gsplat.__version__,
                "rasterizer": "passed",
            }
        return produce_artifact(action, run_dir, Path(camera_file) if camera_file else None, baseline=baseline)
    finally:
        volume.commit()


@app.function(
    image=cpu_image,
    volumes={str(MOUNT): volume},
    cpu=1,
    memory=1024,
    timeout=43200,
    max_containers=1,
)
def full_workflow(
    scene: str,
    run_id: str,
    config: dict,
    upload_id: str,
    manual_name: str = "",
    camera_file: str = "",
):
    """Sequence remote stages; a raised error prevents all subsequent stages."""
    from gamefield.io import write_json
    from gamefield.pipeline import execute_workflow

    safe_name(scene)
    safe_name(run_id)
    cfg = config_from_dict(config)
    volume.reload()
    scene_dir = MOUNT / "scenes" / scene
    run_dir = MOUNT / "runs" / scene / run_id
    manifest_path = MOUNT / "workflows" / scene / f"{run_id}.json"
    completed_stages = []
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if (
            previous.get("status") != "running"
            or previous.get("scene") != scene
            or previous.get("run_id") != run_id
        ):
            raise FileExistsError(f"Workflow output already exists: {manifest_path}")
        completed_stages = previous.get("completed_stages", [])
        if not isinstance(completed_stages, list) or not all(isinstance(name, str) for name in completed_stages):
            raise ValueError("Workflow manifest has invalid completed-stage state")
    elif scene_dir.exists() or run_dir.exists():
        existing = scene_dir if scene_dir.exists() else run_dir
        raise FileExistsError(f"Workflow output already exists: {existing}")
    if (
        cfg.train.disagreement_refinement
        and run_dir.with_name(run_id + "-preliminary").exists()
        and "hud_refine" not in completed_stages
    ):
        raise FileExistsError("Preliminary run already exists; use a new run ID")

    def save(state):
        # Fetch commits from the last child before updating our workflow record.
        volume.reload()
        write_json(manifest_path, {**state, "scene": scene, "run_id": run_id})
        volume.commit()

    stages = [
        ("prepare", lambda: cpu_stage.remote("prepare", scene, config, upload_id, manual_name)),
        ("reconstruct", lambda: cpu_stage.remote("reconstruct", scene, config)),
    ]
    if cfg.train.disagreement_refinement:
        stages.extend(
            [
                ("hud_refine", lambda: gpu_stage.remote("hud_refine", scene, run_id, config)),
                ("reconstruct_refined", lambda: cpu_stage.remote("reconstruct_refined", scene, config)),
            ]
        )
    stages.append(("train", lambda: gpu_stage.remote("train", scene, run_id, config)))
    if cfg.texture.enabled:
        stages.append(("texture", lambda: gpu_stage.remote("texture", scene, run_id, config)))
    stages.extend(
        [
            ("export", lambda: gpu_stage.remote("export", scene, run_id, config)),
            ("render", lambda: gpu_stage.remote("render", scene, run_id, config, camera_file)),
        ]
    )
    result = execute_workflow(stages, save, completed_stages)
    return {**result, "scene": scene, "run_id": run_id, "manifest": str(manifest_path)}


@app.local_entrypoint()
def main(
    action: str,
    scene: str = "demo",
    run_id: str = "splatfacto-v1",
    config: str = "configs/default.yaml",
    video: str = "",
    dataset: str = "",
    manual: str = "",
    camera_path: str = "",
    method: str = "",
    iterations: int = 0,
    baseline: bool = False,
):
    """Actions: run, prepare, upload, reconstruct, reconstruct_refined, hud_refine, train, texture, evaluate, render, export, smoke.

    prepare uploads a video and prepares frames/masks on CPU. upload instead sends
    an already prepared local dataset. GPU training and artifacts are separate jobs.
    """
    import io
    import uuid

    safe_name(scene)
    safe_name(run_id)
    cfg = load_config(Path(config))
    if method:
        cfg.train.method = method
    if iterations:
        cfg.train.iterations = iterations
    cfg.validate()
    if baseline and action not in {"evaluate", "render", "export"}:
        raise ValueError("--baseline is only valid for evaluate, render or export")
    if action == "upload":
        local = Path(dataset)
        if not dataset or not (local / "mask_report.json").is_file():
            raise ValueError("--dataset must be a prepared local dataset")
        # Do not force overwrite: changing masks under an existing run invalidates experiments.
        with volume.batch_upload(force=False) as batch:
            batch.put_directory(local, f"/scenes/{scene}")
        result = {"uploaded": f"/scenes/{scene}"}
    elif action in {"prepare", "run"}:
        source = Path(video)
        if not video or not source.is_file():
            raise ValueError(f"{action} requires --video PATH")
        if action == "run" and camera_path and not Path(camera_path).is_file():
            raise FileNotFoundError(f"Camera path not found: {camera_path}")
        if camera_path and action != "run":
            raise ValueError("--camera-path is only valid for run or render")
        upload_id = uuid.uuid4().hex
        remote = f"/uploads/{upload_id}"
        suffix = source.suffix.lower()
        video_name = "capture" + suffix
        with volume.batch_upload(force=False) as batch:
            batch.put_file(source, f"{remote}/{video_name}")
            batch.put_file(
                io.BytesIO(json.dumps({"video": video_name}).encode()), f"{remote}/input.json"
            )
            if manual:
                batch.put_file(Path(manual), f"{remote}/manual.json")
            if camera_path:
                batch.put_file(Path(camera_path), f"{remote}/camera.json")
        if action == "prepare":
            result = cpu_stage.remote("prepare", scene, cfg.to_dict(), upload_id,
                                      "manual.json" if manual else "")
        else:
            camera_file = str(MOUNT / "uploads" / upload_id / "camera.json") if camera_path else ""
            call = full_workflow.spawn(scene, run_id, cfg.to_dict(), upload_id,
                                       "manual.json" if manual else "", camera_file)
            result = {"function_call_id": call.object_id, "scene": scene, "run_id": run_id,
                      "action": action, "status": "submitted",
                      "manifest": f"/workflows/{scene}/{run_id}.json"}
    elif action in {"reconstruct", "reconstruct_refined"}:
        # Like GPU training, this can outlive the local CLI.  A spawned call is
        # necessary when launching through `modal run --detach`.
        call = cpu_stage.spawn(action, scene, cfg.to_dict())
        result = {"function_call_id": call.object_id, "scene": scene, "status": "submitted"}
    elif action in {"hud_refine", "train", "texture", "evaluate", "render", "export", "smoke"}:
        remote_camera = ""
        if camera_path:
            if action != "render":
                raise ValueError("--camera-path is only valid for render")
            remote_camera = f"/uploads/{uuid.uuid4().hex}/camera.json"
            with volume.batch_upload() as batch:
                batch.put_file(Path(camera_path), remote_camera)
        arguments = (
            action,
            scene,
            run_id,
            cfg.to_dict(),
            str(MOUNT) + remote_camera if remote_camera else "",
            baseline,
        )
        # GPU training and artifact generation can outlive the local CLI. Spawn
        # them so detaching does not cancel a queued request.
        if action in {"hud_refine", "train", "texture", "evaluate", "render", "export"}:
            call = gpu_stage.spawn(*arguments)
            result = {
                "function_call_id": call.object_id,
                "run_id": run_id,
                "action": action,
                "status": "submitted",
            }
        else:
            result = gpu_stage.remote(*arguments)
    else:
        raise ValueError(
            "Unknown action; use run/prepare/upload/reconstruct/reconstruct_refined/hud_refine/train/texture/evaluate/render/export/smoke"
        )
    print(json.dumps(result, indent=2))
