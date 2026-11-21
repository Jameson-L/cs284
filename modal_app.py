"""Modal execution adapter for calibrated datasets and texture refinement."""

import json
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
def texture_workflow(scene: str, run_id: str, config: dict, texture_output: str = "", evidence_from: str = ""):
    import os
    import torch
    from gamesplat.texture import run_texture

    volume.reload()
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/torch_extensions/{major}.{minor}"
    cfg = config_from_dict(config)
    dataset = MOUNT / "scenes" / safe_name(scene)
    run_dir = MOUNT / "runs" / safe_name(scene) / safe_name(run_id)
    try:
        if texture_output:
            evidence = run_dir / "texture" / safe_name(evidence_from) if evidence_from else None
            report = run_texture(run_dir, cfg, run_dir / "texture" / safe_name(texture_output), evidence_from=evidence)
            return {**{key: report.get(key) for key in ("status", "reason", "output", "elapsed_seconds")},
                    "metrics": report.get("validation", {}).get("summary")}
        return run_workflow(dataset, run_dir, cfg)
    finally:
        volume.commit()


@app.function(image=gpu_image, volumes={str(MOUNT): volume}, gpu="L4", cpu=8, memory=32768,
              timeout=14400, max_containers=1)
def artifact(action: str, scene: str, run_id: str, camera_file: str = "", baseline: bool = False,
             texture_output: str = ""):
    import os
    import torch

    from gamesplat.pipeline import produce_artifact

    volume.reload()
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/torch_extensions/{major}.{minor}"
    run_dir = MOUNT / "runs" / safe_name(scene) / safe_name(run_id)
    try:
        if action == "texture-test":
            from gamesplat.ns.texture_validation import evaluate_texture_validation
            from gamesplat.texture import file_sha256

            report = None
            if texture_output:
                output = run_dir / "texture" / safe_name(texture_output)
                report = json.loads((output / "report.json").read_text())
                if (Path(report["output"]).resolve() != output.resolve()
                        or report["source_manifest_sha256"] != file_sha256(run_dir / "run.json")):
                    raise ValueError("The saved texture result belongs to another source run")
            result = evaluate_texture_validation(run_dir, report, split="test")
            return {"action": action, "views": len(result["filenames"]), "metrics": result["summary"]}
        return produce_artifact(action, run_dir, Path(camera_file) if camera_file else None, baseline=baseline)
    finally:
        volume.commit()


@app.function(image=gpu_image, volumes={str(MOUNT): volume}, cpu=8, memory=16384, timeout=1200)
def texture_diagnose(scene: str, run_id: str, evidence_from: str, name: str):
    import numpy as np

    from gamesplat.io import write_json
    from gamesplat.texture_diagnostic import diagnose_donors

    volume.reload()
    run_dir = MOUNT / "runs" / safe_name(scene) / safe_name(run_id)
    source = run_dir / "texture" / safe_name(evidence_from)
    report = json.loads((source / "report.json").read_text())
    evidence = Path(report["attempt"].get("evidence_from", str(source))) / "periodic"
    with np.load(evidence / "observations" / "observations.npz") as archive:
        observations = {key: archive[key] for key in ("images", "renders", "visible", "world",
                                                       "intrinsics", "poses", "base_support")}
    old = json.loads((evidence / "candidates.json").read_text())
    result = diagnose_donors(observations, report["configuration"]["detail_donor_ratio"], old_candidates=old)
    output = run_dir / "diagnostics" / f"{safe_name(name)}.json"
    output.parent.mkdir(exist_ok=True)
    write_json(output, result)
    volume.commit()
    return {"output": str(output), "candidates": len(result["candidates"])}


@app.local_entrypoint()
def main(action: str, scene: str = "scene", run_id: str = "texture", config: str = "configs/default.yaml",
         dataset: str = "", camera_path: str = "", baseline: bool = False, texture_output: str = "",
         evidence_from: str = "", gpu: str = ""):
    """Actions: upload, run, texture, texture-diagnose, evaluate, texture-test, render, export."""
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
    elif action in {"run", "texture"}:
        cfg = load_config(Path(config))
        output = safe_name(texture_output or cfg.texture.method) if action == "texture" else ""
        function = texture_workflow.with_options(gpu=gpu) if gpu else texture_workflow
        result = {"function_call_id": function.spawn(scene, run_id, cfg.to_dict(), output, evidence_from).object_id,
                  "scene": scene, "run_id": run_id, "status": "submitted"}
    elif action == "texture-diagnose":
        diagnostic_name = safe_name(texture_output or (evidence_from+"-donor-headroom"))
        call = texture_diagnose.spawn(scene, run_id, safe_name(evidence_from), diagnostic_name)
        result = {"function_call_id": call.object_id, "scene": scene, "run_id": run_id, "status": "submitted"}
    elif action in {"evaluate", "texture-test", "render", "export"}:
        remote_camera = ""
        if camera_path:
            if action != "render":
                raise ValueError("--camera-path is only valid for render")
            remote_camera = f"/uploads/{safe_name(run_id)}-camera.json"
            with volume.batch_upload() as batch:
                batch.put_file(Path(camera_path), remote_camera)
        function = artifact.with_options(gpu=gpu) if gpu else artifact
        call = function.spawn(action, scene, run_id, str(MOUNT) + remote_camera, baseline, texture_output)
        result = {"function_call_id": call.object_id, "scene": scene, "run_id": run_id, "status": "submitted"}
    else:
        raise ValueError("Unknown action; use upload/run/texture/texture-diagnose/evaluate/texture-test/render/export")
    print(json.dumps(result, indent=2))
