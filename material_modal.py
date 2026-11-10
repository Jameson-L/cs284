"""Bounded repeated-material pilot using an EXISTING reconstruction on Modal."""

from pathlib import Path

import modal

MOUNT = Path("/data")
volume = modal.Volume.from_name("gamefield-data", create_if_missing=True)
# modal_app constructs images from local source paths, so import it only on the
# client. The running container already has the selected image and package.
if modal.is_local():
    from modal_app import gpu_image
else:
    gpu_image = None

app = modal.App("gamefield-material-pilot")


@app.function(image=gpu_image, gpu="A10G", cpu=8, memory=32768,
              volumes={str(MOUNT): volume}, timeout=3600, max_containers=1)
def pilot(scene: str, source_run: str, run_id: str, iterations: int, mode: str = "color",
          reference_run: str = ""):
    import json
    import os

    import torch

    # The main image targets L4. A fallback GPU needs its own compiled kernels;
    # sharing the L4 extension cache with an A10G loads incompatible binaries.
    major, minor = torch.cuda.get_device_capability()
    architecture = f"{major}.{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = architecture
    os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/material_extensions/{architecture}"
    print(f"Material pilot GPU: {torch.cuda.get_device_name()} (sm_{major}{minor})", flush=True)

    from gamefield.pipeline import safe_name

    if mode == "color":
        from gamefield.ns.material_refine import run_pilot
    elif mode in ("geometry", "geometry_ablation"):
        from gamefield.ns.surface_refine import run_surface_pilot as run_pilot
    else:
        raise ValueError("Mode must be color, geometry, or geometry_ablation")

    scene, source_run, run_id = map(safe_name, (scene, source_run, run_id))
    volume.reload()
    source = MOUNT / "runs" / scene / source_run
    manifest = json.loads((source / "run.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Source reconstruction must be complete")
    config = Path(manifest["config_path"])
    output = MOUNT / "material_pilots" / scene / run_id
    kwargs = {}
    if mode == "geometry_ablation":
        reference = MOUNT / "material_pilots" / scene / safe_name(reference_run)
        kwargs = {"reference": reference, "arms": ("split_color_control", "split_color_shared")}
    try:
        return run_pilot(config, MOUNT / "scenes" / scene, output, iterations, **kwargs)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(scene: str, source_run: str, run_id: str, iterations: int = 120, mode: str = "color",
         reference_run: str = ""):
    import json

    print(json.dumps(pilot.remote(scene, source_run, run_id, iterations, mode, reference_run), indent=2))
