"""Repeated-texture experiments with a persistent $20 session spending guard.

At most $17 of conservative worker charges can be committed. $3 is withheld
for image builds, client/startup overhead and egress. An interrupted worker keeps
its full reservation. The ledger is never reset by a new run or new invocation.
"""

from pathlib import Path

import modal

if modal.is_local():
    from modal_app import gpu_image
else:
    gpu_image = None

app = modal.App("gamefield-texture-prior")
volume = modal.Volume.from_name("gamefield-data", create_if_missing=True)
budget = modal.Dict.from_name("gamefield-texture-prior-20usd-20261110-1412", create_if_missing=True)
WORKER_CAP = 17.0
RESERVATION = 1.50
UPPER_RATE = 0.000625  # $2.25/h, above A10 + bounded CPU/RAM list rates.


@app.function(image=gpu_image, gpu="A10G", cpu=(4, 8), memory=(16384, 32768),
              volumes={"/data": volume}, timeout=1800, startup_timeout=180,
              max_containers=1, scaledown_window=5, retries=0)
def worker(action: str, run_id: str, options: dict):
    import json
    import os
    import time

    started = time.monotonic()
    state = budget.get("state")
    if state is None or state["committed"] + RESERVATION > WORKER_CAP:
        raise RuntimeError("$20 budget guard: insufficient reserved credit for another worker")
    if run_id in state["runs"]:
        raise ValueError("A budgeted run ID cannot be reused")
    state["committed"] += RESERVATION
    state["runs"][run_id] = {"reservation": RESERVATION, "status": "running", "action": action}
    budget["state"] = state
    output = Path("/data/texture_prior") / run_id
    status = "failed"
    try:
        import torch

        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        os.environ["TORCH_EXTENSIONS_DIR"] = f"/data/cache/material_extensions/{major}.{minor}"
        volume.reload()
        if action == "audit":
            from gamefield.ns.texture_prior import audit_observations

            result = audit_observations(output, **options)
        elif action == "discover":
            from gamefield.ns.surface_refine import run_surface_pilot
            from gamefield.ns.texture_prior import SCENE, SOURCE_RUN

            scene = options.pop("scene", SCENE)
            source_run = options.pop("source_run", SOURCE_RUN)
            manifest = json.loads((Path("/data/runs")/scene/source_run/"run.json").read_text())
            result = run_surface_pilot(Path(manifest["config_path"]), Path("/data/scenes")/scene,
                                       output, discovery_only=True, **options)
        elif action == "quad_discover":
            from gamefield.ns.quad_prior import discover_quad_instances

            result = discover_quad_instances(output, **options)
        elif action == "plane_discover":
            from gamefield.ns.plane_prior import discover_planar_repeats

            result = discover_planar_repeats(output, **options)
        elif action == "refine":
            from gamefield.ns.texture_prior import refine_prior

            result = refine_prior(output, **options)
        elif action == "evaluate_native":
            from gamefield.ns.native_prior_eval import evaluate_native

            result = evaluate_native(output, **options)
        elif action == "signal":
            from gamefield.ns.native_prior_eval import test_texture_signal

            result = test_texture_signal(output, **options)
        elif action == "hybrid":
            from gamefield.ns.hybrid_prior import select_hybrid

            result = select_hybrid(output, **options)
        elif action == "geometry":
            from gamefield.ns.texture_geometry import evaluate_pose_warps

            result = evaluate_pose_warps(output, **options)
        elif action == "ownership":
            from gamefield.ns.texture_ownership import audit_primitive_ownership

            result = audit_primitive_ownership(output, **options)
        elif action == "scene_geometry":
            from gamefield.ns.texture_ownership import diagnose_scene_geometry

            result = diagnose_scene_geometry(output, **options)
        elif action == "shared_template":
            from gamefield.ns.shared_template import run_shared_template

            result = run_shared_template(output, **options)
        elif action == "final_template_test":
            from gamefield.ns.shared_template import evaluate_frozen_templates

            result = evaluate_frozen_templates(output, **options)
        elif action == "pipeline_texture":
            # Test the public pipeline through the unchanged session budget.
            # A read-only checkpoint reference keeps production artifacts intact.
            import shutil

            from gamefield.config import config_from_dict
            from gamefield.pipeline import artifact_command, produce_artifact
            from gamefield.texture import run_texture

            source = Path(options["source_run_dir"])
            reference = output/"source-reference"
            reference.mkdir(parents=True)
            shutil.copyfile(source/"run.json", reference/"run.json")
            cfg = config_from_dict({"texture": options["texture"]})
            result = run_texture(reference, cfg, output/"result")
            result["export_check"] = produce_artifact("export", reference)
            result["render_command"] = artifact_command("render", reference)
            result["evaluation_command"] = artifact_command("evaluate", reference)
            if options.get("native_validation") and result["status"] == "complete":
                from gamefield.ns.native_prior_eval import evaluate_native

                result["native_validation"] = evaluate_native(output/"native-validation", experiment=run_id,
                    experiment_path=result["fit_path"], use_ply=True, evaluation_split="val")
            from gamefield.io import write_json

            result = {key: result[key] for key in (
                "status", "method", "methods", "output", "reload_max_rgb_error", "export_check",
                "render_command", "evaluation_command", "native_validation") if key in result}
            write_json(output/"integration.json", result)
        else:
            raise ValueError("Unknown experiment action")
        status = "complete"
        return result
    finally:
        seconds = time.monotonic() - started
        # Includes 240 seconds of extra overhead allowance per invocation.
        charge = min(RESERVATION, UPPER_RATE*seconds + 0.15)
        state = budget["state"]
        state["committed"] += charge - RESERVATION
        state["runs"][run_id].update(status=status, seconds=seconds, upper_charge=charge)
        budget["state"] = state
        output.mkdir(parents=True, exist_ok=True)
        (output/"budget.json").write_text(json.dumps(state, indent=2)+"\n")
        volume.commit()


@app.local_entrypoint()
def main(action: str = "audit", run_id: str = "observation-audit-v1", options_json: str = "{}"):
    import json

    from gamefield.pipeline import safe_name

    safe_name(run_id)
    if action not in ("audit", "discover", "quad_discover", "plane_discover", "refine", "evaluate_native", "signal", "hybrid", "geometry", "ownership", "scene_geometry", "shared_template", "final_template_test", "pipeline_texture", "budget"):
        raise ValueError("Unknown budgeted action")
    state = budget.get("state")
    if state is None:
        state = {"user_cap": 20.0, "worker_cap": WORKER_CAP, "overhead_margin": 3.0,
                 "started_utc": "2026-11-10 14:12:00", "committed": 0.0, "runs": {}}
        budget["state"] = state
    if action == "budget":
        print(json.dumps(state, indent=2))
        return
    if state["committed"] + RESERVATION > WORKER_CAP:
        raise RuntimeError("Budget guard refuses a new GPU invocation")
    if run_id in state["runs"]:
        raise ValueError("Run ID already exists in persistent budget ledger")
    print(json.dumps(worker.remote(action, run_id, json.loads(options_json)), indent=2))
