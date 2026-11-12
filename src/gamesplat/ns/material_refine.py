"""Small automatic repeated-texture refinement pilot; exports ordinary PLYs.

No material IDs, UV atlas, or shader are needed by the exported model. This
pilot transfers only verified, better-resolved patch observations into ordinary
Gaussian DC coefficients. It does not claim full material reconstruction.
"""

import json
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

from gamesplat.io import save_image, write_json
from gamesplat.metrics import image_metrics, masked_mean
from gamesplat.material_losses import repeat_transfer_loss, transfer_samples
from gamesplat.materials import RepeatConfig, discover_repeats


def export_ply(model, path, filter_opacity=True):
    from nerfstudio.scripts.exporter import ExportGaussianSplat

    arrays = OrderedDict()
    with torch.no_grad():
        positions = model.means.cpu().numpy()
        n = len(positions)
        for j, name in enumerate(("x", "y", "z")):
            arrays[name] = positions[:, j]
        for name in ("nx", "ny", "nz"):
            arrays[name] = np.zeros(n, np.float32)
        dc = model.shs_0.cpu().numpy()
        for j in range(3):
            arrays[f"f_dc_{j}"] = dc[:, j]
        rest = model.shs_rest.transpose(1, 2).contiguous().cpu().numpy().reshape(n, -1)
        for j in range(rest.shape[1]):
            arrays[f"f_rest_{j}"] = rest[:, j]
        arrays["opacity"] = model.opacities.detach().cpu().numpy().reshape(n)
        for prefix, data in (("scale", model.scales), ("rot", model.quats)):
            values = data.detach().cpu().numpy()
            for j in range(values.shape[1]):
                arrays[f"{prefix}_{j}"] = values[:, j]
        keep = arrays["opacity"] > -5.5373 if filter_opacity else np.ones(n, bool)
        for value in arrays.values():
            keep &= np.isfinite(value)
        arrays = OrderedDict((key, value[keep]) for key, value in arrays.items())
        ExportGaussianSplat.write_ply(str(path), int(keep.sum()), arrays)


def run_pilot(config_path, dataset, output, iterations=120, discovery_frames=8,
              repeat_weight=0.25, learning_rate=0.001):
    from nerfstudio.utils.eval_utils import eval_setup

    config_path, dataset, output = map(Path, (config_path, dataset, output))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite pilot: {output}")
    if not 1 <= iterations <= 1000:
        raise ValueError("Pilot iterations must be between 1 and 1000")
    output.mkdir(parents=True)
    started = time.monotonic()

    def update(config):
        config.pipeline.datamanager.data = dataset
        config.pipeline.datamanager.dataparser.data = dataset
        config.load_dir = config_path.parent / "nerfstudio_models"
        return config

    _, pipeline, _, _ = eval_setup(config_path, test_mode="val", update_config_callback=update)
    manager, model = pipeline.datamanager, pipeline.model
    model.eval()  # Keeps refinement callbacks disabled; autograd remains enabled.
    model.step = 30000
    cached_train = manager.cached_train
    cached_eval = manager.cached_eval
    device = model.device
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.features_dc.requires_grad_(True)
    initial = model.features_dc.detach().clone()
    optimizer = torch.optim.Adam([model.features_dc], lr=learning_rate)

    def camera_at(index, train=True, scale=1):
        cameras = manager.train_dataset.cameras if train else manager.eval_dataset.cameras
        camera = cameras[index:index + 1].to(device)
        if train and model.camera_optimizer.config.mode != "off":
            camera.metadata = {"cam_idx": torch.tensor([index], device=device)}
            camera.camera_to_worlds = model.camera_optimizer.apply_to_camera(camera).detach()
        if scale != 1:
            camera.rescale_output_resolution(scale)
        return camera

    def batch_at(index, train=True):
        batch = (cached_train if train else cached_eval)[index]
        image = batch["image"].to(device)
        image = image.float() / 255 if image.dtype == torch.uint8 else image.float()
        mask = batch.get("mask")
        mask = torch.ones_like(image[..., :1]) if mask is None else mask.to(device).float()
        if mask.ndim == 2:
            mask = mask[..., None]
        return image, mask

    records, training = [], []
    indices = np.unique(np.linspace(0, len(cached_train) - 1,
                                   min(discovery_frames, len(cached_train))).astype(int))
    cfg = RepeatConfig(max_pairs=16, max_proposals=800)
    for index in indices:
        target, valid = batch_at(int(index))
        image = cv2.cvtColor((target.detach().cpu().numpy() * 255).astype(np.uint8),
                             cv2.COLOR_RGB2BGR)
        mask = (valid[..., 0].cpu().numpy() > 0).astype(np.uint8) * 255
        pairs, stats = discover_repeats(image, mask, cfg)
        samples = transfer_samples(target, pairs, valid)
        records.append({"train_index": int(index), "statistics": stats,
                        "transfer_pairs": len(samples), "pairs": pairs})
        if samples:
            training.append((int(index), samples))
        print(f"Material discovery view {index}: {len(pairs)} repeats, "
              f"{len(samples)} with a better-resolved donor", flush=True)
    write_json(output / "matches.json", records)
    if not training:
        raise ValueError("No verified repeats with a resolution advantage; no refinement performed")

    eval_indices = np.unique(np.linspace(0, len(cached_eval) - 1,
                                        min(8, len(cached_eval))).astype(int))

    def evaluate(label):
        metrics, renders = [], []
        with torch.no_grad():
            for index in eval_indices:
                target, valid = batch_at(int(index), False)
                rgb = model.get_outputs(camera_at(int(index), False))["rgb"]
                row = {k: float(v) for k, v in image_metrics(rgb, target, valid).items()}
                row["eval_index"] = int(index)
                metrics.append(row)
                renders.append(rgb.cpu())
                if len(renders) <= 3:
                    save_image(output / f"{label}-{int(index):03d}.png",
                               cv2.cvtColor((rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8),
                                            cv2.COLOR_RGB2BGR))
        return metrics, renders

    baseline_metrics, baseline_renders = evaluate("baseline")
    export_ply(model, output / "baseline.ply")
    weights = initial.clone()
    results = {}
    # Identical update schedule and number of renders for the no-sharing control.
    for label, weight in (("control", 0.0), ("shared", repeat_weight)):
        with torch.no_grad():
            model.features_dc.copy_(weights)
        optimizer = torch.optim.Adam([model.features_dc], lr=learning_rate)
        losses = []
        for step in range(iterations):
            index, samples = training[step % len(training)]
            target, valid = batch_at(index)
            optimizer.zero_grad(set_to_none=True)
            native = model.get_outputs(camera_at(index))["rgb"]
            photometric = masked_mean((native - target).abs(), valid)
            enlarged = model.get_outputs(camera_at(index, scale=2))["rgb"]
            repetition = repeat_transfer_loss(enlarged, samples)
            anchor = (model.features_dc - initial).square().mean()
            loss = photometric + weight * repetition + 0.01 * anchor
            loss.backward()
            optimizer.step()
            losses.append({"step": step, "image_l1": float(photometric.detach()),
                           "repeat_l1": float(repetition.detach())})
            if step % 20 == 0:
                print(f"{label} step {step}: {losses[-1]}", flush=True)
        metrics, renders = evaluate(label)
        export_ply(model, output / f"{label}.ply")
        results[label] = {"metrics": metrics, "loss_trace": losses}
        for j, (before, after) in enumerate(zip(baseline_renders[:3], renders[:3])):
            comparison = torch.cat([before, after], dim=1).clamp(0, 1).numpy()
            save_image(output / f"{label}-comparison-{j}.png",
                       cv2.cvtColor((comparison * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    report = {
        "source_config": str(config_path), "dataset": str(dataset),
        "iterations_per_arm": iterations, "repeat_weight": repeat_weight,
        "gaussian_count": int(model.num_points), "discovery": records,
        "baseline_metrics": baseline_metrics, "results": results,
        "elapsed_seconds": time.monotonic() - started,
        "scope": "automatic same-frame repeated-patch appearance refinement; fixed geometry",
        "caveats": ["No cross-view material identity verification or global texture atlas.",
                    "Only DC colors are refined; limited by existing Gaussian footprints.",
                    "Pilot metrics cover up to eight validation views, not a final test benchmark."],
    }
    write_json(output / "pilot_report.json", report)
    return {"output": str(output), "gaussians": report["gaussian_count"],
            "elapsed_seconds": report["elapsed_seconds"],
            "metrics": {label: float(np.mean([m["masked_psnr"] for m in rows]))
                        for label, rows in [("baseline", baseline_metrics)]
                        + [(name, result["metrics"]) for name, result in results.items()]}}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=120)
    args = parser.parse_args()
    print(json.dumps(run_pilot(args.config, args.dataset, args.output, args.iterations), indent=2))
