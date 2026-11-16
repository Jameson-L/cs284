"""Read the standard binary float Gaussian PLYs exported by this pipeline."""

from pathlib import Path
from collections import OrderedDict

import numpy as np


def export_gaussian_ply(model, path, filter_opacity=True):
    """Write Nerfstudio Gaussian parameters as a standard Gaussian-splat PLY."""
    import torch

    from nerfstudio.scripts.exporter import ExportGaussianSplat

    arrays = OrderedDict()
    with torch.no_grad():
        positions = model.means.cpu().numpy()
        count = len(positions)
        for index, name in enumerate(("x", "y", "z")):
            arrays[name] = positions[:, index]
        for name in ("nx", "ny", "nz"):
            arrays[name] = np.zeros(count, np.float32)
        dc = model.shs_0.cpu().numpy()
        for index in range(3):
            arrays[f"f_dc_{index}"] = dc[:, index]
        rest = model.shs_rest.transpose(1, 2).contiguous().cpu().numpy().reshape(count, -1)
        for index in range(rest.shape[1]):
            arrays[f"f_rest_{index}"] = rest[:, index]
        arrays["opacity"] = model.opacities.detach().cpu().numpy().reshape(count)
        for prefix, data in (("scale", model.scales), ("rot", model.quats)):
            values = data.detach().cpu().numpy()
            for index in range(values.shape[1]):
                arrays[f"{prefix}_{index}"] = values[:, index]
        keep = arrays["opacity"] > -5.5373 if filter_opacity else np.ones(count, bool)
        for values in arrays.values():
            keep &= np.isfinite(values)
        ExportGaussianSplat.write_ply(str(path), int(keep.sum()),
                                      OrderedDict((key, value[keep]) for key, value in arrays.items()))


def read_gaussian_ply(path):
    with Path(path).open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("Not a PLY file")
        names, count, binary = [], None, False
        for _ in range(256):
            line = stream.readline().decode("ascii").strip()
            if line == "format binary_little_endian 1.0":
                binary = True
            elif line.startswith("element vertex "):
                count = int(line.split()[-1])
            elif line.startswith("element "):
                raise ValueError("Only Gaussian vertex PLYs are supported")
            elif line.startswith("property "):
                fields = line.split()
                if len(fields) != 3 or fields[1] not in ("float", "float32"):
                    raise ValueError("Gaussian properties must be scalar float32")
                names.append(fields[2])
            elif line == "end_header":
                break
        else:
            raise ValueError("Missing or oversized PLY header")
        if not binary or count is None or len(set(names)) != len(names):
            raise ValueError("Invalid binary Gaussian PLY header")
        values = np.frombuffer(stream.read(), dtype="<f4")
    if values.size != count*len(names):
        raise ValueError("Gaussian PLY body does not match its declared shape")
    values = values.reshape(count, len(names))
    columns = {name: values[:, i] for i, name in enumerate(names)}

    def fields(prefix, length):
        try:
            return np.stack([columns[f"{prefix}_{i}"] for i in range(length)], -1).copy()
        except KeyError as error:
            raise ValueError("Missing standard Gaussian property") from error

    rest = sum(name.startswith("f_rest_") for name in names)
    if rest % 3:
        raise ValueError("Invalid spherical-harmonic property count")
    try:
        result = {"means": np.stack([columns[k] for k in ("x", "y", "z")], -1).copy(),
                  "features_dc": fields("f_dc", 3),
                  "features_rest": fields("f_rest", rest).reshape(count, 3, rest//3).transpose(0, 2, 1).copy()
                                   if rest else np.zeros((count, 0, 3), np.float32),
                  "opacities": columns["opacity"][:, None].copy(),
                  "scales": fields("scale", 3), "quats": fields("rot", 4)}
    except KeyError as error:
        raise ValueError("Missing standard Gaussian property") from error
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite Gaussian PLY parameter")
    return result
