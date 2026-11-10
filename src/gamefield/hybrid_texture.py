"""Training-only routing between unchanged, appearance and geometry proposals."""

import numpy as np


def choose_patch_route(scores, texture_ok=True, alignment_ok=True):
    """Require useful fit gains and protect neighboring pixels independently.

    Scores are pooled RGB MSE over the same receiving training pixels. They are
    an admissibility heuristic, not evidence of held-out reconstruction quality.
    """
    if not texture_ok or not alignment_ok:
        return "unchanged"
    baseline = scores["unchanged"]
    route, best = "unchanged", baseline
    context_limit = baseline["context_mse"]*1.02+1e-6
    for name, improvement in (("color_only", .02), ("geometry_and_color", .05)):
        candidate = scores.get(name)
        if candidate is None or candidate["views"] < 3:
            continue
        if not np.isfinite([candidate["mse"], candidate["context_mse"]]).all():
            continue
        if candidate["context_mse"] > context_limit:
            continue
        if "scale_mse" in baseline and candidate.get("scale_mse", np.inf) > baseline["scale_mse"]*1.25+1e-6:
            continue
        if "fine_alpha" in baseline and candidate.get("fine_alpha", 0) < baseline["fine_alpha"]-.01:
            continue
        if candidate["mse"] < best["mse"]*(1-improvement):
            route, best = name, candidate
    return route


def retained_indices(original_means, original_scales, proposal_means, proposal_scales):
    """Recover an ordered retained subsequence; appearance values may differ."""
    indices, cursor = [], 0
    for mean, scale in zip(proposal_means, proposal_scales):
        while cursor < len(original_means):
            same = np.array_equal(mean, original_means[cursor]) and np.array_equal(scale, original_scales[cursor])
            cursor += 1
            if same:
                indices.append(cursor-1)
                break
        else:
            raise ValueError("Geometry proposal does not retain the original ordered Gaussian basis")
    return np.asarray(indices, np.int64)


def compose_hybrid(original, appearance_dc, proposal, owners, routes, layout):
    """Copy geometry only for accepted charts; all other receivers keep it exact."""
    n = len(original["means"])
    remove = np.zeros(n, bool)
    base = {k: v.copy() for k, v in original.items()}
    appended = {k: [] for k in original}
    for chart, route in enumerate(routes):
        if route == "color_only":
            ids = owners == chart
            base["features_dc"][ids] = appearance_dc[ids]
        elif route == "geometry_and_color":
            if chart not in layout:
                raise ValueError("A rejected geometry chart cannot be selected")
            row = layout[chart]
            ids = np.asarray(row["removed"], np.int64)
            if remove[ids].any():
                raise ValueError("Overlapping geometry replacements require a joint fit")
            remove[ids] = True
            for key, arrays in appended.items():
                arrays.append(proposal[key][row["children"]])
        elif route != "unchanged":
            raise ValueError("Unknown patch route")
    return {k: np.concatenate([v[~remove]]+appended[k], axis=0) for k, v in base.items()}
