"""Refine a weak overlay of registered donor footprints on the receiver."""

import numpy as np
import torch

from gamesplat.ns.projected_texture import ReceiverColors


class ResidualLayout(ReceiverColors):
    def __init__(self, original, additions):
        base_count = len(original["means"])
        extra_count = len(additions["means"])
        values = {key: torch.cat((value, additions[key])) for key, value in original.items()}
        super().__init__(values, list(range(base_count, base_count+extra_count)))
        self.base_count = base_count
        self.opacity = torch.nn.Parameter(additions["opacities"].new_full((extra_count, 1), -4.6))

    def __getitem__(self, name):
        if name == "opacities":
            return torch.cat((self.original[name][:self.base_count], self.opacity))
        return super().__getitem__(name)


def fit_layout_residual(data, original, additions, batches, iterations, seed):
    old = data.model.gauss_params
    layout = ResidualLayout(original, additions)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam([{"params": [layout.delta], "lr": .012},
                                  {"params": [layout.opacity], "lr": .045}])
    with torch.no_grad():
        references = [data.model.get_outputs(batch["camera"])["rgb"] for batch in batches]
    try:
        data.model.gauss_params = layout
        for step in range(iterations):
            if step % len(batches) == 0:
                order = rng.permutation(len(batches))
            index = order[step % len(batches)]
            batch, reference = batches[index], references[index]
            optimizer.zero_grad(set_to_none=True)
            image = data.model.get_outputs(batch["camera"])["rgb"]
            support = batch["roi"]
            count = 3*support.sum()
            visible_error = ((image-batch["image"]).square()*support).sum()/count
            spill = ((image-reference).square()*(batch["valid"]-support)).sum()/count
            loss = visible_error+.5*spill+.002*layout.delta.square().mean()+.0002*layout.opacity.sigmoid().mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                layout.opacity.clamp_(-9., -1.5)
                layout.delta.clamp_(-.32, .32)
            decay = 1-.9*(step+1)/iterations
            optimizer.param_groups[0]["lr"] = .012*decay
            optimizer.param_groups[1]["lr"] = .045*decay
        baked = layout.materialize()
        if any(not torch.equal(baked[key][:layout.base_count], value) for key, value in original.items()):
            raise ValueError("The overlay changed existing Gaussian parameters")
        return baked, {"added_splats": len(layout.opacity), "original_primitives_preserved": True,
                       "mean_opacity": float(layout.opacity.detach().sigmoid().mean())}
    finally:
        data.model.gauss_params = old


def compare_layouts(data, original, donor, receiver, batches, seed):
    """Compare equal-capacity additions on training views held out of each local fit."""
    folds = [[], []]
    for i, batch in enumerate(batches):
        folds[i//3 % 2].append(batch)

    @torch.no_grad()
    def errors(values, views):
        old = data.model.gauss_params
        data.model.gauss_params = torch.nn.ParameterDict({
            field: torch.nn.Parameter(value, requires_grad=False) for field, value in values.items()
        })
        try:
            return [float(((data.model.get_outputs(row["camera"])["rgb"] - row["image"]).square()
                           * row["roi"]).sum()) for row in views]
        finally:
            data.model.gauss_params = old

    stock, guided, control = [], [], []
    for train, reserve in (folds, folds[::-1]):
        stock.extend(errors(original, reserve))
        for additions, scores in ((donor, guided), (receiver, control)):
            values, _ = fit_layout_residual(data, original, additions, train, 180, seed)
            scores.extend(errors(values, reserve))
    pooled = 1 - sum(guided) / max(min(sum(stock), sum(control)), 1e-12)
    delta = 10*np.log10(np.maximum(control, 1e-10) / np.maximum(guided, 1e-10))
    return pooled, float(delta.mean())
