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
