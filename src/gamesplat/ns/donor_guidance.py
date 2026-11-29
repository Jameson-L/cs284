"""Fixed color and geometry targets for continued donor guidance."""

from math import isfinite

import torch
import torch.nn.functional as F

COLOR_FIELDS = ("features_dc", "features_rest")
GEOMETRY_FIELDS = ("means", "scales", "quats")


def add_donor_guidance(model, specification, editable):
    """Penalize drift from the initialized receiver colors or donor seeds."""
    means = model.gauss_params["means"]
    rows = specification["rows"].to(device=means.device, dtype=torch.long)
    if (rows.ndim != 1 or not len(rows) or not torch.equal(rows, rows.unique(sorted=True))
            or not torch.isin(rows, editable.to(rows)).all()):
        raise ValueError("Guidance rows must be a nonempty subset of the editable Gaussian rows")
    color_fields = COLOR_FIELDS[:1] if specification.get("base_color_only") else COLOR_FIELDS
    fields = color_fields
    position_scale = specification.get("position_scale")
    if position_scale is not None:
        fields += GEOMETRY_FIELDS
        position_scale = position_scale.to(means).reshape(-1, 1)
        if len(position_scale) != len(rows) or not (torch.isfinite(position_scale) & (position_scale > 0)).all():
            raise ValueError("Each guided position requires a positive patch radius")
    weight = float(specification["weight"])
    if not isfinite(weight) or weight <= 0:
        raise ValueError("Donor guidance requires a finite positive weight")

    targets = {field: model.gauss_params[field].detach().index_select(0, rows).clone() for field in fields}
    get_image_loss = model.get_loss_dict

    def get_loss_dict(*args, **kwargs):
        losses = get_image_loss(*args, **kwargs)
        current = {field: model.gauss_params[field].index_select(0, rows) for field in fields}
        # Equal weight for the base color and view-dependent color terms.
        color = sum((current[field] - targets[field]).square().mean() for field in color_fields) / len(color_fields)
        losses["donor_color_loss"] = weight * color
        if position_scale is not None:
            position = ((current["means"] - targets["means"]) / position_scale).square().mean()
            scale = (current["scales"] - targets["scales"]).square().mean()
            current_quat = F.normalize(current["quats"], dim=-1)
            target_quat = F.normalize(targets["quats"], dim=-1)
            # A quaternion and its negation represent the same orientation.
            orientation = torch.minimum((current_quat - target_quat).square().sum(dim=-1),
                                        (current_quat + target_quat).square().sum(dim=-1)).mean()
            losses["donor_geometry_loss"] = weight * (position + scale + orientation) / 3
        return losses

    model.get_loss_dict = get_loss_dict
