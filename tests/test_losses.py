import pytest

torch = pytest.importorskip("torch")
from gamefield.losses import cel_losses, image_metrics, valid_mask


def test_masked_pixels_have_zero_gradient_and_no_effect():
    torch.manual_seed(1)
    target = torch.rand(32, 32, 3)
    pred = torch.rand(32, 32, 3, requires_grad=True)
    mask = torch.ones(32, 32, 1)
    mask[8:18, 5:16] = 0
    losses = cel_losses(pred, target, mask)
    sum(losses.values()).backward()
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[8:18, 5:16].abs().max() == 0
    altered_target = target.clone()
    altered_target[8:18, 5:16] = 100
    altered_pred = pred.detach().clone()
    altered_pred[8:18, 5:16] = -100
    altered = cel_losses(altered_pred, altered_target, mask)
    for key in losses:
        torch.testing.assert_close(losses[key], altered[key])


def test_flat_image_has_zero_cel_terms():
    image = torch.ones(24, 24, 3) * 0.5
    losses = cel_losses(image, image, None)
    for loss in losses.values():
        assert float(loss) == pytest.approx(0, abs=1e-7)


def test_shifted_outline_penalized_and_metrics_ignore_hud():
    target = torch.zeros(32, 32, 3)
    target[:, 16:] = 1
    pred = torch.zeros_like(target)
    pred[:, 17:] = 1
    assert cel_losses(pred, target, None)["edge_loss"] > 0
    mask = torch.ones(32, 32, 1)
    mask[:, 15:19] = 0
    metrics = image_metrics(pred, target, mask)
    assert metrics["masked_psnr"] == 100
    assert metrics["masked_edge_l1"] == 0


def test_conservative_mask_downsampling():
    mask = torch.ones(8, 8, 1)
    mask[0, 0] = 0
    down = valid_mask(mask, torch.zeros(4, 4, 3))
    assert down[0, 0] == 0
    assert down.sum() == 15


def test_fully_masked_rejected_and_tiny_images_finite():
    pred = torch.zeros(4, 4, 3, requires_grad=True)
    with pytest.raises(ValueError, match="no valid pixels"):
        cel_losses(pred, pred, torch.zeros(4, 4, 1))
    loss = sum(cel_losses(pred, torch.ones_like(pred), None).values())
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()
