import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamefield.material_losses import repeat_transfer_loss, transfer_samples


def pair(H):
    return {"source_box": [10, 10, 40, 40], "homography": np.asarray(H).tolist()}


def test_transfer_updates_receiver_without_backpropagating_into_donor():
    image = torch.full((100, 180, 3), 0.6)
    mapping = pair([[0.5, 0, 90], [0, 0.5, 20], [0, 0, 1]])
    samples = transfer_samples(image, [mapping])
    assert len(samples) == 1 and not samples[0]["reverse"]
    assert not samples[0]["expected"].requires_grad
    prediction = torch.zeros((200, 360, 3), requires_grad=True)
    loss = repeat_transfer_loss(prediction, samples)
    loss.backward()
    assert float(loss) == pytest.approx(0.6)
    assert prediction.grad[:, 180:240].abs().sum() > 0
    assert prediction.grad[:100, :100].abs().sum() == 0


def test_automatically_reverses_mapping_to_use_higher_resolution_donor():
    image = torch.full((200, 250, 3), 0.6)
    mapping = pair([[2, 0, 110], [0, 2, 20], [0, 0, 1]])
    samples = transfer_samples(image, [mapping])
    assert len(samples) == 1 and samples[0]["reverse"]
    assert samples[0]["expected"].shape[:2] == (80, 80)


def test_ambiguous_resolution_and_invalid_pixels_do_not_transfer():
    image = torch.full((200, 250, 3), 0.6)
    # Better in one texture direction, worse in the other: abstain.
    mixed = pair([[0.5, 0, 110], [0, 2, 20], [0, 0, 1]])
    assert transfer_samples(image, [mixed]) == []
    mapping = pair([[0.5, 0, 110], [0, 0.5, 20], [0, 0, 1]])
    samples = transfer_samples(image, [mapping], torch.zeros_like(image[..., :1]))
    prediction = torch.zeros_like(image, requires_grad=True)
    loss = repeat_transfer_loss(prediction, samples)
    loss.backward()
    assert loss == 0 and prediction.grad.abs().sum() == 0
