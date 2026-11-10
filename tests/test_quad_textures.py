import cv2
import numpy as np

from gamefield.quad_textures import rectangle_plane, translated_instance
from gamefield.texture_prior import pixel_intersect, pixel_project


def test_repeated_parallel_shape_recovers_separate_instance_translation():
    pose = np.eye(4)[:3]
    k = np.array([600., 610., 320., 240.])
    source = np.array([[-.4, .1, -2.], [.4, .1, -2.], [.4, -.1, -2.], [-.4, -.1, -2.]])
    target = source+np.array([.8, .2, -2.])
    pixels, _ = pixel_project(target, k, pose)
    recovered, error = translated_instance(source, pixels, k, pose)
    assert error < 1e-8
    np.testing.assert_allclose(recovered, target, atol=1e-8)
    assert np.linalg.norm(recovered.mean(0)-source.mean(0)) > 2


def test_nonparallel_shape_does_not_satisfy_translation_only_constraint():
    pose = np.eye(4)[:3]; k = np.array([600., 610., 320., 240.])
    source = np.array([[-.4, .1, -2.], [.4, .1, -2.], [.4, -.1, -2.], [-.4, -.1, -2.]])
    rotation = cv2.Rodrigues(np.array([0., .7, 0.]))[0]
    target = (source-source.mean(0)) @ rotation.T+np.array([.4, 0., -2.5])
    pixels, _ = pixel_project(target, k, pose)
    _, error = translated_instance(source, pixels, k, pose)
    assert error > 1.25


def test_rectangle_vanishing_directions_recover_plane_without_texture_features():
    pose = np.eye(4)[:3]; k = np.array([600., 610., 320., 240.])
    rotation = cv2.Rodrigues(np.array([.3, .4, 0.]))[0]
    corners = np.array([[-.4, .15, 0.], [.4, .15, 0.], [.4, -.15, 0.], [-.4, -.15, 0.]])
    world = corners @ rotation.T+np.array([.1, -.1, -3.])
    true_plane = {"center": world.mean(0), "normal": rotation[:, 2]}
    yy, xx = np.mgrid[:480, :640].astype(np.float64)
    _, depth = pixel_intersect(np.stack([xx, yy], -1), k, pose, true_plane)
    pixels, _ = pixel_project(world, k, pose)
    plane = rectangle_plane(pixels, k, pose, depth.astype(np.float32))
    assert plane is not None
    assert abs(plane["normal"] @ true_plane["normal"]) > .99999
    recovered, _ = pixel_intersect(pixels, k, pose, plane)
    np.testing.assert_allclose(recovered, world, atol=5e-5)
