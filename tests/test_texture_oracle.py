import numpy as np
import pytest

pytest.importorskip("torch")

from gamefield.ns.native_prior_eval import texture_oracle, verify_evaluation_filenames
from gamefield.ns.texture_prior import SCENE, SOURCE_RUN, artifact_scene
from gamefield.texture_prior import pixel_intersect


def test_scene_identity_is_explicit_for_new_artifacts_and_legacy_is_minecraft2():
    assert artifact_scene({}) == (SCENE, SOURCE_RUN)
    assert artifact_scene({'scene': 'minecraft3', 'source_run': 'stock'}) == ('minecraft3', 'stock')
    with pytest.raises(ValueError, match='both scene and source_run'):
        artifact_scene({'scene': 'minecraft3'})


def test_final_test_split_cannot_silently_reuse_validation_images():
    manifest = {'train_filenames': ['images/a.png'], 'val_filenames': ['images/b.png'],
                'test_filenames': ['images/c.png']}
    verify_evaluation_filenames(manifest, 'test', ['/data/images/c.png'])
    with pytest.raises(ValueError, match='declared split'):
        verify_evaluation_filenames(manifest, 'test', ['/data/images/b.png'])
    manifest['test_filenames'] = ['images/a.png']
    with pytest.raises(ValueError, match='overlaps'):
        verify_evaluation_filenames(manifest, 'test', ['/data/images/a.png'])


def test_texture_diagnostic_preserves_identical_signal_and_off_surface_pixels():
    y, x = np.mgrid[10:74, 10:74]
    k, pose = [100., 100., 50., 50.], np.eye(4)[:3]
    plane = {"normal": np.array([0., 0., 1.]), "center": np.array([0., 0., -3.])}
    world, _ = pixel_intersect(np.stack([x, y], -1), k, pose, plane)
    baseline = np.full((100, 100, 3), .4, np.float32)
    mask = np.zeros((100, 100), np.uint8); mask[10:74, 10:74] = 1
    target = np.full((64, 64, 3), .4, np.float32)
    chart = {"world": world, "target": target, "receiver": target,
             "band": np.ones((64, 64), np.float32)}
    result = texture_oracle(baseline, [(chart, mask)], k, pose, "oracle_repeat_band")
    np.testing.assert_array_equal(result, baseline)
    chart["target"] = target+.08*np.cos(2*np.pi*12*np.arange(64)[None, :, None]/64)
    result = texture_oracle(baseline, [(chart, mask)], k, pose, "oracle_repeat_full")
    assert np.abs(result-baseline).max() > .05
    np.testing.assert_array_equal(result[mask == 0], baseline[mask == 0])
