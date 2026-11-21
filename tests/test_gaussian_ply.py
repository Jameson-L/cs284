import numpy as np
import pytest

from gamesplat.gaussian_ply import read_gaussian_ply


def write_fixture(path, truncate=False):
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz']+[f'f_dc_{i}' for i in range(3)]
    names += [f'f_rest_{i}' for i in range(9)]+['opacity']+[f'scale_{i}' for i in range(3)]+[f'rot_{i}' for i in range(4)]
    values = np.arange(2*len(names), dtype=np.float32).reshape(2, len(names))/10
    header = 'ply\nformat binary_little_endian 1.0\nelement vertex 2\n'
    header += ''.join(f'property float {n}\n' for n in names)+'end_header\n'
    body = values.astype('<f4').tobytes()
    path.write_bytes(header.encode()+ (body[:-4] if truncate else body))
    return names, values


def test_standard_ply_restores_all_evaluated_parameters_and_sh_channel_order(tmp_path):
    path = tmp_path/'model.ply';names, values = write_fixture(path)
    actual = read_gaussian_ply(path)
    np.testing.assert_array_equal(actual['means'], values[:, :3])
    rest = values[:, [names.index(f'f_rest_{i}') for i in range(9)]]
    np.testing.assert_array_equal(actual['features_rest'], rest.reshape(2, 3, 3).transpose(0, 2, 1))
    np.testing.assert_array_equal(actual['opacities'][:, 0], values[:, names.index('opacity')])
    np.testing.assert_array_equal(actual['scales'], values[:, [names.index(f'scale_{i}') for i in range(3)]])
    np.testing.assert_array_equal(actual['quats'], values[:, [names.index(f'rot_{i}') for i in range(4)]])


def test_truncated_ply_is_rejected(tmp_path):
    path = tmp_path/'model.ply';write_fixture(path, truncate=True)
    with pytest.raises(ValueError, match='declared shape'):
        read_gaussian_ply(path)


def test_written_gaussian_ply_preserves_standard_array_fields(tmp_path):
    from gamesplat.gaussian_ply import write_gaussian_ply

    source = tmp_path / "source.ply"
    write_fixture(source)
    values = read_gaussian_ply(source)
    result = tmp_path / "result.ply"
    write_gaussian_ply(result, values)
    for name, value in read_gaussian_ply(result).items():
        np.testing.assert_array_equal(value, values[name])
