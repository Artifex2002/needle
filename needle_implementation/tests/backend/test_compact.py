"""Bit-preserving native CPU compaction of general strided views."""
import numpy as np
import pytest

from needle import backend_ndarray as nd

pytestmark = pytest.mark.skipif(not nd.cpu().enabled(), reason='native CPU backend not built')


def bits(shape):
    rng = np.random.default_rng(7361)
    return rng.integers(0, 2**32, size=shape, dtype='uint32').view('float32')


def check(view, expected):
    original = view._handle.ptr()
    compact = view.compact()
    np.testing.assert_array_equal(compact.numpy().view('uint32'), np.ascontiguousarray(expected).view('uint32'))
    assert compact.is_compact()
    if not view.is_compact():
        assert compact._handle.ptr() != original


@pytest.mark.parametrize('shape', [(5, 7), (2, 3, 4), (2, 1, 3, 1, 7)])
def test_offset_contiguous_regions(shape):
    flat = bits((np.prod(shape)+11,))
    base = nd.NDArray(flat, device=nd.cpu())
    view = nd.NDArray.make(shape, strides=nd.NDArray.compact_strides(shape),
                           device=nd.cpu(), handle=base._handle, offset=5)
    check(view, flat[5:5+np.prod(shape)].reshape(shape))


@pytest.mark.parametrize('axes', [(1, 0, 2), (0, 2, 1), (2, 1, 0)])
def test_permutations_with_and_without_contiguous_suffix(axes):
    host = bits((3, 5, 7))
    check(nd.NDArray(host, device=nd.cpu()).permute(axes), host.transpose(axes))


def test_gapped_slice_with_offset():
    host = bits((7, 9, 11))
    check(nd.NDArray(host, device=nd.cpu())[1:7:2, 2:8:2, 1:10], host[1:7:2, 2:8:2, 1:10])


@pytest.mark.parametrize('shape,target', [((1, 7), (6, 7)), ((3, 1), (3, 8)), ((1, 1, 7), (5, 6, 7))])
def test_broadcast_zero_strides(shape, target):
    host = bits(shape)
    check(nd.NDArray(host, device=nd.cpu()).broadcast_to(target), np.broadcast_to(host, target))


@pytest.mark.parametrize('axes', [(0,), (1,), (2,), (0, 2)])
def test_negative_strides(axes):
    host = bits((3, 5, 7))
    view = nd.NDArray(host, device=nd.cpu())
    strides = list(view.strides)
    offset = 0
    for axis in axes:
        offset += (view.shape[axis]-1)*strides[axis]
        strides[axis] = -strides[axis]
    flipped = nd.NDArray.make(view.shape, strides=tuple(strides), device=nd.cpu(), handle=view._handle, offset=offset)
    check(flipped, np.flip(host, axes))


def test_singleton_axis_with_irrelevant_stride():
    host = bits((3, 7))
    base = nd.NDArray(host, device=nd.cpu())
    view = base.as_strided((3, 1, 7), (7, 9123, 1))
    check(view, host[:, None, :])


def test_convolution_im2col_layout():
    host = bits((2, 9, 9, 8))
    base = nd.NDArray(host, device=nd.cpu())
    strides = base.strides
    view = base.as_strided((2, 7, 7, 3, 3, 8), (strides[0], strides[1], strides[2], strides[1], strides[2], 1))
    expected = np.lib.stride_tricks.sliding_window_view(host, (3, 3), axis=(1, 2)).transpose(0, 1, 2, 4, 5, 3)
    check(view, expected)


def test_tiled_matrix_pack_layout():
    host = bits((24, 32))
    base = nd.NDArray(host, device=nd.cpu())
    check(base.as_strided((3, 4, 8, 8), (256, 8, 32, 1)), host.reshape(3, 8, 4, 8).transpose(0, 2, 1, 3))
