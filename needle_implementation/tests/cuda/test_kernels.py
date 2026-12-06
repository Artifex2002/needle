"""Own CUDA kernels vs plain NumPy; only runs with explicit CUDA selection."""
import os
import sys

import numpy as np
import pytest

from devices import requested_device
import needle as ndl
from needle.backend_selection import BACKEND, array_api

pytestmark = pytest.mark.skipif(os.environ.get('NEEDLE_TEST_DEVICE') != 'cuda',
                                reason='user-run CUDA campaign only')


def gpu():
    device = requested_device(None)
    assert BACKEND == 'nd' and device.name == 'cuda'
    return device


def test_cuda_allocation_and_framework_isolation():
    tensor = ndl.Tensor(np.ones((2,3),dtype='float32'),device=gpu(),requires_grad=False)
    assert type(tensor.realize_cached_data()._handle).__module__.endswith('ndarray_backend_cuda')
    assert tensor.device.name == 'cuda'
    assert not ({'torch','tensorflow','jax'} & set(sys.modules))
    np.testing.assert_array_equal((tensor+1).numpy(),np.full((2,3),2,dtype='float32'))


@pytest.mark.parametrize('shape',[(1,1,1),(17,31,19),(37,53,29),(32,64,48),(3,1024,5)])
def test_matmul_tile_edges_and_long_inner_dimension(shape):
    m,n,p = shape
    rng = np.random.default_rng(m+n+p)
    a,b = rng.normal(size=(m,n)).astype('float32'),rng.normal(size=(n,p)).astype('float32')
    result = ndl.Tensor(a,device=gpu())@ndl.Tensor(b,device=gpu())
    np.testing.assert_allclose(result.numpy(),a.astype('float64')@b.astype('float64'),rtol=1e-4,atol=1e-4)


def test_layout_copies_preserve_bits():
    host = np.arange(3*5*7,dtype='float32').reshape(3,5,7)
    host.flat[:4] = [0.,-0.,np.inf,np.nan]
    raw = array_api.NDArray(host,device=gpu())
    for actual,expected in [(raw.permute((2,0,1)).compact(),host.transpose(2,0,1)),
                            (raw[:,1:5:2,:].compact(),host[:,1:5:2,:]),
                            (raw.flip((1,)),np.flip(host,axis=1))]:
        np.testing.assert_array_equal(actual.numpy().view('uint32'),expected.copy().view('uint32'))
    small = array_api.NDArray(np.arange(7,dtype='float32').reshape(1,1,7),device=gpu())
    np.testing.assert_array_equal(small.broadcast_to((3,5,7)).compact().numpy(),np.broadcast_to(np.arange(7),(3,5,7)))


def test_strided_setitem():
    host = np.arange(8*9,dtype='float32').reshape(8,9)
    raw = array_api.NDArray(host,device=gpu())
    values = np.full((3,4),-4,dtype='float32')
    raw[1:7:2,1:9:2] = array_api.NDArray(values,device=gpu())
    host[1:7:2,1:9:2] = values
    raw[0:2,2:8:2] = 9
    host[0:2,2:8:2] = 9
    np.testing.assert_array_equal(raw.numpy(),host)


@pytest.mark.parametrize('length',[1,17,513,4096])
def test_reductions_and_elementwise(length):
    x = np.random.default_rng(length).uniform(.1,2,(3,length)).astype('float32')
    tensor = ndl.Tensor(x,device=gpu(),requires_grad=False)
    np.testing.assert_allclose(tensor.sum(axes=(1,)).numpy(),x.astype('float64').sum(1),rtol=1e-4,atol=1e-4)
    np.testing.assert_array_equal(tensor.realize_cached_data().max(axis=1).numpy(),x.max(1))
    for fn,expected in [(ndl.ops.sin,np.sin(x)),(ndl.ops.cos,np.cos(x)),
                        (ndl.ops.exp,np.exp(x)),(ndl.ops.log,np.log(x)),
                        (ndl.ops.tanh,np.tanh(x)),(ndl.ops.floor,np.floor(x))]:
        np.testing.assert_allclose(fn(tensor).numpy(),expected,rtol=1e-5,atol=1e-6)
