"""The generated weight itself; needs PyTorch only."""

import math

import pytest
import torch

from amsfno.hyper import AmortizedWeight, DegreeNetwork


def make(lmax=9, basis=4, start=0, stop=None, dtype=torch.complex64, seed=0, **options):
    torch.manual_seed(seed)
    options = {"degree_scale": lmax, "frequencies": 3, "width": 8, "depth": 2, **options}
    module = AmortizedWeight(DegreeNetwork(basis, **options), start, lmax if stop is None else stop)
    return module, torch.randn(1, 5, 6, basis, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32])
def test_weight_is_the_sum_over_the_basis(dtype):
    """R(l) = sum_k z_k(l / scale) B_k, with z written out from the network's weights."""
    module, basis = make(dtype=dtype, degree_scale=7.0)
    hidden, output = module.network.hidden, module.network.output
    weight = module(basis)
    assert weight.shape == (1, 5, 6, 9) and weight.dtype == dtype
    for degree in range(9):
        t = degree / 7.0
        x = torch.tensor([t, *(math.sin(math.pi * k * t) for k in (1, 2, 3)),
                          *(math.cos(math.pi * k * t) for k in (1, 2, 3))])
        for layer in (hidden[0], hidden[2]):
            x = torch.nn.functional.gelu(layer.weight @ x + layer.bias)
        z = output.weight @ x + output.bias
        expected = sum(z[k] * basis[..., k] for k in range(4))
        torch.testing.assert_close(weight[..., degree], expected, atol=1e-5, rtol=1e-4)


def test_a_range_of_degrees_is_a_slice_of_all_of_them():
    module, basis = make()
    full = module(basis)
    for start, stop in ((0, 5), (5, 9), (8, 9)):
        part = AmortizedWeight(module.network, start, stop)(basis)
        torch.testing.assert_close(part, full[..., start:stop])


def test_coefficients_have_unit_mean_square():
    module, _ = make(lmax=240, basis=6)
    module.network.standardise(240)
    z = module.network(torch.arange(240))
    torch.testing.assert_close(z.square().mean(dim=0), torch.ones(6), atol=1e-4, rtol=0)


def test_autocast_does_not_change_the_weight():
    module, basis = make()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        weight = module(basis)
    assert weight.dtype == torch.complex64
    torch.testing.assert_close(weight, module(basis), atol=0, rtol=0)


def test_gradients_match_finite_differences():
    module, basis = make(lmax=4, basis=2, width=3, depth=1)
    module = module.double()
    basis = basis[:, :2, :2].to(torch.complex128).requires_grad_()
    parameters = [basis, *module.parameters()]

    def weight(*_):
        return module(basis)

    assert torch.autograd.gradcheck(weight, parameters)


def test_compiles():
    module, basis = make()
    torch.testing.assert_close(torch.compile(module)(basis), module(basis), atol=1e-5, rtol=1e-4)
