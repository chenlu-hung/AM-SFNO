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


@pytest.mark.parametrize("lmax", [240, 360])
def test_default_sizes_resolve_gravity_waves(lmax):
    """The built-in sizes can learn how the atmosphere's fastest waves depend on the degree.

    In 6 h a linear gravity wave of speed c turns height and velocity potential into each other by
    the angle ``c dt / a * sqrt(l (l + 1))``. At 300 m/s that is one turn every 6 degrees, at any
    resolution. A network with too few frequencies for the number of degrees misses the fast waves.
    """
    amortize = pytest.importorskip("amsfno.amortize")  # needs Makani
    torch.manual_seed(0)
    degrees = torch.arange(lmax)
    target = torch.zeros(1, 8, 8, lmax)
    for mode, speed in enumerate((300.0, 120.0, 60.0, 25.0)):
        angle = speed * 21600 / 6.371e6 * torch.sqrt(degrees * (degrees + 1.0))
        h, v = 2 * mode, 2 * mode + 1
        target[0, h, h], target[0, v, v] = torch.cos(angle), torch.cos(angle)
        target[0, h, v], target[0, v, h] = torch.sin(angle), -torch.sin(angle)

    basis = round(lmax / amortize.DEGREES_PER_BASIS_MATRIX)
    module = AmortizedWeight(amortize.coefficient_network(lmax, basis), 0, lmax)
    matrices = torch.nn.Parameter(torch.randn(1, 8, 8, basis) / (8 * basis) ** 0.5)
    steps = 600
    optimizer = torch.optim.Adam([matrices, *module.parameters()], lr=2e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        optimizer.zero_grad()
        error = (module(matrices) - target).square().mean() / target.square().mean()
        error.backward()
        optimizer.step()
        schedule.step()
    print(f"{lmax} degrees, {basis} basis matrices: relative error {error.item():.1e}")
    assert error < 0.01
