"""The amortized spectral weight of HD-SFNO.

A spherical convolution holds one channel-mixing matrix ``R(l)`` per spherical harmonic degree
``l``. HD ("hypernetwork, dense blocks") does not store these matrices. It generates them from a
small basis and a small network of the normalised degree ``t = l / degree_scale``::

    R(l) = sum_k z_k(t) B_k,    k = 1..h

- ``B_k`` are ``h`` learned channel-mixing matrices, shared by all degrees.
- ``z(t)`` is a real coefficient network: Fourier features ``[t, sin(pi k t), cos(pi k t)]``, an
  MLP with GELU, and a linear output layer.

The parameter count is ``h * C_in * C_out`` plus a few thousand real network weights, and does not
grow with the number of degrees. ``R(l)`` is applied as an ordinary dense block, so the cost of
the spectral contraction is that of the dense model.

This module depends on PyTorch only. ``amsfno.amortize`` installs it in a Makani network.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def degree_features(degrees: torch.Tensor, degree_scale: float, frequencies: int) -> torch.Tensor:
    """``[t, sin(pi k t), cos(pi k t)]`` for ``t = degrees / degree_scale`` and ``k = 1..K``."""
    t = degrees.to(torch.float32).unsqueeze(-1) / degree_scale
    k = torch.arange(1, frequencies + 1, dtype=torch.float32, device=degrees.device)
    angles = math.pi * t * k
    return torch.cat([t, torch.sin(angles), torch.cos(angles)], dim=-1)


class DegreeNetwork(nn.Module):
    """The coefficients ``z(l / degree_scale)`` of ``outputs`` basis matrices, for given degrees."""

    def __init__(self, outputs: int, degree_scale: float, frequencies: int, width: int,
                 depth: int) -> None:
        super().__init__()
        if degree_scale <= 0:
            raise ValueError(f"degree_scale must be positive, not {degree_scale}")
        self.degree_scale, self.frequencies = float(degree_scale), frequencies
        layers: list[nn.Module] = []
        size = 1 + 2 * frequencies
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.GELU()]
            size = width
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(size, outputs)

    def forward(self, degrees: torch.Tensor) -> torch.Tensor:
        features = degree_features(degrees, self.degree_scale, self.frequencies)
        return self.output(self.hidden(features.to(self.output.weight.dtype)))

    @torch.no_grad()
    def standardise(self, lmax: int) -> None:
        """Rescale the output layer so that every coefficient has mean square 1 over ``0..lmax-1``."""
        z = self(torch.arange(lmax, device=self.output.weight.device))
        rms = z.square().mean(dim=0).sqrt().clamp_min(1e-6)
        self.output.weight.div_(rms.unsqueeze(1))
        self.output.bias.div_(rms)


class AmortizedWeight(nn.Module):
    """Generates a spectral weight ``[..., l]`` from a basis ``[..., k]``, for a range of degrees.

    It is used as a ``torch.nn.utils.parametrize`` parametrization of the convolution's ``weight``:
    the stored parameter is the basis, and reading ``conv.weight`` generates the weight of degrees
    ``start..stop-1``. Under spatial model parallelism each polar rank generates only the degrees
    it holds, from the same basis and network.

    The weight is generated in full precision whatever the surrounding autocast, and in every
    forward pass, so gradients reach the basis and the network exactly.
    """

    def __init__(self, network: DegreeNetwork, start: int, stop: int) -> None:
        super().__init__()
        self.network = network
        # plain integers, not a buffer: DDP may broadcast buffers from rank 0, and this range
        # differs between polar ranks
        self.start, self.stop = int(start), int(stop)

    def forward(self, basis: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=basis.device.type, enabled=False):
            z = self.network(torch.arange(self.start, self.stop, device=basis.device)).mT
            if not basis.is_complex():
                return torch.matmul(basis, z.to(basis.dtype))
            # z is real, so the real and imaginary parts do not mix
            z = z.to(basis.real.dtype)
            return torch.complex(torch.matmul(basis.real, z), torch.matmul(basis.imag, z))

    def extra_repr(self) -> str:
        return (f"degrees={self.start}..{self.stop - 1}, "
                f"degree_scale={self.network.degree_scale:g}")
