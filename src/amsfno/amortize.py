"""Replace the dense spectral weights of a built Makani network by amortized ones.

Makani is not modified. Every version stores the weight of a spherical convolution as
``conv.weight`` with the degree on the last axis, ``[groups, C_in, C_out, l]``. ``amortize``
registers a parametrization on that attribute, so the convolution's own forward pass, transforms
and contraction run unchanged and only the origin of the weight differs. It handles

- ``makani.models.common.SpectralConv`` with ``operator_type="dhconv"`` (Makani 0.2 and 0.3), and
- ``torch_harmonics.SpectralConvS2`` and its distributed version with ``operator_type``
  ``"complex-degree"`` or ``"driscoll-healy"`` (Makani's main branch after 0.3).

Model parallelism. The dense weight is split over the polar ranks (``h``) by degree. The basis and
the coefficient network are not: every polar rank holds all of them and generates its own degrees.
Their gradient is therefore a sum over ``h`` in addition to the groups the dense weight is already
shared over, which is what the ``is_shared_mp`` annotation below tells Makani. As for every other
shared parameter, the initial values may differ between ranks until ``sync_params`` broadcasts
them, which Makani's trainers do after building the model.
"""

from __future__ import annotations

import logging

import torch
import torch_harmonics as th
import torch_harmonics.distributed as thd
from makani.models.common import SpectralConv
from torch import nn
from torch.nn.utils import parametrize

from amsfno.hyper import AmortizedWeight, DegreeNetwork

logger = logging.getLogger(__name__)

# one weight matrix per degree, shared by its orders
DEGREE_OPERATORS = ("dhconv", "complex-degree", "driscoll-healy")

_CONVOLUTIONS = (SpectralConv,) + tuple(
    getattr(module, name)
    for module, name in ((th, "SpectralConvS2"), (thd, "DistributedSpectralConvS2"))
    if hasattr(module, name)
)


def spherical_convs(net: nn.Module) -> list[tuple[str, nn.Module]]:
    """Every spectral convolution of ``net`` by name, checked to hold one weight per degree."""
    convs = [(name, m) for name, m in net.named_modules() if isinstance(m, _CONVOLUTIONS)]
    if not convs:
        raise ValueError("the network has no linear spectral convolution to amortize; "
                         "filter_type must be 'linear'")
    for name, conv in convs:
        operator = getattr(conv, "operator_type", "diagonal")
        if operator not in DEGREE_OPERATORS:
            raise ValueError(f"{name}: HD needs one spectral weight per degree, operator_type "
                             f"{' or '.join(map(repr, DEGREE_OPERATORS))}, not {operator!r}")
        if not isinstance(_inverse_transform(conv),
                          (th.InverseRealSHT, thd.DistributedInverseRealSHT)):
            raise ValueError(f"{name}: HD needs a spherical harmonic transform")
    return convs


def _inverse_transform(conv: nn.Module) -> nn.Module:
    return conv.isht if hasattr(conv, "isht") else conv.inverse_transform


def local_degrees(conv: nn.Module) -> tuple[int, int]:
    """The degrees ``start, stop`` whose weights this rank holds; all of them without a split."""
    transform = _inverse_transform(conv)
    if not hasattr(transform, "l_shapes"):
        return 0, transform.lmax
    rank = transform.comm_rank_polar
    start = sum(transform.l_shapes[:rank])
    return start, start + transform.l_shapes[rank]


def _shared_over_degrees(sharing):
    """The annotation of a dense weight, extended by a sum over the ranks that split its degrees."""
    if isinstance(sharing, dict):  # Makani's main branch: group -> reduction
        return {"h": "sum", **sharing}
    return [*sharing, "h"]


def _amortize_conv(conv: nn.Module, basis: int, degree_scale: float | None, frequencies: int,
                   width: int, depth: int) -> None:
    dense = conv.weight
    lmax = _inverse_transform(conv).lmax
    start, stop = local_degrees(conv)
    if dense.shape[-1] != stop - start:
        raise RuntimeError(f"expected a weight for degrees {start}..{stop - 1} on the last axis, "
                           f"got shape {tuple(dense.shape)}; this Makani version is not supported")

    # Match the mean square of the dense initialisation. Degree 0 is left out: Makani scales it
    # separately, and a per-degree scale does not exist for a generated weight.
    with torch.no_grad():
        tail = dense[..., 1:] if dense.shape[-1] > 1 else dense
        rms = tail.abs().square().mean().sqrt()
        matrices = torch.randn(*dense.shape[:-1], basis, dtype=dense.dtype, device=dense.device)
        matrices *= rms / basis**0.5
    network = DegreeNetwork(basis, degree_scale or lmax, frequencies, width, depth)
    network.to(dense.device).standardise(lmax)

    stored = nn.Parameter(matrices)
    sharing = _shared_over_degrees(dense.is_shared_mp)
    for parameter in (stored, *network.parameters()):
        parameter.requires_grad_(dense.requires_grad)
        parameter.is_shared_mp = sharing
        parameter.sharded_dims_mp = [None] * parameter.dim()

    conv.weight = stored
    # unsafe only skips the check that the stored and the generated tensor have equal shapes
    parametrize.register_parametrization(conv, "weight", AmortizedWeight(network, start, stop),
                                         unsafe=True)


def amortize(net: nn.Module, basis: int, degree_scale: float | None = None, frequencies: int = 8,
             width: int = 64, depth: int = 2) -> nn.Module:
    """Replace every dense spectral weight of ``net`` by an amortized one, in place.

    Parameters
    ----------
    net : torch.nn.Module
        A built network, for example Makani's SFNO or FCN3. Everything except the spectral weights
        keeps its values.
    basis : int
        Number ``h`` of basis matrices per convolution. With ``h`` as large as the number of
        degrees there is no compression left.
    degree_scale : float, optional
        The degree that maps to ``t = 1``. By default the number of degrees ``lmax`` of the
        convolution.
    frequencies, width, depth : int, optional
        Fourier frequencies, hidden width and hidden layers of the coefficient network.

    Returns
    -------
    torch.nn.Module
        ``net``.
    """
    if basis < 1:
        raise ValueError(f"basis must be at least 1, not {basis}")
    convs = spherical_convs(net)
    for _, conv in convs:
        _amortize_conv(conv, basis, degree_scale, frequencies, width, depth)
    lmax = _inverse_transform(convs[0][1]).lmax
    logger.info("HD: generating the spectral weights of %d convolutions, %d degrees from %d basis "
                "matrices each", len(convs), lmax, basis)
    return net
