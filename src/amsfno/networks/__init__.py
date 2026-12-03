"""Makani networks with amortized spectral weights, one module per network.

They are registered with Makani through the ``makani.models`` entry points of this package, so
they are selected with ``nettype`` in a Makani config and never imported by hand. Each one lives in
its own module because not every Makani version has every network.
"""

from __future__ import annotations

from amsfno.amortize import amortize


class Amortized:
    """Mixin: build the Makani network as usual, then amortize its spectral weights.

    Makani passes every key of the config to the network, so the ``hd_*`` options below are set in
    the config next to ``nettype``.

    Parameters
    ----------
    hd_basis : int
        Number of basis matrices per spectral convolution. Required: the right value depends on
        the number of degrees, so there is no default.
    hd_degree_scale : float, optional
        The degree that maps to ``t = 1``. By default the number of degrees the network keeps.
    hd_frequencies, hd_width, hd_depth : int, optional
        Fourier frequencies, hidden width and hidden layers of the coefficient network.
    *args, **kwargs
        Passed to the Makani network.
    """

    def __init__(self, *args, hd_basis: int, hd_degree_scale: float | None = None,
                 hd_frequencies: int = 8, hd_width: int = 64, hd_depth: int = 2, **kwargs) -> None:
        # Makani's networks swallow unknown keys, which would hide a misspelled option
        unknown = sorted(key for key in kwargs if key.startswith("hd_"))
        if unknown:
            raise TypeError(f"unknown HD options {unknown}")
        super().__init__(*args, **kwargs)
        amortize(self, hd_basis, hd_degree_scale, hd_frequencies, hd_width, hd_depth)
