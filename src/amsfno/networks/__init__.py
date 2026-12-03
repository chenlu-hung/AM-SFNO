"""Makani networks with amortized spectral weights, one module per network.

They are registered with Makani through the ``makani.models`` entry points of this package, so
they are selected with ``nettype`` in a Makani config and never imported by hand. Each one lives in
its own module because not every Makani version has every network.
"""

from __future__ import annotations

from amsfno.amortize import amortize


class Amortized:
    """Mixin: build the Makani network as usual, then amortize its spectral weights.

    Nothing has to be set besides ``nettype``. Makani passes every key of the config to the
    network, so ``hd_basis`` can be set in the config for experiments.

    Parameters
    ----------
    hd_basis : int, optional
        Number of basis matrices per spectral convolution; see :func:`amsfno.amortize.amortize`.
    *args, **kwargs
        Passed to the Makani network.
    """

    def __init__(self, *args, hd_basis: int | None = None, **kwargs) -> None:
        # Makani's networks swallow unknown keys, which would hide a misspelled option
        unknown = sorted(key for key in kwargs if key.startswith("hd_"))
        if unknown:
            raise TypeError(f"unknown HD options {unknown}")
        super().__init__(*args, **kwargs)
        amortize(self, hd_basis)
