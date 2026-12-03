"""``nettype: HD-FCN3.1``: Makani's FourCastNet 3.1 with HD spectral weights (Makani >= 0.3)."""

from makani.models.networks.fourcastnet3_1 import AtmoSphericNeuralOperatorNet31

from amsfno.networks import Amortized


class HDAtmoSphericNeuralOperatorNet31(Amortized, AtmoSphericNeuralOperatorNet31):
    """FCN3.1 whose global (spectral) blocks generate their weight; see :class:`amsfno.networks.Amortized`."""
