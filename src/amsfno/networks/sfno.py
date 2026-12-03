"""``nettype: HD-SFNO``: Makani's SFNO (the FourCastNet 2 network) with HD spectral weights."""

from makani.models.networks.sfnonet import SphericalFourierNeuralOperatorNet

from amsfno.networks import Amortized


class HDSphericalFourierNeuralOperatorNet(Amortized, SphericalFourierNeuralOperatorNet):
    """SFNO whose blocks all generate their spectral weight; see :class:`amsfno.networks.Amortized`."""
