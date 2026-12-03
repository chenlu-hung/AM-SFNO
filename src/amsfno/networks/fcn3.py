"""``nettype: HD-FCN3``: Makani's FourCastNet 3 with HD spectral weights."""

from makani.models.networks.fourcastnet3 import AtmoSphericNeuralOperatorNet

from amsfno.networks import Amortized


class HDAtmoSphericNeuralOperatorNet(Amortized, AtmoSphericNeuralOperatorNet):
    """FCN3 whose global (spectral) blocks generate their weight; see :class:`amsfno.networks.Amortized`.

    The local blocks, encoders and decoders are discrete-continuous convolutions without a
    per-degree weight. They are FCN3's own.
    """
