"""Small versions of the dense and amortized networks, built as Makani's registry builds them."""

from importlib.metadata import entry_points

import torch
from makani.models.common import spectral_convolution

SHAPE = (36, 72)
CHANNELS = ["u10m", "t2m", "u500", "z500", "u850", "z850"]
OPTIONS = {
    "SFNO": {"embed_dim": 12, "num_layers": 3, "scale_factor": 2},
    # blocks 0 and 2 are global (spectral), block 1 is local
    "FCN3": {"atmo_embed_dim": 4, "surf_embed_dim": 4, "num_layers": 3, "sfno_block_frequency": 2,
             "scale_factor": 2},
}
OPTIONS["FCN3.1"] = OPTIONS["FCN3"]

REGISTRY = entry_points(group="makani.models")
NETWORKS = [name for name in OPTIONS if name in REGISTRY.names]
SPECTRAL_LAYERS = {"SFNO": 3, "FCN3": 2, "FCN3.1": 2}

# the operators with one weight per degree: complex ("dhconv" up to Makani 0.3), and real after it
OPERATORS = (["complex-degree", "driscoll-healy"]
             if hasattr(spectral_convolution, "SPHERICAL_OPERATOR_TYPES") else ["dhconv"])


def build(name, seed=0, **options):
    """The network registered as ``name`` (with or without the ``HD-`` prefix)."""
    torch.manual_seed(seed)
    return REGISTRY[name].load()(
        inp_shape=SHAPE, out_shape=SHAPE, inp_chans=len(CHANNELS), out_chans=len(CHANNELS),
        channel_names=CHANNELS, aux_channel_names=[], **{**OPTIONS[name.removeprefix("HD-")], **options})


def field(batch=2, seed=1):
    return torch.randn(batch, len(CHANNELS), *SHAPE, generator=torch.Generator().manual_seed(seed))
