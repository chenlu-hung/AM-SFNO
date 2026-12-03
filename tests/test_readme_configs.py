"""The configs of the README, appended to Makani's shipped yaml files as the README says.

Needs a Makani checkout (0.3 or later) in MAKANI_ROOT and about 10 GB of memory.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from amsfno.amortize import spherical_convs
from networks import REGISTRY

ROOT = os.environ.get("MAKANI_ROOT")
pytestmark = pytest.mark.skipif(not ROOT, reason="needs MAKANI_ROOT")

SNIPPETS = dict(re.findall(r"```yaml\n(\w+):\n(.*?)```",
                           (Path(__file__).parents[1] / "README.md").read_text(), re.DOTALL))

# the dense config the snippet is a copy of, and its yaml file
SHIPPED = {
    "hd_sfno_sc3_layers8_edim384": ("sfno_sc3_layers8_edim384", "sfnonet.yaml"),
    "hd_fcn3_sc2_edim45_layers10_pretrain1": ("fcn3_sc2_edim45_layers10_pretrain1", "fourcastnet3.yaml"),
}
# spectral convolutions, C_in x C_out, degrees; and the "other" parameters, for the README's table
SIZES = {
    "hd_sfno_sc3_layers8_edim384": (8, 384 * 384, 240, 6_275_573),
    "hd_fcn3_sc2_edim45_layers10_pretrain1": (2, 677 * 677, 360, 50_873_910),
}
SMALL = {
    "hd_sfno_sc3_layers8_edim384": """
    embed_dim: 16
    num_layers: 2
    batch_size: 1
""",
    "hd_fcn3_sc2_edim45_layers10_pretrain1": """
    atmo_embed_dim: 4
    surf_embed_dim: 4
    aux_embed_dim: 4
    num_layers: 2
    sfno_block_frequency: 2
    batch_size: 1
    ensemble_size: 2
    input_noise: {type: "diffusion", mode: "concatenate", centered: False, n_channels: 2, sigma: 1.0,
                  kT: [3.0806E-5, 1.2322E-4], lmax: 36}
""",
}


def yaml_params(path, config):
    try:
        from makani.utils.params import YParams
    except ImportError:
        from makani.utils.YParams import YParams
    return YParams(str(path), config)


def with_snippet(tmp_path, config, extra=""):
    """The shipped yaml with the README's snippet at its end, and ``extra`` after that."""
    shipped = (Path(ROOT) / "config" / SHIPPED[config][1]).read_text()
    path = tmp_path / "config.yaml"
    path.write_text(f"{shipped}\n{config}: &README\n{SNIPPETS[config]}\n{extra}")
    return path


def real(parameters):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in parameters)


def test_the_readme_has_these_configs():
    assert SNIPPETS.keys() == SHIPPED.keys()


@pytest.mark.parametrize("config", SHIPPED)
def test_only_the_network_differs_from_the_shipped_config(tmp_path, config):
    path = with_snippet(tmp_path, config)
    own, shipped = (yaml_params(path, name).to_dict() for name in (config, SHIPPED[config][0]))
    changed = {key for key in own.keys() | shipped.keys() if own.get(key) != shipped.get(key)}
    assert changed - {"_config_name"} == {"nettype", "hd_basis", "wandb_group"}
    assert own["nettype"] == "HD-" + shipped["nettype"]


@pytest.mark.parametrize("basis", [10, 80])
@pytest.mark.parametrize("config", SHIPPED)
def test_full_size(tmp_path, config, basis, capsys):
    """Builds the 0.25 degree network, without a forward pass, and counts its parameters."""
    try:
        from makani.data.features import get_auxiliary_channels
    except ImportError:
        from makani.utils.features import get_auxiliary_channels

    params = yaml_params(with_snippet(tmp_path, config), config)
    options = {**params.to_dict(), "hd_basis": basis}
    options["aux_channel_names"] = get_auxiliary_channels(**options)
    shape = (params.img_shape_x, params.img_shape_y)
    assert shape == (721, 1440)
    predicted = len(params.channel_names)
    net = REGISTRY[params.nettype].load()(
        inp_shape=shape, out_shape=shape, inp_chans=predicted + len(options["aux_channel_names"]),
        out_chans=predicted, **options)

    layers, channels, degrees, other = SIZES[config]
    convs = [conv for _, conv in spherical_convs(net)]
    assert len(convs) == layers
    with torch.no_grad():
        assert convs[0].weight.numel() == channels * degrees
    total = real(net.parameters())
    spectral = sum(real(conv.parametrizations.parameters()) for conv in convs)
    network = (17 * 64 + 64) + (64 * 64 + 64) + (64 * basis + basis)
    assert spectral == layers * (2 * channels * basis + network)
    with capsys.disabled():
        print(f"\n{config}: h={basis}, {total:,} parameters, {total - spectral:,} of them not spectral; "
              f"dense {total - spectral + 2 * layers * channels * degrees:,}")
    assert total - spectral == other


@pytest.mark.parametrize("config", SHIPPED)
def test_command_line(tmp_path, config):
    """`python -m makani.benchmark` trains a shrunk version of the config on synthetic data.

    Two processes split the latitudes, and with them the degrees.
    """
    small = f"small:\n    <<: *README\n    img_shape_x: 73\n    img_shape_y: 144\n{SMALL[config]}"
    path = with_snippet(tmp_path, config, small)
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--standalone",
               "-m", "makani.benchmark", "--mode=train", f"--yaml_config={path}", "--config=small",
               "--h_parallel_size=2", "--benchmark_steps=2", "--benchmark_warmup_steps=1",
               f"--output_dir={tmp_path}"]
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-6000:]
    record = json.loads((tmp_path / "results.jsonl").read_text())
    assert record["model"]["nettype"] == yaml_params(path, config).nettype
    assert record["timing"]["median_ms"] > 0
