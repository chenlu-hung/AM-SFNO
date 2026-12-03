"""The README's instructions, applied to Makani's shipped 0.25 degree configs.

Needs a Makani checkout (0.3 or later) in MAKANI_ROOT and about 10 GB of memory.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from amsfno.amortize import spherical_convs
from networks import REGISTRY

ROOT = os.environ.get("MAKANI_ROOT")
pytestmark = pytest.mark.skipif(not ROOT, reason="needs MAKANI_ROOT")

README = (Path(__file__).parents[1] / "README.md").read_text()
# yaml file -> the word to change and what to change it to, from the table of step 2
CHANGES = {name: (old, new) for name, old, new in
           re.findall(r"\(`config/(\w+\.yaml)`\) \| `(.+?)` \| `(.+?)` \|", README)}
# module, yaml file, config and options of the commands of step 3
COMMANDS = [(module, *re.search(r"--yaml_config=config/(\S+) --config=(\S+)", rest).groups(),
             re.findall(r"--\w+", rest))
            for module, rest in re.findall(r"^mpirun .*? -m makani\.(\w+) (.*?)```", README, re.M | re.S)]
CONFIGS = [(file, config) for _, file, config, _ in COMMANDS]

# spectral convolutions, channels, degrees, basis matrices and Fourier frequencies
SIZES = {"sfnonet.yaml": (8, 384, 240, 80, 64), "fourcastnet3.yaml": (2, 677, 360, 120, 96)}
SMALL = {
    "sfnonet.yaml": """
    embed_dim: 16
    num_layers: 2
    batch_size: 1
""",
    "fourcastnet3.yaml": """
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


def changed_yaml(tmp_path, file):
    """The shipped yaml file after step 2."""
    old, new = CHANGES[file]
    shipped = (Path(ROOT) / "config" / file).read_text()
    assert shipped.count(old) == 1, "step 2 is ambiguous"
    path = tmp_path / file
    path.write_text(shipped.replace(old, new))
    return path


def test_the_readme_was_parsed():
    assert CHANGES == {"sfnonet.yaml": ('nettype: "SFNO"', 'nettype: "HD-SFNO"'),
                       "fourcastnet3.yaml": ('nettype: "FCN3"', 'nettype: "HD-FCN3"')}
    assert [(module, file) for module, file, _, _ in COMMANDS] == [("train", "sfnonet.yaml"),
                                                                   ("ensemble", "fourcastnet3.yaml")]


@pytest.mark.parametrize("module, file, config, options", COMMANDS)
def test_the_commands_use_options_that_exist(module, file, config, options):
    sources = [Path(ROOT) / "makani" / f"{module}.py", Path(ROOT) / "makani/utils/argument_parser.py"]
    known = set(re.findall(r'"(--\w+)"', "".join(path.read_text() for path in sources)))
    assert len(options) >= 5 and set(options) <= known


@pytest.mark.parametrize("config", ["sfno_sc3_layers8_edim384", "base_73ch_finetune", *(
    f"fcn3_sc2_edim45_layers10_{stage}" for stage in ("pretrain1", "pretrain2", "finetune"))])
def test_one_word_switches_every_stage(tmp_path, config):
    file = "fourcastnet3.yaml" if config.startswith("fcn3") else "sfnonet.yaml"
    shipped = yaml_params(Path(ROOT) / "config" / file, config).to_dict()
    changed = yaml_params(changed_yaml(tmp_path, file), config).to_dict()
    different = {key for key in shipped.keys() | changed.keys() if shipped.get(key) != changed.get(key)}
    assert different - {"_yaml_filename"} == {"nettype"}


@pytest.mark.parametrize("file, config", CONFIGS)
def test_full_size(tmp_path, file, config):
    """Builds the 0.25 degree network, without a forward pass, and checks the automatic sizes."""
    try:
        from makani.data.features import get_auxiliary_channels
    except ImportError:
        from makani.utils.features import get_auxiliary_channels

    params = yaml_params(changed_yaml(tmp_path, file), config)
    options = params.to_dict()
    options["aux_channel_names"] = get_auxiliary_channels(**options)
    shape = (params.img_shape_x, params.img_shape_y)
    assert shape == (721, 1440)
    predicted = len(params.channel_names)
    net = REGISTRY[params.nettype].load()(
        inp_shape=shape, out_shape=shape, inp_chans=predicted + len(options["aux_channel_names"]),
        out_chans=predicted, **options)

    layers, channels, degrees, basis, frequencies = SIZES[file]
    convs = [conv for _, conv in spherical_convs(net)]
    assert len(convs) == layers
    for conv in convs:
        generated = conv.parametrizations.weight
        assert generated.original.shape == (1, channels, channels, basis)
        assert (generated[0].start, generated[0].stop) == (0, degrees)
        assert generated[0].network.frequencies == frequencies
    total = sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
    print(f"{config}: {total:,} real parameters")


@pytest.mark.parametrize("file, config", CONFIGS)
def test_command_line(tmp_path, file, config):
    """`python -m makani.benchmark` trains a shrunk version of the config on synthetic data.

    Two processes split the latitudes, and with them the degrees.
    """
    path = changed_yaml(tmp_path, file)
    text, count = re.subn(rf"^{config}:$", f"{config}: &README", path.read_text(), flags=re.M)
    assert count == 1
    small = f"small:\n    <<: *README\n    img_shape_x: 73\n    img_shape_y: 144\n{SMALL[file]}"
    path.write_text(f"{text}\n{small}")
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--standalone",
               "-m", "makani.benchmark", "--mode=train", f"--yaml_config={path}", "--config=small",
               "--h_parallel_size=2", "--benchmark_steps=2", "--benchmark_warmup_steps=1",
               f"--output_dir={tmp_path}"]
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-6000:]
    record = json.loads((tmp_path / "results.jsonl").read_text())
    assert CHANGES[file][1] == f'nettype: "{record["model"]["nettype"]}"'
    assert record["timing"]["median_ms"] > 0
