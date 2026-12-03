# HD-SFNO for Makani

HD-SFNO is a new version of the spectral layers in FourCastNet 2 (SFNO) and FourCastNet 3, for
training on 0.25° data with [NVIDIA Makani](https://github.com/NVIDIA/makani).

You keep your data, your config and your commands. **You change one word in the config.** There is
nothing to tune: everything HD needs is set automatically.

## 1. Install

In the environment where you run Makani:

```bash
pip install git+https://github.com/chenlu-hung/AM-SFNO.git
```

This does not change your Makani or PyTorch.

## 2. Change one word

Open the config file you train with and find the line that starts with `nettype`:

| Model | Change this | To this |
|---|---|---|
| FourCastNet 2 (`config/sfnonet.yaml`) | `nettype: "SFNO"` | `nettype: "HD-SFNO"` |
| FourCastNet 3 (`config/fourcastnet3.yaml`) | `nettype: "FCN3"` | `nettype: "HD-FCN3"` |
| FourCastNet 3.1 | `nettype: "FCN3.1"` | `nettype: "HD-FCN3.1"` |

Leave everything else as it is, including the paths to your data.

## 3. Train

Use the training command you already have, with a new `--run_num` so that the new run does not mix
with an old one.

If you do not have a command yet, these are for one machine with 8 GPUs. FourCastNet 2 is the easier
one to start with:

```bash
mpirun -np 8 python -u -m makani.train --run_num=hd \
    --yaml_config=config/sfnonet.yaml --config=sfno_sc3_layers8_edim384 \
    --amp_mode=bf16 --batch_size=8
```

FourCastNet 3 makes ensemble forecasts and needs much more computing time:

```bash
mpirun -np 8 python -u -m makani.ensemble --run_num=hd \
    --yaml_config=config/fourcastnet3.yaml --config=fcn3_sc2_edim45_layers10_pretrain1 \
    --amp_mode=bf16 --batch_size=1 --ensemble_size=4 \
    --h_parallel_size=2 --w_parallel_size=2 --ensemble_parallel_size=2
```

If you stop a run, start it again with the same command and it continues. If you train in several
stages (pretraining, then fine-tuning), do all of them with the changed config, starting from the
first.

## 4. Forecast

Use your usual `makani.inference` command, with the changed config and the same `--run_num`.

## If something goes wrong

| What you see | What to do |
|---|---|
| `Net type HD-SFNO does not exist` | The package is not installed in this environment. Repeat step 1 in the one you run Makani in. |
| `CUDA out of memory` | Add `--checkpointing_level=3` to the command. It is slower but needs less memory. If that is not enough, use a smaller `--batch_size` (FourCastNet 2, a multiple of the number of GPUs) or `--ensemble_size` (FourCastNet 3). |
| `Missing key(s) in state_dict` or `size mismatch` | Makani is loading a model trained without HD. That does not work: use a new `--run_num` and train from the first stage. |

Use `--amp_mode=bf16`, not `fp16`.

## What has been tested

The code is tested automatically with Makani 0.2.1, 0.3.0 and the development version of 2 December
2026, on CPUs and mostly with small networks. This includes Makani's own training, checkpoint and
multi-process tests. The tests on 0.2.1 are fewer.

**It has not been run on a GPU yet, and no 0.25° model has been trained with it.** The automatic
settings were checked on a synthetic wave problem, not on weather forecasts. Please compare a first
run with your normal model before you spend a lot of computing time.

## For developers

SFNO stores one matrix for every spherical harmonic degree `l`. HD generates them from a smaller set
of learned matrices `B_k`, mixed by a small neural network `z` of the degree:
`R(l) = sum_k z_k(l) B_k`. Makani's own layers then use `R(l)` as before.

- [`src/amsfno/hyper.py`](src/amsfno/hyper.py): the generated matrices.
- [`src/amsfno/amortize.py`](src/amsfno/amortize.py): puts them into a Makani network and chooses
  all sizes from the number of degrees.
- [`src/amsfno/networks`](src/amsfno/networks): the networks in the table above.

HD needs one matrix per degree, which Makani's configs use by default. It rejects
`operator_type: "diagonal"` and `filter_type: "non-linear"`.

To run the tests, with `MAKANI_ROOT` pointing at a Makani checkout (0.3 or later) for the full-size
ones, which need about 10 GB of memory:

```bash
pip install -e ".[dev]"
MAKANI_ROOT=/path/to/makani python -m pytest tests
```
