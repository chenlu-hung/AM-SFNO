# HD-SFNO for Makani

This package adds HD spectral weights to the spherical Fourier networks of
[NVIDIA Makani](https://github.com/NVIDIA/makani): SFNO (the FourCastNet 2 architecture),
FourCastNet 3 and FourCastNet 3.1. It installs next to Makani and registers three networks with it.
Makani itself is not modified, so its data loaders, losses, trainers, model parallelism and
inference are used as they are.

| `nettype` | Replaces | Generated weights |
|---|---|---|
| `HD-SFNO` | `SFNO` | the spectral convolution of every block |
| `HD-FCN3` | `FCN3` | the spectral convolutions of the global blocks |
| `HD-FCN3.1` | `FCN3.1` (Makani 0.3 and later) | the spectral convolutions of the global blocks |

## What HD does

A spherical convolution holds one channel-mixing matrix `R(l)` for every spherical harmonic degree
`l`. At 0.25° that is 240 degrees (SFNO) or 360 (FCN3), and nearly all of the parameters. HD does
not store these matrices. It generates them from `h` learned basis matrices `B_k` and a small
network `z` of the degree:

    R(l) = sum_k z_k(l / degree_scale) B_k,    k = 1..h

The generated weight is applied by Makani's own convolution. The number of parameters does not grow
with the number of degrees.

Real parameters of Makani's shipped 0.25° configs (721 x 1440, 73 channels), counted on the built
networks:

| Config | Dense | HD, `h = 10` | HD, `h = 80` |
|---|---|---|---|
| `sfnonet.yaml`, `sfno_sc3_layers8_edim384` | 572.5 M | 29.9 M | 195.1 M |
| `fourcastnet3.yaml`, `fcn3_sc2_edim45_layers10_pretrain1` | 710.9 M | 69.2 M | 197.6 M |

## Install

Into the environment that already runs Makani:

```bash
pip install git+https://github.com/chenlu-hung/AM-SFNO.git
```

The package declares no dependencies, so this does not touch your PyTorch, torch-harmonics or
Makani. Check that Makani sees the networks:

```bash
python -c "from makani.models import model_registry; print(model_registry.list_models())"
```

## Configure

Take your config, change `nettype` and add `hd_basis`. For Makani's FourCastNet 2 architecture,
append this to `config/sfnonet.yaml`:

```yaml
hd_sfno_sc3_layers8_edim384:
    <<: *BASELINE_73CH
    wandb_group: "hd_sfno_sc3_layers8_edim384"

    embed_dim: 384
    num_layers: 8
    scale_factor: 3
    hard_thresholding_fraction: 1.0

    nettype: "HD-SFNO"
    hd_basis: 10
```

For FourCastNet 3, append this to `config/fourcastnet3.yaml`:

```yaml
hd_fcn3_sc2_edim45_layers10_pretrain1:
    <<: *ENSEMBLE_BASE
    wandb_group: "hd_fcn3_sc2_edim45_layers10_pretrain1"

    ensemble_size: 16
    batch_size: 16
    lr: 5E-4
    n_train_samples_per_epoch: 26880
    n_eval_samples: 256

    nettype: "HD-FCN3"
    hd_basis: 10
```

Do the same in the configs of the later stages (`pretrain2`, `finetune`), with the same `hd_*`
values. The shipped configs contain placeholder paths; set yours as for the dense model.

| Key | Default | Meaning |
|---|---|---|
| `hd_basis` | required | `h`, the number of basis matrices per spectral convolution |
| `hd_degree_scale` | number of degrees of the convolution | the degree that maps to `t = 1` |
| `hd_frequencies` | 8 | Fourier features `sin(pi k t)`, `cos(pi k t)`, `k = 1..8` |
| `hd_width`, `hd_depth` | 64, 2 | width and number of hidden layers of `z` |

**`hd_basis` has to be tuned.** HD was developed at 1.5° with 30 degrees and `h = 10`. No value has
been tested at 0.25°, where there are 8 to 12 times as many degrees. `h = 10` is the cheap end;
`h = 80` (SFNO) or `h = 120` (FCN3) keeps the 1.5° ratio of one basis matrix per three degrees. We
suggest comparing a small and a large value in a short run before a long one.

`operator_type` must give one weight per degree: `dhconv` up to Makani 0.3, `complex-degree` or
`driscoll-healy` after it. These are the defaults of the shipped configs. `diagonal` and
`filter_type: "non-linear"` are rejected with an error.

## Run

Every Makani command works as before. Start with a benchmark on synthetic data, which needs no
dataset and reports step time and peak memory (Makani 0.3 and later). On one node with 8 GPUs:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mpirun -np 8 python -u -m makani.benchmark --mode=train \
    --yaml_config=config/sfnonet.yaml --config=hd_sfno_sc3_layers8_edim384 \
    --amp_mode=bf16 --batch_size=8
```

Run it once more with `--config=sfno_sc3_layers8_edim384` for the dense reference. Then train.
SFNO is deterministic and uses `makani.train`:

```bash
mpirun -np 8 python -u -m makani.train --run_num=hd_h10 \
    --yaml_config=config/sfnonet.yaml --config=hd_sfno_sc3_layers8_edim384 \
    --amp_mode=bf16 --batch_size=8
```

FCN3 is trained as an ensemble and uses `makani.ensemble`. This example splits every sample over
2 x 2 GPUs and the ensemble over 2:

```bash
mpirun -np 8 python -u -m makani.ensemble --run_num=hd_h10 \
    --yaml_config=config/fourcastnet3.yaml --config=hd_fcn3_sc2_edim45_layers10_pretrain1 \
    --amp_mode=bf16 --batch_size=1 --ensemble_size=4 \
    --h_parallel_size=2 --w_parallel_size=2 --ensemble_parallel_size=2
```

The batch and ensemble sizes are starting points, not tuned values: nothing here has been run on an
H200. If memory is short, raise `--h_parallel_size` / `--w_parallel_size` or
`--checkpointing_level` (1 to 3).

## Things to know

- **Memory.** Parameters, gradients and optimizer states shrink with the parameter count. The
  generated weight itself exists in every forward pass and is kept until the backward pass: by
  calculation 0.28 GB per SFNO block and 1.3 GB per global FCN3 block in the configs above, for
  each step of an autoregressive rollout, divided by `--h_parallel_size`. With
  `--checkpointing_level=3` the blocks, and the weight with them, are recomputed instead.
- **Speed.** The spectral contraction costs the same as in the dense model, plus the generation of
  the weight once per block and forward pass.
- **Checkpoints.** Both Makani formats (`legacy` and `flexible`) work. A dense checkpoint cannot be
  loaded into an HD network, so HD training starts from scratch. Changing `hd_basis`, `hd_width`,
  `hd_depth` or `hd_frequencies` changes the parameter shapes as well.
- **Inference.** `makani.inference` and model packages build the network from the saved config, so
  this package must be installed where they are loaded.
- **Precision.** The weight is generated in single precision whatever `--amp_mode` is. Use `bf16`.
  `fp16` and `--jit_mode=all` have not been tested with HD.

## What has been tested

Everything below runs on CPUs in this repository's
[GitHub Actions](https://github.com/chenlu-hung/AM-SFNO/actions), on small networks unless stated
otherwise, against pinned commits listed in
[`.github/actions/makani/action.yml`](.github/actions/makani/action.yml).

| | Makani 0.2.1 | Makani 0.3.0 | Makani main (2026-12-02) |
|---|---|---|---|
| HD equals the dense network with the generated weights, in output and gradients | yes | yes | yes |
| The two configs above: 0.25° networks built at full size, parameters counted | no | yes | yes |
| The two configs above, shrunk, trained through `python -m makani.benchmark` on two ranks with `--h_parallel_size=2` | no | yes | yes |
| Makani's own trainer, model and model package tests with HD in place of the dense networks | no | yes | yes |
| Makani's own serial-versus-distributed tests with HD in place of the dense networks: outputs, gradients, checkpoints and training steps, split over latitude (2, 4), longitude (2), both, and ensemble (2) | no | yes | yes, and matmul (2) |
| Makani's own distributed trainer test with HD-SFNO: training, validation and both checkpoint formats | no | no such test | yes |

Makani's tests are run unmodified. The plugin [`tests/makani_swap.py`](tests/makani_swap.py) makes
its registry return the HD networks. Two of Makani's model tests are left out, because they cover
the operators HD rejects and read the gradient of a stored dense weight; the
[workflow](.github/workflows/tests.yml) names them.

**Not tested:** any GPU run, training at 0.25°, and forecast skill at 0.25°.

## Code

- [`src/amsfno/hyper.py`](src/amsfno/hyper.py): the generated weight, in plain PyTorch.
- [`src/amsfno/amortize.py`](src/amsfno/amortize.py): installs it in a built Makani network, with
  the annotations Makani's model parallelism needs. `amortize(net, basis=...)` also works on your
  own network, as long as it uses the same spectral convolutions.
- [`src/amsfno/networks`](src/amsfno/networks): the three registered networks.

To run the tests, in an environment with Makani, with `MAKANI_ROOT` pointing at a Makani checkout
for the full-size ones (about 10 GB of memory):

```bash
pip install -e ".[dev]"
MAKANI_ROOT=/path/to/makani python -m pytest tests
```
