"""HD-SFNO, HD-FCN3 and HD-FCN3.1 as Makani networks, against their dense counterparts."""

import copy
from importlib.metadata import version

import pytest
import torch

from amsfno.amortize import spherical_convs
from networks import CHANNELS, NETWORKS, OPERATORS, SHAPE, SPECTRAL_LAYERS, build, field

BASIS = 3


def real_parameters(net):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())


def stored(conv):
    return conv.parametrizations.weight.original


@pytest.mark.parametrize("name", NETWORKS)
@pytest.mark.parametrize("operator", OPERATORS)
def test_equals_the_dense_network_with_the_generated_weights(name, operator):
    """Only the origin of the spectral weight differs from Makani's network.

    The outputs agree, and the gradient of the basis is the dense weight's gradient projected on
    the coefficients, ``dL/dB_k = sum_l z_k(l) dL/dR(l)``. Both to rounding: the generated weight
    and its copy in the dense network need not have the same memory layout.
    """
    net = build("HD-" + name, hd_basis=BASIS, operator_type=operator)
    dense = build(name, seed=5, operator_type=operator)
    state = {key: value for key, value in net.state_dict().items() if ".parametrizations." not in key}
    for conv_name, conv in spherical_convs(net):
        state[conv_name + ".weight"] = conv.weight.detach()
    dense.load_state_dict(state, strict=True)

    outputs = [model(field()) for model in (net, dense)]
    torch.testing.assert_close(*outputs, atol=1e-4, rtol=1e-4)
    for output in outputs:
        output.square().mean().backward()
    for (conv_name, conv), (_, dense_conv) in zip(spherical_convs(net), spherical_convs(dense), strict=True):
        assert conv.weight.is_complex() == (operator != "driscoll-healy")
        gradient = dense_conv.weight.grad
        z = conv.parametrizations.weight[0].network(torch.arange(gradient.shape[-1])).detach()
        expected = gradient @ z.to(gradient.dtype)
        assert expected.abs().max() > 0
        error = (stored(conv).grad - expected).abs().max() / expected.abs().max()
        assert error < 1e-3, f"{conv_name}: {error}"


@pytest.mark.parametrize("name", NETWORKS)
def test_initialisation(name):
    """Non-spectral values are the dense network's; generated weights have the dense scale."""
    net, dense = build("HD-" + name, hd_basis=8), build(name)
    convs, dense_convs = dict(spherical_convs(net)), dict(spherical_convs(dense))
    assert len(convs) == SPECTRAL_LAYERS[name] and convs.keys() == dense_convs.keys()
    own, reference = net.state_dict(), dense.state_dict()
    spectral = {conv_name + ".weight" for conv_name in convs}
    assert {key for key in own if ".parametrizations." not in key} == reference.keys() - spectral
    for key in reference.keys() - spectral:
        torch.testing.assert_close(own[key], reference[key], atol=0, rtol=0)
    for conv_name, conv in convs.items():
        weight, expected = conv.weight, dense_convs[conv_name].weight
        assert weight.shape == expected.shape and weight.dtype == expected.dtype
        ratio = weight[..., 1:].abs().square().mean() / expected[..., 1:].abs().square().mean()
        assert 0.6 < ratio < 1.6


@pytest.mark.parametrize("name", NETWORKS)
def test_parameter_count(name):
    net, dense = build("HD-" + name, hd_basis=BASIS), build(name)
    _, conv = spherical_convs(dense)[0]
    network = (17 * 64 + 64) + (64 * 64 + 64) + (64 * BASIS + BASIS)
    saved = 2 * conv.weight[..., 0].numel() * (conv.weight.shape[-1] - BASIS) - network
    assert real_parameters(dense) - real_parameters(net) == SPECTRAL_LAYERS[name] * saved


@pytest.mark.parametrize("name", NETWORKS)
def test_trains(name):
    """Under bf16 autocast every HD parameter gets a gradient, and training learns what dense does.

    The target is another network of the same kind, so it is within reach of both.
    """
    inputs = field(batch=4)
    # torch-harmonics 0.8 has no bf16 kernel for FCN3's local blocks on the CPU
    bf16 = name == "SFNO" or tuple(map(int, version("torch_harmonics").split(".")[:2])) >= (0, 9)
    with torch.no_grad():
        target = build(name, seed=7)(inputs)

    def train(net):
        optimizer = torch.optim.Adam(net.parameters(), lr=5e-3, foreach=True)
        losses = []
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                output = net(inputs)
            loss = (output.float() - target).square().mean() / target.var()
            loss.backward()
            for parameter_name, parameter in net.named_parameters():
                if ".parametrizations." in parameter_name:
                    assert parameter.grad is not None and parameter.grad.isfinite().all(), parameter_name
                    assert parameter.grad.abs().max() > 0, parameter_name
            optimizer.step()
            losses.append(loss.item())
        return losses[0], losses[-1]

    (first, last), (dense_first, dense_last) = train(build("HD-" + name, hd_basis=BASIS)), train(build(name))
    print(f"{name}: HD {first:.4f} -> {last:.4f}, dense {dense_first:.4f} -> {dense_last:.4f}")
    assert dense_last < 0.5 * dense_first, "the test problem is not learnable"
    assert last < 0.5 * first


@pytest.mark.parametrize("name", NETWORKS)
def test_state_dict_and_copies(name):
    net = build("HD-" + name, hd_basis=BASIS)
    other = build("HD-" + name, seed=9, hd_basis=BASIS)
    other.load_state_dict(net.state_dict(), strict=True)
    with torch.no_grad():
        expected = net(field())
        torch.testing.assert_close(other(field()), expected, atol=0, rtol=0)
        torch.testing.assert_close(copy.deepcopy(net)(field()), expected, atol=0, rtol=0)


@pytest.mark.parametrize("name", NETWORKS)
@pytest.mark.parametrize("level", [1, 3])
def test_activation_checkpointing_keeps_the_gradients(name, level):
    """checkpointing_level recomputes blocks, and with them the generated weights."""
    gradients = []
    for checkpointing_level in (0, level):
        net = build("HD-" + name, hd_basis=BASIS, checkpointing_level=checkpointing_level)
        net(field()).square().mean().backward()
        gradients.append({key: p.grad for key, p in net.named_parameters() if p.grad is not None})
    assert gradients[0].keys() == gradients[1].keys()
    for key, gradient in gradients[0].items():
        torch.testing.assert_close(gradient, gradients[1][key], atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("name", NETWORKS)
def test_model_parallel_annotations(name):
    """Shared over the polar ranks, which only split the degrees, on top of the dense groups."""
    dense = build(name)
    sharing = spherical_convs(dense)[0][1].weight.is_shared_mp
    for _, conv in spherical_convs(build("HD-" + name, hd_basis=BASIS)):
        for parameter in conv.parametrizations.weight.parameters():
            assert set(parameter.is_shared_mp) == {*sharing, "h"}
            if isinstance(sharing, dict):
                assert parameter.is_shared_mp["h"] == "sum"
            assert parameter.sharded_dims_mp == [None] * parameter.dim()


def test_options_reach_the_network():
    net = build("HD-SFNO", hd_basis=2, hd_degree_scale=30, hd_frequencies=4, hd_width=16, hd_depth=1)
    for _, conv in spherical_convs(net):
        network = conv.parametrizations.weight[0].network
        assert stored(conv).shape[-1] == 2 and network.degree_scale == 30
        assert [m.weight.shape for m in network.hidden if hasattr(m, "weight")] == [(16, 9)]


def test_frozen_processor_stays_frozen():
    net = build("HD-FCN3", hd_basis=BASIS, freeze_processor=True)
    assert not any(p.requires_grad for p in net.blocks.parameters())


@pytest.mark.parametrize("options, error", [
    ({}, TypeError),  # hd_basis is required
    ({"hd_basis": 0}, ValueError),
    ({"hd_basis": 2, "hd_frequency": 4}, TypeError),  # misspelled
])
def test_rejects_options(options, error):
    with pytest.raises(error):
        build("HD-SFNO", **options)


@pytest.mark.parametrize("options", [
    {"operator_type": "diagonal"},
    {"operator_type": "diagonal", "filter_type": "non-linear"},
])
def test_rejects_filters_without_a_weight_per_degree(options):
    try:
        build("SFNO", **options)
    except Exception as error:
        pytest.skip(f"this Makani version cannot build the dense network either: {error}")
    with pytest.raises(ValueError, match="HD needs one spectral weight|no linear spectral convolution"):
        build("HD-SFNO", hd_basis=2, **options)


@pytest.mark.parametrize("name", NETWORKS)
def test_registered_with_makani(name):
    """`nettype: HD-...` with the `hd_*` keys in the config is all Makani needs."""
    from makani.models import model_registry
    try:
        from makani.utils.params import ParamsBase
    except ImportError:
        from makani.utils.YParams import ParamsBase
    from networks import OPTIONS

    params = ParamsBase()
    indices = list(range(len(CHANNELS)))
    params.update_params({
        "nettype": "HD-" + name, "hd_basis": BASIS, **OPTIONS[name],
        "channel_names": CHANNELS, "aux_channel_names": [], "in_channels": indices, "out_channels": indices,
        "N_in_channels": len(CHANNELS), "N_out_channels": len(CHANNELS), "n_history": 0, "n_future": 0,
        "history_normalization_mode": "none", "normalization": "none", "add_zenith": False,
        "target": "default", "normalize_residual": False,  # only Makani 0.2 reads these
        "img_shape_x": SHAPE[0], "img_shape_y": SHAPE[1], "img_shape_x_resampled": SHAPE[0],
        "img_shape_y_resampled": SHAPE[1], "img_crop_shape_x": SHAPE[0], "img_crop_shape_y": SHAPE[1],
        "img_local_shape_x": SHAPE[0], "img_local_shape_y": SHAPE[1], "img_crop_offset_x": 0,
        "img_crop_offset_y": 0, "img_local_offset_x": 0, "img_local_offset_y": 0, "batch_size": 1,
    })
    assert "HD-" + name in model_registry.list_models()
    model = model_registry.get_model(params)
    assert len(spherical_convs(model)) == SPECTRAL_LAYERS[name]
    assert all(stored(conv).shape[-1] == BASIS for _, conv in spherical_convs(model))
