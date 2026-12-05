"""CPU tests of the simulated INT8 W8A8 linear module (no CUDA)."""

import pytest
import torch
import torch.nn.functional as F

from int8_simulation import (ErrorAccumulator, Int8SimulationMode, hadamard, quantize_rows, rotate,
                             simulated_int8_linear)


def integer_reference(x, weight, bias=None):
    """Exact integer product of the same quantization, rescaled in float64, then rounded to x's dtype."""
    qx, sx = quantize_rows(x.reshape(-1, x.shape[-1]))
    qw, sw = quantize_rows(weight)
    product = (qx.long() @ qw.long().T).double() * sx.double() * sw.double().reshape(1, -1)
    if bias is not None:
        product = product + bias.double()
    return product.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])


def sample(rows=37, k=96, n=80, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, k, generator=generator).to(torch.bfloat16)
    weight = (torch.randn(n, k, generator=generator) * 0.05).to(torch.bfloat16)
    x[3] *= 40          # outlier row
    x[:, 5] *= 25       # outlier input channel
    x[7] = 0            # all-zero row
    weight[11] *= 30    # outlier output channel
    return x, weight


def test_quantize_rows_range_and_zero_rows():
    x, _ = sample()
    q, scale = quantize_rows(x)
    assert q.abs().max() <= 127 and torch.equal(q, q.round())
    assert torch.all(q[7] == 0) and scale[7].item() > 0
    assert torch.equal(q.abs().amax(dim=1)[torch.arange(len(q)) != 7], torch.full((len(q) - 1,), 127.0))


@pytest.mark.parametrize("with_bias", [False, True])
def test_matches_integer_product_within_one_bf16_rounding(with_bias):
    x, weight = sample()
    bias = torch.randn(weight.shape[0]).to(torch.bfloat16) if with_bias else None
    expected = integer_reference(x, weight, bias).float()
    actual = simulated_int8_linear(x, weight, bias).float()
    # The simulation rounds the integer product to bfloat16 once before the rescale and bias (relative 2**-8 of the
    # product); that shift can move the final bfloat16 rounding across a boundary, so the result may differ by one
    # bfloat16 ulp (relative 2**-7).
    product = integer_reference(x, weight).float()
    tolerance = 2.0**-8 * product.abs() + 2.0**-7 * expected.abs() + 1e-6
    assert torch.all((actual - expected).abs() <= tolerance)
    assert torch.all(actual[7] == (bias.float() if with_bias else 0))


def test_close_to_bf16_without_outliers_and_worse_with_an_outlier_channel():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(64, 256, generator=generator).to(torch.bfloat16)
    weight = (torch.randn(128, 256, generator=generator) * 0.05).to(torch.bfloat16)

    def relative_error(inputs):
        reference = F.linear(inputs.float(), weight.float())
        simulated = simulated_int8_linear(inputs, weight).float()
        return ((simulated - reference).norm() / reference.norm()).item()

    plain = relative_error(x)
    assert 0 < plain < 0.02
    # One large input channel inflates every per-row activation scale: the known weakness of per-row INT8.
    outlier = x.clone()
    outlier[:, 5] *= 25
    assert relative_error(outlier) > 2 * plain


def test_row_chunking_does_not_change_the_result():
    x, weight = sample(rows=53)
    whole = simulated_int8_linear(x, weight, chunk_rows=4096)
    assert torch.equal(simulated_int8_linear(x, weight, chunk_rows=7), whole)
    assert torch.equal(simulated_int8_linear(x.reshape(1, 53, -1), weight, chunk_rows=5).reshape(53, -1), whole)


def test_mode_intercepts_only_listed_parameters_and_counts_per_forward():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32, bias=False), torch.nn.Linear(32, 8))
    model = model.to(torch.bfloat16)
    x = torch.randn(9, 16).to(torch.bfloat16)
    plain_second = model[1](model[0](x))
    mode = Int8SimulationMode([model[0].weight])
    model.register_forward_pre_hook(lambda module, args: mode.begin_forward())
    with mode:
        first = model(x)
        model(x)
    mode.finish()
    hidden = simulated_int8_linear(x, model[0].weight)
    assert torch.equal(first, model[1](hidden))          # second layer: plain linear, bitwise
    assert not torch.equal(first, plain_second)
    report = mode.report()
    assert report["calls"] == 2 and report["calls_per_forward"] == [1, 1] and report["targets"] == 1
    assert report["targets_per_forward"] == [1, 1]


def test_repeated_calls_of_one_target_count_once_for_coverage():
    linear = torch.nn.Linear(8, 8, bias=False).to(torch.bfloat16)
    mode = Int8SimulationMode([linear.weight])
    with mode:
        mode.begin_forward()
        for chunk in torch.ones(6, 8, dtype=torch.bfloat16).split(2):  # row chunks, like feed-forward chunking
            linear(chunk)
    mode.finish()
    assert mode.report()["calls_per_forward"] == [3] and mode.report()["targets_per_forward"] == [1]


def test_mode_raises_when_a_forward_misses_a_target():
    linear = torch.nn.Linear(8, 8, bias=False).to(torch.bfloat16)
    other = torch.nn.Linear(8, 8, bias=False).to(torch.bfloat16)
    mode = Int8SimulationMode([linear.weight, other.weight])
    with mode:
        mode.begin_forward()
        linear(torch.ones(2, 8, dtype=torch.bfloat16))
        with pytest.raises(RuntimeError, match="intercepted 1 of 2"):
            mode.begin_forward()


def test_without_mode_nothing_changes():
    linear = torch.nn.Linear(16, 24).to(torch.bfloat16)
    x = torch.randn(5, 16).to(torch.bfloat16)
    before = linear(x)
    mode = Int8SimulationMode([linear.weight])
    with mode:
        linear(x)
    assert torch.equal(linear(x), before)


def test_rejects_empty_targets_and_bad_chunks():
    with pytest.raises(ValueError):
        Int8SimulationMode([])
    x, weight = sample()
    with pytest.raises(ValueError):
        simulated_int8_linear(x, weight, chunk_rows=0)


def test_hadamard_is_orthonormal_and_rotation_preserves_the_product():
    h = hadamard(256)
    assert torch.allclose(h @ h.T, torch.eye(256), atol=1e-6)
    with pytest.raises(ValueError):
        hadamard(96)
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(10, 512, generator=generator)
    w = torch.randn(24, 512, generator=generator)
    assert torch.allclose(rotate(x, 256) @ rotate(w, 256).T, x @ w.T, atol=1e-3, rtol=1e-4)
    assert torch.equal(rotate(x, 0), x)
    with pytest.raises(ValueError):
        rotate(torch.randn(2, 300), 256)


def test_convrot_matches_its_integer_reference():
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(33, 512, generator=generator).to(torch.bfloat16)
    weight = (torch.randn(40, 512, generator=generator) * 0.05).to(torch.bfloat16)
    qx, sx = quantize_rows(rotate(x, 256))
    qw, sw = quantize_rows(rotate(weight, 256))
    expected = ((qx.long() @ qw.long().T).double() * sx.double() * sw.double().reshape(1, -1)).to(torch.bfloat16)
    actual = simulated_int8_linear(x, weight, rotation_group=256, chunk_rows=8).float()
    product = ((qx.long() @ qw.long().T).double() * sx.double() * sw.double().reshape(1, -1)).float()
    tolerance = 2.0**-8 * product.abs() + 2.0**-7 * expected.float().abs() + 1e-6
    assert torch.all((actual - expected.float()).abs() <= tolerance)


def test_convrot_reduces_the_error_of_an_outlier_channel():
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(64, 512, generator=generator).to(torch.bfloat16)
    x[:, 5] *= 40
    weight = (torch.randn(128, 512, generator=generator) * 0.05).to(torch.bfloat16)
    reference = F.linear(x.float(), weight.float())

    def error(group):
        simulated = simulated_int8_linear(x, weight, rotation_group=group).float()
        return ((simulated - reference).norm() / reference.norm()).item()

    assert error(256) < 0.5 * error(0)


def test_statistics_sample_chunks_and_label_targets():
    torch.manual_seed(5)
    first = torch.nn.Linear(256, 256, bias=False).to(torch.bfloat16)
    second = torch.nn.Linear(256, 256, bias=False).to(torch.bfloat16)
    mode = Int8SimulationMode({"a": first.weight, "b": second.weight}, chunk_rows=4, stats_every=2)
    x = torch.randn(16, 256).to(torch.bfloat16)
    with mode:
        mode.begin_forward()
        second(first(x))
        mode.begin_forward()
        second(first(x))
    mode.finish()
    report = mode.report()
    assert report["target_names"] == ["a", "b"] and len(report["relative_error_per_forward"]) == 2
    assert all(0 < value < 0.05 for row in report["relative_error_per_forward"] for value in row)
    accumulator = ErrorAccumulator()
    assert accumulator.relative() is None
    with pytest.raises(ValueError):
        Int8SimulationMode([first.weight], rotation_group=128)


def test_regular_hadamard_is_orthonormal_and_matches_comfy_kitchen():
    from int8_simulation import regular_hadamard

    h = regular_hadamard(256)
    assert torch.allclose(h @ h.T, torch.eye(256), atol=1e-6)
    with pytest.raises(ValueError):
        regular_hadamard(128)
    kitchen = pytest.importorskip("comfy_kitchen.tensor.int8_utils")
    assert torch.equal(h, kitchen._build_hadamard(256))


def test_fake_quantizers_round_trip_and_finer_groups_reduce_error():
    from int8_simulation import fake_quant_asymmetric, fake_quant_symmetric

    generator = torch.Generator().manual_seed(6)
    values = torch.randn(16, 1024, generator=generator)
    values[:, 7] *= 30
    error = lambda approx: ((approx - values).norm() / values.norm()).item()
    assert error(fake_quant_symmetric(values, 128)) < error(fake_quant_symmetric(values, 0))
    assert error(fake_quant_asymmetric(values, 128)) < error(fake_quant_asymmetric(values, 1024))
    plain = torch.randn(16, 1024, generator=generator)
    assert ((fake_quant_asymmetric(plain, 1024) - plain).norm() / plain.norm()).item() < 0.01
    exact = torch.tensor([[-1.0, 0.0, 0.5, 1.0]])
    assert torch.allclose(fake_quant_symmetric(exact, 0), exact, atol=1 / 127)


def test_scheme_comparison_leaves_outputs_unchanged_and_ranks_schemes():
    from int8_simulation import COMPARISON_SCHEMES, SchemeComparisonMode

    torch.manual_seed(7)
    linear = torch.nn.Linear(1024, 256, bias=False).to(torch.bfloat16)
    x = torch.randn(64, 1024)
    x[:, 3] *= 40  # outlier input channel
    x = x.to(torch.bfloat16)
    expected = linear(x)
    mode = SchemeComparisonMode({"layer": linear.weight}, forwards=[0], chunk_rows=16, sample_chunks=(0, -1))
    with mode:
        mode.begin_forward()
        actual = linear(x)
        mode.begin_forward()  # forward 1 is not sampled
        linear(x)
    mode.finish()
    assert torch.equal(actual, expected)
    errors = mode.report()["relative_error"]["0"]["layer"]
    assert set(errors) == set(COMPARISON_SCHEMES) and list(mode.report()["relative_error"]) == ["0"]
    assert errors["w8a16_uint8_g1024"] < errors["w8a8_row_channel"]
    assert errors["w8a8_ag128_channel"] < errors["w8a8_row_channel"]


def test_effective_group_falls_back_to_a_dividing_power_of_two():
    from int8_simulation import effective_group, fake_quant_asymmetric

    assert effective_group(5376, 1024) == 256 and effective_group(7168, 1024) == 1024
    assert effective_group(14336, 128) == 128 and effective_group(300, 0) == 300
    assert fake_quant_asymmetric(torch.randn(4, 5376), 1024).shape == (4, 5376)


def test_grouped_simulation_matches_its_dequantized_reference_and_beats_rowwise():
    from int8_simulation import Int8SimulationMode, fake_quant_symmetric, regular_hadamard, simulated_grouped_linear

    generator = torch.Generator().manual_seed(8)
    x = torch.randn(40, 512, generator=generator)
    x[:, 9] *= 40
    x = x.to(torch.bfloat16)
    weight = (torch.randn(96, 512, generator=generator) * 0.05).to(torch.bfloat16)
    h = regular_hadamard(256)
    rot = lambda v: (v.float().reshape(*v.shape[:-1], -1, 256) @ h).reshape(v.shape)
    expected = fake_quant_symmetric(rot(x), 128) @ fake_quant_symmetric(rot(weight), 128).T
    actual = simulated_grouped_linear(x, weight, chunk_rows=16, column_chunk=32).float()
    assert torch.allclose(actual, expected, rtol=2e-2, atol=1e-3)
    assert torch.get_float32_matmul_precision() == "highest"
    reference = x.float() @ weight.float().T
    grouped = ((actual - reference).norm() / reference.norm()).item()
    rowwise = ((simulated_int8_linear(x, weight, rotation_group=256).float() - reference).norm()
               / reference.norm()).item()
    assert grouped < rowwise
    linear = torch.nn.Linear(512, 96, bias=False).to(torch.bfloat16)
    mode = Int8SimulationMode({"l": linear.weight}, rotation_group=256, group_size=128)
    with mode:
        mode.begin_forward()
        linear(x)
    mode.finish()
    assert mode.report()["scheme"] == "convrot256_regular_activation_g128_weight_g128"
    with pytest.raises(ValueError):
        Int8SimulationMode({"l": linear.weight}, rotation_group=0, group_size=128)
