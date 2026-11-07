"""Admission rules for the post-load block-FP8 dense quantization.

The conversion itself is the same ``_quantize`` the LM head component uses and
is exercised on the GPU host; what is testable without a card is which layers
are allowed through, because a wrong admission either quantizes an expert
(the NVFP4 MoE path owns those) or a layer whose forward never reads
``quant_method``.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from sglang_restomod.quant import sm70_fp8_dense_quant as comp  # noqa: E402


class _UnquantizedLinearMethod:
    pass


class _Fp8LinearMethod:
    pass


def _layer(shape=(256, 256), dtype=torch.bfloat16, method=None):
    layer = types.SimpleNamespace()
    layer.weight = torch.nn.Parameter(
        torch.zeros(*shape, dtype=dtype), requires_grad=False
    )
    layer.quant_method = method or _UnquantizedLinearMethod()
    layer.output_size_per_partition = shape[0]
    return layer


def test_dense_unquantized_layer_is_admitted():
    assert comp._admitted("model.layers.0.self_attn.q_proj", _layer())


def test_expert_layers_are_refused():
    layer = _layer((128, 128))
    assert not comp._admitted("model.layers.0.mlp.experts.3.up_proj", layer)


def test_lm_head_is_refused():
    assert not comp._admitted("lm_head", _layer((128, 128)))


def test_unaligned_widths_are_refused():
    # 320 is the Flash-Next hyper-connection low-rank width: not a 128 multiple.
    assert not comp._admitted("model.layers.0.hc.down", _layer((320, 2560)))


def test_already_quantized_layer_is_refused():
    layer = _layer()
    layer.weight_block_size = [comp.BLOCK, comp.BLOCK]
    assert not comp._admitted("model.layers.0.self_attn.q_proj", layer)


def test_a_quantized_method_is_refused():
    layer = _layer(method=_Fp8LinearMethod())
    assert not comp._admitted("model.layers.0.self_attn.q_proj", layer)


def test_a_plain_linear_without_quant_method_is_refused():
    layer = types.SimpleNamespace(weight=torch.zeros(256, 256, dtype=torch.bfloat16))
    assert not comp._admitted("model.layers.0.mlp.dense", layer)


def test_a_real_nn_linear_is_admitted():
    # The model's non-LinearBase projections are plain nn.Linear; convert()
    # wraps their forward so quant_method.apply is reached.
    assert comp._admitted("model.layers.0.mlp.dense", torch.nn.Linear(256, 256).to(torch.bfloat16))


def test_a_plain_linear_is_not_admitted_when_unaligned():
    layer = torch.nn.Linear(320, 256).to(torch.bfloat16)
    assert not comp._admitted("model.layers.0.mlp.dense", layer)


def test_a_non_2d_weight_is_refused():
    layer = _layer((256,))
    assert not comp._admitted("model.layers.0.norm", layer)


def test_fp32_weight_is_refused():
    layer = _layer(dtype=torch.float32)
    assert not comp._admitted("model.layers.0.self_attn.q_proj", layer)


def _linear_base_instance(class_name):
    """An uninitialized engine module carrying only weight and quant_method."""
    linear = pytest.importorskip("sglang.srt.layers.linear")
    module = object.__new__(getattr(linear, class_name))
    torch.nn.Module.__init__(module)
    module.quant_method = _UnquantizedLinearMethod()
    return module


def test_a_row_parallel_linear_is_admitted_without_the_column_attribute():
    # RowParallelLinear is a LinearBase but never sets
    # output_size_per_partition; the old attribute check refused all 151 of
    # them on Flash-Next.
    layer = _linear_base_instance("RowParallelLinear")
    layer.weight = torch.nn.Parameter(torch.zeros(256, 256, dtype=torch.bfloat16))
    assert not hasattr(layer, "output_size_per_partition")
    assert comp._admitted("model.layers.0.self_attn.o_proj", layer)
    assert comp.refusal_reason("model.layers.0.self_attn.o_proj", layer) is None


def test_a_replicated_linear_stays_out_until_its_router_ab():
    # The router's forward is a fused kernel; the class is excluded on purpose.
    layer = _linear_base_instance("ReplicatedLinear")
    layer.weight = torch.nn.Parameter(torch.zeros(512, 2560, dtype=torch.bfloat16))
    assert not comp._admitted("model.layers.0.mlp.gate", layer)
    assert comp.refusal_reason("model.layers.0.mlp.gate", layer) == "replicated"


def test_pad_plan_covers_the_hyper_connection_widths():
    # 320 wide, 10240 in: the Flash-Next hyper-connection pair. 384 is the next
    # 128 multiple and costs 20%.
    assert comp.pad_plan(320, 10240) == (384, 10240)
    assert comp.pad_plan(10240, 320) == (10240, 384)
    # 864 and 1076 are the attention projections; both pad by under 8%.
    assert comp.pad_plan(864, 1152) == (896, 1152)
    assert comp.pad_plan(1152, 1076) == (1152, 1152)


def test_pad_plan_refuses_a_shape_that_wastes_too_much():
    # 160 -> 256 is +60%, 24 -> 128 is +433%; neither is worth the padding.
    assert comp.pad_plan(160, 2560) is None
    assert comp.pad_plan(24, 2560) is None
    # 288 -> 384 is +33%, still over the limit.
    assert comp.pad_plan(1152, 288) is None


def test_pad_plan_is_none_for_a_shape_that_already_fits():
    assert comp.pad_plan(256, 256) is None


def test_a_plain_linear_with_a_padded_shape_is_admitted_for_padding():
    layer = torch.nn.Linear(2560, 320).to(torch.bfloat16)
    assert not comp._admitted("model.layers.0.hc.down", layer)
    assert comp._pad_admitted("model.layers.0.hc.down", layer)


def test_padding_never_touches_experts_or_the_lm_head():
    expert = torch.nn.Linear(10240, 320).to(torch.bfloat16)
    assert not comp._pad_admitted("model.layers.0.mlp.experts.0.down", expert)
    assert not comp._pad_admitted("lm_head", expert)


def test_padding_refuses_a_linear_base_layer():
    # LinearBase forwards are fused in the engine; a padded weight would
    # disagree with the slicing the engine does.
    class _Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros(320, 2560, dtype=torch.bfloat16), requires_grad=False
            )
            self.quant_method = _UnquantizedLinearMethod()
            self.output_size_per_partition = 320

        def forward(self, x):
            return x

    layer = _Base()
    assert comp._is_linear_base(layer)
    assert not comp._pad_admitted("model.layers.0.hc.down", layer)
