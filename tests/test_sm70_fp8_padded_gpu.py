"""GPU test: a zero-padded block-FP8 layer matches the fp16 result.

The padding exists for shapes the 128 block refuses (Flash-Next's 320-wide
hyper-connection projections). Zero K columns must contribute nothing and the
dropped N rows must not leak into the output, so this compares against the fp16
linear the layer replaced, at the decode row count.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu


def _setup():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    import sglang  # noqa: F401  # the fp8 method imports engine types

    from sglang_restomod.quant import sm70_fp8_dense as dense
    from sglang_restomod.quant import sm70_fp8_dense_quant as comp

    dense.install()
    if not dense._method.can_use_sm70_turbomind_fp8([comp.BLOCK, comp.BLOCK]):
        pytest.skip("the TurboMind FP8 kernel is unavailable")
    return torch, comp


def _rel(a, b):
    return (a - b).float().norm() / b.float().norm()


def test_padded_n_matches_the_fp16_linear():
    torch, comp = _setup()
    torch.manual_seed(0)
    x = (torch.randn(4, 2560, device="cuda") * 0.5).to(torch.float16)
    ref = torch.nn.Linear(2560, 320, bias=True, device="cuda").to(torch.float16)
    want = ref(x).detach().clone()

    module = torch.nn.Linear(2560, 320, bias=True, device="cuda").to(torch.float16)
    module.load_state_dict(ref.state_dict())
    plan = comp.pad_plan(*module.weight.shape)
    assert plan == (384, 2560)
    comp.convert(module, plan)
    got = module(x)

    assert got.shape == want.shape
    assert got.dtype == torch.float16
    err = _rel(got, want)
    assert err < 4e-2, f"relative error {err:.4f} exceeds the 4e-2 budget"


def test_padded_k_matches_the_fp16_linear():
    torch, comp = _setup()
    torch.manual_seed(1)
    x = (torch.randn(4, 320, device="cuda") * 0.5).to(torch.float16)
    ref = torch.nn.Linear(320, 10240, bias=False, device="cuda").to(torch.float16)
    want = ref(x).detach().clone()

    module = torch.nn.Linear(320, 10240, bias=False, device="cuda").to(torch.float16)
    module.load_state_dict(ref.state_dict())
    plan = comp.pad_plan(*module.weight.shape)
    assert plan == (10240, 384)
    comp.convert(module, plan)
    got = module(x)

    assert got.shape == want.shape
    err = _rel(got, want)
    assert err < 4e-2, f"relative error {err:.4f} exceeds the 4e-2 budget"


def test_padded_output_rows_are_the_first_n():
    # A padded layer must return N rows, not N padded rows: downstream code
    # indexes the untruncated tensor.
    torch, comp = _setup()
    module = torch.nn.Linear(256, 320, bias=False, device="cuda").to(torch.float16)
    comp.convert(module, comp.pad_plan(*module.weight.shape))
    out = module(torch.randn(2, 256, device="cuda", dtype=torch.float16))
    assert out.shape == (2, 320)
