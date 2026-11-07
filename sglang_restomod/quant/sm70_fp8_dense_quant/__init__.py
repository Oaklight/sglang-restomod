"""Quantize a BF16 checkpoint's dense linears to block FP8 after load.

A BF16 model on SM70 reads two bytes per dense weight on every decode step,
and those GEMMs are bandwidth-bound at M=1..4, so the byte count is the cost.
The block-FP8 path in ``fp8_dense`` already serves the 27B; this component
extends it to checkpoints that ship dense weights in BF16.

Measured on one V100, K=2560, random weights, block 128 (issue #95):

| M | N | fp16 linear | TurboMind FP8 | speedup |
|---:|---:|---:|---:|---:|
| 1 | 3072 | 25.9 us | 19.6 us | 1.32 |
| 4 | 3072 | 30.2 us | 19.4 us | 1.56 |
| 4 | 1280 | 23.9 us | 15.8 us | 1.51 |
| 1 | 62080 | 476.9 us | 198.8 us | 2.40 |

In the engine on Flash-Next NVFP4 (4x V100, TP4): the four 473 us LM-head
launches per step become one 0.84 ms TurboMind GEMM, 32.79 -> 31.54 ms/step.

Admission is deliberately narrow: a layer is converted only when its weight is
2-D BF16/FP16, both sides are a multiple of the 128 block, the layer is not an
expert and not the LM head, and its quantization method is the engine's
unquantized one. Everything else keeps its original path.

``RowParallelLinear`` and ``ReplicatedLinear`` are ``LinearBase`` too, but only
``ColumnParallelLinear`` sets ``output_size_per_partition``. The predicate now
checks the class instead of that one attribute, which is what kept Flash-Next's
151 row-parallel modules on bf16. ``ReplicatedLinear`` stays excluded: it
carries the MoE router, whose forward is a fused kernel, so its conversion
needs a numeric A/B of its own.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

BLOCK = 128
SKIP_PREFIX = ("experts",)
SKIP_SUFFIX = ("lm_head",)
# ReplicatedLinear carries the MoE router and the PLE/QSA key-value
# projections. The router's forward is a fused Triton kernel, so its weight
# conversion needs a numeric A/B of its own; keep the class on its path for
# now. The RowParallelLinear family is the group this component was missing.
SKIP_TYPES = ("ReplicatedLinear",)
ENV_DETAILS = "SGLANG_SM70_FP8_DENSE_QUANT_DETAILS"
# A padded shape may grow only by this fraction. The block is 128, so a 320-wide
# hyper-connection projection needs 384 rows (+20%); a 160-wide one would need
# 256 (+60%) and is refused.
PAD_LIMIT = 0.25

_LINEAR_BASE = None
_LINEAR_BASE_READY = False


def _admitted(name: str, module) -> bool:
    """Return whether this module is a dense linear this component may convert."""
    if not name:
        return False
    if any(part in name for part in SKIP_PREFIX):
        return False
    if any(name.endswith(suffix) for suffix in SKIP_SUFFIX):
        return False
    if type(module).__name__ in SKIP_TYPES:
        return False
    weight = getattr(module, "weight", None)
    if weight is None or weight.dim() != 2:
        return False
    if weight.dtype not in (torch.float16, torch.bfloat16):
        return False
    if getattr(module, "weight_block_size", None) == [BLOCK, BLOCK]:
        return False
    if not (_is_linear_base(module) or isinstance(module, torch.nn.Linear)):
        return False
    if _is_linear_base(module) and "Unquantized" not in type(
        module.quant_method
    ).__name__:
        return False
    n, k = weight.shape
    return n % BLOCK == 0 and k % BLOCK == 0


def pad_plan(n: int, k: int) -> tuple[int, int] | None:
    """Shape to pad to, when the 128 block forces it and the waste is small.

    Zero padding is exact: extra K columns contribute zero products, extra N
    rows are dropped from the output. Only plain ``nn.Linear`` modules take
    this path; ``LinearBase`` forward methods are fused in the engine and a
    padded weight would silently disagree with their slicing.
    """
    n_pad = (n + BLOCK - 1) // BLOCK * BLOCK
    k_pad = (k + BLOCK - 1) // BLOCK * BLOCK
    if (n_pad, k_pad) == (n, k):
        return None
    if n_pad * k_pad > n * k * (1.0 + PAD_LIMIT):
        return None
    return n_pad, k_pad


def _pad_admitted(name: str, module) -> bool:
    """Whether a module refused by shape may be converted through zero padding."""
    if not name:
        return False
    if any(part in name for part in SKIP_PREFIX):
        return False
    if any(name.endswith(suffix) for suffix in SKIP_SUFFIX):
        return False
    if type(module).__name__ in SKIP_TYPES:
        return False
    if _is_linear_base(module) or not isinstance(module, torch.nn.Linear):
        return False
    weight = getattr(module, "weight", None)
    if weight is None or weight.dim() != 2:
        return False
    if weight.dtype not in (torch.float16, torch.bfloat16):
        return False
    if getattr(module, "weight_block_size", None) == [BLOCK, BLOCK]:
        return False
    return pad_plan(*weight.shape) is not None


def _is_linear_base(module) -> bool:
    """True for the engine's ``LinearBase`` family.

    ``output_size_per_partition`` is set only by ``ColumnParallelLinear``;
    checking for it alone refuses ``RowParallelLinear`` and
    ``ReplicatedLinear``, which are ``LinearBase`` too. That misclassification
    is why Flash-Next's 151 row-parallel modules stayed on bf16. The import is
    lazy so the CPU tests do not need the engine.
    """
    global _LINEAR_BASE, _LINEAR_BASE_READY
    if not _LINEAR_BASE_READY:
        try:
            from sglang.srt.layers.linear import LinearBase
        except ImportError:
            _LINEAR_BASE = None
        else:
            _LINEAR_BASE = LinearBase
        _LINEAR_BASE_READY = True
    if _LINEAR_BASE is not None and isinstance(module, _LINEAR_BASE):
        return True
    # Test doubles and out-of-tree linear classes keep the old duck check.
    return hasattr(module, "quant_method") and hasattr(
        module, "output_size_per_partition"
    )


def _plain_linear_forward(self, x):
    """Forward for a converted ``nn.Linear``: route through the FP8 method."""
    return self.quant_method.apply(self, x, self.bias)


def _padded_linear_forward(self, x):
    """Forward for a zero-padded ``nn.Linear``: pad K in, slice N out.

    The prepared weight is not (N, K) any more - the TurboMind layout packs it -
    so the padded input width is recorded on the module, not read off the
    parameter.
    """
    k = self.sm70_fp8_padded_in_features
    if x.shape[-1] != k:
        pad = torch.zeros(
            *x.shape[:-1], k - x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat((x, pad), dim=-1)
    out = self.quant_method.apply(self, x, self._sm70_pad_bias)
    return out[..., : self.sm70_fp8_out_features]


def convert(module, plan: tuple[int, int] | None = None) -> bool:
    """Quantize one admitted layer in place and point it at the FP8 method.

    With ``plan``, the weight is copied into a zero-padded [n_pad, k_pad]
    buffer first and the forward pads the input and slices the output.
    """
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    from sglang_restomod.quant.sm70_fp8_lm_head import _quantize

    plain = not _is_linear_base(module)
    weight = module.weight.data.to(torch.float16)
    out_features = weight.shape[0]
    if plan is not None:
        n_pad, k_pad = plan
        padded = torch.zeros(
            (n_pad, k_pad), dtype=weight.dtype, device=weight.device
        )
        padded[: weight.shape[0], : weight.shape[1]] = weight
        weight = padded
    q, scale = _quantize(weight)

    class _Config:
        weight_block_size = [BLOCK, BLOCK]

    method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    method.quant_config = _Config()
    method.use_sm70_turbomind = True

    module.weight = torch.nn.Parameter(q, requires_grad=False)
    module.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
    module.weight_block_size = [BLOCK, BLOCK]
    module.orig_dtype = torch.float16
    module.output_size_per_partition = q.shape[0]
    module.input_size_per_partition = q.shape[1]
    module.quant_method = method
    method.process_weights_after_loading(module)
    if plan is not None:
        bias = getattr(module, "bias", None)
        padded_bias = None
        if bias is not None:
            padded_bias = torch.zeros(
                q.shape[0], dtype=bias.dtype, device=bias.device
            )
            padded_bias[: bias.shape[0]] = bias
        module._sm70_pad_bias = padded_bias
        module.sm70_fp8_out_features = out_features
        module.sm70_fp8_padded_in_features = plan[1]
        module.forward = _padded_linear_forward.__get__(module, type(module))
    elif plain:
        module.forward = _plain_linear_forward.__get__(module, type(module))
    return True


def quantize_dense_linears(model) -> tuple[int, int]:
    """Convert every admitted layer; return (converted, refused).

    A layer whose shape misses the 128 block is tried again through a
    zero-padded weight when ``pad_plan`` admits the waste, which is the only
    route the hyper-connection low-rank projections (320 wide) have.
    """
    converted = refused = padded = 0
    for name, module in model.named_modules():
        plan = None
        if _admitted(name, module):
            pass
        elif _pad_admitted(name, module):
            plan = pad_plan(*module.weight.shape)
        else:
            continue
        try:
            convert(module, plan)
            converted += 1
            padded += plan is not None
        except Exception as exc:  # noqa: BLE001 - one bad layer must not stop the rest
            refused += 1
            logger.warning(
                "sm70_fp8_dense_quant: %s stays on its original path (%s)", name, exc
            )
    return converted, refused, padded


def weight_holder_types(model) -> dict[str, int]:
    """Count the module types that carry a 2-D float weight.

    Logged once so a launch says which layer classes the admission saw, instead
    of only how many it converted.
    """
    counts: dict[str, int] = {}
    for _name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        if weight.dtype not in (torch.float16, torch.bfloat16):
            continue
        key = type(module).__name__
        counts[key] = counts.get(key, 0) + 1
    return counts


def refusal_reason(name: str, module) -> str | None:
    """Return why ``_admitted`` refuses this module, or None when it admits it.

    Kept next to ``_admitted`` so the log explains a count instead of leaving
    the reader to guess which of six checks rejected a layer.
    """
    if not name:
        return "unnamed"
    if any(part in name for part in SKIP_PREFIX):
        return "expert"
    if any(name.endswith(suffix) for suffix in SKIP_SUFFIX):
        return "lm_head"
    if type(module).__name__ in SKIP_TYPES:
        return "replicated"
    weight = getattr(module, "weight", None)
    if weight is None or weight.dim() != 2:
        return "no-2d-weight"
    if weight.dtype not in (torch.float16, torch.bfloat16):
        return "dtype"
    if getattr(module, "weight_block_size", None) == [BLOCK, BLOCK]:
        return "already-fp8"
    if not (_is_linear_base(module) or isinstance(module, torch.nn.Linear)):
        return "not-a-linear"
    if _is_linear_base(module) and "Unquantized" not in type(
        module.quant_method
    ).__name__:
        return "method:" + type(module.quant_method).__name__
    n, k = weight.shape
    if n % BLOCK or k % BLOCK:
        return f"shape:{n}x{k}"
    return None


def admission_report(model) -> dict[str, dict[str, int]]:
    """Per module type, how many layers each refusal reason accounts for."""
    report: dict[str, dict[str, int]] = {}
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        if weight.dtype not in (torch.float16, torch.bfloat16):
            continue
        key = type(module).__name__
        bucket = report.setdefault(key, {})
        reason = refusal_reason(name, module) or "admitted"
        bucket[reason] = bucket.get(reason, 0) + 1
    return report


def admission_details(model) -> list[str]:
    """One line per 2-D float weight, for the env-gated log.

    The report aggregates by type; this names the modules behind a refusal so
    a budget can say which projection stayed on bf16.
    """
    rows = []
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        if weight.dtype not in (torch.float16, torch.bfloat16):
            continue
        reason = refusal_reason(name, module)
        rows.append(
            f"{name} type={type(module).__name__} "
            f"shape={tuple(weight.shape)} "
            f"{'admitted' if reason is None else reason}"
        )
    return rows


def install() -> bool:
    """Quantize the dense linears once, after the model weights are loaded."""
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.model_executor.model_runner import ModelRunner

    from sglang_restomod.quant.sm70_fp8_dense import _method as kernels

    if not getattr(Fp8LinearMethod.apply, "_restomod_sm70", False):
        logger.warning("sm70_fp8_dense_quant: fp8_dense is not installed, skipped")
        return False
    if not kernels.can_use_sm70_turbomind_fp8([BLOCK, BLOCK]):
        logger.warning("sm70_fp8_dense_quant: the TurboMind FP8 kernel is unavailable")
        return False

    original = ModelRunner.load_model
    if getattr(original, "_restomod_fp8_dense_quant", False):
        return False

    def load_model(self):
        result = original(self)
        try:
            # The report runs first: after conversion the admitted layers read
            # as already-fp8.
            report = admission_report(self.model)
            if os.environ.get(ENV_DETAILS, "").strip().lower() in (
                "1",
                "true",
                "on",
                "yes",
            ):
                for line in admission_details(self.model):
                    logger.info("sm70_fp8_dense_quant: %s", line)
            converted, refused, padded = quantize_dense_linears(self.model)
            logger.info(
                "sm70_fp8_dense_quant: %d dense linears quantized to block FP8 "
                "(%d through zero padding), %d refused; admission by type: %s",
                converted,
                padded,
                refused,
                report,
            )
        except Exception as exc:  # noqa: BLE001 - a BF16 server beats a dead one
            logger.warning("sm70_fp8_dense_quant: skipped (%s)", exc)
        return result

    load_model._restomod_fp8_dense_quant = True
    ModelRunner.load_model = load_model
    return True


def register() -> None:
    """Component entry point."""
    install()
