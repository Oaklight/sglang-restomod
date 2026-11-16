# 2026-11-16 — 1Cat's vLLM: what it has that we do not, ranked for prefill

Status: **partial**. Three artifact facts established; no arm of the study has run
yet, so every delta below is "not yet tested". The one number that circulates as a
gap — 17.1% — is shown here to be a cross-host, cross-window ratio and is **not**
a finding under the study protocol
([`2026-11-16-competitor-study-protocol.md`](2026-11-16-competitor-study-protocol.md)).

Scope: **prefill only**. Decode is level within 2.7% (126.2 vs 129.6 tok/s,
served arm), so decode-only differences are out of scope this round and are named
as excluded rather than omitted: TileLang GEMV (#301), QPN8 (#306), MTP draft
graphs, and the M=1 GEMV plans.

## What is measured, and from where

| number | value | source | valid? |
|---|---|---|---|
| 1Cat prefill | 4825 tok/s (849 ms, 4121 prompt tokens) | this lane, lambda1 GPUs 4-7, 2026-11-15 ~08:44, median of 3, run 0 discarded (JIT; spread 47.5% with it) | **host and window differ from ours** |
| our prefill, served arm | 4001 tok/s (1030 ms) | lambda4 4-7, 2026-11-16, performance-tuner's arm | same host as no 1Cat arm |

The 17.1% therefore compares **lambda1 yesterday morning** against **lambda4
today**. Under the protocol that is a ratio awaiting controls, not a gap. Nothing
in this page treats it as a measured deficit.

## Artifact fact 1 — their arithmetic is not the cheaper class

`Qwen3.8-Flash-Next-NVFP4`, `config.json` → `quantization_config`:
`quant_method: modelopt`, `quant_algo: NVFP4`, weights and input activations
4-bit float, `group_size: 16`, producer `modelopt 0.46.0`. The engine is started
with `quantization=modelopt_fp4` and **no** quantization flag on the command line:
the artifact decides.

The ignore list has **13 entries**: `model.embed_tokens`, `mtp.*`, `model.mtp.*`,
`*.self_attn.*`, `*.linear_attn.*`, `*.mlp.gate*`, shared expert, `lm_head`, the
PLE modules and the visual tower. So in their build **only the routed-expert MLP
projections are 4-bit**; attention projections, linear attention, the router, the
shared expert, the LM head and MTP all run **fp16**.

Ours runs NVFP4 experts **plus block-128 fp8 on 98 dense linears plus an fp8 LM
head**. On this evidence we run lower precision on *more* tensors, so "their
arithmetic is cheaper and part of the 17% is arithmetic" is not supported. The
testable version is the opposite: **at prefill M=4096 our W8A16 fp8 path may be
slower than their plain fp16 s884gemm**, because at large M the GEMM is
compute-bound and dequantisation is overhead rather than a bandwidth saving.

## Artifact fact 2 — their prefill is graph-captured and ours is not

From their launch log:

```text
Using SM70 Flash-V100 0.0.3 compile CUDA graph policy: mode=VLLM_COMPILE,
  cudagraph_mode=FULL_AND_PIECEWISE, capture_sizes=(1, 2, 4, 5, 8, 9, 18)
Extending SM70 Flash-V100 0.0.3 compile range endpoint to 8193 for CUDA graph capture
Enabled custom fusions: norm_quant, act_quant
```

Ours launches with `--cuda-graph-backend-prefill=disabled`. So they run inductor
`VLLM_COMPILE` with piecewise graphs across the prefill range and fused
norm/act-quant, and we run eager prefill with separate norm and quant kernels.

**The ceiling is bounded by our own measurement, not asserted:** inside the
844.4 ms prefill span, kernel sum equals union (779.7 ms), so only **64.7 ms
(7.7%)** is host gap that a graph could remove.

## The ranked table

| # | candidate difference | evidence | expected prefill effect | measured delta | bound |
|---|---|---|---|---|---|
| 1 | Dense path: our fp8 W8A16 + bf16 remnants vs their fp16 `s884gemm` | our family table: fp8_dense 89.5 ms + volta_gemm 107.0 ms = 196.5 ms of an 844.4 ms window (23.3%); their dense is fp16 per the ignore list | direction **unknown**; if fp8 is the slower arithmetic at M=4096, matching fp16 efficiency buys up to ~10% | not yet tested | 196.5 ms is the bucket; ~10% of prefill is the ceiling if the delta is the whole bucket |
| 2 | Prefill piecewise CUDA graph (`FULL_AND_PIECEWISE`, range to 8193) vs our `--cuda-graph-backend-prefill=disabled` | their launch log; our flag | launch overhead only | not yet tested | **≤64.7 ms (7.7%)** from our union measurement |
| 3 | Compile fusions `norm_quant`, `act_quant` vs our separate norm + quant | their launch log: `Enabled custom fusions: norm_quant, act_quant`; our norm family 28.7 ms (3.4%) | fuses two kernels per norm site | not yet tested | ~3% of the window |
| 4 | `max_num_batched_tokens 8192` vs our chunk 4096 | both launch configs | none for a 4096-token request — one chunk either way | excluded | — |

## The one I would test first

**#1, the dense path**, not #2. Reason: #2's ceiling is already fixed at 7.7% by
our own union measurement, so the best possible outcome is bounded and small;
#1's bucket is 23.3% of the window and its **direction is genuinely unknown** —
our fp8 may be winning or losing at this M, and nobody has measured which. It is
a one-flag A/B on the same arm (`fp8_dense` off for the dense linears) in one
window, and its outcome decides whether the next work is a kernel fix or nothing.

If the lead prefers the launch-side cost settled first because it is one flag and
one line, #2 is also a same-window A/B; the table carries whichever is chosen.

## What this page does not say

- It does not say we are 17.1% behind: that number spans two hosts and two
  windows.
- It does not say their quantization is lighter or heavier overall; it says which
  tensors are 4-bit on each side, and that the "they use lower precision" premise
  fails.
- It does not rank decode differences, and it names them as excluded.
- It does not claim any measured delta. Every row is "not yet tested" until an
  arm runs under the protocol.
