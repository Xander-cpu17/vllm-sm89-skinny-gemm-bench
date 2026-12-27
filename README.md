# RTX 4090 (SM89) skinny GEMM plan search for Qwen4-35B-A3B at TP=2 and TP=4

Scripts and raw results behind the kernel microbenchmark of the vLLM pull request
**[Perf][Qwen4Exp] Add SM89 TP=2 and TP=4 skinny GEMM plans for Qwen4-35B-A3B**.

The PR adds 7 shapes / 44 entries to `QWEN4_EXP_SM89_GEMM_PLANS` in
`vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`. This repository shows how those entries were
selected and lets anyone with RTX 4090s repeat the selection. The end-to-end serving runs, the GSM8K
runs and the unit tests are documented in the PR itself.

## Files

| Path | Content |
|---|---|
| `gemm_tune.py` | Config search, comparison with `F.linear`, accuracy check, re-measurement on every GPU |
| `shapes.py`, `shapes_fn.py` | List the BF16 linear layers of one rank at a given TP |
| `patch_table.py` | Writes the entries of `final.json` into `QWEN4_EXP_SM89_GEMM_PLANS` |
| `results/` | Raw output of the recorded run: `probe/`, `tune/`, `plans.json`, `verify/`, `final.json` |
| `shapes/` | Output of `shapes.py` for TP=2 and TP=4 |
| `RESULTS.md` | The results as tables |

## Recorded run

- 4x NVIDIA GeForce RTX 4090 24 GB in one host, no other GPU load
- vLLM `f84f11ae3dedb74b612164d9e80f2d8f25e67b83`, Python 3.13.18, `torch==2.14.0+cu132`,
  `nvidia-cutlass-dsl==4.8.0`
- `probe` took about 1 minute, `tune` about 12 minutes, `verify` under 1 minute (4 GPUs in parallel)

## Commands

The scripts need an environment with vLLM and `nvidia-cutlass-dsl` installed and idle GPUs.
From vLLM, `gemm_tune.py` uses only the kernel module
(`vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm`) and `current_stream`; it does not load a
model.

```bash
OUT=$PWD/out                      # a new directory
python gemm_tune.py probe  $OUT   # optional quick pass: M = 1, 2, 4 with a reduced config space
python gemm_tune.py tune   $OUT   # full search, writes $OUT/plans.json
python gemm_tune.py verify $OUT   # re-measures plans.json on every GPU, writes $OUT/final.json
python patch_table.py <vllm>/vllm/models/qwen4_exp/nvidia/low_latency_gemm.py $OUT/final.json patched.py
```

`GPUS=0,1,2,3` (the default) selects the GPUs. `probe` and `tune` run one job per `(K, M)` and spread
the jobs over the GPUs; `verify` runs the whole list on each GPU. A re-run skips finished jobs.

The shape listing starts the model with dummy weights on `TP` GPUs. It passes
`trust_remote_code=True`, which the Qwen4 tokenizer needs and which executes code from the model
repository, and it sets `VLLM_ALLOW_INSECURE_SERIALIZATION=1` for its own process, because
`apply_model` sends a function to the workers:

```bash
python shapes.py 2 shapes_tp2.json <model directory or Qwen/Qwen4-35B-A3B-FP8>
python shapes.py 4 shapes_tp4.json <model directory or Qwen/Qwen4-35B-A3B-FP8>
```

## Shapes

Local `(N, K)` shapes of the BF16 projections that change with TP (TP=2 and TP=4 from `shapes/`,
TP=1 from [vllm-project/vllm#73269](https://github.com/vllm-project/vllm/pull/73269)):

| Projection | Calls per step | TP=1 | TP=2 | TP=4 | Searched here |
|---|---:|---|---|---|---|
| `linear_attn.in_proj_ba` | 30 | `(64, 2048)` | `(32, 2048)` | `(16, 2048)` | TP=2, TP=4 |
| `linear_attn.in_proj_qkvz` | 30 | `(12288, 2048)` | `(6144, 2048)` | `(3072, 2048)` | TP=2, TP=4 |
| `self_attn.qkv_proj` (+ indexer Q/K) | 10 | `(9856, 2048)` | `(5248, 2048)` | `(3200, 2048)` | TP=2, TP=4 |
| `linear_attn.out_proj`, `self_attn.o_proj` | 40 | `(2048, 4096)` | `(2048, 2048)` | `(2048, 1024)` | TP=4; `(2048, 2048)` already has a plan |
| `mlp.shared_expert.gate_up_proj` | 40 | `(1024, 2048)` | `(512, 2048)` | `(256, 2048)` | TP=2; `(256, 2048)` already has the router plan |
| `mlp.shared_expert.down_proj` | 40 | `(2048, 512)` | `(2048, 256)` | `(2048, 128)` | TP=2, TP=4 |
| `lm_head` | 1 | `(248320, 2048)` | `(124160, 2048)` | `(62080, 2048)` | probe only |

The router, the hyper-connection projections, `shared_expert_gate` and `ple.kv_proj` have the same
shape at every TP and are not searched.

## Method

**Timing.** One measurement is one CUDA graph replay, timed on the GPU with `torch.cuda.Event` and
divided by the number of calls in the graph.

- cold: the graph holds up to 256 calls and each call reads a different copy of the weight, taken
  from a pool of at least 384 MB. Before every replay a 160 MB tensor is read (`sum()`) to push the
  pool out of the 72 MB L2 cache.
- hot: the graph holds 64 calls that read the same weight (8 calls for weights above 32 MB, which
  only applies to `lm_head`). There is no flush and the first replay is discarded.

**Comparison with `F.linear`.** The order is `F.linear -> CuTe -> CuTe -> F.linear` with 3 replays
each, repeated 5 times. This gives 30 samples per side; the medians are compared.

**Search (`tune`).** For every shape and every `M` in `{1, 2, 3, 4, 6, 8, 12, 16}`:

1. Every `SkinnyGemmConfig` of the search space is compiled and timed cold (3 replays). The space is
   `block_size` in `{32, 64, 128, 256}` x `vector_width` in `{2, 4, 8}` x `outputs_per_block` in
   `{1, 2, 4, 8}` x (`static_k = K` or `k_unroll` in `{1, 2, 4}`), reduced by the divisibility and
   size conditions in `configs()`. For the 7 shapes of the PR this is 129 to 172 configs per point.
2. The 5 fastest are compared with `F.linear` cold and hot as described above, and their accuracy is
   checked.
3. Of the candidates whose error is not larger than that of `F.linear`, the one with the best
   `min(cold ratio, hot ratio)` is taken. It is kept if that value is at least `1.03`.

**Accuracy (`Bench.error_ratio`).** For 3 seeds, the input is a column slice of a wider random
tensor (row stride `K + 64`) and the weight is random BF16. The max abs error of the kernel output
against `x.double() @ w.double().T` is divided by the same error of `F.linear`. The worst of the 3
ratios is stored as `err`; a candidate with `err > 1.0` is rejected.

**Re-measurement on every GPU (`verify`).** Each GPU repeats the cold and the hot comparison for
every entry of `plans.json`. `verify_min` is the smallest of the 8 ratios (4 GPUs x {cold, hot}).
Entries below `1.03` are dropped. The `cold` and `hot` values in `final.json` are the medians over
the 4 GPUs.

## Result of the recorded run

- `tune` kept 63 of 80 `(shape, M)` points in `plans.json`.
- `verify` kept 61 of them in `final.json`. It dropped `(5248, 2048)` at `M=6` (worst ratio `0.929x`)
  and `(6144, 2048)` at `M=1` (`1.028x`).
- 44 of the 61 belong to the 7 GDN/QSA shapes. These are the entries of the PR: the output of
  `patch_table.py`, regrouped by TP there.
- The other 17 belong to the shared-expert shapes. The PR leaves these shapes out, because adding
  their `M <= 2` entries (`patch_table.py --shared`) made end-to-end serving slower; the PR has the
  numbers.
- `lm_head` was `1.00x` to `1.03x` in the probe and stays on cuBLAS.

The kernel numbers quoted in the PR can be recomputed from the raw data:

```python
import json

rows = [r for r in json.load(open("results/final.json")) if not r["shared"]]
cold = [r["cold"][0] / r["cold"][1] for r in rows]
hot = [r["hot"][0] / r["hot"][1] for r in rows]
print(len(rows), f"cold {min(cold):.2f}x-{max(cold):.2f}x", f"hot {min(hot):.2f}x-{max(hot):.2f}x",
      f"worst of 4 GPUs {min(r['verify_min'] for r in rows):.3f}x", f"max error ratio {max(r['err'] for r in rows):.4f}")
# 44 cold 1.04x-9.44x hot 1.11x-7.71x worst of 4 GPUs 1.040x max error ratio 1.0000
```

## Notes

- If `OUT/shapes_tp2.json` or `OUT/shapes_tp4.json` exist, `gemm_tune.py` adds every shape listed
  there that is not in `SKIP` to the search, including shapes that already have a plan. The recorded
  run had no such files in `OUT` (the listing was made afterwards, as a check) and searched exactly
  the 10 shapes of `SHAPES`. This is why `shapes/` is kept apart from `results/`.
- The probe was recorded with an earlier revision of `gemm_tune.py` that still searched the two
  `lm_head` shapes. They were moved to `SKIP` before `tune`. `tune` and `verify` were run with the
  script published here.
- Comments, docstrings and console messages of the scripts were translated to English for
  publication. The code is otherwise unchanged: the syntax tree is identical apart from those string
  literals.
- The scripts were written with AI assistance. The runs were done on the hardware listed above.

## License

Apache-2.0, see `LICENSE`.
