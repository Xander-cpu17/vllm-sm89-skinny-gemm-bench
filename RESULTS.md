# Results

Generated from the JSON files in `results/`. Times are microseconds per call.

## Entries added by the PR

44 entries on 7 shapes; cold 1.04x–9.44x, hot 1.11x–7.71x; worst of 4 GPUs x {cold, hot}: 1.040x; largest error ratio: 1.0000.

## All candidates that passed `tune`

`tune` measured 80 `(shape, M)` points (10 shapes x 8 token counts) and kept 63 of them in `plans.json`
(at least `1.03x` both cold and hot on the GPU that ran the job, error not larger than that of `F.linear`). `verify` re-measured
these 63 on all 4 GPUs and kept 61 in `final.json`.

Columns: cold and hot are `F.linear → CuTe` and the resulting ratio, each the median over the 4 GPUs of `verify`.
"Worst" is the smallest ratio over 4 GPUs x {cold, hot} (`verify_min`). "Error" is the max abs error against an FP64
reference divided by that of `F.linear`, worst of 3 seeds, measured in `tune`.

| Shape `(N, K)` | Role | `M` | `SkinnyGemmConfig` | Cold (µs) | Cold ratio | Hot (µs) | Hot ratio | Worst | Error | Status |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `(16, 2048)` | linear_attn.in_proj_ba (TP=4) | 1 | `(1, 256, 1, vector_width=4, static_k=2048)` | 2.12 → 1.23 | 1.71x | 1.91 → 1.18 | 1.61x | 1.608x | 1.0000 | **in the PR** |
| `(16, 2048)` | linear_attn.in_proj_ba (TP=4) | 2 | `(2, 128, 1, vector_width=2, static_k=2048)` | 12.02 → 1.27 | 9.44x | 9.43 → 1.22 | 7.71x | 7.671x | 1.0000 | **in the PR** |
| `(16, 2048)` | linear_attn.in_proj_ba (TP=4) | 3 | `(3, 128, 1, vector_width=4, static_k=2048)` | 11.19 → 1.24 | 9.05x | 9.06 → 1.26 | 7.21x | 7.179x | 1.0000 | **in the PR** |
| `(16, 2048)` | linear_attn.in_proj_ba (TP=4) | 4 | `(4, 128, 1, static_k=2048)` | 11.19 → 1.32 | 8.45x | 9.06 → 1.35 | 6.70x | 6.667x | 1.0000 | **in the PR** |
| `(16, 2048)` | linear_attn.in_proj_ba (TP=4) | 6 | `(6, 128, 1, vector_width=2, static_k=2048)` | 11.19 → 1.46 | 7.66x | 9.06 → 1.51 | 5.99x | 5.957x | 1.0000 | **in the PR** |
| `(16, 2048)` | linear_attn.in_proj_ba (TP=4) | 8 | `(8, 128, 1, vector_width=2, static_k=2048)` | 11.19 → 1.65 | 6.77x | 9.06 → 1.68 | 5.39x | 5.342x | 1.0000 | **in the PR** |
| `(16, 2048)` | linear_attn.in_proj_ba (TP=4) | 12 | `(12, 128, 1, vector_width=4, static_k=2048)` | 11.20 → 1.97 | 5.68x | 9.22 → 2.02 | 4.57x | 4.560x | 1.0000 | **in the PR** |
| `(16, 2048)` | linear_attn.in_proj_ba (TP=4) | 16 | `(16, 128, 1, vector_width=4, static_k=2048)` | 11.20 → 2.30 | 4.87x | 9.48 → 2.30 | 4.11x | 4.098x | 1.0000 | **in the PR** |
| `(32, 2048)` | linear_attn.in_proj_ba (TP=2) | 1 | `(1, 256, 1, vector_width=4, static_k=2048)` | 2.00 → 1.22 | 1.64x | 1.78 → 1.14 | 1.55x | 1.533x | 1.0000 | **in the PR** |
| `(32, 2048)` | linear_attn.in_proj_ba (TP=2) | 2 | `(2, 128, 1, vector_width=2, static_k=2048)` | 11.28 → 1.26 | 8.92x | 9.10 → 1.22 | 7.43x | 7.289x | 1.0000 | **in the PR** |
| `(32, 2048)` | linear_attn.in_proj_ba (TP=2) | 3 | `(3, 128, 1, vector_width=2, static_k=2048)` | 11.28 → 1.31 | 8.61x | 9.10 → 1.34 | 6.81x | 6.680x | 1.0000 | **in the PR** |
| `(32, 2048)` | linear_attn.in_proj_ba (TP=2) | 4 | `(4, 128, 1, vector_width=2, static_k=2048)` | 11.28 → 1.36 | 8.30x | 9.09 → 1.41 | 6.43x | 6.310x | 1.0000 | **in the PR** |
| `(32, 2048)` | linear_attn.in_proj_ba (TP=2) | 6 | `(6, 128, 1, static_k=2048)` | 11.28 → 1.53 | 7.38x | 9.10 → 1.57 | 5.80x | 5.781x | 1.0000 | **in the PR** |
| `(32, 2048)` | linear_attn.in_proj_ba (TP=2) | 8 | `(8, 128, 1, static_k=2048)` | 11.29 → 1.72 | 6.58x | 9.10 → 1.77 | 5.14x | 5.083x | 1.0000 | **in the PR** |
| `(32, 2048)` | linear_attn.in_proj_ba (TP=2) | 12 | `(12, 128, 1, vector_width=4, static_k=2048)` | 11.29 → 2.05 | 5.51x | 9.26 → 2.11 | 4.38x | 4.319x | 1.0000 | **in the PR** |
| `(32, 2048)` | linear_attn.in_proj_ba (TP=2) | 16 | `(16, 128, 1, vector_width=2, static_k=2048)` | 11.30 → 2.36 | 4.80x | 9.54 → 2.40 | 3.98x | 3.932x | 1.0000 | **in the PR** |
| `(3072, 2048)` | linear_attn.in_proj_qkvz (TP=4) | 1 | `(1, 128, 1, vector_width=2, static_k=2048)` | 15.09 → 14.42 | 1.05x | 7.94 → 5.73 | 1.39x | 1.044x | 1.0000 | **in the PR** |
| `(3072, 2048)` | linear_attn.in_proj_qkvz (TP=4) | 2 | `(2, 64, 1, vector_width=4)` | 15.84 → 14.45 | 1.10x | 9.22 → 4.97 | 1.86x | 1.092x | 1.0000 | **in the PR** |
| `(3072, 2048)` | linear_attn.in_proj_qkvz (TP=4) | 3 | `(3, 64, 1, vector_width=4)` | 16.00 → 14.50 | 1.10x | 9.88 → 5.77 | 1.71x | 1.095x | 1.0000 | **in the PR** |
| `(3072, 2048)` | linear_attn.in_proj_qkvz (TP=4) | 4 | `(4, 32, 1)` | 16.00 → 14.53 | 1.10x | 9.74 → 5.68 | 1.71x | 1.093x | 1.0000 | **in the PR** |
| `(3072, 2048)` | linear_attn.in_proj_qkvz (TP=4) | 6 | `(6, 32, 1)` | 16.03 → 14.56 | 1.10x | 9.90 → 6.96 | 1.42x | 1.091x | 1.0000 | **in the PR** |
| `(3072, 2048)` | linear_attn.in_proj_qkvz (TP=4) | 8 | `(8, 32, 1, static_k=2048)` | 16.08 → 14.86 | 1.08x | 10.24 → 8.13 | 1.26x | 1.074x | 1.0000 | **in the PR** |
| `(3072, 2048)` | linear_attn.in_proj_qkvz (TP=4) | 12 | `(12, 32, 2, static_k=2048)` | 16.19 → 15.50 | 1.04x | 10.72 → 8.54 | 1.26x | 1.043x | 1.0000 | **in the PR** |
| `(3200, 2048)` | self_attn.qkv_proj + index_qk (TP=4) | 1 | `(1, 128, 1, static_k=2048)` | 16.06 → 15.04 | 1.07x | 7.93 → 4.34 | 1.83x | 1.059x | 1.0000 | **in the PR** |
| `(3200, 2048)` | self_attn.qkv_proj + index_qk (TP=4) | 2 | `(2, 128, 1, static_k=2048)` | 16.49 → 15.07 | 1.09x | 9.88 → 4.50 | 2.19x | 1.082x | 1.0000 | **in the PR** |
| `(3200, 2048)` | self_attn.qkv_proj + index_qk (TP=4) | 3 | `(3, 32, 2)` | 16.49 → 15.07 | 1.09x | 9.96 → 5.41 | 1.84x | 1.081x | 1.0000 | **in the PR** |
| `(3200, 2048)` | self_attn.qkv_proj + index_qk (TP=4) | 4 | `(4, 32, 2)` | 16.49 → 15.14 | 1.09x | 9.93 → 5.68 | 1.75x | 1.077x | 1.0000 | **in the PR** |
| `(3200, 2048)` | self_attn.qkv_proj + index_qk (TP=4) | 6 | `(6, 32, 1, vector_width=4, static_k=2048)` | 16.55 → 15.22 | 1.09x | 10.30 → 7.40 | 1.39x | 1.085x | 1.0000 | **in the PR** |
| `(3200, 2048)` | self_attn.qkv_proj + index_qk (TP=4) | 8 | `(8, 32, 1, vector_width=4, static_k=2048)` | 16.47 → 15.37 | 1.07x | 10.17 → 8.48 | 1.20x | 1.068x | 1.0000 | **in the PR** |
| `(5248, 2048)` | self_attn.qkv_proj + index_qk (TP=2) | 1 | `(1, 128, 1, vector_width=2, static_k=2048)` | 24.82 → 23.81 | 1.04x | 22.69 → 17.62 | 1.29x | 1.041x | 1.0000 | **in the PR** |
| `(5248, 2048)` | self_attn.qkv_proj + index_qk (TP=2) | 2 | `(2, 128, 1, vector_width=4, static_k=2048)` | 24.80 → 23.78 | 1.04x | 9.97 → 6.24 | 1.60x | 1.041x | 1.0000 | **in the PR** |
| `(5248, 2048)` | self_attn.qkv_proj + index_qk (TP=2) | 3 | `(3, 64, 1, vector_width=4)` | 24.80 → 23.84 | 1.04x | 10.00 → 7.97 | 1.26x | 1.041x | 1.0000 | **in the PR** |
| `(5248, 2048)` | self_attn.qkv_proj + index_qk (TP=2) | 4 | `(4, 32, 1)` | 24.80 → 23.84 | 1.04x | 10.05 → 8.12 | 1.24x | 1.040x | 1.0000 | **in the PR** |
| `(5248, 2048)` | self_attn.qkv_proj + index_qk (TP=2) | 6 | `(6, 32, 1)` | 24.80 → 23.86 | 1.04x | 10.20 → 10.29 | 0.99x | 0.929x | 1.0000 | dropped by `verify` |
| `(6144, 2048)` | linear_attn.in_proj_qkvz (TP=2) | 1 | `(1, 128, 1, vector_width=2, static_k=2048)` | 28.38 → 27.58 | 1.03x | 27.38 → 20.79 | 1.32x | 1.028x | 1.0000 | dropped by `verify` |
| `(6144, 2048)` | linear_attn.in_proj_qkvz (TP=2) | 2 | `(2, 128, 1, vector_width=4, static_k=2048)` | 28.96 → 27.62 | 1.05x | 10.21 → 7.10 | 1.44x | 1.046x | 1.0000 | **in the PR** |
| `(6144, 2048)` | linear_attn.in_proj_qkvz (TP=2) | 3 | `(3, 32, 1)` | 28.93 → 27.58 | 1.05x | 10.18 → 8.33 | 1.22x | 1.046x | 1.0000 | **in the PR** |
| `(6144, 2048)` | linear_attn.in_proj_qkvz (TP=2) | 4 | `(4, 32, 1)` | 28.93 → 27.62 | 1.05x | 10.18 → 9.15 | 1.11x | 1.046x | 1.0000 | **in the PR** |
| `(2048, 1024)` | GDN and QSA out_proj (TP=4) | 1 | `(1, 256, 1, vector_width=2, static_k=1024)` | 6.05 → 5.57 | 1.09x | 3.96 → 2.66 | 1.49x | 1.083x | 1.0000 | **in the PR** |
| `(2048, 1024)` | GDN and QSA out_proj (TP=4) | 2 | `(2, 128, 1, vector_width=4, static_k=1024)` | 7.54 → 5.63 | 1.34x | 5.17 → 2.44 | 2.12x | 1.320x | 1.0000 | **in the PR** |
| `(2048, 1024)` | GDN and QSA out_proj (TP=4) | 3 | `(3, 128, 1, vector_width=4, static_k=1024)` | 7.54 → 5.65 | 1.33x | 5.18 → 2.81 | 1.84x | 1.312x | 1.0000 | **in the PR** |
| `(2048, 1024)` | GDN and QSA out_proj (TP=4) | 4 | `(4, 32, 1)` | 7.54 → 5.66 | 1.33x | 5.19 → 3.08 | 1.68x | 1.310x | 1.0000 | **in the PR** |
| `(2048, 1024)` | GDN and QSA out_proj (TP=4) | 6 | `(6, 32, 1)` | 7.54 → 5.70 | 1.32x | 5.21 → 3.82 | 1.36x | 1.306x | 1.0000 | **in the PR** |
| `(2048, 1024)` | GDN and QSA out_proj (TP=4) | 8 | `(8, 32, 1)` | 7.55 → 5.77 | 1.31x | 5.46 → 4.11 | 1.33x | 1.290x | 1.0000 | **in the PR** |
| `(2048, 1024)` | GDN and QSA out_proj (TP=4) | 12 | `(12, 32, 1, static_k=1024)` | 7.58 → 6.19 | 1.22x | 5.65 → 4.77 | 1.18x | 1.155x | 1.0000 | **in the PR** |
| `(2048, 1024)` | GDN and QSA out_proj (TP=4) | 16 | `(16, 32, 2, static_k=1024)` | 7.91 → 6.98 | 1.13x | 6.77 → 6.07 | 1.11x | 1.114x | 1.0000 | **in the PR** |
| `(512, 2048)` | shared_expert.gate_up_proj (TP=2) | 1 | `(1, 256, 1, vector_width=4, static_k=2048)` | 3.95 → 3.48 | 1.14x | 2.59 → 1.99 | 1.30x | 1.123x | 1.0000 | shared expert, not in the PR |
| `(512, 2048)` | shared_expert.gate_up_proj (TP=2) | 2 | `(2, 32, 1, static_k=2048)` | 5.28 → 3.43 | 1.54x | 3.68 → 2.06 | 1.78x | 1.531x | 0.9305 | shared expert, not in the PR |
| `(512, 2048)` | shared_expert.gate_up_proj (TP=2) | 3 | `(3, 32, 1, static_k=2048)` | 5.29 → 3.47 | 1.52x | 3.76 → 2.45 | 1.54x | 1.517x | 0.9305 | shared expert, not in the PR |
| `(512, 2048)` | shared_expert.gate_up_proj (TP=2) | 4 | `(4, 32, 1, static_k=2048)` | 5.29 → 3.53 | 1.50x | 4.08 → 2.76 | 1.48x | 1.475x | 1.0000 | shared expert, not in the PR |
| `(512, 2048)` | shared_expert.gate_up_proj (TP=2) | 6 | `(6, 64, 1, static_k=2048)` | 5.57 → 3.73 | 1.49x | 4.16 → 3.33 | 1.25x | 1.245x | 1.0000 | shared expert, not in the PR |
| `(512, 2048)` | shared_expert.gate_up_proj (TP=2) | 8 | `(8, 64, 1, static_k=2048)` | 5.58 → 3.91 | 1.43x | 4.25 → 3.67 | 1.16x | 1.153x | 0.9288 | shared expert, not in the PR |
| `(2048, 256)` | shared_expert.down_proj (TP=2) | 1 | `(1, 32, 2, vector_width=2, static_k=256)` | 3.01 → 2.33 | 1.29x | 2.70 → 1.81 | 1.49x | 1.274x | 1.0000 | shared expert, not in the PR |
| `(2048, 256)` | shared_expert.down_proj (TP=2) | 2 | `(2, 64, 2, vector_width=2, static_k=256)` | 3.23 → 2.35 | 1.37x | 2.78 → 1.94 | 1.43x | 1.356x | 1.0000 | shared expert, not in the PR |
| `(2048, 256)` | shared_expert.down_proj (TP=2) | 3 | `(3, 32, 2, vector_width=4, static_k=256)` | 3.23 → 2.37 | 1.36x | 2.79 → 1.90 | 1.47x | 1.333x | 1.0000 | shared expert, not in the PR |
| `(2048, 256)` | shared_expert.down_proj (TP=2) | 4 | `(4, 32, 2, vector_width=4, static_k=256)` | 3.31 → 2.41 | 1.37x | 2.80 → 2.02 | 1.39x | 1.349x | 1.0000 | shared expert, not in the PR |
| `(2048, 256)` | shared_expert.down_proj (TP=2) | 6 | `(6, 32, 2, vector_width=4, static_k=256)` | 3.41 → 2.58 | 1.32x | 2.95 → 2.37 | 1.25x | 1.242x | 1.0000 | shared expert, not in the PR |
| `(2048, 256)` | shared_expert.down_proj (TP=2) | 8 | `(8, 32, 2, vector_width=4, static_k=256)` | 3.44 → 2.75 | 1.25x | 3.01 → 2.62 | 1.15x | 1.134x | 1.0000 | shared expert, not in the PR |
| `(2048, 128)` | shared_expert.down_proj (TP=4) | 1 | `(1, 32, 4, vector_width=2, static_k=128)` | 2.08 → 1.77 | 1.18x | 1.92 → 1.62 | 1.19x | 1.172x | 1.0000 | shared expert, not in the PR |
| `(2048, 128)` | shared_expert.down_proj (TP=4) | 2 | `(2, 32, 4, vector_width=2, static_k=128)` | 2.47 → 1.85 | 1.34x | 2.06 → 1.69 | 1.22x | 1.217x | 1.0000 | shared expert, not in the PR |
| `(2048, 128)` | shared_expert.down_proj (TP=4) | 3 | `(3, 32, 4, vector_width=2, static_k=128)` | 2.48 → 1.90 | 1.30x | 2.08 → 1.76 | 1.18x | 1.171x | 1.0000 | shared expert, not in the PR |
| `(2048, 128)` | shared_expert.down_proj (TP=4) | 4 | `(4, 32, 2, vector_width=2, static_k=128)` | 2.49 → 1.97 | 1.27x | 2.32 → 1.94 | 1.20x | 1.198x | 1.0000 | shared expert, not in the PR |
| `(2048, 128)` | shared_expert.down_proj (TP=4) | 6 | `(6, 32, 2, vector_width=2, static_k=128)` | 2.49 → 2.13 | 1.17x | 2.34 → 2.16 | 1.08x | 1.075x | 1.0000 | shared expert, not in the PR |

## `lm_head` (probe only)

From `results/probe/k2048_m{1,2,4}.json`. The probe uses a reduced config space and one GPU per job; the two `lm_head` shapes
were then excluded from `tune` (see `SKIP` in `gemm_tune.py`). Ratios: 1.002x–1.031x.

| Shape `(N, K)` | `M` | Cold (µs) | Cold ratio | Hot (µs) | Hot ratio |
|---|---:|---:|---:|---:|---:|
| `(62080, 2048)` | 1 | 267.52 → 266.75 | 1.003x | 267.65 → 266.88 | 1.003x |
| `(62080, 2048)` | 2 | 273.41 → 266.75 | 1.025x | 273.66 → 268.29 | 1.020x |
| `(62080, 2048)` | 4 | 274.94 → 266.75 | 1.031x | 275.46 → 269.57 | 1.022x |
| `(124160, 2048)` | 1 | 532.99 → 531.97 | 1.002x | 532.61 → 531.71 | 1.002x |
| `(124160, 2048)` | 2 | 539.14 → 531.97 | 1.013x | 539.14 → 534.40 | 1.009x |
| `(124160, 2048)` | 4 | 542.21 → 531.97 | 1.019x | 542.08 → 536.06 | 1.011x |
