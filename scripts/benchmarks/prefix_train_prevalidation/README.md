# TP1 Shared-Prefix Megatron Prevalidation

This benchmark is a performance pretest for the RFC. It intentionally does not implement the RFC's complete end-to-end production design. The standalone TP1 harness uses simplified physical layouts and core-attention adapters only to validate performance feasibility quickly; its results do not qualify production Relax integration or the RFC's distributed execution design.

## Scope

The topology is fixed to one H20 process with `TP=1`, `PP=1`, `CP=1` (disabled), and sequence parallelism off. The
complete train unit is:

```text
token embedding -> 36 language layers -> final norm -> nR response predictor gather
                -> tied LM head -> response-only loss -> backward
```

The full phase uses BF16, zero dropout, target Qwen GQA (`32Q/8KV`, head dimension 128), logical three-axis MRoPE,
the local checkpoint, and uniform full recomputation. Optimizer time is not included in performance measurements.

The five required backends are:

| ID       | Physical layout                | Core attention                                     |
| -------- | ------------------------------ | -------------------------------------------------- |
| `d0`     | duplicated prompt per response | unmodified MCore TE Flash/THD                      |
| `s-te-u` | one shared prompt              | one TE arbitrary-mask call using the unfused path  |
| `s-te-2` | one shared prompt              | TE causal prefix call plus rectangular suffix call |
| `s-flex` | one shared prompt              | PyTorch FlexAttention with a tree `BlockMask`      |
| `s-ffa`  | one shared prompt              | MagiAttention local Flex-Flash-Attention           |

`d-ffa` is the supplementary unshared control: it uses exactly D0's duplicated-prompt THD layout and independent
causal branch ranges, but replaces only core attention with Magi FFA. It is not part of the shared-prefix backend
recommendation. For Qwen's `32Q/8KV` GQA, D-FFA disables forward atomic reduction because its causal ranges are
disjoint, but retains backward dK/dV atomic reduction; `pack_gqa` and `cat_gqa` remain disabled.

`PrefixTreePlan` is the immutable source of physical/logical token maps, positions, loss predictors, TE metadata,
Flex masks, and Magi ranges. Every model layer shares one backend metadata cache while retaining an independent core
attention module. The Qwen wrapper calls the inner language model directly because the installed outer
`Qwen3VLModel.forward()` regenerates positions from physical offsets.

## Validated environment

The recorded results in this README were collected on 2026-07-19 with the following environment. Other hardware or
software versions require a fresh qualification rather than reusing these performance numbers.

| Component            | Validated value                                                            |
| -------------------- | -------------------------------------------------------------------------- |
| GPU                  | H20                                                                        |
| Distributed topology | NCCL world size 1; TP1, SP off, PP1, CP disabled                           |
| Python               | 3.12.3 from the repository `.venv`                                         |
| PyTorch              | 2.11.0+cu129                                                               |
| Transformer Engine   | 2.10.0                                                                     |
| MagiAttention        | 1.1.1                                                                      |
| Megatron Core        | 0.18.0, source commit `85bced0ae6ab46f61a0fd774074a3273daf6ae02`           |
| Model                | `Qwen/Qwen3-VL-4B-Instruct`                                                |
| Training mode        | BF16, zero dropout, full 36-layer language decoder, uniform full recompute |

## Fixed matrix

| ID  | Prompt | Response | Group | Dense tokens | Shared tokens |
| --- | -----: | -------: | ----: | -----------: | ------------: |
| E1  |   4096 |      512 |     4 |       18,432 |         6,144 |
| E2  |   4096 |      512 |     8 |       36,864 |         8,192 |
| E3  |   4096 |      512 |    16 |       73,728 |        12,288 |
| E4  |    512 |     4096 |     8 |       36,864 |        33,280 |

E2 is the recommendation anchor. E4 is an intentional negative control: sharing removes only 9.72% of token-linear
work and 1.08% of valid attention edges.

## Scripts and configuration

| Path                            | Purpose                                                                                          |
| ------------------------------- | ------------------------------------------------------------------------------------------------ |
| `run_matrix.py`                 | expands the shape/backend matrix, launches isolated subprocesses, and writes aggregate summaries |
| `run_attention.py`              | isolated attention correctness, sibling-isolation, timing, and peak-memory benchmark             |
| `run_megatron_layer.py`         | one real Qwen TransformerLayer correctness and performance check                                 |
| `run_megatron_step.py`          | complete 36-layer forward/backward, recompute, gradients, optimizer diagnostic, and profiling    |
| `configs/matrix.json`           | E1-E4 shared-prefix matrix over `d0`, `s-te-u`, `s-te-2`, `s-flex`, and `s-ffa`                  |
| `configs/unshared_backend.json` | supplementary dense-layout comparison between `d0` and `d-ffa`                                   |

## Running the benchmark

Set `MODEL` to a local Qwen3-VL-4B-Instruct checkpoint directory. Run commands from the repository root with the
current `.venv`:

```bash
RESULTS=results/prefix_train_prevalidation
MODEL=Qwen/Qwen3-VL-4B-Instruct
CONFIG=scripts/benchmarks/prefix_train_prevalidation/configs/matrix.json

.venv/bin/python scripts/benchmarks/prefix_train_prevalidation/run_matrix.py \
  --phase attention --config "$CONFIG" --output-dir "$RESULTS" --gpu 0 --blocks 3

.venv/bin/python scripts/benchmarks/prefix_train_prevalidation/run_matrix.py \
  --phase layer --config "$CONFIG" --output-dir "$RESULTS" --model-path "$MODEL" --gpu 0 --blocks 1

.venv/bin/python scripts/benchmarks/prefix_train_prevalidation/run_matrix.py \
  --phase full --config "$CONFIG" --output-dir "$RESULTS" --model-path "$MODEL" --gpu 0 --blocks 3
```

These are the output paths used by the recorded run. Select a new `RESULTS` directory for a new experiment, or add
`--resume` to rebuild summaries while reusing passed and controlled-OOM rows already present in that directory.

The default config runs attention as 3 blocks of 10 warmups/50 samples, one layer as 1 block of 5/20, and the full
36-layer train unit as 3 blocks of 3/10. Backend order reverses on alternating blocks. Each row is a fresh subprocess
so TE environment selection, compilation state, allocator peaks, and controlled OOMs cannot leak between backends.
Use `--resume` to reuse only successful or controlled-OOM rows. `--shape E2` and `--backend s-ffa` restrict a run.
`--dry-run` writes no benchmark results and is useful for inspecting the expanded commands.

Run the supplementary unshared TE-versus-Magi matrix with its dedicated config:

```bash
UNSHARED_RESULTS=results/unshared_te_vs_magi
UNSHARED_CONFIG=scripts/benchmarks/prefix_train_prevalidation/configs/unshared_backend.json

.venv/bin/python scripts/benchmarks/prefix_train_prevalidation/run_matrix.py \
  --phase attention \
  --config "$UNSHARED_CONFIG" \
  --output-dir "$UNSHARED_RESULTS" --gpu 0

.venv/bin/python scripts/benchmarks/prefix_train_prevalidation/run_matrix.py \
  --phase layer \
  --config "$UNSHARED_CONFIG" \
  --output-dir "$UNSHARED_RESULTS" --model-path "$MODEL" --gpu 0

.venv/bin/python scripts/benchmarks/prefix_train_prevalidation/run_matrix.py \
  --phase full \
  --config "$UNSHARED_CONFIG" \
  --output-dir "$UNSHARED_RESULTS" --model-path "$MODEL" --gpu 0
```

This matrix runs E1-E4 under both `d0` and `d-ffa`. Attention uses 3 blocks of 10 warmups/50 samples, one layer uses
3 blocks of 5/20, and the full 36-layer unit uses 3 blocks of 3/10. D0-relative summaries therefore answer only the
unshared backend question; they must not be mixed into the shared-layout recommendation.

Run an unequal-length correctness case independently with:

```bash
.venv/bin/python scripts/benchmarks/prefix_train_prevalidation/run_attention.py \
  --backend s-ffa --prompt 17 --responses 7,8,9 --skip-benchmark
```

Run a D0-paired full-model correctness diagnostic with:

```bash
.venv/bin/python scripts/benchmarks/prefix_train_prevalidation/run_megatron_step.py \
  --backend s-ffa --model-path "$MODEL" --prompt 16 --response 8 --group 2 \
  --layers 36 --load-checkpoint --full-recompute --compare-d0 \
  --no-instrument-attention --warmup 1 --iterations 1 \
  --logit-atol 0.25 --gradient-atol 0.25 --gradient-rtol 0.02
```

Add `--optimizer-diagnostic` to a tiny/one-layer paired run to execute one untimed AdamW correctness step. Add
`--profile-output TRACE.json` to a post-warmup layer run to collect one PyTorch profiler iteration; the profiler
iteration is excluded from the primary timing.

## Recorded results

### Shared-prefix 36-layer result

The table below uses median complete forward/backward time over three alternating-order blocks. Each block contains
ten measured iterations after three warmups. S-FFA was the fastest shared backend for E1-E3.

| Shape | D0 F+B ms | S-FFA F+B ms | D0/S-FFA speedup (95% CI) | D0 / S-FFA peak GiB |
| ----- | --------: | -----------: | ------------------------: | ------------------: |
| E1    |  5,120.28 |     1,854.62 | 2.761x \[2.7597, 2.7628\] |       17.79 / 16.00 |
| E2    | 10,162.99 |     2,583.35 | 3.934x \[3.9336, 3.9345\] |       20.55 / 16.26 |
| E3    | 20,285.68 |     3,947.15 | 5.139x \[5.1376, 5.1407\] |       31.74 / 16.88 |
| E4    | 10,740.49 |    10,051.64 | 1.069x \[1.0683, 1.0687\] |       42.32 / 41.66 |

On the E2 recommendation anchor, the complete backend comparison was:

| Backend |    F+B ms | D0-relative speedup | Peak GiB | Peak-memory saving |
| ------- | --------: | ------------------: | -------: | -----------------: |
| D0      | 10,162.99 |              1.000x |    20.55 |              0.00% |
| S-TE-U  |  5,144.47 |              1.976x |    23.82 |            -15.88% |
| S-TE-2  |  2,631.46 |              3.862x |    16.46 |             19.93% |
| S-Flex  |  2,704.64 |              3.758x |    16.34 |             20.51% |
| S-FFA   |  2,583.35 |              3.934x |    16.26 |             20.87% |

A separate instrumented E2 run measured total attention work across the original forward, recompute forward, and
attention backward as 1,739.38 ms for D0, 3,135.82 ms for S-TE-U, 627.65 ms for S-TE-2, 700.17 ms for S-Flex, and
577.39 ms for S-FFA. All four shared backends passed the unaligned and block-boundary attention checks, one-layer
checks, and real-checkpoint 36-layer full-recompute checks. S-TE-U recorded a controlled CUDA OOM for E4.

The result supports shared-prefix execution for long prompts with several short responses on this TP1 setup. E4 is
close to break-even because its short prompt and long responses leave almost no attention work to remove, so the
optimization must not be assumed profitable for every prompt/response geometry.

### Unshared TE versus Magi control

The dense control keeps D0's duplicated physical layout and changes only core attention. Values below are means over
the successful samples; a speedup below 1.0 favors TE.

| Shape | D0 F+B ms | D-FFA F+B ms |  D0/D-FFA speedup (95% CI) | D0 / D-FFA peak GiB |
| ----- | --------: | -----------: | -------------------------: | ------------------: |
| E1    |  5,121.24 |     5,137.17 | 0.9968x \[0.9967, 0.9969\] |       17.79 / 17.79 |
| E2    | 10,164.18 |    10,181.25 | 0.9983x \[0.9982, 0.9984\] |       20.55 / 20.55 |
| E3    | 20,286.16 |    20,307.07 | 0.9990x \[0.9988, 0.9992\] |       31.74 / 31.74 |
| E4    | 10,741.36 |    10,761.17 | 0.9981x \[0.9979, 0.9983\] |       42.32 / 42.32 |

D-FFA passed the dense correctness gates but was consistently 0.10%-0.32% slower for the complete train unit, with
effectively identical full-model peak allocation. The shared S-FFA gain therefore comes from eliminating duplicated
prompt execution, not from Magi being intrinsically faster than TE on unchanged dense work. Default Megatron TE
remains the representative unshared baseline.

## Metrics and artifacts

Each result records the exact command, device snapshot, runtime versions/source commit, selected TE backend, logical
work, timing samples, and allocator peaks. Full runs report:

- complete and transformer-only forward/backward/combined time;
- original attention forward, recompute forward, and attention backward in separately instrumented runs;
- peak/incremental allocated and reserved bytes;
- selected gradient digests and controlled failure stage/allocator state;
- backend diagnostics such as TE two-call regions, dense-mask edges, Flex settings, and loaded Magi libraries.

For each phase, `run_matrix.py` writes per-row JSON plus phase-local `manifest.json`, `rows.csv`, and `summary.json`.
The summary contains medians, p10/p90, D0-relative speedup, paired bootstrap confidence intervals, memory saving, and
the E2 recommendation. Speedup is always `D0 time / candidate time`; memory saving is
`1 - candidate peak / D0 peak`.

## Runtime policy and limitations

- `magi_attention==1.1.1` must already be importable; this benchmark does not install dependencies.
- No source under `.venv` is modified. The existing MCore `core_attention` seam is sufficient, so no repository-local
  Megatron patch is currently required.
- Packed THD represents unequal lengths without physical padding. Boundary tests cover both block-aligned and
  unaligned tree partitions.
- D-FFA correctness compares dense output and dQ/dK/dV directly with D0 and perturbs one whole dense branch to prove
  sibling isolation. It does not use the shared-prefix gradient-sum rule.
- S-TE-U materializes a square arbitrary mask/score path and may OOM on E4; that is a valid, recorded result.
- The harness validates TP1 only. TP2/SP, distributed CP/Magi, multi-node execution, and integration into the Relax
  production launcher remain outside this prevalidation.
