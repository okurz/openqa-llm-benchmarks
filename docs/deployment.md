# LLM failure-triage deployment record

What the o3 LLM investigation backend runs and which candidates were measured and not adopted. This
page keeps the deployment facts and the decisions that rest on them; the datasets, the harness and the
measurement records are beside it under `docs/benchmarks/` and `scripts/benchmarking/`.

## Current state

Production runs `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` on the dedicated workers w26/w27 from the
`openqa-llm-server.service` system unit shipped by `openQA-llm-server` (openQA PR 8263), 64 threads,
131072 context, `q8_0` KV cache, `--cache-ram 65536`, `--no-mmproj`, `--jinja`, `--temp 1.0 --top-p 0.95
--top-k 20 --min-p 0`. The unit uses the floating `ghcr.io/ggml-org/llama.cpp:server` tag; on 2026-12-18
both hosts ran build `b13449`, newer than the `b12977` floor that carries the `qwen4exp` architecture.
The model is loaded by path from `/opt/llm/models/qwen4/`, both shards, so a restart cannot start a
35.18 GB download inside the unit's `TimeoutStartSec`. The hand-maintained rootless quadlet was removed
from `/home/llama/.config/containers/systemd/` on both hosts on 2026-12-18, backup kept in
`/home/llama/llama-server.container.bak-2026-12-05`.

The switch ran on 2026-12-14, w26 at 17:40 UTC and w27 at 19:31 UTC, each after a spare-port rehearsal
and a byte-exact pre-pull. Seven investigations that landed within the next four hours were read against
their jobs and judged correct, one of them answered by w27 while it still ran Gemma; that is the first
production evidence for the model, not a new ranking.

The 131072 context is capacity: `openqa-llm-investigate` cuts its prompt to a 49152-token default
budget since 2026-12-18 (os-autoinst-scripts PR 866, raised from 32768) and the gateway keeps its
600 s `proxy_read_timeout`.

The 51.2% reference below was measured on runner build `b8740`; on `b12977` the same-build control
scored 42.9%, which is the figure the Qwen4 60.7% is paired against. The 56.0% and 41.7% baselines are
properties of the labelled sample and do not move with the runner.

### w38 coding line

w38's `:8080` serves a separate line for interactive coding, not o3 triage: Qwen4-35B-A3B GSQ-RCO
`IQ3_XXS` plus the BF16 n-gram table. Its runner is pinned by digest to
`ghcr.io/ggml-org/llama.cpp@sha256:a43fd2e2f8bb0caf7cf5ba80cbd017e4ba350ee72cfa91dcde8777b6950b444b`
(build 13151, commit f7c9e791e); the previously cached `server` tag, build 12627, fails on this model
with `unknown pre-tokenizer type: 'qwen4'`. The pair is loaded with `-m` and a relative symlink for
the n-gram table, because the release ships that table as a separate file rather than as the split's
second shard. `-fa off` was adopted on 2026-12-11 from the paired flag sweep in
[w38_flag_tuning.md](benchmarks/w38_flag_tuning.md); the rest stays at `-t 32`, 196608 context, f16
KV, MTP n-max 3. That flag does not transfer to the o3 triage line: its `q8_0` V cache requires
Flash Attention, so `-fa off` cannot run there at all, and with an `f16` V cache it showed no gain
([benchmarks/qwen4_flag_decomposition.md](benchmarks/qwen4_flag_decomposition.md)).

## Reference verdict quality

[verdict_dataset_v2.md](benchmarks/verdict_dataset_v2.md): **51.2% [40.5, 60.7]** over 84 audited
tickets, 82 of 84 answered, 2 jobs lost to the harness timeout, 235 s median per investigation. The trivial
baselines on the same sample are 56.0% for a constant `Test issue` answer and 41.7% for a constant
`Product bug` answer.

The 62.0% (31/50) that earlier records quote is the 7-ticket tracker-label sample, not the model: on
ticket-diverse audited labels the incumbent does not reach the constant-answer baseline. The audited
dataset supersedes every verdict figure measured on the 50-row sample.

## Candidates

| Candidate | Outcome | Deciding measurement | Record |
|---|---|---|---|
| `gemma-4-26B-A4B-it:UD-Q4_K_M` | replaced 2026-12-14 | 51.2% on 84 audited tickets, and 42.9% as the same-build control against Qwen4 | [verdict_dataset_v2.md](benchmarks/verdict_dataset_v2.md) |
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | **deployed** 2026-12-14 | 60.7% on 84 audited tickets against 42.9% for the same-build control, paired +17.9 CI [+6.0, +31.0], 195.6 s median | [qwen4_35b_a3b.md](benchmarks/qwen4_35b_a3b.md) |
| `gemma-4-E4B-it:UD-IQ2_M` | replaced | 44.0% (22/50) as the previous production model | [model_variations_benchmark.md](benchmarks/model_variations_benchmark.md) |
| `gemma-4-26B-A4B-it` `UD-IQ2_M`, `UD-Q8_0` | not adopted | 64.0% equals the constant-answer ceiling; `Q8_0` doubles footprint for no gain | [model_variations_benchmark.md](benchmarks/model_variations_benchmark.md) |
| `Ornith-1.5-9B-GSQ-RCO` `IQ3_M` | rejected | 16.0% (4/25), 322.8 s median, 8/25 at the runner timeout | [ornith_9b_gsq_rco.md](benchmarks/ornith_9b_gsq_rco.md) |
| `Swift-1.5-Qwen3.8-27B` `IQ3_S` | rejected | 18.7 tok/s prefill on 5k-11k-token logs | [swift_qwen38_27b.md](benchmarks/swift_qwen38_27b.md) |
| `Inkling-2-Mini` `UD-Q4_K_M` (Mainline_Support, looped) | rejected | 50.0% against 51.2%, paired CI [-13.1, +11.9] over 84 tickets, 1.6x slower and 7 against 2 jobs lost to the timeout | [inkling2_mini.md](benchmarks/inkling2_mini.md), [verdict_dataset_v2.md](benchmarks/verdict_dataset_v2.md) |
| `SenseNova-Loop-9B` | not started | no upstream `llama.cpp` support (ggml-org/llama.cpp#31571) | tracked in the [`openQA-tasks`](https://github.com/okurz/openQA-tasks) plan repository |
| gemma-4 MTP draft head | not adopted | 1.81x decode and 63% acceptance, but greedy outputs diverge from a draftless control | [gemma4_mtp_qat.md](benchmarks/gemma4_mtp_qat.md) |
| gemma-4 QAT weights | not adopted | 13.27 vs 15.78 GiB and 1.15-1.23x decode, but accuracy not separable from the single-class collapse | [gemma4_mtp_qat.md](benchmarks/gemma4_mtp_qat.md) |

## The collapse that governs the next step

The tool answers `Product bug` on 66 of 84 audited rows against 35 product tickets, and it did the same on
the 50-row sample, so the single-class collapse is not a property of either sample: on build `b12977` the
incumbent answered `Product bug` on 64 of 84. A rule-based fix was
tried and reverted at 28/50. The Qwen4 candidate spreads its answers 42/39/3 on the same 84 tickets and
scores 60.7%, so the collapse is at least partly a property of the incumbent rather than of the task.
What would move the number further is evidence the tool does not fetch today — a
known-issues lookup or the culprit module from the ticket — or a classification policy that reweights the
three classes.

Host facts, image builds and quadlet flags measured per candidate are in
[SPEC-cpu-llm-benchmarking.md](spec/SPEC-cpu-llm-benchmarking.md).
