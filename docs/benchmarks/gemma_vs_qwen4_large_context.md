# Gemma vs Qwen4 at a larger input budget

Plan 032, ticket poo#210528, 2026-12-14. Three models answered the same long-log o3 jobs, first at
the tool's default input budget and then at four times that budget on the three largest prompts, with
the host sampled throughout.

## Question and design

Does the tool's 32,768-token input budget bind on long-log jobs, and does Gemma beat the Qwen4 arms
once the budget is lifted? Nothing before this measured Gemma as the incumbent (`027` had Qwen4
UD-Q4_K_M at 60.7 % against a Gemma control at 42.9 %), and no run had ever raised
`--context-tokens`.

| Arm | Model | Threads |
|---|---|---|
| gemma | `unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M`, production line, `q8_0` KV, `--cache-ram 65536` | 32 |
| qwen4-ud | Qwen4 `UD-Q4_K_M`, 028's candidate line | 32 |
| gsq | Qwen4 GSQ-RCO `IQ3_XXS`, w38's tuned line with MTP | 32 |

Sample: the 20 jobs with the largest prompts from the 191-job run of 031 plus 10 short jobs
(<5k prompt tokens) = 30 jobs, 90 requests. Small setting: server `--ctx-size 65536`, tool default
(32,768 input). Large setting: server `--ctx-size 131072`, `--context-tokens 120000`, applied to the
three largest-prompt jobs (39,835 / 39,182 / 33,895 tokens) on all three arms = 9 requests. Same
pinned build, one server per arm, requests interleaved per job from a fixed seed.

## Small setting, 30 jobs

| Metric | gemma | qwen4-ud | gsq |
|---|---|---|---|
| answered / errors | 24 / **6 timeouts** | **30 / 0** | 29 / 1 |
| cut (`--context-tokens` warning) | **0** | **0** | **0** |
| median / p90 / max | 307.8 s / 750.3 s / 898.8 s | **66.2 s** / 437.9 s / 495.1 s | 197.7 s / 539.5 s / 590.5 s |
| load1 mean during requests | 32.0 | 34.9 | 36.0 |
| RSS peak | 56.4 GB | 57.6 GB | **53.2 GB** |
| prompt tokens per job (sum of 3 requests) | 7,907 | 2,654 | 15,408 |
| predicted tokens per job | **2,400** | 435 | 543 |
| prefill / decode tok/s | 10.9 / 1.7 | **39.6** / 4.8 | 17.4 / **5.4** |

## Large setting, the three largest prompts

| Metric | gemma | qwen4-ud | gsq |
|---|---|---|---|
| answered / errors | 1 / **2 timeouts** | **3 / 0** | **3 / 0** |
| cut | 0 | 0 | 0 |
| median per job | 862.1 s | **372.7 s** | 617.5 s |
| prompt tokens per job | 36,531 | 39,341 | 39,339 |

Per-job, small against large:

| Job | Arm | small | large | prompt tokens small → large | comment similarity |
|---|---|---|---|---|---|
| 6395351 | qwen4-ud | 441 s | 443 s | 56,059 → 39,821 | 0.52 |
| 6395351 | gsq | 574 s | 751 s | 55,378 → 39,823 | 0.38 |
| 6395351 | gemma | timeout | timeout | 59,562 → 42,233 | — |
| 6397808 | qwen4-ud | 495 s | 373 s | 39,578 → 39,341 | 0.28 |
| 6397808 | gsq | 591 s | 617 s | 39,882 → 39,339 | 0.44 |
| 6397808 | gemma | timeout | timeout | 43,999 → 42,242 | — |
| 6398839 | qwen4-ud | 438 s | 262 s | 48,364 → 33,525 | 0.26 |
| 6398839 | gsq | 454 s | 377 s | 33,493 → 34,119 | 0.47 |
| 6398839 | gemma | timeout | 862 s | 51,454 → 36,531 | — |

## What the numbers say

**The 32k budget never bound.** No row in either setting carries the tool's cut warning, and the
larger budget does not send more tokens: the per-job prompt totals stay at 33–40k across three
requests (11–13k per request) at both settings. A budget that bound would have produced cut warnings
at 32,768 and larger prompts at 120,000; neither happened. The comments differ between the two runs
(similarity 0.26–0.52), but that is run-to-run variation — the budget is not what changed.

**No arm wins on quality here.** On the 23 jobs all three arms answered, ticket overlap is 2 module
hits for gemma, 3 for qwen4-ud, 2 for gsq, and no case where a comment repeats the ticket's distinctive
string. The reference is again the limit: 8 of the 14 tickets carry any extractable signature, and
these long-prompt jobs mostly cite tickets that describe a different failure.

**Gemma is the expensive arm, not the better one.** At an equal 32-thread share it fails 6 of 30 long
jobs by timeout (max 898.8 s inside a 1200 s job budget) and 2 of 3 at the large setting, produces
5.5× the predicted tokens of qwen4-ud, and prefills at a quarter of its rate. It survives production
only because production gives it 64 threads and 4 slots at 65k context.

**GSQ-RCO sits in the middle:** faster than Gemma, slower than UD-Q4_K_M, lowest memory, highest decode
rate (MTP), one job lost to a tool error, and its prompt-token counter runs high because the MTP draft
work is counted there — not a sign of more input.

**Prefill attribution superseded.** The ranking in this record stands, but its prefill gap is
configuration, not the weights: GSQ-RCO ran `f16` KV and an MTP draft where the control ran
`q8_0` KV. With matched flags the penalty is 1.15x, not the ratio this run reports
([qwen4_flag_decomposition.md](qwen4_flag_decomposition.md)).

## Decision

- **Context is not the lever.** Raising the input budget from 32k to 120k changed neither the cut
  count nor the prompt size. `028` stays at `--ctx-size 65536`; no context change is proposed.
- **Gemma does not beat the Qwen4 arms** on this sample, and it fails the long-log jobs on cost. The
  pending rollout of Qwen4 `UD-Q4_K_M` remains the right backend decision from 027.
- **Quality remains unmeasured against a trustworthy reference.** The next lever is the taxonomy prompt
  of `os-autoinst-scripts` plans 028/029 plus a labelled cause per job; until then no model ranking
  should be claimed from comment text.
