# Qwen4 GSQ-RCO against Qwen4 UD-Q4_K_M on the o3 workers

Plan 029, ticket poo#210528, 2026-12-10/11. Two quants of the same model answered the same 84 audited
jobs through one tool revision on `w26`, and their complete comments were judged pairwise and blind.
The verdict is **not separable** on quality. The cost question that the run was also meant to answer
stays open, because the two arms differed in more than the weights.

## Sample and method

84 audited tickets (labels product 35 / test 47 / infrastructure 2, cluster key `reference`),
`tests/data/eval_sample_v2_tickets.json`, 3-turn investigations, one run 2026-12-10 22:03 UTC to
2026-12-11 05:07 UTC: 168 rows, 84 per arm, **0 errors**, no timeouts. Both arms on w26, `:8082`
candidate and `:8083` control, requests strictly sequential (0 of 168 rows overlap), production `:8080`
served live traffic throughout. Tool revision digest `d968cdcf17cc`.

| Arm | Model | Flags as recorded |
|---|---|---|
| candidate | `Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` + 41 GB n-gram shard | `-ctk f16 -ctv f16 -fa on`, `--spec-type draft-mtp --spec-draft-n-max 3`, temp 0.7, top-p 0.8 |
| control | `Qwen4-35B-A3B UD-Q4_K_M` | the 028 line; `q8_0` KV and `--cache-ram 65536` per the 031/032 launch script (`/home/llama/serve032.sh` on w26). The 029 run metadata stores no flags |

## Quality

**Blinded pairwise judgement** on the complete comments, both orders per pair, judge
`deepseek-v4-flash`, seed 20261210. A pair counts only when both orders name the same winner.

| Result | Value |
|---|---|
| decided / ambiguous / tie | 53 / 29 / 1 |
| candidate / control wins | 30 / 23 |
| win rate with cluster bootstrap | **0.566, CI [0.431, 0.698]** |
| rubric score delta | median +1 (43 positive, 34 negative) |

**Calibration gate unfilled.** The human sheet (`/tmp/opencode/029-human-sheet.md`) lists 24 pairs and
**11 carry a winner**; no Cohen's kappa was computed. 029's decision rule 4 required kappa ≥ 0.6 or a
32-pair human subset that reproduces rule 1, so the judge was never calibrated and the plan's own
decision rule did not fire. What the run supports is "no measurable difference", not "the candidate
lost".

**Mechanical evidence grounding**, all 168 comments:

| Metric | candidate | control |
|---|---|---|
| claims extracted | 612 | 555 |
| grounded | 347 (**67.0 %**) | 298 (**62.5 %**) |
| ungrounded | 171 | 179 |
| unverifiable (log gone, HTTP 404) | 94 | 78 |
| fabricated references | **0** | **0** |
| classification line present | 84/84 | 84/84 |

**Class accuracy is not a gate.** The incumbent itself sits at 51.2 % on this sample against an
always-`Test issue` baseline of 56.0 %; 025 closed the rule layer as not separable. The complete
comment is the artifact that was judged.

**Corroborating runs** agree with the no-difference result: 19 jobs read against their own Progress
ticket (`recent_jobs_ticket_crosscheck.md`), 191 jobs with mechanical ticket overlap and a 12-job hand
reading (`overnight_load_footprint_eval.md`), and 30 long-log jobs (`gemma_vs_qwen4_large_context.md`).
No run found a job where one arm explained the failure and the other did not.

## Cost

| Metric | candidate | control |
|---|---|---|
| median per job | 90.4 s | 99.7 s |
| p90 per job | 250.5 s | 226.2 s |
| max per job | 525.9 s | 428.2 s |
| jobs where the arm was faster | 41 of 84 | 43 of 84 |
| server RSS (031, same flags) | 58.7-62.2 GB | 99.6-102.1 GB |
| prefill / decode tok/s (031 median) | 17.6 / **4.2** | **23.8** / 3.2 |

**The per-arm medians do not carry a cost verdict.** The second run for a job was faster in 72 of 84
pairs, median ratio **0.62**, and the effect grows with job size: 1.03 below 40 s, 0.80 at 40-80 s,
0.62 at 80-160 s, 0.54 at 160-400 s. It is symmetric between arms (candidate first: candidate 135.0 s,
control 73.6 s; control first: candidate 76.1 s, control 152.2 s), so the aggregate medians cancel it —
but each arm's median depends on which half of the jobs it led, and a 2x position term is larger than
any difference between the arms.

**The arms differ in three variables.** The launch script keeps `q8_0` KV and `--cache-ram 65536` for
every arm except GSQ-RCO, which runs `f16` KV, no prompt cache and an MTP draft head. A prefill rate
therefore mixes quant, KV bytes and draft work. In 032 the candidate's `prompt_tokens` counter ran
13.5k-28k against the control's 1.2k-13.4k on the same jobs, consistent with the MTP draft being
counted as prompt.

**No run measured an idle host.** w27 never took part in any evaluation. w26 also served production
`:8080` in 029, 030 and 031, and 032 added two more resident models. 029's sampler over its own window
(865 samples, 128 threads): `load1` median 20.2, p90 28.9, peak 86.4, 16 samples (2 %) above 64, first
half 22.6 against second half 13.1.

## Decision

**Keep `UD-Q4_K_M`** — on quality, because no instrument separated the arms, not because GSQ-RCO lost.
028 proceeded unchanged and both workers now serve `UD-Q4_K_M`.

**The cost question is settled by** [qwen4_flag_decomposition.md](qwen4_flag_decomposition.md)
(2026-12-15): with matched flags GSQ-RCO prefills 13-15 % slower and decodes 11-12 % faster than
`UD-Q4_K_M`, and on the tool's prompt shape that is +10.6 % per job. The 1.4-2.3x gap this record could
not attribute came from `f16` KV, the MTP draft and the long-prompt cohort.

**Quality needs a better reference, not another model.** Five of twelve hand-checked jobs cite a ticket
that is not their failure, so the mechanical instruments measure agreement with a stale reference. The
next lever is the taxonomy prompt in `os-autoinst-scripts` plans 028/029 plus a labelled cause per job.

**Harness lesson.** The run record stored no per-row counters and no load, `run_paired_eval.py` warms
neither arm, and the judge script attributed a seeded order to a prompt that did not follow it until
that was fixed before the full pass. The first two are fixed: the driver now records the server
`/metrics` delta per row, `load1`, and one discarded warm-up job per arm.
