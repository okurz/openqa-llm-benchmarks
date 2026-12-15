# Benchmark records

- [../deployment.md](../deployment.md): what o3 runs now, the reference verdict quality, and the deciding measurement for every candidate.
- [gemma4_verdict_regression.md](gemma4_verdict_regression.md) and [llm_verdict_dataset_audit.md](llm_verdict_dataset_audit.md): the verdict quality of `openqa-llm-investigate` on the 50-job dataset, and why its verdicts collapse to one class.
- [gemma4_mtp_qat.md](gemma4_mtp_qat.md) and [gemma4_speculative_qat.md](gemma4_speculative_qat.md): the llama.cpp MTP draft-head and QAT-weight evaluation for the same model, with its dossier.
- [gemma_26b_a4b.md](gemma_26b_a4b.md), [model_variations_benchmark.md](model_variations_benchmark.md), [ornith_9b_gsq_rco.md](ornith_9b_gsq_rco.md) and [swift_qwen38_27b.md](swift_qwen38_27b.md): the candidate record — the incumbent's baseline, the quantisation and context-size variations, and the two candidates that were measured and rejected.
- [recent_jobs_ticket_crosscheck.md](recent_jobs_ticket_crosscheck.md): Qwen4 GSQ-RCO and UD-Q4_K_M on 19 recent o3 jobs, each comment read against the Progress ticket that names the failure.
- [overnight_load_footprint_eval.md](overnight_load_footprint_eval.md): the same two arms on 191 recent jobs, with host load, RSS, tokens and per-request time alongside the ticket comparison.
- [gemma_vs_qwen4_large_context.md](gemma_vs_qwen4_large_context.md): Gemma, Qwen4 UD-Q4_K_M and GSQ-RCO on 30 long-log jobs at the tool's 32k input budget and at 120k; the budget never bound.
- [qwen4_flag_decomposition.md](qwen4_flag_decomposition.md): Qwen4 on w26 decomposed into quant, KV type and MTP — the published GSQ-RCO prefill gap is 1.15x with matched flags, not 1.4-2.3x, and no flag beats the deployed line on the tool's prompt shape.
- [qwen4_gsq_rco_o3.md](qwen4_gsq_rco_o3.md): the 84-job blinded pairwise comparison of Qwen4 GSQ-RCO against UD-Q4_K_M — not separable on comment quality, unconsummated calibration gate, and a cost comparison the arms' own flags invalidate.
- [w38_flag_tuning.md](w38_flag_tuning.md): the paired flag sweep on w38's coding line — Flash Attention off gains 23-26% decode at 8k, MTP pays only on short prompts, draft depth 3 and 32 threads are already right.
- [w38_load_curve.md](w38_load_curve.md): 105 probes across 2.5k-80k prompt tokens binned by host load, the long-prompt decode drop, and the measured co-tenancy cost to the openQA workers on the same host.
- [inkling2_mini.md](inkling2_mini.md) and [inkling2_mini_verdict.md](inkling2_mini_verdict.md): the looped-`inkling2_loop` candidate — throughput, deployment and effort handling, and its quality replay against a same-build control.

## Verdict reference caveat

Every verdict percentage in the records below is measured on `tests/data/eval_dataset.json`, whose 50 rows
come from 7 tickets, one of them covering 21 rows. A ticket-content audit replaced those labels:
`tests/data/eval_dataset_v2.json` holds 204 scored rows over 84 tickets under the written policy in
`docs/research/verdict_label_policy.md`, and [verdict_dataset_v2.md](verdict_dataset_v2.md) records that
the policy reproduces on 16 of 20 rows against an independent reading. Read the numbers below as the
record of what was measured on that sample, not as a model ranking; the ticket-diverse comparison lives
in that file.

The evaluation tooling is in `scripts/benchmarking/`: `build_evaluation_sample.py` picks recent failures that cite a ticket, `run_paired_eval.py` drives any number of arms per job, `summarise_run.py` joins a run with the host sampling, and `ticket_overlap.py` scores comments against the ticket's own module and error strings.

The benchmark harness is in `scripts/benchmarking/`: `deploy_candidate.sh` starts and stops an isolated candidate container on an openQA worker, `fetch_eval_dataset.py` builds the dataset from the API, and `bench_throughput.py`, `run_investigate_eval.py`, `compare_spec_outputs.py` and `score_verdicts.py` measure it.

The design and the decision it serves are in [../spec/SPEC-cpu-llm-benchmarking.md](../spec/SPEC-cpu-llm-benchmarking.md) and [../intent/cpu-only-llm-models-o3.md](../intent/cpu-only-llm-models-o3.md); the background reads
in [../research/cpu-only-llm-inference.md](../research/cpu-only-llm-inference.md) and [../research/ornith_1_5_9b_gsq_rco.md](../research/ornith_1_5_9b_gsq_rco.md).

## Tool revisions

The verdict-quality records name tool revisions by what they changed rather than by commit hash,
because those changes were evaluated before they were upstream:

| Name used in the records | What it changes |
|---|---|
| pre-normalisation revision | reads the verdict without normalising it first |
| normalisation revision | normalises the verdict before reading it |
| base revision | the normalisation revision plus formatting only; the classification path is identical to the current revision |
| current revision | spells the verdict lines out and moves the classification into the summary header |
| rule-based fix | adds a rule that names the cause explicitly; measured and reverted |
| revert | drops the rule-based fix |
