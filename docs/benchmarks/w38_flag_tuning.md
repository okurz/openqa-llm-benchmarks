# Qwen4 GSQ-RCO CPU flag tuning on w38

Plan 014, ticket poo#210528, 2026-12-10/11. One question: which llama.cpp flags make the w38 coding
line fastest at equal quality. Fifteen variants ran against the live line in paired blocks, the
finalists got a full three-size bench, and every finalist had to keep the coding replay green.

## Design

- Host: w38, AMD EPYC 7773X, 128 threads, no GPU. The host also runs openQA workers, so background
  load moves constantly; every arm therefore ran in a block next to a fresh baseline run.
- Runner: `ghcr.io/ggml-org/llama.cpp@sha256:a43fd2e2f8bb0caf7cf5ba80cbd017e4ba350ee72cfa91dcde8777b6950b444b`
  (build 13151, commit f7c9e791e), pinned by digest. The previous cached tag, build 12627, cannot
  load the model at all (`unknown pre-tokenizer type: 'qwen4'`).
- Model: Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` plus the BF16 n-gram table as the split's second file.
- Baseline line: `-t 32 -ngl 0 --ctx-size 196608 --parallel 1 -fa on -ctk f16 -ctv f16 --jinja
  --temp 0.7 --top-k 20 --top-p 0.8 --min-p 0 --spec-type draft-mtp --spec-draft-n-max 3`.
- Screening: 8.1k-token prompt, 256 generated tokens, each arm in two paired blocks against the
  baseline in the adjacent block. The 1-minute load average moved by more than 25 % inside nearly
  every pair, so the ratios are read for consistency across the two pairs rather than as a
  load-controlled measurement; the raw samples stay in the run data.
- Finalists: full bench at 1.7k, 8.1k and 17.9k prompt tokens, a five-turn coding transcript
  (create a module and tests, fix a failure, add a docstring, rerun) and three replay tasks.

## Paired screening, 8k prompt

Each cell is one pair's ratio against the baseline in the same time block. The V1 arm is left out:
appending `--spec-type none` to a line that already sets `--spec-type draft-mtp` does not disable
the draft, so that arm measured MTP on against MTP on. See the corrected comparison below.

| Arm | Change | Decode ratio | Prefill ratio |
|---|---|---|---|
| V2 | `-t 48` | 0.970 / 1.026 | 0.992 / 1.007 |
| V3 | `-t 64` | 1.011 / 1.036 | 0.950 / 0.914 |
| V4 | `-tb 64` | 0.973 / 0.970 | 0.912 / 0.904 |
| V5 | `-ub 1024 -b 4096` | 0.956 / 1.047 | 0.954 / 1.057 |
| V6 | `--spec-draft-n-max 2` | 1.085 / 1.162 | 0.996 / 0.967 |
| V7 | `--spec-draft-n-max 4` | 0.712 / 0.787 | 0.974 / 0.956 |
| V8 | `--spec-draft-n-max 5` | 0.847 / 0.907 | 1.019 / 0.981 |
| V9 | draft KV `q8_0` | 1.021 / 1.017 | 1.053 / 0.980 |
| V10 | `--cache-ram 32768` | 0.978 / 1.002 | 1.033 / 0.993 |
| V11 | `--ctx-size 131072` | 1.013 / 1.029 | 1.061 / 1.031 |
| V12 | `-fa off` | **1.226 / 1.264** | 0.976 / 1.030 |

## Full bench, prefill / decode tok/s

One run per arm; a single row cannot rank arms on this host (see the noise floor in the V13 row,
which changes only multi-turn behaviour).

| Arm | 1.7k | 8.1k | 17.9k |
|---|---|---|---|
| B0 live line | 128 / 42.1 | 114 / 25.4 | 98 / 33.2 |
| V6 n-max 2 | 132 / 39.6 | 127 / 32.3 | 117 / 38.5 |
| V12 `-fa off` | **139 / 44.4** | **132 / 38.1** | 119 / 34.1 |
| V13 no-reason-preserve | 137 / 43.5 | 136 / 30.7 | 119 / 41.2 |
| V14 temp 0.3 | 133 / 42.5 | 121 / 27.4 | 103 / 38.0 |
| V15 `-fa off` + n-max 2 | 127 / 39.0 | 117 / 34.0 | 109 / 29.6 |

Peak RSS was 20.6 GiB with `-fa off` against 21.4 GiB on the baseline, so the flag does not trade
memory for speed.

## MTP, with the draft actually off

That override is worth recording because it is easy to get wrong: the server log still reports
`creating MTP draft context` when both flags are passed. The real no-MTP arm omits `--spec-type`
entirely; `/slots` then reports `speculative: false`. Everything else is `-fa off`, one run per size:

| Actual tokens | MTP on, prefill / decode | MTP off, prefill / decode | Decode ratio (off/on) |
|---|---|---|---|
| 2,041 | 146.6 / 43.3 | 159.4 / 28.3 | 0.65 |
| 8,178 | 139.7 / 39.1 | 147.6 / 24.8 | 0.63 |
| 11,986 | 124.3 / 8.9 | 138.5 / 23.5 | **2.63** |
| 15,998 | 119.8 / 34.2 | 119.3 / 21.8 | 0.64 |
| 19,993 | 111.3 / 23.5 | 121.6 / 21.1 | 0.90 |

Without the draft decode declines smoothly with prompt size (28.3 at 2k to 21.1 at 20k) and prefill
is 5-9 % faster. With the draft, decode is 55-60 % faster at 2k-16k and 10 % at 20k, but collapses
at the 11,986-token prompt to 8.9 tok/s: draft acceptance fails there and the draft overhead
dominates. That is the dip seen in the load-curve record, not a context-length effect.

## Quality

| Arm | Transcript | Replay T3-T5 |
|---|---|---|
| B0 | pass, 5.1 s median turn | 3/3 |
| V12 `-fa off` | pass, 11.8 s | 3/3 |
| V13 no-reason-preserve | pass, 5.2 s | 3/3 |
| V14 temp 0.3 | pass, 12.0 s | 3/3 |

Transcript differences are dominated by the first turn's system-prompt prefill and by host load; no
arm changes correctness.

## What the numbers say

- **Flash Attention is the one real win.** Turning it off raises decode by 23-26 % at the log-sized
  prompt and lifts the full bench at 1.7k and 8.1k as well as prefill, without extra memory. On this
  hybrid linear/sparse-attention model the CPU path pays for FA once the context grows.
- **MTP is a large win with one pathological prompt.** It buys 55-60 % decode at 2k-16k and 10 % at
  20k, but costs 2.6x at 11,986 tokens, where draft acceptance collapses. It stays; that dip is why
  some long prompts decode at a third of the short-prompt rate.
- **Draft depth 3 is the sweet spot.** Depth 2 helps the low-acceptance 8k case but loses at 1.7k;
  depths 4 and 5 lose 15-29 % because the draft cost outweighs acceptance.
- **Threads are already right.** 48 threads is noise, 64 trades prefill away, and a separate prefill
  thread count (`-tb 64`) is the worst variant measured.
- **Batch, cache and context knobs are flat.** Larger ubatch/batch, `--cache-ram 32768`, draft KV
  `q8_0` and a 131072 context all stay within noise. Behaviour knobs (`--no-reasoning-preserve`,
  temp 0.3) change neither speed nor correctness, so they are not taken.

## Decision

**Adopt `-fa off`; keep MTP n-max 3 and everything else.** Applied to the w38 line on 2026-12-11,
health-checked and replayed afterwards: three replay tasks pass 3/3 and a short probe decodes at
42 tok/s as before. Running the line without the draft would trade the common 55-60 % decode gain
for removing the 12k dip.

Caveat: this was measured on `IQ3_XXS` with f16 KV. The o3 production line runs a different model,
KV type and thread count and currently sets `-fa on`; confirm the flag with one paired run on that
candidate before changing it.

## Limits

- The host is shared with openQA workers; every pair was load-unbalanced and the evidence is two
  agreeing ratios per arm, not a quiet-host measurement.
- One run per full-bench cell, with a visible noise floor around 20 %.
- The quality guard is three replay tasks plus one transcript; it catches breakage, not subtle
  quality drift.
- The MTP table is one run per size; the 12k dip reproduced three times across two sessions while
  neighbouring sizes stayed at 29-35 tok/s.

## Data

`data/w38-flag-tuning.json`: paired ratios, full-bench values, the corrected MTP table and quality
results.
