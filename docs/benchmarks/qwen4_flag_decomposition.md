# Qwen4 latency decomposed: quant, KV type and MTP on w26

Plan 036, ticket poo#210528, 2026-12-15. One host, one evaluation server at a time, cold probes at
1.7k, 5.2k, 13k and 33k target prompt tokens. The point is not another model ranking: it is to say which
of the three things that changed together in 031 and 032 costs the prefill rate they reported.

## Result

**The attributes split, and the deployed line wins on the workload the tool actually runs.**

| Cell | Weights | KV | MTP | `-fa` | prefill tok/s at 5.2k / 13k | vs R | decode tok/s at 13k | vs R |
|---|---|---|---|---|---|---|---|---|
| **R** | `UD-Q4_K_M` | `q8_0` | none | on | 190 / 185 | — | 22.6 | — |
| R2 (drift control) | `UD-Q4_K_M` | `q8_0` | none | on | 194 / 190 | 0.98 / 0.97 | 22.8 | 0.99 |
| K2 | `UD-Q4_K_M` | `f16` | none | on | 191 / 160 | 1.00 / 0.86 | 23.9 | 1.06 |
| M | `UD-Q4_K_M` | `q8_0` | `draft-mtp` n3 | on | 170 / 164 | 0.89 / 0.89 | 26.3 | 1.16 |
| G | `GSQ-RCO IQ3_XXS` | `f16` | `draft-mtp` n3 | on | 145 / 112 | 0.76 / 0.60 | 44.5 | 1.97 |
| Gq | `GSQ-RCO IQ3_XXS` | `q8_0` | none | on | 165 / 161 | 0.87 / 0.87 | 25.4 | 1.12 |
| Koff | `UD-Q4_K_M` | `f16` | none | off | 146 / 146 | 0.77 / 0.79 | 18.1 | 0.80 |

Every cell: pinned image `1c8e5aba7d20` (= digest `a43fd2e2…`, build `b13151`), `-t 64`, `--ctx-size
131072`, `--parallel 1`, `--cache-ram 65536`, one container on `w26:8082`, production `:8080` untouched.
Probes are cold (`cache_prompt: false`), 64 predicted tokens, sizes probed forward then in reverse, two
samples per cell and size. The ratio columns pair probes by pass and slot; a missing probe removes its
key instead of shifting a neighbour.

**The decomposition.** GSQ-RCO's prefill penalty was published as 17.6 against 23.8 tok/s (031) and
17.4 against 39.6 (032), i.e. 1.4x to 2.3x. With matched flags it is **1.15x**: 13 % at 5.2k and 13k,
growing to 1.35x only at the 53k-token probe. The rest of the published gap is configuration:

- **`f16` KV costs nothing at 5.2k and 14 % at 13k, and decodes 6-10 % faster** (K2 against R). The
  first `f16` cell (`K` in `data/036/K.json`) ran at `load1` 86-94 and is excluded: a rerun at ordinary
  load reproduces R at 5.2k and only loses at the largest prompt.
- **MTP costs 11 % prefill and buys 0-16 % decode** on `UD-Q4_K_M` (M against R), and 27 % prefill at
  53k tokens, where it loses more than it gains. On GSQ-RCO (G against Gq) the same flag nearly doubles
  decode, 1.46x to 2.0x, which is what made the old arm look fast on COST and slow on QUALITY.
- **The quant itself**, at production flags, is 13 % slower to prefill and 11-12 % faster to decode
  (Gq against R) at every size.

**On the tool's shape, every alternative is slower.** A job sends ~13,000 prompt tokens over three
requests and predicts ~350 tokens (031). Time from the measured rates:

| Cell | prefill | decode | per job | vs R |
|---|---|---|---|---|
| R | 69.5 s | 15.4 s | **84.9 s** | — |
| Gq | 80.2 s | 13.7 s | 93.9 s | +10.6 % |
| M | 78.3 s | 13.8 s | 92.1 s | +8.5 % |
| G | 100.0 s | 8.5 s | 108.5 s | +27.8 % |
| K2 | 81.3 s | 14.6 s | 95.9 s | +13.0 % |

Prefill is 82 % of the time, so decode speed barely moves a job, and no flag or quant tested here pays
for the prefill it costs. The 191-job run measured 77.1 s and 79.2 s for the two arms on the same host
(`overnight_load_footprint_eval.md`), consistent with this estimate.

**`-fa off` cannot be applied to the deployed line.** `q8_0` V cache requires Flash Attention, so the
deployed flags cannot take `-fa off` at all; with an `f16` V cache the cell (Koff) shows no consistent
gain over `f16` + `-fa on` (K2) and stays below the deployed line. Plan 033's premise came from w38's
coding line, a different model, KV type, thread count and build.

## Newer upstream builds, 2026-12-16

The GSQ-RCO repository published seven more builds and a Q8_0 n-gram table on 2026-12-15/16, and its
README now recommends `Q3_K` for a "speed and quality balance". The two K builds that could plausibly
change the prefill bound were probed the same way, against the same reference cell in a second session
whose own reference (`R3`) reproduced `R` within 2 %. The n-gram table was not re-downloaded: the
README states its type "changes neither VRAM nor speed".

| Cell (production flags otherwise) | 5.2k prefill | 13k prefill | vs R | 13k decode | vs R | per job |
|---|---|---|---|---|---|---|
| R | 192 | 188 | — | 22.7 | — | **84.4 s** |
| Q3_K | 159 | 157 | 0.83 | 23.9 | 0.95 | 97.4 s (+15.4 %) |
| Q3_K + MTP | 150 | 147 | 0.78 | 45.5 | 0.50 | 96.3 s (+14.1 %) |
| Q4_K_S | 143 | 163 | 0.74-0.87 | 23.2 | 0.98 | 95.1 s (+12.7 %) |
| Q4_K_S + MTP | 152 | 150 | 0.79 | 44.7 | 0.51 | 94.5 s (+12.0 %) |
| `IQ3_XXS` (the build measured above) | 165 | 161 | 0.87 | 25.4 | 1.12 | 94.5 s (+11.6 %) |

**No build reaches the bound that would make it win.** A GSQ-RCO build needs ≥ 183 tok/s prefill at 13k
with ~25 decode to match the deployed line's 84 s per job; the best measured is `IQ3_XXS` at 161. The
K builds read more weight bytes per token and their scalar dequant does not buy that back: `Q3_K` is
17 % slower to prefill than `UD-Q4_K_M`, and `Q4_K_S` 13 %. The README's recommendation ranks quality per
gigabyte, not CPU prefill.

MTP behaves the same as above: it doubles decode (0.50 against R) and costs 6-9 % prefill on the K
builds, which is not enough prefill loss to matter and not enough decode gain to pay for the prefill
these weights still cost. Adding it lands every K build at 94-97 s per job against 84 s for the deployed
line.

`Q4_K_S` is the noisiest cell here (its 5.2k probe is lower than its 13k probe, and one 1.7k decode
sample is an outlier); it was measured at `load1` 56-66 while the reference sat at 33-48.

## What this changes

- **031 and 032's prefill attribution is superseded.** Their within-run rankings stand; the cause of the
  gap is configuration, not the quant. A reader must not carry "GSQ-RCO prefills at half rate" into the
  next decision.
- **Production flags stay.** No cell beat the deployed line on the tool's prompt shape, so no rollout is
  proposed. `--spec-type draft-mtp` and an `f16` KV cache are both negatives here.
- **GSQ-RCO stays on w38 for coding**, where decode-heavy interactive use is the workload its draft head
  was tuned for, and its newer K builds do not change the o3 bound either.
- **The open lever is prefill**, not the model: 82 % of a job's model time is prompt processing at 185
  tok/s on 64 threads. A cheaper prompt (fewer log lines) or a faster prefill path would move a job by
  tens of seconds; swapping quants by 13 % does not.

## Data

The recorded probe reports and the three comparisons are in [data/036/](data/036/) as the harness wrote them.

## Limits

- **The host was not idle.** Production served `:8080` throughout; `load1` sat at 47-62 while the matrix
  ran and 28-45 during the drift control. The drift control reproduced R within 3 %, so the relative
  ratios are sound, but no absolute number here compares with 027's 252 tok/s isolated figure, which was
  measured on the production build with production flags and no co-tenant.
- **One cell had to be rerun.** `K` ran while production load reached `load1` 86-94 and reported 0.70
  prefill at 5.2k; `K2` at ordinary load reports 1.00. The lesson is in the harness, not the model: a
  cell is only comparable at a load the reference also saw, which is why every probe carries `load1`.
- **One build.** Every cell ran the pinned `b13151` image because the GSQ-RCO split is known to load only
  there; production runs `60d87f234f86` (build `b12977`). A flag winner would have needed a re-check on
  the production image; there is no winner.
- **Two samples per cell and size.** The reported range is the observed spread over the two passes, not
  an interval. The K cell ran at `load1` 86-94 and its decode numbers are visibly affected; its prefill
  deficit is larger than the others and is the one number to treat as approximate.
- **The 33k probes are single-shot** (`R`, `M`, `Gq`, 53,507 prompt tokens each), because a cold 53k
  prefill on GSQ-RCO costs five minutes.
