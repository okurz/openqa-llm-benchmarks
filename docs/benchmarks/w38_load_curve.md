# Qwen4 GSQ-RCO on w38: load-binned size curve and co-tenancy cost

Plan 015, ticket poo#210528, 2026-12-12 to 2026-12-14. Two questions: what the w38 coding line's
throughput curve looks like across prompt sizes when binned by the host's own load, and what running
inference costs the openQA workers co-located on the same host.

## Design

- Host and line: w38, Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` with the BF16 n-gram table, llama.cpp build
  13151 pinned by digest, `-fa off`, MTP n-max 3, 32 threads, 196608 context, one slot on an isolated
  server port. Production `:8080` stayed untouched.
- Probes: six prompt sizes requested at 2k, 8k, 16k, 32k, 48k, 64k tokens with a repeated-text
  prompt, 128 generated tokens, temperature 0. Overshoot gives actual sizes 2.5k to 79.6k tokens.
- Duty cycle: one probing pass over the six sizes in random order, then an idle window of twice the
  pass duration. Every 30 s the controller sampled load, running worker processes, both servers' CPU
  ticks and their busy state.
- Coverage: 105 probes (17-18 per size) over 46.8 h of samples in a 72 h window. The host's weekly
  reboot at Sunday 04:29 stopped the experiment container for 16 h before the restart fix; those
  hours have no probes. Both limitations are visible in the numbers below.
- Contention: every few hours, and only while `:8080` was idle, a fixed workload ran in three
  states: 16 processes hashing for 20 s (throughput), and one process hashing 120 rounds (latency),
  each with inference idle and during a 48k prefill.
- Real load: jobs assigned to host `worker38` were tracked through the public `openqa.suse.de` API
  with their exact start and finish times.

## Curve by prompt size

Median over all load bands.

| Requested | Actual tokens | Probes | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|
| 2k | 2,483 | 18 | 153.4 | 44.8 |
| 8k | 9,946 | 17 | 138.4 | 38.2 |
| 16k | 19,891 | 17 | 123.9 | **17.0** |
| 32k | 39,781 | 17 | 99.5 | 20.3 |
| 48k | 59,671 | 18 | 82.3 | 19.1 |
| 64k | 79,578 | 18 | 70.2 | 17.3 |

Prefill falls by half from the smallest to the largest prompt, roughly in line with prompt growth.
Decode falls from 38.2 tok/s at ~10k to 17.0 at ~20k in these weekend runs and then stays flat.

That looked like a cliff in context length, and the follow-up in the flag-tuning record shows it is
not that simple. With the MTP draft genuinely disabled, decode declines smoothly: 24.8 tok/s at 8k,
23.5 at 12k, 21.8 at 16k, 21.1 at 20k. With the draft on in the same window it was 39.1 at 8k and
34.2 at 16k and collapsed only at an 11,986-token prompt (8.9 tok/s, 2.6x slower than without the
draft). The weekend medians at 16k and above sit below that window's 34 tok/s at 16k because host
load and draft acceptance both move long-prompt decode; the size curve is a shape, not a fixed
speed.

## Curve by background load

Only the 24-32 and 32+ load bands carry enough samples at every size; lower bands fell into the
reboot gap or idle phases.

| Actual tokens | 24-32 load: prefill / decode | 32+ load: prefill / decode | Decode delta |
|---|---|---|---|
| 2,483 | 154.7 / 46.5 (n=7) | 144.8 / 43.5 (n=6) | -6.5 % |
| 9,946 | 141.6 / 39.8 (n=9) | 128.3 / 36.2 (n=6) | -9.0 % |
| 19,891 | 126.0 / 17.3 (n=9) | 116.9 / 16.0 (n=8) | -7.5 % |
| 39,781 | 100.8 / 20.8 (n=7) | 97.2 / 19.6 (n=10) | -5.8 % |
| 59,671 | 82.5 / 19.6 (n=5) | 81.5 / 18.9 (n=13) | -3.6 % |
| 79,578 | 71.7 / 17.7 (n=6) | 67.6 / 16.8 (n=12) | -5.1 % |

Prefill shows the same 1-9 % penalty. Background load matters, but less than prompt size: one band
step costs at most 9 %, while 2k to 80k costs 55 % of prefill and 60 % of decode.

## Co-tenancy cost

| Measurement | Idle | During 48k prefill | Ratio |
|---|---|---|---|
| 16-process hashing throughput | 25,588 MB/s | 25,535 MB/s | 0.998 |
| Single-process latency (120 rounds) | 0.62 s | 0.67 s | **1.078** |

The multi-process workload saturates and cannot see the 32 inference threads; the single-process
probe can: **+7.8 % wall time**, four samples per side, every prefill sample confirmed busy.

Server CPU share over the 46.8 h window: 464.7 CPU-hours, **7.8 % of the host's 128 threads**, about
20 cores while busy. The production server on its own port added 14.3 CPU-hours (0.24 %) because it
was barely used.

## Real openQA jobs

402 tracked jobs had both start and finish inside the sample window; median duration 980 s; 40 % of
all job-time ran while inference was busy. A per-scenario comparison is not usable: no test had five
high-overlap and five low-overlap jobs, and the raw high-versus-low split is circular because longer
jobs accumulate more overlap. The job data therefore supports no impact claim in either direction.

## What the numbers say

- The host's openQA workers are the dominant load (median `load1` 26.7, p90 39.9). The experiment
  added a 7.8 % average CPU share and an 8 % latency penalty to one sensitive probe.
- No cap or pinning is justified by these numbers. If worker latency ever becomes a complaint, a
  container CPU quota is the cheaper lever than changing per-request threads.
- Long-prompt decode is the user-facing limit: under the weekend load, analyses above 16k tokens
  decoded at 17-20 tok/s against 38-45 for short turns, and MTP draft acceptance can drop it further
  at specific prompt lengths. Keeping agent context under ~10k stays good advice; MTP itself remains
  a net win (55-60 % at 2-16k in the flag-tuning record).

## Decision

Leave the w38 line as it is. The curve and the co-tenancy numbers are recorded so a future cap or
context-budget change starts from a measurement.

## Limits

- Load bands below 24 have too few samples for large prompts, because the host was busy or the
  reboot gap covered the quiet windows.
- The latency probe has four samples per condition; the 7.8 % is consistent but not precise.
- Job durations are observational and confounded; the record deliberately makes no causal claim.

## Data

`data/w38-load-curve.json`: per-size and per-band medians, contention medians, CPU share and job
counts.
