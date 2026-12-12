# openQA LLM benchmarks

Measured model evaluations for the CPU-only LLM backend behind openQA's automatic failure triage
(`openqa-llm-investigate`) on o3. The records answer one question: which model and inference harness
o3 should run, resting on a measured number instead of a single job's impression.

## What is here

- [`docs/deployment.md`](docs/deployment.md) — what o3 runs now, the reference verdict quality, and the
deciding measurement for every candidate that was measured.
- [`docs/benchmarks/README.md`](docs/benchmarks/README.md) — the index of the individual reports, with
their verdict caveat and the tool revisions they cite.
- `docs/benchmarks/` — the individual measurement records.
- `docs/intent/`, `docs/spec/`, `docs/research/` — the goal, the design, and the background reads.
- `scripts/benchmarking/` — the harness. `deploy_candidate.sh` starts and stops an isolated candidate
  container on an openQA worker; `fetch_eval_dataset.py` builds the dataset from the API; the rest
  replay, score and compare runs.
- `tests/data/` — the labelled datasets and the audit sheet, built from public `openqa.opensuse.org` jobs.

Deployment facts for the o3 host (worker hosts, gateway port, quadlet parameters) stay in
[`os-autoinst/o3-config`](https://github.com/os-autoinst/o3-config).

## Running

```sh
make test    # pytest
make style   # ruff, shellcheck, shfmt
make check   # both
```

The harness itself needs an OpenAI-compatible endpoint plus access to o3 and the issue trackers. The
tests need neither: they drive the parsers, scorers and report writers with recorded inputs.

## Provenance

Carved out of [`os-autoinst/os-autoinst-scripts#832`](https://github.com/os-autoinst/os-autoinst-scripts/pull/832)
and the earlier `os-autoinst/o3-config` pull requests #1 and #2, none of which was the right home: it is
not `/etc` configuration and not a small openQA helper script. The reports keep the numbers and prose
they were written with; host names in the records are neutralised where the measurement does not need
them.

The request behind the work is https://progress.opensuse.org/issues/210528, a more capable model for the
CPU-only backend on o3.
