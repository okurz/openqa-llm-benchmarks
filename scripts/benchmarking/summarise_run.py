#!/usr/bin/env python3
# Copyright SUSE LLC
"""Summarise one or more evaluation runs together with the host sampling taken alongside them.

A run records what each arm answered and how long it took; the sampler records what the host and
each server did while answering. Joining them per request window turns "arm A is faster" into a
number that also says what it cost: load, resident memory, tokens and prefill/decode rates.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

DEFAULT_SETTINGS = {"default": None}


def load_samples(path: Path) -> list[dict[str, Any]]:
    """Return the sampler lines in time order."""
    return sorted(
        (json.loads(line) for line in path.read_text().splitlines() if line.strip()), key=lambda row: row["t"]
    )


def server_mb(server: dict[str, Any]) -> float | None:
    """Return one server's memory in MB from whichever field the sampler wrote."""
    if server.get("rss_mb") is not None:
        return float(server["rss_mb"])
    if server.get("rss_kb"):
        return float(server["rss_kb"]) / 1024
    return None


def mean(values: list[float]) -> float | None:
    """Return the arithmetic mean, or None when there is nothing to average."""
    return round(statistics.fmean(values), 2) if values else None


def counter_delta(rows: list[dict[str, Any]], arm: str, counter: str) -> float | None:
    """Return a server counter's change over the window, or None with fewer than two readings."""
    values = [row["servers"].get(arm, {}).get("metrics", {}).get(counter) for row in rows]
    present = [value for value in values if value is not None]
    return round(present[-1] - present[0], 2) if len(present) >= 2 else None


def enrich(rows: list[dict[str, Any]], samples: list[dict[str, Any]], setting: str) -> list[dict[str, Any]]:
    """Attach the sampling numbers of each request window to its row."""
    enriched = []
    for row in rows:
        arm = row["arm"]
        inside = [s for s in samples if float(row["started_at"]) <= s["t"] <= float(row["finished_at"])]
        mine = [s["servers"].get(arm, {}) for s in inside]
        enriched.append(
            row
            | {
                "setting": setting,
                "load1_mean": mean([float(s["load"][0]) for s in inside]),
                "rss_mb_mean": mean([m for m in (server_mb(server) for server in mine) if m is not None]),
                "rss_mb_peak": max((m for m in (server_mb(server) for server in mine) if m is not None), default=None),
                "prompt_tokens": counter_delta(inside, arm, "llamacpp:prompt_tokens_total"),
                "predicted_tokens": counter_delta(inside, arm, "llamacpp:tokens_predicted_total"),
                "prefill_tok_s": mean([
                    s["metrics"]["llamacpp:prompt_tokens_seconds"]
                    for s in mine
                    if "llamacpp:prompt_tokens_seconds" in s.get("metrics", {})
                ]),
                "decode_tok_s": mean([
                    s["metrics"]["llamacpp:predicted_tokens_seconds"]
                    for s in mine
                    if "llamacpp:predicted_tokens_seconds" in s.get("metrics", {})
                ]),
            }
        )
    return enriched


def summarise(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return answered, error, cut, latency, load, memory and token figures per setting and arm."""
    summary: dict[str, dict[str, Any]] = {}
    for setting, arm in sorted({(row["setting"], row["arm"]) for row in rows}):
        group = [row for row in rows if row["setting"] == setting and row["arm"] == arm]
        answered = [row for row in group if not row.get("error")]
        durations = sorted(float(row["duration_sec"]) for row in answered)
        summary[f"{setting}/{arm}"] = {
            "jobs": len(group),
            "answered": len(answered),
            "errors": len(group) - len(answered),
            "cuts": sum(1 for row in group if row.get("cut")),
            "median_sec": round(statistics.median(durations), 1) if durations else None,
            "p90_sec": round(durations[int(len(durations) * 0.9)], 1) if durations else None,
            "max_sec": round(max(durations), 1) if durations else None,
            "load1_mean": mean([row["load1_mean"] for row in answered if row.get("load1_mean") is not None]),
            "rss_mb_peak": max((row["rss_mb_peak"] for row in answered if row.get("rss_mb_peak")), default=None),
            "prompt_tokens_median": _median(answered, "prompt_tokens"),
            "predicted_tokens_median": _median(answered, "predicted_tokens"),
            "prefill_tok_s_median": _median(answered, "prefill_tok_s"),
            "decode_tok_s_median": _median(answered, "decode_tok_s"),
        }
    return summary


def _median(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return round(statistics.median(values), 2) if values else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="Run file; can be repeated")
    parser.add_argument("--setting", action="append", default=[], help="Setting label per --run, in order")
    parser.add_argument("--samples", required=True, help="JSON-lines sampler file written during the runs")
    parser.add_argument("--output", help="Write the enriched report here")
    args = parser.parse_args(argv)

    samples = load_samples(Path(args.samples))
    settings = args.setting or ["default"] * len(args.run)
    rows: list[dict[str, Any]] = []
    for path, setting in zip(args.run, settings, strict=True):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows.extend(enrich(payload["jobs"], samples, setting))
    summary = summarise(rows)
    if args.output:
        Path(args.output).write_text(json.dumps({"summary": summary, "jobs": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
