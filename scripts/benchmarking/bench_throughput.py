#!/usr/bin/env python3
# Copyright SUSE LLC
"""Measure llama.cpp prompt-evaluation and decode throughput on a completion endpoint.

Sends deterministic log-shaped prompts of configurable token size, once cold and then
repeatedly with a warm prefix cache, and reports the server-side `timings` values:
prompt eval tokens/second (prefill) and predicted tokens/second (decode).
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bench_throughput")

DEFAULT_URL = "http://127.0.0.1:8082/v1/completions"
CHARS_PER_TOKEN = 4
LOG_LINE = (
    '[  512.345678] audit: type=1400 apparmor="DENIED" operation="open" '
    'profile="/usr/sbin/libvirtd" name="/var/run/libvirt/libvirt-sock" pid=4711 comm="libvirtd"\n'
)
BENCH_SEED = (
    "# Test died: no candidate needle with tag(s) 'gnome-desktop-ready' matched\n"
    "## Result: failed\n"
    "zypper: error: Failed to download 'repo-oss': Curl error 28: Operation timed out\n"
)


@dataclass
class Sample:
    """One request against the endpoint."""

    mode: str
    target_tokens: int
    wall_sec: float
    prompt_tokens: int | None
    prompt_per_second: float | None
    predicted_tokens: int | None
    predicted_per_second: float | None
    estimated: bool
    cell: str = ""
    probe_pass: int = 0
    warmup: bool = False
    timestamp: str = ""
    load1: float | None = None


@dataclass(frozen=True)
class Endpoint:
    """Completion endpoint and the request settings shared by every probe."""

    url: str
    model: str
    timeout: int


@dataclass(frozen=True)
class Cell:
    """One configuration under test: its name and the server attributes that differ."""

    name: str
    attributes: dict[str, str]


def parse_attributes(text: str) -> dict[str, str]:
    """Return `key=value` pairs from a comma-separated string."""
    attributes: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        key, _, value = item.partition("=")
        attributes[key.strip()] = value.strip()
    return attributes


def sample_load(command: str | None) -> float | None:
    """Return the 1-minute load average of the probed host, or None without a command."""
    if not command:
        return None
    try:
        completed = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30, check=False)
        return float(completed.stdout.split()[0])
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None


def probe_plan(sizes: list[int], repeats: int, mode: str, abba: bool) -> list[tuple[int, int, str]]:
    """Return (size, pass, mode) probes; `abba` replays the sizes in reverse after the forward pass.

    Reversing the size order in the second pass cancels a drift that grows with elapsed time,
    which otherwise lands on whichever size is probed last.
    """
    modes = ["cold", "warm"] if mode == "both" else [mode]
    forward = [(size, probe_mode) for size in sizes for probe_mode in modes for _ in range(repeats)]
    backward = list(reversed(forward))
    passes = [forward, backward] if abba else [forward]
    return [(size, index, probe_mode) for index, block in enumerate(passes) for size, probe_mode in block]


def build_prompt(target_tokens: int) -> str:
    """Return deterministic log-shaped text of roughly `target_tokens` tokens."""
    target_chars = max(target_tokens, 1) * CHARS_PER_TOKEN
    body = (BENCH_SEED + LOG_LINE * (target_chars // len(LOG_LINE) + 1))[:target_chars]
    return f"{BENCH_SEED}Continue this autoinst log analysis:\n{body}"


def parse_timings(payload: dict[str, Any], wall_sec: float) -> dict[str, Any]:
    """Extract the server timings; fall back to usage counters when the server omits them.

    `timings` is llama.cpp's authoritative server-side measurement and is what the
    benchmark reports; without it the wall clock includes queueing and HTTP overhead,
    so such a sample is flagged as estimated instead of being mixed in silently.
    """
    timings = payload.get("timings") or {}
    usage = payload.get("usage") or {}
    prompt_n = timings.get("prompt_n", usage.get("prompt_tokens"))
    predicted_n = timings.get("predicted_n", usage.get("completion_tokens"))
    estimated = timings.get("prompt_per_second") is None
    prompt_per_second = timings.get("prompt_per_second")
    predicted_per_second = timings.get("predicted_per_second")
    if estimated and prompt_n and wall_sec > 0:
        prompt_per_second = round(prompt_n / wall_sec, 2)
        predicted_per_second = round(predicted_n / wall_sec, 2) if predicted_n else None
    return {
        "prompt_tokens": prompt_n,
        "prompt_per_second": prompt_per_second,
        "predicted_tokens": predicted_n,
        "predicted_per_second": predicted_per_second,
        "estimated": estimated,
    }


def run_probe(
    endpoint: Endpoint,
    prompt: str,
    max_tokens: int,
    mode: str = "cold",
    target_tokens: int = 0,
    cell: str = "",
    probe_pass: int = 0,
    warmup: bool = False,
    load_command: str | None = None,
) -> Sample:
    """POST one completion request and return its throughput sample.

    A cold probe disables the server prefix cache, so its prefill rate covers the whole
    prompt; a warm probe relies on that cache and only measures the incremental tail.
    """
    body = json.dumps({
        "model": endpoint.model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "cache_prompt": mode != "cold",
    }).encode()
    # The endpoint URL is operator-supplied (--llm-url), not untrusted input.
    request = urllib.request.Request(endpoint.url, data=body, headers={"Content-Type": "application/json"})
    load_before = sample_load(load_command)
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=endpoint.timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")[:200]
        message = f"endpoint returned HTTP {err.code}: {detail}"
        raise RuntimeError(message) from err
    except urllib.error.URLError as err:
        message = f"endpoint unreachable: {err.reason}"
        raise RuntimeError(message) from err
    wall_sec = round(time.monotonic() - start, 2)
    timings = parse_timings(json.loads(raw), wall_sec)
    return Sample(
        mode=mode,
        target_tokens=target_tokens,
        wall_sec=wall_sec,
        prompt_tokens=timings["prompt_tokens"],
        prompt_per_second=timings["prompt_per_second"],
        predicted_tokens=timings["predicted_tokens"],
        predicted_per_second=timings["predicted_per_second"],
        estimated=timings["estimated"],
        cell=cell,
        probe_pass=probe_pass,
        warmup=warmup,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        load1=load_before,
    )


def _fmt(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


def format_markdown(samples: list[Sample], llm_model: str) -> str:
    """Return one Markdown table with a row per sample."""
    lines = [
        f"### Throughput ({llm_model})",
        "",
        "| Mode | Eval tokens | Wall (s) | Prefill tok/s | Decode tok/s | Estimated |",
        "|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {s.mode} | {s.prompt_tokens if s.prompt_tokens is not None else s.target_tokens} "
        f"| {s.wall_sec} | {_fmt(s.prompt_per_second)} | {_fmt(s.predicted_per_second)} "
        f"| {'yes' if s.estimated else 'no'} |"
        for s in samples
    )
    return "\n".join(lines)


def summarize(samples: list[Sample], modes: tuple[str, ...] = ("warm",)) -> dict[str, Any]:
    """Return the median throughput per target size over the recorded, non-warm-up probes."""
    summary: dict[str, Any] = {}
    targets = sorted({s.target_tokens for s in samples})
    for target in targets:
        recorded = [
            s for s in samples if s.target_tokens == target and s.mode in modes and not s.warmup and not s.estimated
        ]
        prefill = [s.prompt_per_second for s in recorded if s.prompt_per_second]
        decode = [s.predicted_per_second for s in recorded if s.predicted_per_second]
        summary[str(target)] = {
            "prefill_tok_s": round(statistics.median(prefill), 2) if prefill else None,
            "decode_tok_s": round(statistics.median(decode), 2) if decode else None,
            "samples": len(recorded),
        }
    return summary


def cell_values(report: dict[str, Any], mode: str) -> dict[str, dict[str, dict[tuple[int, int], float]]]:
    """Return per target size the recorded rates of one report, keyed by pass and slot.

    The key is `(probe_pass, ordinal within that pass and size)` so two cells that probed the same
    plan line up. Dropping an estimated sample removes its key instead of shifting the following
    ones onto a neighbour's value.
    """
    values: dict[str, dict[str, dict[tuple[int, int], float]]] = {}
    ordinals: dict[tuple[str, int], int] = {}
    for row in report.get("samples", []):
        if row.get("mode") != mode or row.get("warmup"):
            continue
        size = str(row.get("target_tokens"))
        probe_pass = int(row.get("probe_pass") or 0)
        ordinal = ordinals.get((size, probe_pass), 0)
        ordinals[size, probe_pass] = ordinal + 1
        key = (probe_pass, ordinal)
        entry = values.setdefault(size, {"prefill": {}, "decode": {}})
        if row.get("estimated"):
            continue
        if row.get("prompt_per_second") is not None:
            entry["prefill"][key] = float(row["prompt_per_second"])
        if row.get("predicted_per_second") is not None:
            entry["decode"][key] = float(row["predicted_per_second"])
    return values


def paired_ratio(reference: dict[tuple[int, int], float], other: dict[tuple[int, int], float]) -> dict[str, Any] | None:
    """Return the median ratio reference/other over the probes both cells recorded."""
    shared = sorted(set(reference) & set(other))
    ratios = [reference[key] / other[key] for key in shared if other[key]]
    if not ratios:
        return None
    return {
        "ratio": round(statistics.median(ratios), 3),
        "range": [round(min(ratios), 3), round(max(ratios), 3)],
        "samples": len(ratios),
    }


def compare_reports(reports: dict[str, dict[str, Any]], reference: str, mode: str) -> dict[str, Any]:
    """Return each cell's prefill and decode ratio against the reference cell, per prompt size."""
    if reference not in reports:
        message = f"reference cell {reference!r} not among {sorted(reports)}"
        raise ValueError(message)
    base = cell_values(reports[reference], mode)
    comparison: dict[str, Any] = {}
    for name, report in sorted(reports.items()):
        if name == reference:
            continue
        values = cell_values(report, mode)
        sizes: dict[str, Any] = {}
        for size in sorted(base, key=int):
            if size not in values:
                continue
            prefill_values = list(values[size]["prefill"].values())
            decode_values = list(values[size]["decode"].values())
            sizes[size] = {
                "prefill_tok_s": round(statistics.median(prefill_values), 2) if prefill_values else None,
                "decode_tok_s": round(statistics.median(decode_values), 2) if decode_values else None,
                "prefill_ratio": paired_ratio(base[size]["prefill"], values[size]["prefill"]),
                "decode_ratio": paired_ratio(base[size]["decode"], values[size]["decode"]),
            }
        comparison[name] = sizes
    return {"reference": reference, "mode": mode, "cells": comparison}


def ratio_text(entry: dict[str, Any] | None) -> str:
    """Return `median [low, high]` for one paired ratio, or a dash when it could not be paired."""
    return f"{entry['ratio']} [{entry['range'][0]}, {entry['range'][1]}]" if entry else "-"


def format_comparison(comparison: dict[str, Any], reports: dict[str, dict[str, Any]]) -> str:
    """Return a Markdown table of the ratios, one row per cell and prompt size."""
    lines = [
        (
            f"### Ratio against {comparison['reference']} ({comparison['mode']} probes, "
            "above 1 means the reference is faster)"
        ),
        "",
        "| Cell | Size | Prefill tok/s | Prefill ratio | Decode tok/s | Decode ratio |",
        "|---|---|---|---|---|---|",
    ]
    for name, sizes in comparison["cells"].items():
        attributes = reports[name].get("cell", {}).get("attributes", {})
        label = f"{name} ({', '.join(f'{key}={value}' for key, value in attributes.items())})" if attributes else name
        for size, row in sizes.items():
            lines.append(
                f"| {label} | {size} | {_fmt(row['prefill_tok_s'])} "
                f"| {ratio_text(row['prefill_ratio'])} "
                f"| {_fmt(row['decode_tok_s'])} | {ratio_text(row['decode_ratio'])} |"
            )
    return "\n".join(lines)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        message = "must be a positive integer"
        raise argparse.ArgumentTypeError(message)
    return number


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        message = "must not be negative"
        raise argparse.ArgumentTypeError(message)
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure llama.cpp prefill and decode throughput on a completion endpoint."
    )
    parser.add_argument("--llm-url", default=DEFAULT_URL, help="Completion endpoint URL")
    parser.add_argument("--llm-model", required=True, help="Model name served by the endpoint")
    parser.add_argument(
        "--token-target",
        type=positive_int,
        action="append",
        default=None,
        help="Prompt size in tokens, repeatable (default: 1000 5000 11000)",
    )
    parser.add_argument("--repeat", type=positive_int, default=2, help="Repetitions per size")
    parser.add_argument("--mode", choices=("cold", "warm", "both"), default="both", help="Probe modes")
    parser.add_argument("--abba", action="store_true", help="Replay the sizes in reverse after the first pass")
    parser.add_argument(
        "--warmup-probes",
        type=non_negative_int,
        default=0,
        help="Discarded probes before each recorded slot (size, mode, repeat and pass)",
    )
    parser.add_argument("--cell-name", default="", help="Name of this configuration, recorded in the report")
    parser.add_argument(
        "--cell-attributes",
        default="",
        help="Comma-separated key=value pairs that distinguish this cell, e.g. kv=q8_0,mtp=none",
    )
    parser.add_argument(
        "--load-command",
        default=None,
        help="Shell command printing the probed host's loadavg, sampled before each probe",
    )
    parser.add_argument("--max-tokens", type=positive_int, default=32)
    parser.add_argument("--timeout", type=positive_int, default=900)
    parser.add_argument("--compare", nargs="+", metavar="REPORT", help="Compare recorded reports instead of probing")
    parser.add_argument("--reference", default="R", help="Cell name every other cell is divided by")
    parser.add_argument(
        "--output",
        default=None,
        help="Report path (default: bench_throughput.json, or bench_throughput_compare.json with --compare)",
    )
    args = parser.parse_args(argv)

    if args.compare:
        reports: dict[str, Any] = {}
        for path in args.compare:
            report = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
            name = report.get("cell", {}).get("name") or pathlib.Path(path).stem
            if name in reports:
                parser.error(f"duplicate cell name {name!r}; give each report its own --cell-name")
            reports[name] = report
        modes = {str(report.get("probe_mode", "cold")) for report in reports.values()}
        if len(modes) != 1:
            parser.error(f"reports disagree on probe mode: {sorted(modes)}")
        mode = modes.pop()
        if args.reference not in reports:
            parser.error(f"--reference {args.reference!r} not among {sorted(reports)}")
        comparison = compare_reports(reports, args.reference, mode)
        output = pathlib.Path(args.output or "bench_throughput_compare.json")
        with output.open("w", encoding="utf-8") as handle:
            json.dump(comparison, handle, indent=2)
            handle.write("\n")
        print(format_comparison(comparison, reports))
        return 0

    endpoint = Endpoint(args.llm_url, args.llm_model, args.timeout)
    cell = Cell(args.cell_name, parse_attributes(args.cell_attributes))
    targets = args.token_target or [1000, 5000, 11000]
    prompts = {target: build_prompt(target) for target in targets}
    samples: list[Sample] = []
    discarded = 0
    for target, probe_pass, probe_mode in probe_plan(targets, args.repeat, args.mode, args.abba):
        for _ in range(args.warmup_probes):
            run_probe(
                endpoint,
                prompts[target],
                args.max_tokens,
                mode=probe_mode,
                target_tokens=target,
                cell=cell.name,
                probe_pass=probe_pass,
                warmup=True,
                load_command=args.load_command,
            )
            discarded += 1
        logger.info("Measuring %d target tokens (%s, pass %d)", target, probe_mode, probe_pass + 1)
        samples.append(
            run_probe(
                endpoint,
                prompts[target],
                args.max_tokens,
                mode=probe_mode,
                target_tokens=target,
                cell=cell.name,
                probe_pass=probe_pass,
                load_command=args.load_command,
            )
        )

    modes = tuple({"cold": ("cold",), "warm": ("warm",), "both": ("warm",)}[args.mode])
    report = {
        "cell": {"name": cell.name, "attributes": cell.attributes},
        "llm_url": args.llm_url,
        "llm_model": args.llm_model,
        "probe_mode": args.mode,
        "warmup_discarded": discarded,
        "summary": summarize(samples, modes),
        "samples": [asdict(s) for s in samples],
    }
    with pathlib.Path(args.output or "bench_throughput.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    # The Markdown table is the command's stdout output, consumed by callers.
    print(format_markdown(samples, args.llm_model))
    logger.info("Wrote %s", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
