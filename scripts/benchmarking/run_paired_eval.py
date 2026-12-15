#!/usr/bin/env python3
# Copyright SUSE LLC
"""Drive two investigation endpoints over the same jobs, alternating the arm order.

A run of `run_investigate_eval` measures one endpoint. Comparing two comments per job needs
both endpoints answered in the same window on the same host, so this driver alternates the
arm order per job from a recorded seed: drift on a shared host then hits both arms inside a
job instead of between days. Rows carry the arm name and their own start/finish times; the
serving host's load is sampled separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts.benchmarking.run_investigate_eval import (  # ruff: ignore[module-import-not-at-top-of-file]
    DEFAULT_RETRIES,
    DEFAULT_SCRIPT_PATH,
    InvestigateSettings,
    JobResult,
    investigate_job,
    load_dataset,
    write_report,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("run_paired_eval")

DEFAULT_JOB_TIMEOUT_SEC = 900
DEFAULT_LLM_TIMEOUT_SEC = 600
DEFAULT_SEED = 20261210
DEFAULT_WARMUP_JOBS = 1
FINDINGS_HEADER = "**LLM Investigation summary:**"


def script_digest(script_path: str) -> str:
    """Return a short content digest of the tool, so a non-git copy is still identifiable."""
    try:
        return hashlib.sha256(Path(script_path).read_bytes()).hexdigest()[:12]
    except OSError:
        return ""


def load1(path: str = "/proc/loadavg") -> float | None:
    """Return the local 1-minute load average, or None when it cannot be read."""
    try:
        return float(Path(path).read_text(encoding="utf-8").split()[0])
    except (OSError, IndexError, ValueError):
        return None


def metrics_url(chat_url: str) -> str | None:
    """Return the server's `/metrics` endpoint for a chat completions URL, keeping any path prefix."""
    parts = urllib.parse.urlsplit(chat_url)
    if not parts.scheme or not parts.netloc:
        return None
    base = parts.path
    for suffix in ("/v1/chat/completions", "/chat/completions"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, f"{base}/metrics", "", ""))


def sample_load(command: str | None) -> float | None:
    """Return the investigated host's 1-minute load, from a command or from the local `/proc`."""
    if not command:
        return load1()
    try:
        completed = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30, check=False)
        return float(completed.stdout.split()[0])
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None


EMPTY_COUNTERS: dict[str, float | None] = dict.fromkeys((
    "prompt_tokens",
    "predicted_tokens",
    "prefill_seconds",
    "decode_seconds",
    "prefill_tok_s",
    "decode_tok_s",
))
COUNTER_NAMES = (
    "prompt_tokens_total",
    "prompt_seconds_total",
    "tokens_predicted_total",
    "tokens_predicted_seconds_total",
)


def parse_metrics(text: str) -> dict[str, float]:
    """Return llama.cpp's cumulative token and time counters from a Prometheus body."""
    counters: dict[str, float] = {}
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if not name or name.startswith("#"):
            continue
        for counter in COUNTER_NAMES:
            if name.endswith(counter):
                try:
                    counters[counter] = float(value)
                except ValueError:
                    continue
                break
    return counters


def metrics_counters(chat_url: str, timeout: int = 5) -> dict[str, float] | None:
    """Return the server counters before or after one row, or None when it has no `/metrics`."""
    url = metrics_url(chat_url)
    if url is None:
        return None
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            counters = parse_metrics(response.read().decode(errors="replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return counters or None


def counter_delta(before: dict[str, float] | None, after: dict[str, float] | None) -> dict[str, float | None]:
    """Return one row's prompt and predicted work, with the rates the server reports for it."""
    if not before or not after:
        return EMPTY_COUNTERS.copy()
    prompt = after.get("prompt_tokens_total", 0.0) - before.get("prompt_tokens_total", 0.0)
    predicted = after.get("tokens_predicted_total", 0.0) - before.get("tokens_predicted_total", 0.0)
    prompt_sec = after.get("prompt_seconds_total", 0.0) - before.get("prompt_seconds_total", 0.0)
    predicted_sec = after.get("tokens_predicted_seconds_total", 0.0) - before.get("tokens_predicted_seconds_total", 0.0)
    if min(prompt, predicted, prompt_sec, predicted_sec) < 0:
        # A restarted server resets its counters, so the row has no measurable work.
        return EMPTY_COUNTERS.copy()
    return {
        "prompt_tokens": round(prompt, 1),
        "predicted_tokens": round(predicted, 1),
        "prefill_seconds": round(prompt_sec, 2),
        "decode_seconds": round(predicted_sec, 2),
        "prefill_tok_s": round(prompt / prompt_sec, 2) if prompt_sec > 0 else None,
        "decode_tok_s": round(predicted / predicted_sec, 2) if predicted_sec > 0 else None,
    }


def row_key(row: dict[str, Any]) -> tuple[int, str]:
    """Return the identity of a recorded row: one arm's answer for one job."""
    return int(row["job_id"]), str(row["arm"])


def load_rows(path: str | Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Return the rows of an earlier run, keyed by job and arm, so a restart resumes."""
    target = Path(path)
    if not target.exists():
        return {}
    payload = json.loads(target.read_text(encoding="utf-8"))
    return {row_key(row): row for row in payload.get("jobs", [])}


def arm_order(seed: int, job_id: int, names: tuple[str, ...] = ("candidate", "control")) -> list[str]:
    """Return the arm order for one job: deterministic per job, rotated by the seed."""
    digest = hashlib.sha256(f"{seed}:{job_id}".encode()).digest()
    offset = digest[0] % len(names)
    return list(names[offset:]) + list(names[:offset])


@dataclass(frozen=True)
class PairRun:
    """Everything one paired run needs besides the jobs: endpoints, order seed, output and metadata."""

    settings: dict[str, InvestigateSettings]
    seed: int
    output: str
    metadata: dict[str, Any]
    load_command: str | None = None


def run_pairs(
    entries: list[dict[str, Any]],
    config: PairRun,
    recorded: dict[tuple[int, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Investigate every job on both arms, persisting after each answer."""
    rows = dict(recorded)
    for index, entry in enumerate(entries, start=1):
        job_id = int(entry["job_id"])
        order = arm_order(config.seed, job_id, tuple(config.settings))
        for arm in order:
            if (job_id, arm) in rows:
                continue
            logger.info("[%d/%d] job %d arm %s", index, len(entries), job_id, arm)
            started = time.time()
            before = metrics_counters(config.settings[arm].llm_url)
            verdict, summary, comment, duration, error, cut = investigate_job(job_id, config.settings[arm])
            after = metrics_counters(config.settings[arm].llm_url)
            row = asdict(
                JobResult(
                    job_id=job_id,
                    test_name=entry.get("test_name", ""),
                    ground_truth=entry["ground_truth"],
                    baseline_verdict=entry.get("baseline_verdict", entry.get("llm_verdict")),
                    verdict=verdict,
                    is_match=verdict == entry["ground_truth"],
                    baseline_match=entry.get("baseline_verdict", entry.get("llm_verdict")) == entry["ground_truth"],
                    duration_sec=duration,
                    summary=summary,
                    error=error,
                    comment=comment,
                    cut=cut,
                )
            )
            row |= {
                "arm": arm,
                "arm_order": order,
                "started_at": round(started, 3),
                "finished_at": round(time.time(), 3),
                "load1": sample_load(config.load_command),
                "counters": counter_delta(before, after),
            }
            rows[job_id, arm] = row
            write_report(config.output, build_payload(rows, config.metadata))
    return sorted(rows.values(), key=row_key)


def warm_up(entries: list[dict[str, Any]], settings: dict[str, InvestigateSettings]) -> None:
    """Investigate and discard one job per arm, so the first measured row of no arm is a cold one."""
    for entry in entries:
        for arm, setting in settings.items():
            logger.info("warm-up job %d arm %s (discarded)", int(entry["job_id"]), arm)
            investigate_job(int(entry["job_id"]), setting)


def summarise(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return per-arm answered, error, median and p90 latency."""
    summary: dict[str, Any] = {}
    for arm in sorted({str(row["arm"]) for row in rows}):
        arm_rows = [row for row in rows if row["arm"] == arm]
        answered = [row for row in arm_rows if row.get("error") is None]
        durations = sorted(float(row["duration_sec"]) for row in answered)
        summary[arm] = {
            "jobs": len(arm_rows),
            "answered": len(answered),
            "errors": len(arm_rows) - len(answered),
            "median_latency_sec": statistics.median(durations) if durations else None,
            "p90_latency_sec": durations[int(len(durations) * 0.9)] if durations else None,
        }
    return summary


def build_payload(rows: dict[tuple[int, str], dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    """Return the run report for every recorded row, ordered by job then arm."""
    ordered = sorted(rows.values(), key=row_key)
    return {"metadata": metadata, "summary": summarise(ordered), "jobs": ordered}


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        message = "must not be negative"
        raise argparse.ArgumentTypeError(message)
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        message = "must be a positive integer"
        raise argparse.ArgumentTypeError(message)
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candidate-url", help="Chat completions endpoint of the candidate")
    parser.add_argument("--candidate-model")
    parser.add_argument("--control-url", help="Chat completions endpoint of the control")
    parser.add_argument("--control-model")
    parser.add_argument(
        "--variants",
        help="JSON list of {name, url, model, args} variants; each is one arm of the run",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--script-path", default=DEFAULT_SCRIPT_PATH)
    parser.add_argument("--job-timeout", type=positive_int, default=DEFAULT_JOB_TIMEOUT_SEC)
    parser.add_argument("--llm-timeout", type=positive_int, default=DEFAULT_LLM_TIMEOUT_SEC)
    parser.add_argument("--retries", type=positive_int, default=DEFAULT_RETRIES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixes the per-job arm order")
    parser.add_argument(
        "--load-command",
        default=None,
        help="Shell command printing the investigated host's loadavg (default: this host's /proc/loadavg)",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=positive_int, default=None)
    parser.add_argument(
        "--warmup-jobs",
        type=non_negative_int,
        default=DEFAULT_WARMUP_JOBS,
        help="Discarded jobs per arm before the measured set, so no arm pays the cold first run",
    )
    args = parser.parse_args(argv)

    try:
        entries = load_dataset(args.dataset)[args.start_index :][: args.limit]
    except (OSError, TypeError, ValueError):
        logger.exception("Invalid dataset %s", args.dataset)
        return 1
    variants = (
        json.loads(Path(args.variants).read_text(encoding="utf-8"))
        if args.variants
        else [
            {"name": "candidate", "url": args.candidate_url, "model": args.candidate_model, "args": []},
            {"name": "control", "url": args.control_url, "model": args.control_model, "args": []},
        ]
    )
    settings = {
        variant["name"]: InvestigateSettings(
            args.script_path,
            variant["url"],
            variant["model"],
            job_timeout_sec=args.job_timeout,
            llm_timeout_sec=args.llm_timeout,
            retries=args.retries,
            extra_args=tuple(variant.get("args") or ()),
        )
        for variant in variants
    }
    metadata = {
        "dataset": args.dataset,
        "seed": args.seed,
        "arms": {
            variant["name"]: {"url": variant["url"], "model": variant["model"], "args": variant.get("args") or []}
            for variant in variants
        },
        "script_path": args.script_path,
        "script_digest": script_digest(args.script_path),
        "llm_timeout": args.llm_timeout,
        "retries": args.retries,
        "job_timeout": args.job_timeout,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "warmup_jobs": args.warmup_jobs,
        "load_command": args.load_command,
    }
    config = PairRun(
        settings=settings, seed=args.seed, output=args.output, metadata=metadata, load_command=args.load_command
    )
    recorded = load_rows(args.output)
    if not recorded:
        warm_up(entries[: args.warmup_jobs], settings)
    rows = run_pairs(entries, config, recorded)
    logger.info("saved %d row(s) to %s", len(rows), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
