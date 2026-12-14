# Copyright SUSE LLC
"""Unit tests for summarise_run."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from scripts.benchmarking.summarise_run import counter_delta, enrich, load_samples, main, server_mb, summarise


def sample(t: float, load: str = "10.0", rss_mb: float = 100.0, prompt: float = 1000.0) -> dict:
    """Return one sampler line."""
    return {
        "t": t,
        "load": [load, "5.0", "1.0"],
        "mem": {"MemAvailable": 1},
        "servers": {
            "arm": {
                "rss_mb": rss_mb,
                "metrics": {"llamacpp:prompt_tokens_total": prompt, "llamacpp:prompt_tokens_seconds": 12.0},
            }
        },
    }


def row(
    job: int = 1,
    arm: str = "arm",
    start: float = 0.0,
    end: float = 30.0,
    duration: float = 30.0,
    error: str | None = None,
) -> dict:
    """Return one run row."""
    return {
        "job_id": job,
        "arm": arm,
        "duration_sec": duration,
        "error": error,
        "cut": False,
        "started_at": start,
        "finished_at": end,
    }


class TestLoading:
    """Samples come back in time order and memory prefers the explicit field."""

    @staticmethod
    def test_samples_are_sorted() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            path.write_text("\n".join(json.dumps(sample(t)) for t in (3.0, 1.0, 2.0)))
            assert [s["t"] for s in load_samples(path)] == [1.0, 2.0, 3.0]

    @staticmethod
    def test_server_mb_prefers_rss_mb() -> None:
        assert server_mb({"rss_mb": 12.5, "rss_kb": 99999}) == pytest.approx(12.5)

    @staticmethod
    def test_server_mb_falls_back_to_kb() -> None:
        assert server_mb({"rss_kb": 2048}) == pytest.approx(2.0)

    @staticmethod
    def test_missing_memory_is_none() -> None:
        assert server_mb({}) is None


class TestCounters:
    """A counter needs two readings inside the window."""

    @staticmethod
    def test_delta_over_window() -> None:
        rows = [sample(1.0, prompt=100.0), sample(2.0, prompt=200.0)]
        assert counter_delta(rows, "arm", "llamacpp:prompt_tokens_total") == pytest.approx(100.0)

    @staticmethod
    def test_single_reading_is_none() -> None:
        assert counter_delta([sample(1.0)], "arm", "llamacpp:prompt_tokens_total") is None

    @staticmethod
    def test_unknown_arm_is_none() -> None:
        assert counter_delta([sample(1.0), sample(2.0)], "other", "llamacpp:prompt_tokens_total") is None


class TestEnrich:
    """Each row gets the numbers of its own request window."""

    @staticmethod
    def test_window_values_are_attached() -> None:
        samples = [
            sample(0.0, load="2.0", rss_mb=50.0, prompt=100.0),
            sample(20.0, load="4.0", rss_mb=60.0, prompt=300.0),
        ]
        enriched = enrich([row()], samples, "small")[0]
        assert enriched["setting"] == "small"
        assert enriched["load1_mean"] == pytest.approx(3.0)
        assert enriched["rss_mb_peak"] == pytest.approx(60.0)
        assert enriched["prompt_tokens"] == pytest.approx(200.0)

    @staticmethod
    def test_row_without_samples_has_no_numbers() -> None:
        enriched = enrich([row(start=100.0, end=200.0)], [sample(0.0)], "small")[0]
        assert enriched["load1_mean"] is None
        assert enriched["prompt_tokens"] is None


class TestSummarise:
    """Counts, cuts and medians are reported per setting and arm."""

    @staticmethod
    def test_errors_and_cuts_are_counted() -> None:
        rows = [row(job=1), row(job=2), row(job=3, error="timed out"), row(job=4)]
        rows[0]["cut"] = True
        for enriched in rows:
            enriched.setdefault("setting", "small")
        summary = summarise(enrich(rows, [sample(0.0), sample(10.0)], "small"))
        assert summary["small/arm"]["jobs"] == 4
        assert summary["small/arm"]["answered"] == 3
        assert summary["small/arm"]["errors"] == 1
        assert summary["small/arm"]["cuts"] == 1

    @staticmethod
    def test_median_latency() -> None:
        rows = [row(job=job, duration=duration) for job, duration in ((1, 10.0), (2, 20.0), (3, 60.0))]
        summary = summarise(enrich(rows, [sample(0.0), sample(10.0)], "small"))
        assert summary["small/arm"]["median_sec"] == pytest.approx(20.0)
        assert summary["small/arm"]["max_sec"] == pytest.approx(60.0)


class TestMain:
    """The command line joins a run with a sampler file and writes the report."""

    @staticmethod
    def test_report_is_written() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run.json"
            samples = Path(tmp) / "samples.jsonl"
            out = Path(tmp) / "out.json"
            run.write_text(json.dumps({"jobs": [row()]}))
            samples.write_text("\n".join(json.dumps(sample(t)) for t in (0.0, 10.0)))
            assert main(["--run", str(run), "--setting", "small", "--samples", str(samples), "--output", str(out)]) == 0
            payload = json.loads(out.read_text())
        assert payload["summary"]["small/arm"]["answered"] == 1
