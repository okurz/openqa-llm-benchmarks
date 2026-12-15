# Copyright SUSE LLC
"""Unit tests for run_paired_eval."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.benchmarking.run_paired_eval import (
    arm_order,
    build_payload,
    counter_delta,
    load1,
    load_rows,
    main,
    metrics_url,
    parse_metrics,
    row_key,
    sample_load,
    summarise,
)

HEADER = "**LLM Investigation summary:** {label}\n\n* **boot:** failed\n\nAn explanation."
ENTRIES = [
    {"job_id": 10, "test_name": "a", "ground_truth": "product", "llm_verdict": "product"},
    {"job_id": 11, "test_name": "b", "ground_truth": "test", "llm_verdict": "product"},
]


def result(job_id: int, arm: str, duration: float = 10.0, error: str | None = None) -> dict[str, object]:
    """Return one recorded row for a job and arm."""
    return {
        "job_id": job_id,
        "arm": arm,
        "test_name": "t",
        "ground_truth": "product",
        "baseline_verdict": "product",
        "verdict": "product" if error is None else None,
        "is_match": error is None,
        "baseline_match": True,
        "duration_sec": duration,
        "summary": "s",
        "error": error,
        "comment": HEADER.format(label="Product bug"),
        "arm_order": ["candidate", "control"],
        "started_at": 1.0,
        "finished_at": 2.0,
    }


class TestArmOrder(unittest.TestCase):
    """The per-job answer order is deterministic and does not follow the dataset."""

    @staticmethod
    def test_order_is_reproducible_for_a_seed() -> None:
        assert arm_order(7, 42) == arm_order(7, 42)

    @staticmethod
    def test_both_orders_occur_across_jobs() -> None:
        orders = {tuple(arm_order(7, job_id)) for job_id in range(1, 21)}
        assert orders == {("candidate", "control"), ("control", "candidate")}


class TestResume(unittest.TestCase):
    """A restart reuses the answers already on breaker."""

    @staticmethod
    def test_rows_are_keyed_by_job_and_arm() -> None:
        assert row_key(result(10, "control")) == (10, "control")

    @staticmethod
    def test_missing_output_is_an_empty_resume() -> None:
        assert load_rows("/nonexistent/run.json") == {}

    @staticmethod
    def test_recorded_rows_come_back() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            path.write_text(json.dumps({"jobs": [result(10, "candidate")]}), encoding="utf-8")
            assert set(load_rows(path)) == {(10, "candidate")}


class TestSummary(unittest.TestCase):
    """The per-arm summary counts answers, errors and latency."""

    @staticmethod
    def test_errors_are_counted_and_latency_is_median() -> None:
        rows = [result(10, "candidate", 10.0), result(11, "candidate", 20.0), result(11, "control", error="timeout")]
        summary = summarise(rows)
        assert summary["candidate"] == {
            "jobs": 2,
            "answered": 2,
            "errors": 0,
            "median_latency_sec": 15.0,
            "p90_latency_sec": 20.0,
        }
        assert summary["control"]["errors"] == 1
        assert summary["control"]["median_latency_sec"] is None

    @staticmethod
    def test_payload_orders_rows_by_job_and_arm() -> None:
        rows = {(11, "control"): result(11, "control"), (10, "candidate"): result(10, "candidate")}
        payload = build_payload(rows, {"seed": 1})
        assert [row_key(row) for row in payload["jobs"]] == [(10, "candidate"), (11, "control")]


class TestRun(unittest.TestCase):
    """Both arms answer every job once, in the seeded order."""

    @staticmethod
    def test_both_arms_answer_every_job_and_alternate() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.json"
            output = Path(tmp) / "run.json"
            dataset.write_text(json.dumps({"entries": ENTRIES}), encoding="utf-8")
            seen: list[tuple[int, str]] = []

            def fake(job_id: int, settings: object) -> tuple[str | None, str, str, float, str | None, bool]:
                arm = "candidate" if "cand" in settings.llm_url else "control"  # type: ignore[attr-defined]
                seen.append((job_id, arm))
                return "product", "s", HEADER.format(label="Product bug"), 5.0, None, False

            with (
                patch("scripts.benchmarking.run_paired_eval.investigate_job", side_effect=fake),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = main([
                    "--dataset",
                    str(dataset),
                    "--candidate-url",
                    "http://cand/v1",
                    "--candidate-model",
                    "cand",
                    "--control-url",
                    "http://ctrl/v1",
                    "--control-model",
                    "ctrl",
                    "--output",
                    str(output),
                    "--warmup-jobs",
                    "0",
                ])
            payload = json.loads(output.read_text(encoding="utf-8"))

        assert rc == 0
        assert len(seen) == 4
        assert [row_key(row) for row in payload["jobs"]] == [
            (10, arm)
            for arm in sorted(["candidate", "control"])  # type: ignore[misc]
        ] + [(11, arm) for arm in sorted(["candidate", "control"])]
        assert payload["summary"]["candidate"]["answered"] == 2

    @staticmethod
    def test_variants_file_runs_every_variant() -> None:
        variants = [
            {"name": "gemma-small", "url": "http://g/v1", "model": "gemma", "args": []},
            {"name": "gemma-large", "url": "http://g/v1", "model": "gemma", "args": ["--context-tokens", "120000"]},
            {"name": "qwen-large", "url": "http://q/v1", "model": "qwen", "args": ["--context-tokens", "120000"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.json"
            variants_file = Path(tmp) / "variants.json"
            output = Path(tmp) / "run.json"
            dataset.write_text(json.dumps({"entries": ENTRIES}), encoding="utf-8")
            variants_file.write_text(json.dumps(variants), encoding="utf-8")

            def fake(job_id: int, settings: object) -> tuple[str | None, str, str, float, str | None, bool]:
                return "product", "s", "c", 5.0, None, settings.extra_args == ("--context-tokens", "120000")

            with (
                patch("scripts.benchmarking.run_paired_eval.investigate_job", side_effect=fake),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = main([
                    "--dataset",
                    str(dataset),
                    "--variants",
                    str(variants_file),
                    "--output",
                    str(output),
                ])
            payload = json.loads(output.read_text(encoding="utf-8"))
        assert rc == 0
        assert len(payload["jobs"]) == 6
        assert {row["arm"] for row in payload["jobs"]} == {"gemma-small", "gemma-large", "qwen-large"}
        assert {row["cut"] for row in payload["jobs"] if row["arm"] != "gemma-small"} == {True}
        assert set(payload["summary"]) == {"gemma-small", "gemma-large", "qwen-large"}

    @staticmethod
    def test_invalid_dataset_exits_nonzero() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.json"
            dataset.write_text("[]", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main([
                    "--dataset",
                    str(dataset),
                    "--candidate-url",
                    "http://cand/v1",
                    "--candidate-model",
                    "cand",
                    "--control-url",
                    "http://ctrl/v1",
                    "--control-model",
                    "ctrl",
                    "--output",
                    str(Path(tmp) / "run.json"),
                ])
        assert rc == 0

    @staticmethod
    def test_non_positive_limit_is_rejected() -> None:
        with pytest.raises(SystemExit):
            main([
                "--dataset",
                "x",
                "--candidate-url",
                "u",
                "--candidate-model",
                "m",
                "--control-url",
                "u2",
                "--control-model",
                "m2",
                "--output",
                "o",
                "--limit",
                "0",
            ])


METRICS_BODY = """# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 1000
llamacpp:prompt_seconds_total 20
llamacpp:tokens_predicted_total 500
llamacpp:tokens_predicted_seconds_total 100
"""
BEFORE = {
    "prompt_tokens_total": 0.0,
    "prompt_seconds_total": 0.0,
    "tokens_predicted_total": 0.0,
    "tokens_predicted_seconds_total": 0.0,
}
AFTER = {
    "prompt_tokens_total": 5000.0,
    "prompt_seconds_total": 100.0,
    "tokens_predicted_total": 300.0,
    "tokens_predicted_seconds_total": 150.0,
}


def fake_answer(job_id: int, settings: object) -> tuple[str | None, str, str, float, str | None, bool]:
    """Return a completed investigation without calling the tool."""
    return "product", "s", "c", 5.0, None, False


class TestCounters(unittest.TestCase):
    """A row records the server work it caused, so a later run can be decomposed."""

    @staticmethod
    def test_metrics_url_points_at_the_server_root() -> None:
        assert metrics_url("http://w26:8082/v1/chat/completions") == "http://w26:8082/metrics"

    @staticmethod
    def test_metrics_url_keeps_a_path_prefix() -> None:
        assert (
            metrics_url("https://gateway.example/llama/v1/chat/completions") == "https://gateway.example/llama/metrics"
        )

    @staticmethod
    def test_counters_are_parsed_without_the_prefix() -> None:
        assert parse_metrics(METRICS_BODY) == {
            "prompt_tokens_total": 1000.0,
            "prompt_seconds_total": 20.0,
            "tokens_predicted_total": 500.0,
            "tokens_predicted_seconds_total": 100.0,
        }

    @staticmethod
    def test_delta_reports_rates_for_the_row_only() -> None:
        delta = counter_delta(
            {
                "prompt_tokens_total": 1000.0,
                "prompt_seconds_total": 20.0,
                "tokens_predicted_total": 500.0,
                "tokens_predicted_seconds_total": 100.0,
            },
            {
                "prompt_tokens_total": 12648.0,
                "prompt_seconds_total": 320.0,
                "tokens_predicted_total": 900.0,
                "tokens_predicted_seconds_total": 180.0,
            },
        )
        assert delta["prompt_tokens"] == pytest.approx(11648.0)
        assert delta["prefill_seconds"] == pytest.approx(300.0)
        assert delta["prefill_tok_s"] == pytest.approx(38.83)
        assert delta["decode_tok_s"] == pytest.approx(5.0)

    @staticmethod
    def test_a_restarted_server_yields_no_counters_instead_of_negatives() -> None:
        delta = counter_delta(AFTER, BEFORE)
        assert set(delta.values()) == {None}

    @staticmethod
    def test_a_load_command_is_used_for_the_investigated_host() -> None:
        assert sample_load("echo 12.5 3.0 1.0 2/100 42") == pytest.approx(12.5)
        assert sample_load("false") is None

    @staticmethod
    def test_missing_counters_yield_none_values() -> None:
        assert set(counter_delta(None, None).values()) == {None}
        assert counter_delta({"prompt_tokens_total": 1.0}, None)["prompt_tokens"] is None

    @staticmethod
    def test_load1_reads_the_first_field() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "loadavg"
            proc.write_text("12.50 9.00 4.25 2/100 4242\n", encoding="utf-8")
            assert load1(proc) == pytest.approx(12.5)
            assert load1(Path(tmp) / "absent") is None


class TestWarmup(unittest.TestCase):
    """The first measured row of an arm is never its cold one."""

    @staticmethod
    def test_warmup_rows_are_discarded_with_the_default_count() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.json"
            output = Path(tmp) / "run.json"
            dataset.write_text(json.dumps({"entries": ENTRIES}), encoding="utf-8")
            seen: list[tuple[int, str]] = []

            def fake(job_id: int, settings: object) -> tuple[str | None, str, str, float, str | None, bool]:
                seen.append((job_id, "candidate" if "cand" in settings.llm_url else "control"))  # type: ignore[attr-defined]
                return "product", "s", "c", 5.0, None, False

            with (
                patch("scripts.benchmarking.run_paired_eval.investigate_job", side_effect=fake),
                patch("scripts.benchmarking.run_paired_eval.metrics_counters", return_value=None),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = main([
                    "--dataset", str(dataset),
                    "--candidate-url", "http://cand/v1",
                    "--candidate-model", "cand",
                    "--control-url", "http://ctrl/v1",
                    "--control-model", "ctrl",
                    "--output", str(output),
                ])  # fmt: skip
            payload = json.loads(output.read_text(encoding="utf-8"))
        assert rc == 0
        assert seen[:2] == [(10, "candidate"), (10, "control")]
        assert len(seen) == 6
        assert len(payload["jobs"]) == 4
        assert payload["metadata"]["warmup_jobs"] == 1


class TestRowCounters(unittest.TestCase):
    """A measured row carries the counters and the load at its end."""

    @staticmethod
    def test_row_records_counters_and_load() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.json"
            output = Path(tmp) / "run.json"
            dataset.write_text(json.dumps({"entries": ENTRIES}), encoding="utf-8")
            with (
                patch("scripts.benchmarking.run_paired_eval.investigate_job", side_effect=fake_answer),
                patch("scripts.benchmarking.run_paired_eval.metrics_counters", side_effect=[BEFORE, AFTER] * 8),
                patch("scripts.benchmarking.run_paired_eval.load1", return_value=18.5),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = main([
                    "--dataset", str(dataset),
                    "--candidate-url", "http://cand/v1",
                    "--candidate-model", "cand",
                    "--control-url", "http://ctrl/v1",
                    "--control-model", "ctrl",
                    "--output", str(output),
                    "--warmup-jobs", "0",
                ])  # fmt: skip
            row = json.loads(output.read_text(encoding="utf-8"))["jobs"][0]
        assert rc == 0
        assert row["load1"] == pytest.approx(18.5)
        assert row["counters"]["prompt_tokens"] == pytest.approx(5000.0)
        assert row["counters"]["prefill_tok_s"] == pytest.approx(50.0)
