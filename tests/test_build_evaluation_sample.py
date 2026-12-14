# Copyright SUSE LLC
"""Unit tests for build_evaluation_sample."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from scripts.benchmarking.build_evaluation_sample import job_refs, main, recent_failures, select, started_at


class TestTimes:
    """Job start times arrive with or without an offset."""

    @staticmethod
    def test_offset_is_kept() -> None:
        assert started_at({"t_started": "2026-12-01T10:00:00Z"}) == datetime(2026, 12, 1, 10, 0, tzinfo=UTC)

    @staticmethod
    def test_naive_time_becomes_utc() -> None:
        assert started_at({"t_started": "2026-12-01T10:00:00"}).tzinfo is UTC


class TestJobRefs:
    """A job's own log wins over its comments."""

    @staticmethod
    def test_log_reference_is_used() -> None:
        def get(url: str, **kwargs: object) -> bytes:
            return b"soft failure boo#123456\n"

        assert job_refs({"id": 1}, get) == ["boo#123456"]

    @staticmethod
    def test_comments_are_the_fallback() -> None:
        def get(url: str, **kwargs: object) -> bytes:
            if "comments" in url:
                return json.dumps([{"text": "bsc#999 issue"}]).encode()
            return b"no reference here"

        assert job_refs({"id": 1}, get) == ["bsc#999"]

    @staticmethod
    def test_job_without_reference_is_dropped() -> None:
        def get(url: str, **kwargs: object) -> bytes:
            return b"" if "comments" not in url else b"[]"

        assert job_refs({"id": 1}, get) == []


class TestSelect:
    """The newest jobs are taken and one ticket cannot dominate."""

    @staticmethod
    def test_cap_per_ticket_and_newest_first() -> None:
        jobs = [{"id": job_id, "name": f"t{job_id}"} for job_id in range(1, 8)]

        def get(url: str, **kwargs: object) -> bytes:
            job_id = int(url.rsplit("/tests/", maxsplit=1)[-1].split("/", maxsplit=1)[0]) if "/tests/" in url else 0
            return b"boo#111" if job_id in {6, 7} else b"boo#222"

        chosen = select(jobs, per_ticket=1, target=2, get=get)
        assert [row["job_id"] for row in chosen] == [7, 5]
        assert chosen[0]["refs"] == ["boo#111"]


class TestRecentFailures:
    """Only jobs inside the window are kept."""

    @staticmethod
    def test_old_jobs_are_dropped() -> None:
        payload = {
            "jobs": [
                {"id": 1, "t_started": datetime.now(UTC).isoformat(), "name": "new"},
                {"id": 2, "t_started": "2020-01-01T00:00:00Z", "name": "old"},
            ]
        }
        pages = [json.dumps(payload).encode(), json.dumps({"jobs": []}).encode()]
        calls = iter(pages)

        def get(url: str, **kwargs: object) -> bytes:
            return next(calls)

        assert [job["id"] for job in recent_failures(days=2, get=get)] == [1]


class TestMain:
    """The command line writes a dataset and a reference map."""

    @staticmethod
    def test_files_are_written(monkeypatch) -> None:
        jobs = [{"id": 5, "t_started": datetime.now(UTC).isoformat(), "name": "t"}]
        monkeypatch.setattr("scripts.benchmarking.build_evaluation_sample.recent_failures", lambda days: jobs)
        monkeypatch.setattr(
            "scripts.benchmarking.build_evaluation_sample.job_refs",
            lambda job, get=None: ["poo#1"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.json"
            refs = Path(tmp) / "refs.json"
            assert main(["--dataset", str(dataset), "--refs", str(refs)]) == 0
            entries = json.loads(dataset.read_text())["entries"]
            mapping = json.loads(refs.read_text())
        assert entries == [{"job_id": 5, "test_name": "t", "ground_truth": "unknown", "reference": "poo#1"}]
        assert mapping == {"5": ["poo#1"]}
