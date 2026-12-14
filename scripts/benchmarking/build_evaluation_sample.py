#!/usr/bin/env python3
# Copyright SUSE LLC
"""Build an evaluation sample from recent failures whose log or comments name a ticket.

Jobs from the last days that still serve `autoinst-log.txt` and cite a bug or ticket give a
reference for nothing: the sample is only worth building because those tickets describe a cause
that a comment can be compared with. At most a few jobs per ticket keeps one recurring known issue
from dominating, and the reference map written next to the dataset says which ticket a job carries.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

OPENQA = "https://openqa.opensuse.org"
HEADERS = {"User-Agent": "openqa-llm-benchmarks/1", "Accept": "*/*"}
BUGREF_RE = re.compile(r"(?:boo|bsc|poo|bnc)#\d+")
LOG_WINDOW = 1_500_000


def fetch(url: str, timeout: int = 60, extra_headers: dict[str, str] | None = None) -> bytes:
    """Return a URL body."""
    request = urllib.request.Request(url, headers=dict(HEADERS) | (extra_headers or {}))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def started_at(job: dict[str, Any]) -> datetime:
    """Return a job's start time in UTC."""
    value = datetime.fromisoformat(job["t_started"])
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def job_refs(job: dict[str, Any], get: Callable[..., bytes] = fetch) -> list[str]:
    """Return the tickets a job's log head or its comments name."""
    try:
        head = get(
            f"{OPENQA}/tests/{job['id']}/file/autoinst-log.txt", extra_headers={"Range": f"bytes=0-{LOG_WINDOW}"}
        ).decode(errors="replace")
    except (urllib.error.URLError, OSError):
        return []
    refs = sorted(set(BUGREF_RE.findall(head)))
    if refs:
        return refs
    try:
        comments = json.loads(get(f"{OPENQA}/api/v1/jobs/{job['id']}/comments"))
    except (urllib.error.URLError, OSError, ValueError):
        return []
    return sorted({ref for comment in comments for ref in BUGREF_RE.findall(comment.get("text", ""))})


def recent_failures(days: int, get: Callable[..., bytes] = fetch) -> list[dict[str, Any]]:
    """Return the failed and incomplete jobs started within the last `days` days."""
    cutoff = datetime.now(UTC) - timedelta(days=days)
    jobs: list[dict[str, Any]] = []
    for page in range(20):
        url = f"{OPENQA}/api/v1/jobs?result=failed&result=incomplete&limit=100&order=-id&offset={page * 100}"
        batch = json.loads(get(url))["jobs"]
        if not batch:
            break
        keep = [job for job in batch if started_at(job) >= cutoff]
        jobs.extend(keep)
        if len(keep) < len(batch):
            break
    return jobs


def select(
    jobs: list[dict[str, Any]], per_ticket: int, target: int, get: Callable[..., bytes] = fetch
) -> list[dict[str, Any]]:
    """Return the chosen jobs with their references, newest first and capped per ticket."""
    with ThreadPoolExecutor(max_workers=10) as pool:
        found = [
            (job, refs) for job, refs in zip(jobs, pool.map(lambda job: job_refs(job, get), jobs), strict=True) if refs
        ]
    seen: dict[str, int] = defaultdict(int)
    chosen = []
    for job, refs in sorted(found, key=lambda pair: -pair[0]["id"]):
        if seen[refs[0]] >= per_ticket:
            continue
        seen[refs[0]] += 1
        chosen.append({"job_id": int(job["id"]), "test_name": job["name"], "refs": refs})
        if len(chosen) >= target:
            break
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--per-ticket", type=int, default=3)
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--dataset", required=True, help="Where the run dataset is written")
    parser.add_argument("--refs", required=True, help="Where the job-to-ticket map is written")
    args = parser.parse_args(argv)

    jobs = recent_failures(args.days)
    chosen = select(jobs, args.per_ticket, args.target)
    entries = [
        {"job_id": row["job_id"], "test_name": row["test_name"], "ground_truth": "unknown", "reference": row["refs"][0]}
        for row in chosen
    ]
    Path(args.dataset).write_text(
        json.dumps(
            {
                "metadata": {
                    "source": f"o3 failures of {args.days} days citing a ticket, max {args.per_ticket} per ticket"
                },
                "entries": entries,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    Path(args.refs).write_text(
        json.dumps({str(row["job_id"]): row["refs"] for row in chosen}, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{len(jobs)} job(s) scanned, {len(entries)} chosen", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
