#!/usr/bin/env python3
# Copyright SUSE LLC
"""Score investigation comments on whether they share the ticket's own words.

A comment can be checked without a judge when the job's ticket names a module or quotes an error
line: either the comment repeats that, or it does not. The score is crude on purpose — it measures
overlap with the reference, so a ticket that describes something else scores everything as "none",
which is why the records built on it always report the number of tickets that carry a signature.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

HEADERS = {"User-Agent": "openqa-llm-benchmarks/1", "Accept": "*/*"}
PROGRESS = "https://progress.opensuse.org"
BUGZILLA = "https://bugzilla.suse.com"
BACKTICK_RE = re.compile(r"`([^`\n]{15,})`")
FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
FAILS_IN_RE = re.compile(r"(?:test |job )?fails in[ `*]*([A-Za-z0-9_:./-]{3,})", re.IGNORECASE)
STEP_RE = re.compile(r"/tests/\d+#step/([A-Za-z0-9_]+)")
QUALIFIED_RE = re.compile(r"\b([a-z][a-z0-9_]+::[a-z0-9_]+)\b")


def fetch(url: str, timeout: int = 40) -> bytes:
    """Return a URL body."""
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def ticket_text(ref: str, timeout: int = 40) -> str:
    """Return a ticket's title and body, or an empty string when it cannot be read."""
    kind, _, number = ref.partition("#")
    try:
        if kind == "poo":
            issue = json.loads(fetch(f"{PROGRESS}/issues/{number}.json", timeout))["issue"]
            return f"{issue.get('subject', '')}\n{issue.get('description', '')}"
        if kind in {"boo", "bsc", "bnc"}:
            bug = json.loads(fetch(f"{BUGZILLA}/rest/bug/{number}", timeout))["bugs"][0]
            text = f"{bug.get('summary', '')}\n"
            try:
                comments = json.loads(fetch(f"{BUGZILLA}/rest/bug/{number}/comment", timeout))["bugs"][str(number)]
                text += "\n".join(comment.get("text", "") for comment in comments["comments"][:3])
            except (urllib.error.URLError, OSError, ValueError, KeyError):
                pass
            return text
    except (urllib.error.URLError, OSError, ValueError, IndexError, KeyError):
        return ""
    return ""


def signatures(text: str, limit: int = 20) -> dict[str, list[str]]:
    """Return the module names and distinctive strings a ticket names."""
    modules = {match.group(1).split("/")[-1] for match in FAILS_IN_RE.finditer(text)}
    modules |= set(STEP_RE.findall(text))
    modules |= {match.group(1) for match in QUALIFIED_RE.finditer(text)}
    modules = {module.strip("*` ") for module in modules if len(module.strip("*` ")) >= 3}
    strings = [span.strip() for span in BACKTICK_RE.findall(text)]
    strings += [line.strip() for block in FENCE_RE.findall(text) for line in block.splitlines()]
    return {"modules": sorted(modules), "strings": [value for value in strings if len(value) >= 15][:limit]}


def hits(comment: str, sig: dict[str, list[str]]) -> dict[str, Any]:
    """Return which of the ticket's modules and strings the comment repeats."""
    flat = " ".join(comment.lower().split())
    module_hits = [module for module in sig["modules"] if module.lower() in flat]
    string_hits = [value for value in sig["strings"] if " ".join(value.lower().split())[:40] in flat]
    score = "both" if module_hits and string_hits else "module" if module_hits else "string" if string_hits else "none"
    return {"module_hits": module_hits, "string_hits": string_hits[:3], "score": score}


def load_comments(path: str) -> dict[int, dict[str, str]]:
    """Return every job's comment per arm from a run file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    comments: dict[int, dict[str, str]] = {}
    for row in payload["jobs"]:
        if row.get("comment"):
            comments.setdefault(int(row["job_id"]), {})[str(row["arm"])] = str(row["comment"])
    return comments


def score_run(
    comments: dict[int, dict[str, str]],
    refs: dict[str, list[str]],
    texts: dict[str, str],
) -> dict[str, Any]:
    """Return the per-arm score counts over the jobs that carry a ticket."""
    scores: dict[str, Counter[str]] = {}
    per_job: list[dict[str, Any]] = []
    for job, arms in sorted(comments.items()):
        ref = (refs.get(str(job)) or ["none"])[0]
        sig = signatures(texts.get(ref, "")) if ref != "none" else signatures("")
        entry: dict[str, Any] = {"job_id": job, "ticket": ref, "signature": bool(sig["modules"] or sig["strings"])}
        for arm, comment in arms.items():
            entry[arm] = hits(comment, sig)
            scores.setdefault(arm, Counter())[entry[arm]["score"]] += 1
        per_job.append(entry)
    tally = {
        arm: dict(Counter({key: counter[key] for key in ("both", "module", "string", "none")}))
        for arm, counter in scores.items()
    }
    return {"jobs": len(per_job), "tally": tally, "entries": per_job}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Run file with one comment per job and arm")
    parser.add_argument("--refs", required=True, help="JSON map job id to its ticket references")
    parser.add_argument("--output", help="Write the per-job result here")
    args = parser.parse_args(argv)

    comments = load_comments(args.run)
    refs = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    texts: dict[str, str] = {}
    for ref in {ref for refs_list in refs.values() for ref in refs_list}:
        if ref != "none" and ref not in texts:
            texts[ref] = ticket_text(ref)
    result = score_run(comments, refs, texts)
    signed = sum(1 for entry in result["entries"] if entry["signature"])
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({"jobs": result["jobs"], "tickets_with_signature": signed, "tally": result["tally"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
