# Copyright SUSE LLC
"""Unit tests for ticket_overlap."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from scripts.benchmarking.ticket_overlap import hits, load_comments, main, score_run, signatures, ticket_text

TICKET = """test fails in ima_setup

Observation
`Test died: Root file system is not ext4 but 'btrfs' at opensuse/tests/security/ima/ima_setup.pm line 28.`

```
root is not ext4
```

See also /tests/5221962#step/verify_efi_mok and x11utils::update_x11_vt.
"""


class TestSignatures:
    """Modules and quoted strings are what a ticket contributes."""

    @staticmethod
    def test_failing_module_is_extracted() -> None:
        assert "ima_setup" in signatures(TICKET)["modules"]

    @staticmethod
    def test_step_and_qualified_names_are_extracted() -> None:
        modules = signatures(TICKET)["modules"]
        assert "verify_efi_mok" in modules
        assert "x11utils::update_x11_vt" in modules

    @staticmethod
    def test_backticked_and_fenced_strings_are_extracted() -> None:
        strings = signatures(TICKET)["strings"]
        assert any("Root file system is not ext4" in value for value in strings)
        assert "root is not ext4" in strings

    @staticmethod
    def test_empty_text_has_no_signature() -> None:
        assert signatures("") == {"modules": [], "strings": []}


class TestHits:
    """A comment scores on the ticket's modules and strings."""

    @staticmethod
    def test_both_module_and_string() -> None:
        sig = signatures(TICKET)
        result = hits("The ima_setup module died: Test died: Root file system is not ext4 but 'btrfs'", sig)
        assert result["score"] == "both"

    @staticmethod
    def test_module_only() -> None:
        result = hits("The ima_setup module failed.", signatures(TICKET))
        assert result["score"] == "module"

    @staticmethod
    def test_nothing_in_common() -> None:
        assert hits("something unrelated", signatures(TICKET))["score"] == "none"


class TestScoreRun:
    """The tally counts every arm over the jobs of a run."""

    @staticmethod
    def test_tally_per_arm() -> None:
        comments = {
            1: {"a": "ima_setup died", "b": "unrelated text"},
            2: {"a": "unrelated", "b": "ima_setup died"},
        }
        result = score_run(comments, {"1": ["poo#1"], "2": ["poo#1"]}, {"poo#1": TICKET})
        assert result["jobs"] == 2
        assert result["tally"]["a"] == {"both": 0, "module": 1, "string": 0, "none": 1}
        assert result["tally"]["b"] == {"both": 0, "module": 1, "string": 0, "none": 1}
        assert result["entries"][0]["signature"] is True


class TestLoading:
    """Run files give comments per job and arm; unknown references are not fetched."""

    @staticmethod
    def test_comments_are_grouped() -> None:
        payload = {"jobs": [{"job_id": 1, "arm": "a", "comment": "c"}, {"job_id": 1, "arm": "b", "comment": ""}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            path.write_text(json.dumps(payload))
            assert load_comments(str(path)) == {1: {"a": "c"}}

    @staticmethod
    def test_unknown_reference_is_empty() -> None:
        assert ticket_text("none") == ""
        assert ticket_text("gh#owner/repo#1") == ""


class TestMain:
    """The command line scores a run against a reference map without network for missing tickets."""

    @staticmethod
    def test_scores_a_run_file() -> None:
        payload = {"jobs": [{"job_id": 1, "arm": "a", "comment": "ima_setup died"}]}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run.json"
            refs = Path(tmp) / "refs.json"
            out = Path(tmp) / "out.json"
            run.write_text(json.dumps(payload))
            refs.write_text(json.dumps({"1": ["none"]}))
            assert main([str(run), "--refs", str(refs), "--output", str(out)]) == 0
            result = json.loads(out.read_text())
        assert result["jobs"] == 1
        assert result["tally"]["a"] == {"both": 0, "module": 0, "string": 0, "none": 1}
