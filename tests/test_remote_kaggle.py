"""The Kaggle job script echoes result files into its log; restore_files must rebuild them exactly."""

import contextlib
import io
import json

import pytest

from src.remote import kaggle


def _render(embed_limit: int) -> str:
    return kaggle.SCRIPT.format(
        code="", job=json.dumps(["x"]), pip="[]", pip_no_deps="[]", pip_uninstall="[]",
        embed_limit=embed_limit, mark=kaggle.FILE_MARK,
    )


def _run_embed(script: str, working) -> str:
    """Execute only the embedding tail of the job script against a fake /kaggle/working."""
    tail = script[script.index("# Echo small result files"):].replace("/kaggle/working", str(working))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
        exec("import base64, gzip, os, sys\nrc = 0\n" + tail, {})
    return buf.getvalue()


def test_results_round_trip_through_the_log(tmp_path):
    working = tmp_path / "working"
    (working / "results").mkdir(parents=True)
    summary = json.dumps({"acc": 0.98}).encode()
    blob = bytes(range(256)) * 2000  # binary, compresses poorly enough to need several chunks
    (working / "results" / "summary.json").write_bytes(summary)
    (working / "big.bin").write_bytes(blob)

    log_text = _run_embed(_render(10_000_000), working)
    dest = tmp_path / "dest"
    restored = kaggle.restore_files(log_text, dest)

    assert sorted(restored) == ["big.bin", "results/summary.json"]
    assert (dest / "results" / "summary.json").read_bytes() == summary
    assert (dest / "big.bin").read_bytes() == blob


def test_files_over_the_budget_are_reported_not_embedded(tmp_path):
    working = tmp_path / "working"
    working.mkdir()
    (working / "huge.bin").write_bytes(b"\x00" * 10)
    log_text = _run_embed(_render(0), working)
    assert kaggle.FILE_MARK + "-SKIPPED huge.bin" in log_text
    assert kaggle.restore_files(log_text, tmp_path / "dest") == []


def test_restore_refuses_paths_outside_dest(tmp_path):
    evil = f"{kaggle.FILE_MARK} ../escape.txt 0 1 H4sIAAAAAAAAA0sEAOjOOiwBAAAA\n"
    assert kaggle.restore_files(evil, tmp_path / "dest") == []
    assert not (tmp_path / "escape.txt").exists()
