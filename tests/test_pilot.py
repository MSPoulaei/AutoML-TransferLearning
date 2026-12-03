"""Pilot scoring and LLM-reply parsing (no LLM calls)."""

import pytest

from src.benchmark.pilot import DATASETS, LLM, describe, parse_ranking, score
from src.benchmark.quicktune_data import ConfigRecord, ReplayTask

TRUTH = {"a": 0.9, "b": 0.7, "c": 0.5, "d": 0.1}


def test_score_perfect_and_reversed_orders():
    best = score(["a", "b", "c", "d"], TRUTH)
    assert best["spearman"] == pytest.approx(1.0) and best["regret@1"] == 0.0
    worst = score(["d", "c", "b", "a"], TRUTH)
    assert worst["spearman"] == pytest.approx(-1.0)
    assert worst["regret@1"] == pytest.approx(1.0) and worst["regret@3"] == pytest.approx(0.25)


def test_parse_ranking_tolerates_chatter_unknown_and_missing_names():
    reply = 'Sure!\n```json\n{"ranking": ["c", "zzz", "a", "c"]}\n```'
    order, valid = parse_ranking(reply, ["a", "b", "c", "d"])
    assert order == ["c", "a", "b", "d"] and not valid
    order, valid = parse_ranking('{"ranking": ["d", "c", "b", "a"]}', ["a", "b", "c", "d"])
    assert valid and order == ["d", "c", "b", "a"]
    assert parse_ranking("no json here", ["a", "b"]) == (["a", "b"], False)


def test_levels_reveal_only_what_they_should():
    task = ReplayTask("mtlbm/micro/set1/PNU", "micro", 19, [ConfigRecord("x", {"model": "a"}, (0.5,), (1.0,))])
    l0, l1, l2 = (describe(task, lv, ["a", "b"]) for lv in ("L0", "L1", "L2"))
    assert "X-ray" not in l0 and "Pneumonia" not in l0
    assert "X-ray" in l1 and "Meta-Album" not in l1
    assert "Pneumonia" in l2
    assert all(len(v) == 3 for v in DATASETS.values())


def test_llm_cache_prevents_paying_twice(tmp_path, monkeypatch):
    calls = []

    class Resp:
        status_code = 200
        headers: dict = {}

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": '{"ranking": []}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    import requests

    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(1) or Resp())
    llm = LLM("http://x", "k", "m", tmp_path / "cache.jsonl")
    llm.ask("p", 0)
    llm.ask("p", 0)
    assert len(calls) == 1 and llm.tokens["prompt"] == 10 and llm.tokens["cached"] == 1
    again = LLM("http://x", "k", "m", tmp_path / "cache.jsonl")  # cache survives restarts
    again.ask("p", 0)
    assert len(calls) == 1
