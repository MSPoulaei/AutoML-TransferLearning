"""Replay environment accounting, protocol scoring and baseline behaviour."""

from pathlib import Path

import numpy as np
import pytest

from src.benchmark.baselines import METHODS
from src.benchmark.protocol import RunResult, aggregate, regret_curve, run_one
from src.benchmark.quicktune_data import ConfigRecord, ReplayTask, load_tasks
from src.benchmark.replay_env import BudgetExhausted, ReplayEnv

MODELS = ["m_small", "m_big"]


def _task(n_configs=40, epochs=10, seed=0, name="synthetic/set0/T0") -> ReplayTask:
    """Configs whose quality depends on model and lr; curves rise towards a plateau."""
    rng = np.random.default_rng(seed)
    configs = []
    for i in range(n_configs):
        model = MODELS[i % 2]
        lr = float(10 ** rng.uniform(-5, -2))
        plateau = 0.5 + 0.3 * (model == "m_big") - 0.1 * abs(np.log10(lr) + 3.5) + 0.02 * rng.standard_normal()
        curve = tuple(float(plateau * (1 - np.exp(-(e + 1) / 3))) for e in range(epochs))
        cost = 2.0 if model == "m_big" else 1.0
        configs.append(
            ConfigRecord(f"c{i}", {"model": model, "lr": lr, "opt": "adamw"}, curve, tuple([cost] * epochs))
        )
    return ReplayTask(name=name, split="synthetic", num_classes=10, configs=configs)


# ---------------------------------------------------------------- environment


def test_freeze_thaw_charges_only_new_epochs():
    task = _task()
    env = ReplayEnv(task, budget_seconds=1e9, max_epochs=10)
    cid = task.configs[1].config_id  # m_big, 2 s/epoch
    env.train(cid, 3)
    assert env.elapsed == pytest.approx(6.0)
    env.train(cid, 5)  # continue: +2 epochs
    assert env.elapsed == pytest.approx(10.0)
    env.train(cid, 2)  # already seen: free
    assert env.elapsed == pytest.approx(10.0)
    assert env.observed_curve(cid) == list(task.configs[1].curve[:5])


def test_budget_exhaustion_keeps_epochs_that_fit():
    task = _task()
    env = ReplayEnv(task, budget_seconds=5.0, max_epochs=10)
    with pytest.raises(BudgetExhausted):
        env.train(task.configs[1].config_id, 10)  # 2 s/epoch -> only 2 epochs fit
    assert env.epochs_done(task.configs[1].config_id) == 2
    assert env.elapsed == pytest.approx(5.0)


def test_short_curves_finish_early_and_cost_nothing_more():
    rec = ConfigRecord("short", {"model": "m_small"}, (0.1, 0.2), (1.0, 1.0))
    task = ReplayTask("t", "s", 2, [rec, ConfigRecord("other", {"model": "m_small"}, (0.3,) * 5, (1.0,) * 5)])
    env = ReplayEnv(task, budget_seconds=100, max_epochs=5)
    assert env.train("short", 5) == pytest.approx(0.2)
    assert env.is_finished("short") and env.elapsed == pytest.approx(2.0)


def test_incumbent_and_regret():
    task = _task()
    env = ReplayEnv(task, 1e9, max_epochs=10)
    assert env.normalized_regret() == 1.0
    best = max(task.configs, key=lambda c: c.best)
    env.train(best.config_id, 10)
    assert env.incumbent == pytest.approx(task.best_value)
    assert env.normalized_regret() == pytest.approx(0.0)


# ---------------------------------------------------------------- protocol


def _result(method, traj, seed=0, task="t"):
    return RunResult(method, task, "s", seed, 100.0, traj, 1.0, 0.0, traj[-1][1] if traj else float("-inf"), 0, 0, 0, 0.0)


def test_regret_curve_is_a_step_function():
    r = _result("a", [(10.0, 0.5), (50.0, 0.9)])
    grid = np.array([5.0, 10.0, 49.0, 50.0, 100.0])
    np.testing.assert_allclose(regret_curve(r, grid), [1.0, 0.5, 0.5, 0.1, 0.1])


def test_aggregate_ranks_and_rejects_unbalanced_runs():
    good = _result("good", [(1.0, 0.9)])
    bad = _result("bad", [(1.0, 0.5)])
    s = aggregate([good, bad], grid=np.array([10.0, 100.0]))
    assert s["methods"]["good"]["final_rank_mean"] == 1.0
    assert s["methods"]["bad"]["final_rank_mean"] == 2.0
    with pytest.raises(ValueError):
        aggregate([good, bad, _result("good", [(1.0, 0.9)], seed=1)], grid=np.array([10.0]))


# ---------------------------------------------------------------- baselines


FAST_METHODS = [m for m in METHODS if not m.startswith("quicktune")]  # quicktune has its own test (needs QTT)


@pytest.mark.parametrize("name", FAST_METHODS)
def test_every_method_respects_budget_and_is_deterministic(name):
    tasks = [_task(seed=s, name=f"synthetic/set0/T{s}") for s in range(4)]
    target, meta = tasks[0], tasks[1:]
    budget = 120.0
    a = run_one(METHODS[name](), target, budget, seed=3, meta_tasks=meta)
    b = run_one(METHODS[name](), target, budget, seed=3, meta_tasks=meta)
    assert a.trajectory and a.trajectory[-1][0] <= budget + 1e-9
    assert a.trajectory == b.trajectory
    assert 0.0 <= a.final_regret <= 1.0


def test_meta_prior_learns_the_shared_structure():
    """In the synthetic tasks the big model is always better; the meta prior must pick it first."""
    tasks = [_task(seed=s, name=f"synthetic/set0/T{s}") for s in range(6)]
    env = ReplayEnv(tasks[0], 1e9, max_epochs=10)
    from src.benchmark.baselines.model_based import _MetaSurrogate

    scores = _MetaSurrogate(tasks[1:], seed=0).score(env)
    top = sorted(scores, key=scores.get, reverse=True)[:5]
    assert all(env.hps(c)["model"] == "m_big" for c in top)


def test_tpe_acquisition_prefers_what_the_good_configs_share():
    """With m_big configs scored high and m_small low, TPE must propose an untried m_big config near lr=10^-3.5."""
    from src.benchmark.baselines.tpe import PoolParzen, tpe_pick

    task = _task(n_configs=60)
    env = ReplayEnv(task, 1e9, max_epochs=10)
    ids = env.config_ids
    scored = {c.config_id: c.best for c in task.configs[:20]}
    pool = PoolParzen([env.hps(c) for c in ids])
    pick = tpe_pick(pool, scored, ids[20:], env.hps, gamma=0.25, rng=np.random.default_rng(0))
    assert env.hps(pick)["model"] == "m_big"
    assert abs(np.log10(env.hps(pick)["lr"]) + 3.5) < 1.0


# ---------------------------------------------------------------- real data (optional)

REAL = Path("data/quicktune_metadataset/micro/eval_top1.json")


@pytest.mark.skipif(not REAL.exists(), reason="Quick-Tune meta-dataset not downloaded")
def test_real_micro_split_loads_cleanly():
    tasks = load_tasks("micro")
    assert len(tasks) == 30
    for t in tasks:
        assert 150 < len(t.configs) < 400
        for c in t.configs[:20]:
            assert len(c.curve) == len(c.epoch_cost) <= 50
            assert all(0.0 <= v <= 1.0 for v in c.curve)
            assert all(x > 0 for x in c.epoch_cost)
            assert c.hps["model"]


# ---------------------------------------------------------------- Quick-Tune (QTT)


@pytest.mark.slow
def test_quicktune_runs_through_qtt_and_caches_meta_training(tmp_path):
    pytest.importorskip("qtt")
    pytest.importorskip("gpytorch")
    from src.benchmark.baselines.quicktune import QuickTune

    tasks = [_task(n_configs=30, seed=s, name=f"synthetic/set0/T{s}") for s in range(4)]
    target, meta = tasks[0], tasks[1:]
    a = run_one(QuickTune(cache_dir=tmp_path), target, 150.0, seed=1, meta_tasks=meta)
    assert list(tmp_path.rglob("*.pt")), "meta-trained predictors must be cached"
    b = run_one(QuickTune(cache_dir=tmp_path), target, 150.0, seed=1, meta_tasks=meta)  # from cache
    assert a.trajectory and a.trajectory[-1][0] <= 150.0 + 1e-9
    assert a.n_epochs_observed > a.n_configs_touched, "QTT must continue some configs (multi-fidelity)"
    assert a.trajectory == b.trajectory, "same seed + cached predictors must reproduce the run"


# ---------------------------------------------------------------- report


def test_friedman_nemenyi_matches_demsar_example():
    """Demšar (2006): k=4 methods, N=14 datasets, alpha=0.05 -> CD = 2.569 * sqrt(4*5/(6*14)) = 1.25."""
    from src.benchmark.report import friedman_nemenyi

    rng = np.random.default_rng(0)
    final = rng.random((4, 14)) + np.arange(4)[:, None] * 0.5  # method 0 best
    st = friedman_nemenyi(final)
    assert st["cd"] == pytest.approx(1.25, abs=0.01)
    assert st["ranks"][0] < st["ranks"][3]
    assert sum(st["ranks"]) == pytest.approx(4 * 5 / 2)


def test_report_end_to_end(tmp_path):
    import json

    from src.benchmark.report import main

    tasks = [_task(seed=s, name=f"synthetic/set0/T{s}") for s in range(3)]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with open(run_dir / "runs.jsonl", "w") as f:
        for name in ("random", "hyperband", "tpe"):
            for i, t in enumerate(tasks):
                for seed in range(2):
                    r = run_one(METHODS[name](), t, 60.0, seed, [x for x in tasks if x is not t])
                    f.write(json.dumps(r.to_dict()) + "\n")
    main([run_dir], out=tmp_path / "out", alpha=0.05)
    for name in ("regret.png", "cd.png", "report.md", "stats.json"):
        assert (tmp_path / "out" / name).stat().st_size > 0
