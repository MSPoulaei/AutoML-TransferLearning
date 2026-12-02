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


@pytest.mark.parametrize("name", list(METHODS))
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
