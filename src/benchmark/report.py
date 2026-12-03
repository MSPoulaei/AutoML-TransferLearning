"""Paper-ready report for replay runs: regret curves, a critical-difference diagram and a table.

Several run directories can be merged, for example a baseline run plus a later
Quick-Tune run. They must share the split and budget, and every method must
cover the same (task, seed) pairs. For a duplicate (method, task, seed), the
directory given last wins.

    python -m src.benchmark.report results/replay/micro/A results/replay/micro/B --out results/report/micro

Statistics follow Demšar (2006):
1. Average each task's final regret over seeds.
2. Rank the methods per task.
3. Run the Friedman test, then the Nemenyi critical difference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Sequence

import numpy as np
import typer
from scipy import stats

from .protocol import RunResult, regret_curve, time_grid

app = typer.Typer(add_completion=False)

# One fixed colour per method (it follows the method across every figure), from a
# colour-vision-deficiency-checked 8-hue palette. Line styles are a second cue.
STYLE = {
    "random": ("#ec4647", (0, (1, 1.5))),
    "hyperband": ("#f47230", (0, (4, 1.5))),
    "tpe": ("#f2a600", (0, (6, 2, 1, 2))),
    "bohb": ("#ee7fac", (0, (3, 1, 1, 1))),
    "rf_bo": ("#6a4ce2", (0, (2, 2))),
    "meta_prior": ("#00b894", "-"),
    "meta_prior_hyperband": ("#008a17", (0, (5, 1))),
    "quicktune": ("#257de0", "-"),
}
FALLBACK = ("#6b6b6b", "-")


def load_runs(dirs: Sequence[Path]) -> list[RunResult]:
    by: dict[tuple, RunResult] = {}
    for d in dirs:
        with open(Path(d) / "runs.jsonl") as f:
            for line in f:
                r = RunResult(**json.loads(line))
                by[(r.method, r.task, r.seed)] = r
    runs = list(by.values())
    if len({(r.split, r.budget) for r in runs}) > 1:
        raise ValueError("runs mix splits or budgets")
    return runs


def _balanced(runs: list[RunResult]) -> tuple[list[str], list[str], list[int]]:
    methods = sorted({r.method for r in runs})
    tasks = sorted({r.task for r in runs})
    seeds = sorted({r.seed for r in runs})
    have = {(r.method, r.task, r.seed) for r in runs}
    missing = [(m, t, s) for m in methods for t in tasks for s in seeds if (m, t, s) not in have]
    if missing:
        raise ValueError(f"{len(missing)} runs missing, e.g. {missing[:3]}")
    return methods, tasks, seeds


def regret_tensor(runs: list[RunResult], grid: np.ndarray) -> tuple[list[str], np.ndarray]:
    """(methods, R) where R[m, task, t] is the regret averaged over seeds."""
    methods, tasks, seeds = _balanced(runs)
    by = {(r.method, r.task, r.seed): r for r in runs}
    R = np.array(
        [[np.mean([regret_curve(by[(m, t, s)], grid) for s in seeds], 0) for t in tasks] for m in methods]
    )
    return methods, R


def average_ranks(final: np.ndarray) -> np.ndarray:
    """final: (methods, tasks) regret; returns each method's mean rank (1 = best, ties shared)."""
    return np.vstack([stats.rankdata(final[:, j]) for j in range(final.shape[1])]).mean(0)


def friedman_nemenyi(final: np.ndarray, alpha: float = 0.05) -> dict:
    k, n = final.shape
    ranks = average_ranks(final)
    p = float(stats.friedmanchisquare(*final).pvalue) if k >= 3 else float("nan")
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2)
    cd = float(q * math.sqrt(k * (k + 1) / (6 * n)))
    return {"ranks": ranks.tolist(), "friedman_p": p, "cd": cd, "alpha": alpha, "n_tasks": n}


def _cliques(names: list[str], ranks: np.ndarray, cd: float) -> list[tuple[int, int]]:
    """Maximal runs of rank-sorted methods whose rank spread is below the CD (not significantly different)."""
    order = np.argsort(ranks)
    r = ranks[order]
    spans = []
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in spans):
            spans.append((i, j))
    return spans


def plot_regret(methods: list[str], R: np.ndarray, grid: np.ndarray, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    n = R.shape[1]
    final_order = np.argsort(R[:, :, -1].mean(1))
    for i in final_order:
        color, ls = STYLE.get(methods[i], FALLBACK)
        mean = R[i].mean(0)
        sem = R[i].std(0, ddof=1) / math.sqrt(n) if n > 1 else np.zeros_like(mean)
        ax.fill_between(grid / 3600, mean - sem, mean + sem, color=color, alpha=0.12, linewidth=0)
        ax.plot(grid / 3600, mean, color=color, linestyle=ls, linewidth=2, label=methods[i])
    ax.set_xscale("log")
    ax.set_yscale("log", nonpositive="clip")
    ax.set_xlabel("wall-clock budget spent (hours, log)")
    ax.set_ylabel("normalized regret (log, lower is better)")
    ax.set_title(title, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, which="major", color="#e4e4e4", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower left")  # ordered by final regret, best first
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_cd(methods: list[str], stats_: dict, path: Path) -> None:
    """Demšar-style critical-difference diagram."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranks, cd, k = np.asarray(stats_["ranks"]), stats_["cd"], len(methods)
    lo, hi = 1, k
    fig, ax = plt.subplots(figsize=(6.4, 0.9 + 0.28 * k))
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(-(math.ceil(k / 2) + 0.2), 1.6)
    ax.axis("off")
    ax.hlines(0, lo, hi, color="#333333", linewidth=1)
    for x in range(lo, hi + 1):
        ax.vlines(x, 0, 0.12, color="#333333", linewidth=1)
        ax.text(x, 0.22, str(x), ha="center", va="bottom", fontsize=8)
    ax.hlines(1.15, lo, lo + cd, color="#333333", linewidth=1.5)
    ax.text(lo + cd / 2, 1.25, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)
    order = np.argsort(ranks)
    half = math.ceil(k / 2)
    for pos, i in enumerate(order):
        left = pos < half
        y = -(pos + 0.6) if left else -(k - pos - 0.4)
        x_text = lo - 0.25 if left else hi + 0.25
        color = STYLE.get(methods[i], FALLBACK)[0]
        ax.plot([ranks[i], ranks[i], x_text], [0, y, y], color="#666666", linewidth=0.8)
        ax.plot(ranks[i], 0, "o", color=color, markersize=5, zorder=3)
        ax.text(x_text, y, f"{methods[i]} ({ranks[i]:.2f})", ha="right" if left else "left", va="center", fontsize=8)
    for n_bar, (a, b) in enumerate(_cliques(methods, ranks, cd)):
        ra, rb = ranks[order[a]], ranks[order[b]]
        ax.hlines(-0.25 - 0.18 * n_bar, ra - 0.03, rb + 0.03, color="#111111", linewidth=3)
    p = stats_["friedman_p"]
    ax.set_title(f"mean rank of final regret over {stats_['n_tasks']} tasks (Friedman p = {p:.1e})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def markdown_table(methods: list[str], R: np.ndarray, st: dict) -> str:
    final = R[:, :, -1]
    n = final.shape[1]
    rows = []
    for i in np.argsort(st["ranks"]):
        sem = final[i].std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
        rows.append(
            f"| {methods[i]} | {final[i].mean():.4f} ± {sem:.4f} | {st['ranks'][i]:.2f} | {R[i].mean():.4f} |"
        )
    head = "| method | final regret (± sem over tasks) | mean rank | anytime regret (mean over log grid) |\n| --- | --- | --- | --- |"
    return head + "\n" + "\n".join(rows)


@app.command()
def main(run_dirs: List[Path], out: Path = typer.Option(...), alpha: float = 0.05):
    runs = load_runs(run_dirs)
    split, budget = runs[0].split, runs[0].budget
    grid = time_grid(budget)
    methods, R = regret_tensor(runs, grid)
    st = friedman_nemenyi(R[:, :, -1], alpha)
    out.mkdir(parents=True, exist_ok=True)
    title = f"Quick-Tune {split}: {R.shape[1]} tasks, budget {budget / 3600:g} h"
    plot_regret(methods, R, grid, title, out / "regret.png")
    plot_cd(methods, st, out / "cd.png")
    table = markdown_table(methods, R, st)
    (out / "report.md").write_text(
        f"# {title}\n\nSources: {', '.join(str(d) for d in run_dirs)}\n\n{table}\n\n"
        f"Friedman p = {st['friedman_p']:.2e}; Nemenyi CD (alpha={alpha}) = {st['cd']:.2f}\n\n"
        "![regret](regret.png)\n\n![cd](cd.png)\n"
    )
    (out / "stats.json").write_text(json.dumps({"methods": methods, **st}, indent=1))
    typer.echo(table)
    typer.echo(f"Friedman p = {st['friedman_p']:.2e}, CD = {st['cd']:.2f}. Written to {out}")


if __name__ == "__main__":
    app()
