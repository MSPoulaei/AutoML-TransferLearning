"""Run the replay benchmark.

Example (CPU only, a few minutes on a laptop):

    python -m src.benchmark.run --split micro --methods random,hyperband,rf_bo,meta_prior --seeds 5

Writes ``runs.jsonl`` (one line per method x task x seed) and ``summary.json``
to ``results/replay/<split>/<timestamp>/``, then prints a summary table.
Meta-learning methods are evaluated leave-one-dataset-out: for each target
task they only see the other tasks of the same split.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .baselines import METHODS
from .protocol import RunResult, aggregate, run_one
from .quicktune_data import DEFAULT_ROOT, QUICKTUNE_BUDGETS, download, load_tasks

app = typer.Typer(add_completion=False)
console = Console()


def _job(method_name: str, split: str, root: str, task_idx: int, seed: int, budget: float) -> dict:
    tasks = load_tasks(split, root)
    target = tasks[task_idx]
    meta = [t for i, t in enumerate(tasks) if i != task_idx]
    result = run_one(METHODS[method_name](), target, budget, seed, meta)
    return result.to_dict()


def _find_cache_root(base: Path, split: str) -> Path:
    """The directory whose ``<split>/`` child holds .pt files: ``base`` itself or one below it."""
    for cand in [base / split, *sorted(base.rglob(split))]:
        if cand.is_dir() and any(cand.glob("*.pt")):
            return cand.parent
    raise typer.BadParameter(f"no {split}/*.pt Quick-Tune cache under {base}")


@app.command()
def main(
    split: str = typer.Option("micro", help="micro | mini | extended"),
    methods: str = typer.Option(",".join(METHODS), help="Comma-separated method names"),
    seeds: int = typer.Option(5, min=1),
    budget: Optional[float] = typer.Option(None, help="Seconds; default = Quick-Tune's budget for the split"),
    root: str = typer.Option(str(DEFAULT_ROOT)),
    out: str = typer.Option("results/replay"),
    jobs: int = typer.Option(max(1, (os.cpu_count() or 2) - 1)),
    max_tasks: Optional[int] = typer.Option(None, help="Only the first N tasks (quick checks)"),
    quicktune_cache: Optional[Path] = typer.Option(
        None, help="Directory holding <split>/*.pt Quick-Tune predictors; searched recursively (e.g. /kaggle/input)"
    ),
):
    if quicktune_cache:
        found = _find_cache_root(quicktune_cache, split)
        os.environ["QUICKTUNE_CACHE"] = str(found)  # inherited by the worker processes
        console.print(f"Quick-Tune cache: {found}")
    download(Path(root), (split,))
    tasks = load_tasks(split, root)
    n_tasks = min(len(tasks), max_tasks or len(tasks))
    budget = budget or QUICKTUNE_BUDGETS[split]
    names = [m.strip() for m in methods.split(",") if m.strip()]
    unknown = set(names) - set(METHODS)
    if unknown:
        raise typer.BadParameter(f"Unknown methods {unknown}; choose from {list(METHODS)}")

    out_dir = Path(out) / split / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [(m, split, root, i, s, budget) for m in names for i in range(n_tasks) for s in range(seeds)]
    console.print(f"{len(specs)} runs: {len(names)} methods x {n_tasks} tasks x {seeds} seeds, budget {budget:.0f}s")

    results: list[RunResult] = []
    with open(out_dir / "runs.jsonl", "w") as f, ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_job, *spec) for spec in specs]
        for i, fut in enumerate(as_completed(futures), 1):
            d = fut.result()
            f.write(json.dumps(d) + "\n")
            results.append(RunResult(**d))
            if i % max(1, len(specs) // 20) == 0:
                console.print(f"  {i}/{len(specs)} done")

    summary = aggregate(results)
    summary.update({"split": split, "budget": budget, "seeds": seeds, "n_tasks": n_tasks})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    table = Table(title=f"Quick-Tune {split} replay, budget {budget / 3600:.1f}h (lower is better)")
    for col in ("method", "final regret", "± sem", "final rank", "anytime regret", "anytime rank"):
        table.add_column(col, justify="right" if col != "method" else "left")
    rows = sorted(summary["methods"].items(), key=lambda kv: kv[1]["anytime_rank_auc"])
    for m, s in rows:
        table.add_row(
            m,
            f"{s['final_regret_mean']:.4f}",
            f"{s['final_regret_sem']:.4f}",
            f"{s['final_rank_mean']:.2f}",
            f"{s['anytime_regret_auc']:.4f}",
            f"{s['anytime_rank_auc']:.2f}",
        )
    console.print(table)
    console.print(f"Results in {out_dir}")


if __name__ == "__main__":
    app()
