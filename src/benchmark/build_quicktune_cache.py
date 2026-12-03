"""Pre-build Quick-Tune's meta-trained predictors (one per held-out dataset).

Meta-training QTT's deep-kernel GP takes minutes per held-out dataset on a
CPU, so build the cache once and reuse it in every benchmark run. Datasets are
independent, so ``--workers`` builds several at once (each worker gets
``--threads`` torch threads; keep workers x threads <= cores).

    python -m src.benchmark.build_quicktune_cache --split micro --workers 6 --threads 2
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import typer

from .baselines.quicktune import DEFAULT_CACHE, cache_path, cached_predictors
from .quicktune_data import DEFAULT_ROOT, download, load_tasks

app = typer.Typer(add_completion=False)


def _build(split: str, root: str, cache_dir: str, index: int, threads: int) -> str:
    import torch

    torch.set_num_threads(threads)
    tasks = load_tasks(split, root)
    target = tasks[index]
    cached_predictors(target, [t for t in tasks if t is not target], Path(cache_dir))
    return target.name


@app.command()
def main(
    split: str = "micro",
    root: str = str(DEFAULT_ROOT),
    cache_dir: str = str(DEFAULT_CACHE),
    max_tasks: Optional[int] = None,
    workers: int = 1,
    threads: int = 2,
):
    download(Path(root), (split,))
    tasks = load_tasks(split, root)[:max_tasks]
    todo = [i for i, t in enumerate(tasks) if not cache_path(t, Path(cache_dir)).exists()]
    typer.echo(f"{len(tasks) - len(todo)}/{len(tasks)} cached; meta-training {len(todo)} with {workers} worker(s)")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_build, split, root, cache_dir, i, threads) for i in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            typer.echo(f"[{n}/{len(todo)}] {fut.result()}: done")


if __name__ == "__main__":
    app()
