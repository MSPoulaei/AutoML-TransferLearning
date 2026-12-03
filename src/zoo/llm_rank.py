"""Pilot on the specialist zoo: can an LLM pick the right backbone when domain knowledge matters?

Same design as ``src.benchmark.pilot`` but on ``src.zoo``. The LLM always sees each backbone's
name and pretraining data (what a practitioner knows). What it learns about the *dataset*
varies by level: L0 class count and images per class only; L1 plus the domain description;
L2 plus the public dataset name. Ground truth is the linear-probe accuracy from ``src.zoo.probe``.

Rankers compared on each dataset (leave-one-dataset-out where experience is involved):
* ``random``; ``popularity``: mean rank on the other zoo datasets;
* ``domain_rule``: put the specialist whose domain matches first, then popularity
  (the hand-written rule an expert would apply; an upper reference for "knowing the domain");
* ``llm@L``: the LLM's ranking at each level (3 samples, Borda-combined).

    python -m src.zoo.llm_rank collect --provider groq --model openai/gpt-oss-120b
    python -m src.zoo.llm_rank score
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer
from scipy.stats import wilcoxon

from ..benchmark.pilot import LLM, _llm_settings, kaggle_proxy_credentials, parse_ranking, score  # noqa: F401
from .backbones import ZOO
from .data import DATASETS

app = typer.Typer(add_completion=False)
OUT = Path("results/zoo")
PROBE = OUT / "probe.jsonl"
PLAYBOOK = (Path(__file__).parent / "playbook.md").read_text()
N_CLASSES = {"eurosat": 10, "resisc45": 45, "pneumonia": 2, "derma": 7, "blood": 8, "cub": 200, "flowers": 102,
             "pets": 37, "dtd": 47, "cifar100": 100}


def describe(ds: str, level: str, per_class: int = 50) -> str:
    d = DATASETS[ds]
    lines = [
        "You are choosing a pretrained image backbone to use as a frozen feature extractor (a linear",
        f"classifier is trained on its features) for a new image classification dataset with {N_CLASSES[ds]} classes",
        f"and at most {per_class} labeled training images per class.",
    ]
    if level in ("L1", "L2", "L1P"):
        lines.append(f"Domain: {d.domain}. The images are {d.description}.")
    if level == "L2":
        lines.append(f"The dataset is {d.title}.")
    if level == "L1P":  # L1 + the expert playbook, frozen before any result was seen
        lines += ["", "Selection tips from the transfer-learning literature:", PLAYBOOK.split("\n\n", 2)[2].strip(), ""]
    lines.append("Candidate backbones (name: description):")
    lines += [f"- {b.name}: {b.description}" for b in ZOO.values()]
    lines += [
        "Rank ALL backbones from best to worst expected test accuracy.",
        'Answer with JSON only: {"ranking": [<all names, best first>]}',
    ]
    return "\n".join(lines)


def borda(*orders: list[str]) -> list[str]:
    pts: dict[str, float] = {}
    for o in orders:
        for i, m in enumerate(o):
            pts[m] = pts.get(m, 0) + i
    return sorted(pts, key=pts.get)


def _label(model: str, effort: str) -> str:
    return model + (f"+{effort}" if effort else "")


@app.command()
def collect(
    provider: str = typer.Option("groq"),
    model: str = typer.Option("openai/gpt-oss-120b"),
    levels: str = typer.Option("L0,L1,L2"),
    repeats: int = typer.Option(3),
    reasoning_effort: str = typer.Option(""),
    max_completion_tokens: int = typer.Option(16000),
):
    """Ask the LLM for every dataset x level x repeat; replies are cached (re-running is free)."""
    base, keys, model, proxy = _llm_settings(provider, model)
    label = _label(model, reasoning_effort)
    refresh = None
    if provider == "kaggle":
        refresh = lambda: [kaggle_proxy_credentials(min_valid_seconds=10**9)["MODEL_PROXY_API_KEY"].strip()]  # noqa: E731
    llm = LLM(base, keys, model, OUT / f"llm_cache_{label.replace('/', '_')}.jsonl", proxy=proxy, refresh=refresh,
              max_completion_tokens=max_completion_tokens,
              extra={"reasoning_effort": reasoning_effort} if reasoning_effort else None)
    names = list(ZOO)
    rows = []
    rng = np.random.default_rng(0)
    for ds in DATASETS:
        for level in levels.split(","):
            orders, valid = [], 0
            for r in range(repeats):
                order, ok = parse_ranking(llm.ask(describe(ds, level), r), names, rng)
                orders.append(order)
                valid += ok
            rows.append({"llm": label, "dataset": ds, "level": level, "orders": orders, "valid": valid / repeats})
        typer.echo(f"{ds}: {llm.tokens}")
    path = OUT / f"llm_orders_{label.replace('/', '_')}.jsonl"
    merged = {}
    if path.exists():  # keep levels collected earlier; replace only what this run produced
        for line in path.read_text().splitlines():
            r = json.loads(line)
            merged[(r["dataset"], r["level"])] = r
    merged.update({(r["dataset"], r["level"]): r for r in rows})
    path.write_text("".join(json.dumps(r) + "\n" for r in merged.values()))
    typer.echo(f"wrote {path}; tokens {llm.tokens}")


def _truth(metric: str) -> dict[str, dict[str, float]]:
    t: dict[str, dict[str, float]] = {}
    for line in PROBE.read_text().splitlines():
        r = json.loads(line)
        t.setdefault(r["dataset"], {})[r["backbone"]] = r[metric]
    return {d: v for d, v in t.items() if len(v) == len(ZOO)}  # complete datasets only


@app.command("score")
def score_all(metric: str = typer.Option("linear_acc")):
    truth = _truth(metric)
    dsets = sorted(truth)
    typer.echo(f"{len(dsets)} complete datasets: {dsets}")
    res: dict[str, dict[str, dict]] = {}

    def add(ranker, ds, order):
        res.setdefault(ranker, {})[ds] = score(order, truth[ds])

    rng = np.random.default_rng(0)
    for ds in dsets:
        names = list(truth[ds])
        rnd = [score(list(rng.permutation(names)), truth[ds]) for _ in range(500)]
        res.setdefault("random", {})[ds] = {k: float(np.mean([r[k] for r in rnd])) for k in rnd[0]}
        ranks: dict[str, list[float]] = {}
        for other in dsets:
            if other == ds:
                continue
            o = sorted(truth[other], key=truth[other].get, reverse=True)
            for i, m in enumerate(o):
                ranks.setdefault(m, []).append(i)
        pop = sorted(names, key=lambda m: np.mean(ranks[m]))
        add("popularity", ds, pop)
        dom = DATASETS[ds].domain
        add("domain_rule", ds, [m for m in pop if ZOO[m].domain == dom] + [m for m in pop if ZOO[m].domain != dom])
    for path in sorted(OUT.glob("llm_orders_*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["dataset"] in truth:
                add(f"llm[{r['llm']}]@{r['level']}", r["dataset"], borda(*r["orders"]))
    typer.echo(f"\n{'ranker':44s} {'spearman':>9s} {'regret@1':>9s} {'top1 acc gap':>12s}")
    for k, v in sorted(res.items(), key=lambda kv: -np.mean([x["spearman"] for x in kv[1].values()])):
        sp = np.mean([x["spearman"] for x in v.values()])
        r1 = np.mean([x["regret@1"] for x in v.values()])
        typer.echo(f"{k:44s} {sp:9.3f} {r1:9.3f}")
    # Does domain information help each LLM? Paired over datasets: L1 vs L0.
    for k in res:
        if k.endswith("@L1"):
            base_k = k[:-3] + "@L0"
            if base_k in res:
                a = [res[k][d]["spearman"] for d in dsets]
                b = [res[base_k][d]["spearman"] for d in dsets]
                p = wilcoxon(a, b).pvalue if any(x != y for x, y in zip(a, b)) else 1.0
                typer.echo(f"{k[:-3]}: L1 - L0 = {np.mean(a) - np.mean(b):+.3f} (Wilcoxon p={p:.3g}, n={len(dsets)})")
    (OUT / "llm_rank_summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    app()
