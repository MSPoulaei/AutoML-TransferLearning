"""Pilot: can an LLM rank pretrained backbones for a task as well as a prior learned from other tasks?

This decides the paper's direction before GroundedTune is built (see docs/RESEARCH_PLAN.md).

The task: for each Quick-Tune micro dataset (Meta-Album, 20 classes, 40 images per class,
128x128 px), rank the 24 backbones in its pool. The ground truth is each backbone's best
logged validation accuracy on that dataset (max over its sampled configurations).

Rankers:
* ``random``: the expected score of a uniformly random order (averaged over 200 draws).
* ``popularity``: mean within-task rank of each backbone over the *other* datasets.
* ``meta_prior@k``: the forest of ``baselines.model_based`` trained on ``k`` other datasets
  (k=29 is leave-one-dataset-out), aggregated per backbone (max over its configurations).
* ``llm@L``: an LLM ranks the 24 names, given information level L:
    L0  size only (identical for every micro task: the LLM's task-independent prior)
    L1  L0 + a hand-written domain description, without the dataset's name
    L2  L1 + the dataset's Meta-Album name (and so its probable source dataset)
  L2 vs L1 measures how much naming the data helps (the contamination question).

Metrics per dataset: Spearman correlation with the true backbone order, and the normalized
regret of the top-1 and best-of-top-3 backbones (0 = picked the best backbone, 1 = the worst).

    python -m src.benchmark.pilot --rankers baselines             # part C, no LLM
    python -m src.benchmark.pilot --rankers llm --levels L0,L1,L2  # parts A and B

LLM access is any OpenAI-compatible endpoint: LLM_BASE_URL, LLM_API_KEY and LLM_MODEL
(from the environment or .env). Every reply is cached in results/pilot/llm_cache.jsonl,
so re-running never pays twice, and token usage is reported.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from dotenv import dotenv_values
from scipy.stats import spearmanr

from .baselines.model_based import _MetaSurrogate
from .quicktune_data import DEFAULT_ROOT, ReplayTask, load_tasks
from .replay_env import ReplayEnv

app = typer.Typer(add_completion=False)
OUT = Path("results/pilot")

# Meta-Album micro datasets: (domain, content description without the name, Meta-Album name).
# Descriptions are written from the Meta-Album paper's domain list; they say what the images
# show, never which public dataset they come from.
DATASETS = {
    "BCT": ("microscopy", "microscope images of bacteria colonies, one class per bacterial species", "Bacteria (DIBaS)"),
    "BRD": ("large animals", "photos of birds, one class per bird species", "Birds"),
    "CRS": ("vehicles", "photos of cars, one class per make and model", "Cars (Stanford Cars)"),
    "FLW": ("plants", "photos of flowers, one class per flower species", "Flowers (Oxford 102 Flowers)"),
    "MD_MIX": ("OCR", "synthetic images of printed characters from many alphabets and fonts, one class per character", "OmniPrint MD-mix"),
    "PLK": ("small animals", "grayscale microscope images of plankton organisms, one class per taxon", "Plankton (WHOI)"),
    "PLT_VIL": ("plant diseases", "close-up photos of single leaves on a plain background, one class per crop and disease", "PlantVillage"),
    "RESISC": ("remote sensing", "aerial and satellite image patches, one class per land-use or scene type", "RESISC45"),
    "SPT": ("human actions", "photos of people playing sports, one class per sport", "Sports"),
    "TEX": ("manufacturing", "close-up photos of material surfaces, one class per texture or material", "Textures"),
    "ACT_40": ("human actions", "photos of people doing everyday actions, one class per action", "Stanford 40 Actions"),
    "APL": ("vehicles", "aerial photos of airplanes on the ground, one class per aircraft type", "Airplanes"),
    "DOG": ("large animals", "photos of dogs, one class per dog breed", "Dogs (Stanford Dogs)"),
    "INS_2": ("small animals", "photos of insect pests in the field, one class per pest species", "Insects 2 (IP102)"),
    "MD_5_BIS": ("OCR", "synthetic images of printed characters with varied fonts and distortions, one class per character", "OmniPrint MD-5-bis"),
    "MED_LF": ("plant diseases", "photos of leaves of medicinal plants, one class per plant species", "Medicinal Leaf"),
    "PLT_NET": ("plants", "photos of plants in the wild, one class per plant species", "PlantNet"),
    "PNU": ("microscopy", "chest X-ray images, classes for normal lungs and kinds of pneumonia", "Pneumonia (chest X-ray)"),
    "RSICB": ("remote sensing", "satellite image patches, one class per land-cover or scene type", "RSI-CB"),
    "TEX_DTD": ("manufacturing", "photos of textures in the wild, one class per describable texture attribute", "Textures DTD"),
    "ACT_410": ("human actions", "photos of people doing many kinds of activities, one class per activity", "MPII Human Actions"),
    "AWA": ("large animals", "photos of animals, one class per animal species", "Animals with Attributes"),
    "BTS": ("vehicles", "photos of boats and ships, one class per vessel type", "Boats (MARVEL)"),
    "FNG": ("plants", "photos of fungi and mushrooms in the wild, one class per species", "Fungi (Danish Fungi)"),
    "INS": ("small animals", "photos of insects on flowers, one class per insect taxon", "Insects (SPIPOLL)"),
    "MD_6": ("OCR", "synthetic images of printed characters on textured backgrounds, one class per character", "OmniPrint MD-6"),
    "PLT_DOC": ("plant diseases", "photos of plant leaves in real field conditions, one class per crop and disease", "PlantDoc"),
    "PRT": ("microscopy", "fluorescence microscopy images of human cells, one class per protein location pattern", "Human Protein Atlas"),
    "RSD": ("remote sensing", "high-resolution aerial image patches, one class per scene or object type", "RSD46-WHU"),
    "TEX_ALOT": ("manufacturing", "photos of material textures under varied lighting, one class per material", "Textures ALOT"),
}


# ----------------------------------------------------------------------------- ground truth and metrics


def model_truth(task: ReplayTask) -> dict[str, float]:
    best: dict[str, float] = {}
    for c in task.configs:
        m = c.hps["model"]
        best[m] = max(best.get(m, float("-inf")), c.best)
    return best


def score(order: list[str], truth: dict[str, float]) -> dict[str, float]:
    """Spearman of the predicted order vs the truth, and normalized top-1 / top-3 regret."""
    order = [m for m in order if m in truth] + [m for m in truth if m not in order]
    vals = np.array([truth[m] for m in order])
    rho = spearmanr(-np.arange(len(order)), vals).statistic
    hi, lo = max(truth.values()), min(truth.values())
    span = (hi - lo) or 1.0
    return {"spearman": float(rho), "regret@1": (hi - vals[0]) / span, "regret@3": (hi - vals[:3].max()) / span}


def summarize(rows: list[dict]) -> dict[str, float]:
    out = {}
    for k in ("spearman", "regret@1", "regret@3"):
        v = np.array([r[k] for r in rows])
        out[k] = float(v.mean())
        out[k + "_sem"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    if "valid" in rows[0]:
        out["valid"] = float(np.mean([r["valid"] for r in rows]))
    return out


# ----------------------------------------------------------------------------- non-LLM rankers


def rank_random(task: ReplayTask, truth, rng) -> dict[str, float]:
    rows = [score(list(rng.permutation(list(truth))), truth) for _ in range(200)]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def rank_popularity(others: list[ReplayTask], truth) -> list[str]:
    ranks: dict[str, list[float]] = {}
    for t in others:
        tt = model_truth(t)
        order = sorted(tt, key=tt.get, reverse=True)
        for i, m in enumerate(order):
            ranks.setdefault(m, []).append(i / max(1, len(order) - 1))
    return sorted(truth, key=lambda m: np.mean(ranks.get(m, [0.5])))


def rank_meta_prior(task: ReplayTask, others: list[ReplayTask], seed: int) -> list[str]:
    scores = _MetaSurrogate(others, seed=seed).score(ReplayEnv(task, 1e9))
    per_model: dict[str, float] = {}
    for cid, s in scores.items():
        m = next(c.hps["model"] for c in task.configs if c.config_id == cid)
        per_model[m] = max(per_model.get(m, float("-inf")), s)
    return sorted(per_model, key=per_model.get, reverse=True)


# ----------------------------------------------------------------------------- LLM ranker


def describe(task: ReplayTask, level: str, models: list[str]) -> str:
    code = task.name.split("/")[-1]
    domain, content, name = DATASETS[code]
    lines = [
        "You are choosing a pretrained image backbone (timm model names below) to fine-tune on a new image",
        f"classification dataset with {task.num_classes} classes and 40 images per class at 128x128 pixels.",
    ]
    if level in ("L1", "L2"):
        lines.append(f"Domain: {domain}. The images are {content}.")
    if level == "L2":
        lines.append(f"The dataset is the Meta-Album dataset '{name}'.")
    lines += [
        "Every backbone gets a well-tuned fine-tuning run; ignore compute cost.",
        "Rank ALL of the following backbones from best to worst expected validation accuracy:",
        ", ".join(models),
        'Answer with JSON only: {"ranking": [<all names, best first>]}',
    ]
    return "\n".join(lines)


class LLM:
    """OpenAI-compatible chat client with a reply cache, key rotation and rate-limit retries."""

    def __init__(
        self, base_url: str, api_key: str | list[str], model: str, cache: Path, proxy: str = "",
        max_retries: int = 8, refresh=None, max_completion_tokens: int = 16000, extra: Optional[dict] = None,
    ):
        self.refresh = refresh  # () -> new keys, called once on 401 (expired short-lived keys)
        self.max_completion_tokens = max_completion_tokens
        self.extra = dict(extra or {})  # e.g. {"reasoning_effort": "low"}; part of the cache key
        self.base_url, self.model, self.cache_path = base_url.rstrip("/"), model, cache
        self.keys = [api_key] if isinstance(api_key, str) else list(api_key)
        self.proxies = {"https": proxy, "http": proxy} if proxy else None
        self.max_retries = max_retries
        self._k = 0
        self.cache: dict[str, dict] = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                d = json.loads(line)
                self.cache[d["key"]] = d
        self.tokens = {"prompt": 0, "completion": 0, "calls": 0, "cached": 0, "retries": 0}

    def _post(self, payload: dict):
        import time

        import requests

        for attempt in range(self.max_retries):
            key = self.keys[self._k % len(self.keys)]
            try:
                r = requests.post(
                    f"{self.base_url}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                    json=payload, timeout=300, proxies=self.proxies,
                )
            except requests.RequestException:
                r = None
            if r is not None and r.status_code == 200:
                return r
            if r is not None and r.status_code == 401 and self.refresh is not None:
                self.keys = self.refresh()
                self.refresh = None  # a second 401 is a real error
                continue
            if r is not None and r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
            self._k += 1  # rotate keys on rate limits / transient errors
            self.tokens["retries"] += 1
            wait = float(r.headers.get("retry-after", 0) or 0) if r is not None else 0
            time.sleep(max(wait, min(60, 2**attempt)))
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts")

    def ask(self, prompt: str, repeat: int) -> str:
        extra = f"|{json.dumps(self.extra, sort_keys=True)}" if self.extra else ""  # empty keeps old keys valid
        key = hashlib.sha256(f"{self.model}|{repeat}|{prompt}{extra}".encode()).hexdigest()
        if key in self.cache:
            self.tokens["cached"] += 1
            return self.cache[key]["text"]
        r = self._post(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7 if repeat else 0.0,
                # Reasoning models spend hidden tokens first; a low cap returns an empty answer.
                "max_completion_tokens": self.max_completion_tokens,
                **self.extra,
            }
        )
        body = r.json()
        text = body["choices"][0]["message"]["content"] or ""
        usage = body.get("usage") or {}
        self.tokens["prompt"] += usage.get("prompt_tokens", 0)
        self.tokens["completion"] += usage.get("completion_tokens", 0)
        self.tokens["calls"] += 1
        rec = {"key": key, "model": self.model, "repeat": repeat, "prompt": prompt, "text": text, "usage": usage}
        self.cache[key] = rec
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return text


def parse_ranking(text: str, models: list[str], rng: Optional[np.random.Generator] = None) -> tuple[list[str], bool]:
    """Names in the reply's order; unknown names dropped, missing ones appended in random order
    (never alphabetical: alphabetical order happens to put a strong backbone first). Returns (order, valid)."""
    m = re.search(r"\{.*\}", text, re.S)
    names: list[str] = []
    if m:
        try:
            names = [str(x) for x in json.loads(m.group(0)).get("ranking", [])]
        except json.JSONDecodeError:
            names = []
    seen, order = set(), []
    for n in names:
        if n in models and n not in seen:
            order.append(n)
            seen.add(n)
    valid = len(order) == len(models)
    missing = [x for x in models if x not in seen]
    if rng is not None:
        missing = [missing[i] for i in rng.permutation(len(missing))]
    return order + missing, valid


KBENCH_ENV = Path(".env.kbench.primary")


def kaggle_proxy_credentials(min_valid_seconds: int = 300) -> dict:
    """Kaggle Model Proxy credentials (short-lived, about 1 h). Refreshed with `kaggle b auth` when
    missing or about to expire; the primary account's KAGGLE_API_TOKEN pays from its AI quota."""
    import subprocess
    import sys
    from datetime import datetime, timezone

    def fresh(kb: dict) -> bool:
        exp = (kb.get("MODEL_PROXY_EXPIRY_TIME") or "").strip()
        if not exp:
            return False
        left = datetime.fromisoformat(exp.replace("Z", "+00:00")) - datetime.now(timezone.utc)
        return left.total_seconds() > min_valid_seconds

    kb = dotenv_values(KBENCH_ENV) if KBENCH_ENV.exists() else {}
    if not fresh(kb):
        token = (dotenv_values(".env").get("KAGGLE_API_TOKEN") or "").strip()
        KBENCH_ENV.unlink(missing_ok=True)  # auth appends; start clean so only one key is in the file
        subprocess.run(
            [str(Path(sys.executable).with_name("kaggle")), "b", "auth", "-y", "--env-file", str(KBENCH_ENV)],
            env={**os.environ, "KAGGLE_API_TOKEN": token}, check=True, capture_output=True,
        )
        KBENCH_ENV.chmod(0o600)
        kb = dotenv_values(KBENCH_ENV)
    return kb


def _llm_settings(provider: str, model: str) -> tuple[str, list[str], str, str]:
    """(base_url, keys, model, proxy) for ``groq`` (OPENAI_* in .env, through LLM_PROXY) or
    ``kaggle`` (Kaggle Benchmarks Model Proxy; run `kaggle b auth --env-file .env.kbench.primary`)."""
    env = {**dotenv_values(".env"), **os.environ}
    if provider == "groq":
        base = (env.get("OPENAI_BASE_URL") or "").strip()
        keys = [k.strip() for k in (env.get("OPENAI_API_KEYS") or "").split(",") if k.strip()]
        proxy = (env.get("LLM_PROXY") or "").strip()
    elif provider == "kaggle":
        kb = kaggle_proxy_credentials()
        base = (kb.get("MODEL_PROXY_URL") or "").strip().rstrip("/") + "/openapi"
        keys = [(kb.get("MODEL_PROXY_API_KEY") or "").strip()]
        proxy = (env.get("LLM_PROXY") or "").strip()  # mp-staging.kaggle.net is blocked from some networks
    else:
        raise typer.BadParameter("provider must be groq or kaggle")
    if not (base and keys and keys[0] and model):
        raise typer.BadParameter(f"missing settings for provider {provider} or --model")
    return base, keys, model, proxy


# ----------------------------------------------------------------------------- CLI


@app.command()
def main(
    rankers: str = typer.Option("baselines", help="baselines | llm | all"),
    levels: str = typer.Option("L0,L1,L2"),
    repeats: int = typer.Option(1, help="LLM samples per prompt (repeat 0 is temperature 0)"),
    meta_sizes: str = typer.Option("1,3,10,29", help="number of other datasets the meta-prior may learn from"),
    draws: int = typer.Option(5, help="random subsets per meta-data size (k < 29)"),
    root: str = typer.Option(str(DEFAULT_ROOT)),
    max_tasks: Optional[int] = typer.Option(None),
    provider: str = typer.Option("groq", help="groq | kaggle"),
    model: str = typer.Option("openai/gpt-oss-20b"),
    reasoning_effort: str = typer.Option("", help="low | medium | high for reasoning models; empty = provider default"),
    max_completion_tokens: int = typer.Option(16000, help="Groq rejects prompt+cap above its 8k tokens/minute limit"),
):
    label = model + (f"+{reasoning_effort}" if reasoning_effort else "")
    tasks = load_tasks("micro", root)[:max_tasks]
    all_tasks = load_tasks("micro", root)
    rng = np.random.default_rng(0)
    rows: list[dict] = []
    if rankers in ("baselines", "all"):
        for t in tasks:
            truth = model_truth(t)
            others = [o for o in all_tasks if o is not t]
            rows.append({"ranker": "random", "task": t.name, **rank_random(t, truth, rng)})
            rows.append({"ranker": "popularity@29", "task": t.name, **score(rank_popularity(others, truth), truth)})
            for k in [int(x) for x in meta_sizes.split(",")]:
                n_draws = 1 if k >= len(others) else draws
                per = []
                for d in range(n_draws):
                    sub = [others[i] for i in rng.choice(len(others), size=min(k, len(others)), replace=False)]
                    per.append(score(rank_meta_prior(t, sub, seed=d), truth))
                    if k < len(others):
                        per.append(score(rank_popularity(sub, truth), truth) | {"_pop": True})
                mp = [p for p in per if "_pop" not in p]
                pp = [p for p in per if "_pop" in p]
                rows.append({"ranker": f"meta_prior@{k}", "task": t.name, **{m: float(np.mean([p[m] for p in mp])) for m in mp[0]}})
                if pp:
                    rows.append({"ranker": f"popularity@{k}", "task": t.name, **{m: float(np.mean([p[m] for p in pp])) for m in ("spearman", "regret@1", "regret@3")}})
            typer.echo(f"baselines done: {t.name}")
    llm = None
    if rankers in ("llm", "all"):
        base, keys, model, proxy = _llm_settings(provider, model)
        refresh = None
        if provider == "kaggle":
            refresh = lambda: [kaggle_proxy_credentials(min_valid_seconds=10**9)["MODEL_PROXY_API_KEY"].strip()]  # noqa: E731
        llm = LLM(
            base, keys, model, OUT / f"llm_cache_{label.replace('/', '_')}.jsonl", proxy=proxy, refresh=refresh,
            max_completion_tokens=max_completion_tokens,
            extra={"reasoning_effort": reasoning_effort} if reasoning_effort else None,
        )
        for t in tasks:
            truth = model_truth(t)
            models = sorted(truth)
            for level in [x.strip() for x in levels.split(",") if x.strip()]:
                per, n_valid = [], 0
                for rep in range(repeats):
                    order, valid = parse_ranking(llm.ask(describe(t, level, models), rep), models, rng)
                    n_valid += valid
                    per.append(score(order, truth))
                rows.append(
                    {"ranker": f"llm[{label}]@{level}", "task": t.name, "valid": n_valid / repeats,
                     **{m: float(np.mean([p[m] for p in per])) for m in per[0]}}
                )
            typer.echo(f"llm done: {t.name} ({llm.tokens})")

    OUT.mkdir(parents=True, exist_ok=True)
    tag = rankers if rankers != "llm" else f"llm_{label.replace('/', '_')}"
    (OUT / f"rows_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["ranker"], []).append(r)
    summary = {k: summarize(v) | {"n_tasks": len(v)} for k, v in by.items()}
    if llm:
        summary["_tokens"] = llm.tokens
    (OUT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1))
    typer.echo(f"{'ranker':34s} {'spearman':>9s} {'regret@1':>9s} {'regret@3':>9s}")
    for k, s in sorted(((k, s) for k, s in summary.items() if not k.startswith("_")), key=lambda kv: -kv[1]["spearman"]):
        valid = f"  valid replies {s['valid']:.0%}" if "valid" in s else ""
        typer.echo(f"{k:34s} {s['spearman']:9.3f} {s['regret@1']:9.3f} {s['regret@3']:9.3f}{valid}")
    if llm:
        typer.echo(f"tokens: {llm.tokens}")


if __name__ == "__main__":
    app()
