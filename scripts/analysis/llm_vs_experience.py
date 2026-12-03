"""LLM prior vs a little experience vs both (Borda blend), from cached pilot replies. Paired Wilcoxon over tasks."""
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
from src.benchmark.pilot import LLM, describe, model_truth, parse_ranking, rank_popularity, score
from src.benchmark.quicktune_data import load_tasks

tasks = load_tasks("micro", "data/quicktune_metadataset")
MODELS = {"gemini-3.5-flash-lite": "gemini-3.5-flash-lite", "gpt-5.4-nano": "gpt-5.4-nano-2026-03-17", "gpt-oss-120b": "openai/gpt-oss-120b"}

def borda(*orders, w=None):
    w = w or [1.0] * len(orders)
    pts = {}
    for o, wi in zip(orders, w):
        for i, m in enumerate(o):
            pts[m] = pts.get(m, 0) + wi * i
    return sorted(pts, key=pts.get)

for short, model in MODELS.items():
    llm = LLM("http://cache-only", "x", model, Path(f"results/pilot/llm_cache_{model.replace('/', '_')}.jsonl"), max_retries=1)
    res = {k: [] for k in ["llm", "pop@1", "pop@3", "llm+pop@1", "llm+pop@3", "pop@29"]}
    for t in tasks:
        truth = model_truth(t); models = sorted(truth)
        rng = np.random.default_rng(0)
        orders = [parse_ranking(llm.ask(describe(t, "L0", models), r), models, rng)[0] for r in range(3)]
        llm_order = borda(*orders)                      # the LLM's own 3 samples, combined
        others = [o for o in tasks if o is not t]
        res["llm"].append(score(llm_order, truth)["spearman"])
        res["pop@29"].append(score(rank_popularity(others, truth), truth)["spearman"])
        for k in (1, 3):
            p, b = [], []
            for d in range(20):
                sub = [others[i] for i in rng.choice(len(others), size=k, replace=False)]
                pop = rank_popularity(sub, truth)
                p.append(score(pop, truth)["spearman"]); b.append(score(borda(llm_order, pop), truth)["spearman"])
            res[f"pop@{k}"].append(np.mean(p)); res[f"llm+pop@{k}"].append(np.mean(b))
    print(f"\n== {short}  (L0 prompt, 3 samples combined; mean Spearman over 30 tasks)")
    for k, v in res.items():
        print(f"  {k:10s} {np.mean(v):.3f} ± {np.std(v, ddof=1)/np.sqrt(len(v)):.3f}")
    for a, b in [("llm", "pop@1"), ("llm", "pop@3"), ("llm+pop@1", "pop@1"), ("llm+pop@1", "llm"), ("llm+pop@3", "pop@3"), ("llm+pop@3", "pop@29")]:
        p = wilcoxon(res[a], res[b]).pvalue
        print(f"  {a:10s} vs {b:7s}: diff {np.mean(res[a]) - np.mean(res[b]):+.3f}  p={p:.3g}")
