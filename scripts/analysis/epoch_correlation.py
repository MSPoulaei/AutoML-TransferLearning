"""How well does the score after k epochs predict the final (best) score? Spearman per task, then median."""
import numpy as np
from scipy.stats import spearmanr
from src.benchmark.quicktune_data import load_tasks
for split in ("micro", "mini"):
    try:
        tasks = load_tasks(split, "data/quicktune_metadataset")
    except Exception as e:
        print(split, "unavailable", e); continue
    for k in (1, 2, 5, 10):
        rhos, hit = [], []
        for t in tasks:
            cs = [c for c in t.configs if len(c.curve) >= k]
            early = np.array([c.curve[k - 1] for c in cs]); final = np.array([c.best for c in cs])
            rhos.append(spearmanr(early, final).statistic)
            top10 = set(np.argsort(-final)[: max(1, len(cs) // 10)])
            hit.append(int(np.argmax(early)) in top10)
        print(f"{split:5s} epoch {k:2d}: median Spearman {np.nanmedian(rhos):.2f} "
              f"(IQR {np.nanpercentile(rhos,25):.2f}-{np.nanpercentile(rhos,75):.2f}); "
              f"best-at-epoch-{k} is in final top-10%: {np.mean(hit):.0%} of {len(tasks)} tasks")
