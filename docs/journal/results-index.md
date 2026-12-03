# Results index

Where every result lives and how to reproduce it. Results under `results/` are gitignored, so
regenerate them with the commands below. Keep this table current.

| Result | Files | Reproduce |
| --- | --- | --- |
| GPU sanity, CIFAR-10 (ViT-S full, ResNet-50 gradual) | `results/kaggle/gt-sanity-*/`, `results/kaggle/logs/` | `python -m src.remote.kaggle push gt-sanity src.experiments.sanity_cifar10 -- --out /kaggle/working/results` |
| Replay micro, 5 baselines | `results/replay/micro/20261202_155054/` | `python -m src.benchmark.run --split micro --methods random,hyperband,rf_bo,meta_prior,meta_prior_hyperband --seeds 5` |
| Replay micro, TPE + BOHB | `results/replay/micro/20261203_100732/` | `python -m src.benchmark.run --split micro --methods tpe,bohb --seeds 5` |
| Replay micro, Quick-Tune | `results/replay/micro/20261203_qt_kaggle/` | Kaggle `gt-qt-micro` (mounts the `gt-qtt-cache-micro` output); see the 2026-12-03 journal |
| Replay micro, 8-method report, plots, CD diagram | `results/report/micro_8methods/` | `python -m src.benchmark.report <the three dirs above> --out results/report/micro_8methods` |
| Replay mini, 7 baselines | `results/replay/mini/20261203_141356/` | `python -m src.benchmark.run --split mini --methods random,hyperband,tpe,bohb,rf_bo,meta_prior,meta_prior_hyperband --seeds 5` |
| Epoch-k vs final correlation | (numbers in the 2026-12-03 journal) | `PYTHONPATH=. python scripts/analysis/epoch_correlation.py` |
| Pilot 1, part C (no LLM) | `results/pilot/rows_baselines.jsonl`, `summary_baselines.json` | `python -m src.benchmark.pilot --rankers baselines` |
| Pilot 1, LLM rankings (5 models) | `results/pilot/rows_llm_*.jsonl`, `llm_cache_*.jsonl` | `python -m src.benchmark.pilot --rankers llm --provider groq\|kaggle --model <m> --repeats 3` |
| Pilot 1, LLM vs experience vs blend (Wilcoxon) | (numbers in the 2026-12-03 journal) | `PYTHONPATH=. python scripts/analysis/llm_vs_experience.py` |
| Zoo probes, ground truth | `results/zoo/probe.jsonl`; Kaggle `gt-zoo-probe` | `python -m src.zoo.probe --datasets all --backbones all` |
| Zoo LLM rankings (L0, L1, L2, L1P) | `results/zoo/llm_orders_*.jsonl`, `llm_cache_*.jsonl` | `python -m src.zoo.llm_rank collect --provider ... --model ... --levels L0,L1,L2,L1P` |
| Expert playbook v1 (frozen) | `src/zoo/playbook.md`, `results/zoo/playbook_v1.sha256` | n/a |
| Supervisor report 01 | `reports/01_1405-09-12.md` / `.pdf` | `python scripts/render_report.py reports/01_1405-09-12.md` |
