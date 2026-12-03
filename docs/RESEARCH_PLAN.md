# Plan: Turning the AutoML-TransferLearning thesis into an evidence-grounded hybrid agent

## Status

| Phase | State | Notes |
| --- | --- | --- |
| 0. Hygiene and correctness | **Done (2026-12-02)**, branch `phase0-correctness` | 77 tests pass on CPU. GPU sanity check on Kaggle T4 (CIFAR-10, 224px), below. LoRA rerun pending. |
| 1. Replay benchmark and baselines | **In progress** | micro: 8 methods incl. Quick-Tune, TPE, BOHB done; mini: 7 non-QT methods done. Plots and CD diagrams done ([report.py](../src/benchmark/report.py)). Remaining: Quick-Tune on mini (cache queued on a Kaggle GPU), the Quick-Tune cost-aware ablation, extended. |
| 2. GroundedTune core | **On hold: pilot done, direction pending (2026-12-03)** | GroundedTune's trust weighting is already published (CALIPER arXiv:2606.01730, LLINBO arXiv:2505.14756). No GroundedTune run exists. Pilot results and the decision are in *Pilot* below. |
| 3. Service layer (FastAPI, Postgres queue, Langfuse) | Not started | |
| 4. Real experiments | Not started | |
| 5. Writing | Not started | |

## Pilot: does an LLM add anything beyond experience? ([pilot.py](../src/benchmark/pilot.py))

**Pilot results (2026-12-03, micro, 5 LLMs, 3 samples each).** Mean Spearman over 30 tasks for the L0 / L1 / L2 prompts:

| Model | L0 | L1 | L2 |
| --- | --- | --- | --- |
| Gemini 3.5 Flash-Lite | 0.49 | 0.43 | 0.43 |
| GPT-5.4 nano | 0.41 | 0.41 | 0.39 |
| gpt-oss-120b | 0.37 | 0.39 | 0.39 |
| qwen3.8-27b | 0.32 | 0.32 | 0.32 |
| gpt-oss-20b (low effort, ~35% valid replies) | 0.26 | 0.32 | 0.33 |

1. The best small LLM is worth about **3 datasets of experience** (Gemini 0.488 vs pop@3 0.483, p=0.82). It significantly beats 1 dataset (p=4e-4).
2. **Domain descriptions and dataset names don't help.** L1 and L2 are no better than L0. The LLMs' backbone prior is task-agnostic, roughly "bigger and newer is better". Naming the dataset (the contamination test) has no measurable effect here.
3. **LLM + 1 dataset (Borda blend) beats 1 dataset alone for all 3 models tested** (p ≤ 2e-4). LLM + 3 datasets beats 3 datasets alone only for Gemini (p=0.011). Nothing reaches the 29-dataset popularity ranking (0.583).
4. **Limitation, and the next question:** the Quick-Tune zoo has only general-purpose ImageNet backbones, so domain knowledge has little room to matter. LLM domain knowledge should matter when the zoo contains **specialist backbones** (medical, remote sensing, CLIP vs DINOv2). That needs a new zoo with real runs (Tier 2).

**Step 2 of the pilot: the specialist zoo (started 2026-12-03, [src/zoo/](../src/zoo/)).**
- **Backbones:** 11 in total.
  - General: ResNet-50, EfficientNet-B3, ConvNeXt-T, ViT-B IN-21k, DINOv2-S, DINOv2-B, CLIP, SigLIP.
  - Specialists: BioCLIP, BiomedCLIP, RemoteCLIP.
- **Datasets:** 10 in total.
  - Remote sensing: EuroSAT, RESISC45.
  - Medical: Pneumonia, Derma, Blood (MedMNIST).
  - Biology: CUB, Flowers, Pets.
  - General controls: DTD, CIFAR-100.
- **Ground truth:** linear-probe and kNN accuracy on frozen features (≤50 training images per class, ≤2000 test images).
- **LLM rankings** at L0/L1/L2 come from the same 5 small LLMs. A `domain_rule` ranker (the matching specialist first) is the reference for "knowing the domain".
- **First signal:** on Pneumonia, BiomedCLIP reaches 0.925 linear-probe accuracy vs ResNet-50's 0.821.

**Decision rule:** if the LLM beats this bar only when meta-data is scarce, the paper becomes "LLM priors for cold-start model selection". If it never does, it becomes a rigorous budget-matched and contamination-controlled evaluation of LLM agents.


**What Phase 0 changed** (details in the git history of `phase0-correctness`):

- `src/training/trial_runner.py` and `src/training/strategies.py` replace the old trainer:
  - Strategies use timm's own head and layer-group metadata.
  - A strategy that doesn't apply raises an error instead of silently falling back.
  - BitFit was added.
  - Model selection uses validation only; the test split is evaluated once, at the end.
- `src/data/dataset_loader.py`:
  - Seeded, stratified train/val/test splits.
  - 11 torchvision datasets plus ImageFolder.
  - A missing dataset is an error.
- Agents:
  - Each agent has its own provider; temperature and seed reach the model; rate-limit retries work.
  - Failed trials and the executor's critique now reach the analyzer.
  - Unknown models are priced at $0 unless set in `LLM_PRICING_JSON`.
- Orchestrator: resume, patience and final status fixed.
- Packaging: `pyproject.toml` + `uv.lock` replace `setup.py`.
- `.gitignore`: the `data/` rule had been hiding `src/data/`.

**Phase 0 GPU sanity check (Kaggle T4, 2026-12-02, [sanity_cifar10.py](../src/experiments/sanity_cifar10.py)).** It ran on both accounts, seed 0:

| Trial | Test accuracy | Threshold | Time |
| --- | --- | --- | --- |
| ViT-S/16 full fine-tune, 3 epochs | 98.42% / 98.47% | 95% | ~29 min |
| ResNet-50 gradual unfreezing, 4 epochs | 95.39% / 95.39% | 90% | ~7 min |
| ViT-S/16 LoRA r=16 | rerun pending | 95% | |

- The old loop's best on CIFAR-10 was 70.4%.
- The ResNet runs were bit-identical across the two machines, so seeding works.
- **Why LoRA needs a rerun:** it failed on import. Kaggle's torchao 0.10 makes peft raise, so the job script now uninstalls torchao.

**Phase 1 so far (2026-12-02):**

- **Meta-dataset** ([quicktune_data.py](../src/benchmark/quicktune_data.py)):
  - 86 Meta-Album datasets (micro 30, mini 30, extended 26) and 24 timm models.
  - 129–327 sampled configurations per dataset, with curves of up to 50 epochs and per-epoch timings.
  - Smoke-test runs (`test_mode`) are dropped.
  - **License:** none is declared by the Quick-Tune repo or the data host, and Meta-Album licenses vary per dataset. So we download the files at runtime and never redistribute them.
- **Budgets** come from Quick-Tune's own scripts: 1h / 4h / 16h for micro / mini / extended.
- **Replay env** ([replay_env.py](../src/benchmark/replay_env.py)):
  - Freeze-thaw cost accounting: continuing a config costs only the extra epochs.
  - The anytime incumbent is tracked.
  - Normalized regret uses the pool's best and worst values.
- **Protocol** ([protocol.py](../src/benchmark/protocol.py)):
  - Regret on a log time grid.
  - Mean regret and mean rank per method.
  - Final and anytime summaries.
- **Baselines** ([baselines/](../src/benchmark/baselines/)):
  - `random`, `hyperband` (eta=3, freeze-thaw).
  - `rf_bo` (SMAC-style random-forest EI on the pool).
  - `meta_prior`: a zero-shot forest trained on the other datasets.
  - `meta_prior_hyperband`: the classical prior combined with multi-fidelity racing, without an LLM. GroundedTune must beat this to show what the LLM adds.
- **Run it:** `python -m src.benchmark.run --split micro --seeds 5`

**First results** (micro, 30 tasks × 5 seeds, 1h budget; lower is better):

| method | final regret ± sem | final rank | anytime regret | anytime rank |
| --- | --- | --- | --- | --- |
| meta_prior | 0.057 ± 0.008 | 1.84 | 0.310 | 1.85 |
| meta_prior_hyperband | 0.099 ± 0.012 | 2.30 | 0.401 | 2.47 |
| hyperband | 0.138 ± 0.014 | 2.85 | 0.605 | 3.46 |
| rf_bo | 0.345 ± 0.023 | 3.99 | 0.662 | 3.61 |
| random | 0.344 ± 0.023 | 4.03 | 0.662 | 3.61 |

What these results say:

- **Meta-learning dominates.** A zero-shot prior learned from the other datasets is the baseline to beat, and adding Hyperband to it *hurts* at this budget.
- **RF-BO cannot beat random here.** A 1h budget fits only about 10 full trainings, and its first 5 picks are the same random picks as random search, so the anytime curves match.
- **Implication for GroundedTune.** Its LLM prior must add information that this learned prior lacks, for example from the dataset fingerprint or from evidence probes. Being a decent default is not enough.

**Still to remove later:** the stale `docs/*.md` (except this file) and `src/training/simulated_trainer.py`. The replay benchmark in Phase 1 replaces the simulated trainer.

## Context

**Thesis (approved proposal):** "Design and Implementation of an Agent-Based AutoML System for Pretrained Model Selection and Tuning". The system picks a pretrained vision backbone and a fine-tuning strategy for image classification.

**Where it stands today (code audit).** Most of the system has to be rebuilt:

- **The LLM only sees text metadata, and that metadata names the dataset.** The CIFAR-10 preset lists its class names, and the LLM's own reasoning starts with "The dataset is essentially CIFAR-10". So it recalls published results instead of reasoning.
- **The strategy code is broken in several ways** (`src/training/real_trainer.py`):
  - Gradual unfreezing never trains the layers it unfreezes (L777).
  - Discriminative LR is inverted (L842).
  - head_only also unfreezes the ViT `mlp.fc*` layers (L613, L756).
  - The LoRA target names are torchvision names, not timm names (L51-64). LoRA then quietly falls back to head_only and is still logged as "lora".
- **Validation is wrong:**
  - The test split is used to pick the best epoch (L387-392).
  - The reported "f1" is really accuracy (L984).
  - There are no random seeds.
  - CIFAR is trained at 32px.
  - Missing datasets train on random noise without warning (L427-434).
- **There is no baseline, no memory across tasks, and no cheap evidence** such as transferability scores or probes.
- **Only one real run exists:** 3 iterations on CIFAR-10, best 70.4%. Standard fine-tuning gets about 95%+.
- **Smaller defects:** resume crashes (`main_orchestrator.py:173`), the rate-limit handler is dead code (`base_agent.py:203`), and `base_url` is set through process-global env vars (`base_agent.py:158`).
- **Security:** `Thesis.ipynb` cell 2 contains two Groq API keys in plain text. Revoke them.

**What the literature says (2024–2026):**

- **Pure LLM optimizers lose in a fixed search space.** Ferreira et al. 2026 (arXiv:2603.24647) found that CMA-ES and TPE beat pure LLM agents under a matched budget, and that the *hybrid* (Centaur) was best. Rodrigues et al. 2026 (arXiv:2606.21641) found that an LLM-HPO "warm start" is really just a good default configuration.
- **Quick-Tune already solves model + HP selection without an LLM.** Quick-Tune (ICLR'24) and QTT (pip `quicktunetool`) meta-learn a gray-box predictor from 24 models × 87 Meta-Album datasets, with learning curves released. So "an LLM picks the model" alone is **not** novel and must be compared against these.
- **Metadata rankers and transferability scores are strong, cheap competitors.**
  - ModelLens 2026 (arXiv:2605.07075) ranks models from metadata alone.
  - Transferability scores (LogME, SFDA, Model Spider) are cheap evidence.
  - The 2025 critique (arXiv:2510.06448) shows that a *static ranking heuristic* can beat them, so that heuristic is a baseline we must include.
- **Agents that automate fine-tuning exist, but none for vision transfer CASH under budget.** TREX (2604.14116), FT-Dojo (2603.01712), AutoAdapt (2603.08181), Pioneer (2604.09791) and LLM-aided BO for LoRA (2602.11171) all target **LLM** fine-tuning. Agentic model editing (2611.28105, 2611.34036) adapts vision heads by writing code, but only helps at about 5 shots.
- **Your own survey's open problems** that this thesis can answer directly:
  - Conflict resolution between prior knowledge and empirical evidence.
  - Budget-matched evaluation (your proposed 4-point protocol).
  - Contamination.
  - Small/cheap LLMs.

**Decisions (from your answers):**

- Innovation: the evidence-grounded hybrid.
- Compute: Colab/Kaggle only.
- Time: 9+ months, so we aim for a paper as well as the thesis.
- Enterprise scope: Langfuse tracing and evals, plus an API service with a job queue.

## The contribution (thesis core)

**Working name: GroundedTune.** It is an agentic CASH system for transfer learning. A role-separated LLM agent supplies a *prior* and does the *arbitration*. Measured cheap evidence and a classical multi-fidelity scheduler do the *allocation* of the budget.

**Search space:** backbone *m* from a modern zoo × adaptation *a* × hyperparameters *λ*.

- The zoo includes foundation backbones: DINOv2/v3, CLIP/SigLIP2, EVA02, ConvNeXt, plus small CNNs.
- *a* is one of: linear probe, head-only, LoRA, adapters, BitFit/partial, full fine-tune.
- **Budget:** GPU-seconds plus LLM dollars.
- **Objectives:** accuracy, with latency/params as constraints or a Pareto front.

### Five novel components (each one can be ablated)

1. **Anonymized, measured dataset fingerprint.** It replaces the declared metadata.
   - Basic statistics: size, class count, imbalance, resolution.
   - Embedding statistics from one fixed cheap encoder: class separability, intrinsic dimension, and distance to ImageNet.
   - An optional VLM caption of a few sampled images, so the agent knows the domain without being told its name.
   - The dataset name is never shown to the LLM. This removes the name-based leakage seen in the CIFAR-10 run.
2. **Cost-aware evidence tools that the agent calls.** Each tool has a known cost the agent must budget for.
   - Transferability scores on cached features: LogME, SFDA, kNN/linear-probe accuracy.
   - Low-fidelity trials: a data subset, 1–2 epochs, or lower resolution.
   - Learning-curve extrapolation (power law, optionally ifBO's FT-PFN).
3. **Hybrid control loop.**
   - The LLM outputs a ranked candidate portfolio with confidence and reasons.
   - A classical racer (successive halving / Hyperband, or Optuna TPE warm-started from the prior) spends the budget.
   - At each rung boundary the LLM is called to prune or expand candidates and to diagnose failed trials. Failures *are* now fed back to it.
4. **Cross-task experience memory.** It stores (fingerprint, evidence, outcome) cases.
   - It is seeded from the Quick-Tune meta-dataset and our own runs.
   - At decision time it retrieves the k nearest tasks as in-context examples. This is meta-learning by retrieval, with no surrogate to train.
5. **Prior–evidence conflict resolution with self-calibration.** This answers the survey's open problem.
   - The agent tracks how well its own prior ranking correlates (Spearman) with the evidence on the *current* task.
   - It down-weights the prior when that correlation is poor. The trust weight is explicit and logged.
   - **Measurable output:** prior calibration and the trust-weight trajectory for each task.

**Mapping to the proposal's three agents, so the approved title still fits:**

- Analyzer = perception and fingerprint.
- Strategist = prior, memory and arbitration.
- Executor = deterministic trial runner plus scheduler, with an LLM critic.

### Research questions

- **RQ1:** Does it beat pure-LLM, classical, Quick-Tune and transferability-only selection under *budget-matched*, anytime evaluation?
- **RQ2:** What does each component contribute? Ablations: no prior, no evidence, no memory, no conflict resolution.
- **RQ3:** How much do results depend on contamination? Compare name revealed vs anonymized.
- **RQ4:** Do small open LLMs (about 8B) keep the gains? This is the cost study.
- **RQ5 (optional):** Are the rationales faithful? Test with counterfactual edits to the fingerprint.

## Evaluation design (made for Colab/Kaggle compute)

- **Tier 1: replay benchmark (needs no GPU).**
  - Wrap the Quick-Tune meta-dataset (learning curves) as a lookup-table environment, in the style of HPOBench.
  - Every method queries the table and pays the logged training time as virtual budget.
  - This gives thousands of runs, 10+ seeds, and leave-one-dataset-out testing for the memory.
  - The action space is limited to the table's configurations.
- **Tier 2: real runs (Kaggle, about 30 GPU-h per week, T4/P100).**
  - About 8 datasets: EuroSAT, DTD, Oxford Pets, Flowers102, FGVC-Aircraft, Stanford Cars, a MedMNIST-224 subset, and at least one dataset **released after the LLM's training cutoff** (contamination bound).
  - 3 seeds, and 2–4 GPU-h per method per dataset.
  - Cached frozen features make probes and transferability scores almost free.
- **Baselines:**
  - Random search, Optuna TPE, DEHB/Hyperband.
  - Quick-Tune/QTT.
  - LogME top-1 followed by a default fine-tune.
  - A static heuristic (rule scorers already in `src/models/backbones.py:125-202` and `src/models/training_strategies.py:81-149`).
  - A strong default: DINOv2-B with LoRA and default HPs.
  - The current pure-LLM loop, with its bugs fixed.
- **Protocol (the survey's §Challenges 4 points):**
  - Report LLM tokens and dollars together with GPU-hours.
  - Run classical baselines under the same budget.
  - Include at least one dataset from after the cutoff.
  - Release full action traces from the Langfuse export.
- **Metrics:**
  - Test accuracy on a held-out split that is never used for selection.
  - Normalized regret and anytime area under the curve.
  - Critical-difference rank diagrams.

## Engineering plan

### Phase 0: Hygiene and correctness (December)

- Revoke the leaked keys and clear the notebook outputs.
- Move to `pyproject.toml` + `uv.lock`. Drop the `asyncio` requirement and the OpenAI SDK monkey-patch.
- **Rewrite the trial runner from `src/training/real_trainer.py`**, keeping its structure:
  - Correct strategy implementations, driven by a per-family parameter registry using timm names (`attn.qkv`, `attn.proj`, `mlp.fc1/fc2`, …).
  - Rebuild the optimizer when layers unfreeze.
  - Fix the discriminative LR direction.
  - Seeded train/val/test splits; the test split is only read at the end.
  - Real metrics (accuracy and macro-F1).
  - Resize to the model's input size.
  - A hard error when a dataset is missing.
  - Release GPU memory between trials.
- **Merge dataset loading into `src/data/dataset_loader.py`**, which already supports Cars and Aircraft, and add HF `datasets` loading.
- **Fix the agent plumbing:**
  - Per-agent providers instead of global env vars (`src/agents/base_agent.py`).
  - Pass the temperature and seed through.
  - Make retries work with pydantic-ai's `ModelHTTPError`.
  - Price unknown models correctly (`src/utils/pricing.py`).
- **Tests for every strategy:** the trainable-parameter set, and LoRA modules matched for each timm family. Also a CPU smoke run on a tiny subset.

### Phase 1: Replay benchmark and baselines (January–February)

- New `src/benchmark/`: `replay_env.py` (Quick-Tune table), `baselines/` (random, tpe, dehb, quicktune, static_heuristic, logme_top1), and `protocol.py` (budget accounting, regret, CD diagrams).
- First verify that the Quick-Tune meta-dataset can be downloaded, its license, and its schema.

### Phase 2: GroundedTune core (March–May)

- `src/perception/fingerprint.py`: statistics, encoder features, optional VLM caption.
- `src/evidence/`: `transferability.py` (LogME, SFDA, kNN probe on cached features), `low_fidelity.py`, `curve_extrapolation.py`.
- `src/strategy/`:
  - `prior.py`: the LLM portfolio, as pydantic-ai structured output that extends `AnalyzerOutput` in `src/agents/analyzer_agent.py`.
  - `arbiter.py`: the trust weight and conflict resolution.
  - `memory.py`: the case base in Postgres with pgvector.
- `src/scheduler/racer.py`: successive halving / TPE with prior warm start and LLM hooks at rung boundaries.
- Run Tier-1 experiments and ablations as they are built.

### Phase 3: Service layer (April–May, in parallel)

- **FastAPI app (`src/api/`).** Endpoints:
  - `POST /datasets` (zip upload or HF id).
  - `POST /runs` (budget, objectives, constraints).
  - `GET /runs/{id}`.
  - `GET /runs/{id}/events` (SSE stream of agent decisions).
  - `GET /runs/{id}/report`.
- **Database:** Postgres with SQLAlchemy 2 and Alembic. It replaces the JSON-blob SQLite in `src/orchestrator/experiment_tracker.py` with typed tables: runs, trials, evidence, decisions, memory_cases, and token/cost columns.
- **Job queue:** a Postgres `SKIP LOCKED` queue with an **HTTP lease API for remote workers**.
  - A Kaggle/Colab notebook runs `worker.py`. It leases a trial, sends heartbeats, and uploads results and artifacts.
  - This works behind NAT and needs no Redis or Celery. It is the practical fit for Colab/Kaggle-only compute.
- **Langfuse in place of Logfire** (`src/utils/logging_config.py`):
  - pydantic-ai OpenTelemetry instrumentation (`Agent.instrument_all()`) exporting to Langfuse.
  - Custom spans for each run, rung and trial, with one Langfuse session per run.
  - Prompts versioned in Langfuse prompt management.
  - Tier-1 results pushed as Langfuse dataset and experiment scores.
  - Self-hosted with docker compose, or cloud.
  - Check current SDK details with context7 when implementing.

### Phase 4: Real experiments (June–July)

- Run the Tier-2 grid on Kaggle workers through the queue.
- Run the small-LLM study (Groq/OpenRouter about 8B vs a frontier model) and the contamination study.

### Phase 5: Writing (August–September)

- A paper for AutoML-Conf, TMLR or EAAI (the same venue family as your survey).
- Thesis chapters.
- Update related work with the papers listed in Context.

## Files: reuse vs replace

- **Reuse:**
  - The pydantic-ai agent pattern in `src/agents/base_agent.py` (fix the providers).
  - The schemas in `src/models/schemas.py` (extend them).
  - `src/utils/api_key_manager.py` and `src/utils/pricing.py` (fix them).
  - The rule scorers in `src/models/backbones.py` and `src/models/training_strategies.py`, as a baseline.
  - `src/data/dataset_loader.py`.
- **Rewrite:**
  - `src/training/real_trainer.py`, becoming the trial runner.
  - `src/orchestrator/main_orchestrator.py`, becoming the run controller plus racer.
  - `src/orchestrator/experiment_tracker.py`, becoming the Postgres repositories.
  - `main.py`, slimmed to a CLI over the same service layer.
- **Delete:** `src/training/simulated_trainer.py`, whose made-up formulas are replaced by the replay environment. Also the auto-generated `docs/*.md` (about 1,300 lines).

## Verification

- **pytest unit tests:**
  - For each strategy × timm family: the expected trainable-parameter sets and that LoRA modules match.
  - Discriminative-LR ordering.
  - The optimizer is rebuilt on unfreeze.
  - Split determinism under a fixed seed.
  - The test split is untouched until the final evaluation.
- **Replay benchmark checks:**
  - The same seed reproduces the same trajectory.
  - Random search regret matches the Quick-Tune paper's reported curves, as a sanity check.
- **CPU smoke test:** the end-to-end run on a 200-image subset finishes, with LLM calls mocked through pydantic-ai `TestModel`.
- **Service end-to-end test:**
  1. Run `docker compose up` for the API, Postgres and Langfuse.
  2. Submit a run with `POST /runs`.
  3. Start a worker on Kaggle, which leases trials.
  4. Confirm that SSE events stream, that trials land in Postgres, and that the Langfuse session shows the full trace with token cost.
- **Research sanity checks:**
  - The bug-fixed pure-LLM baseline reaches at least 95% on CIFAR-10 at 224px.
  - DINOv2 linear-probe numbers match published values within about 1–2 points.
