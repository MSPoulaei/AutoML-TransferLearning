# Lessons learned

A dated log of what went wrong or surprised us, and what to do differently. Add new entries at the top of the matching section. Keep each entry short: what happened, then the lesson.

## Tooling and environment

- **2026-12-03 · Kaggle GPU jobs sat QUEUED for 1–5+ hours with no failure message**, on both accounts. A CPU-only push (`--accelerator none`) started at once.
  - **Diagnosis:** the shared T4 pool is busy; nothing is wrong with the accounts.
  - **Lesson:** anything that doesn't need a GPU (the replay benchmark, Quick-Tune runs on cached predictors) runs as a CPU-only Kaggle job or locally. Queue real GPU work early; it may wait hours.

- **2026-12-03 · General Markdown → PDF tool, `scripts/md2pdf.py`.**
  - It uses markdown-it-py (CommonMark/GFM) instead of python-markdown, which needs a blank line before lists and 4-space nesting, so most Markdown files rendered wrongly.
  - Two hard-won details:
    - Put Times before the fallback Persian fonts in the font list. A Persian fallback that contains Latin digits otherwise steals digits and colons from English text.
    - In LTR documents, `unicode-bidi: plaintext` lets a Persian paragraph read right-to-left. Never do this in RTL documents: a paragraph starting with an English name would flip.
  - Dollar amounts ("$10/day") stay text thanks to `allow_digits=False` in dollarmath.
- **2026-12-03 · Persian reports.**
  - python-markdown needs a blank line before a list and 4-space nesting. Otherwise lists collapse into paragraphs.
  - Mixed RTL/LTR math needs a `<span dir="ltr">`.
  - The user corrected two things in the first report:
    - Never mention the two Kaggle accounts to the professor.
    - Write the Persian with the `persian-writer` skill, using connected academic paragraphs instead of bold-colon bullet lists.

- **2026-12-03 · Kaggle outputs could not be downloaded from this machine.**
  - The kernel API worked: push, status, the output listing and the log. Every file download returned 403, because the files are served from `www.kaggleusercontent.com`. Even that host's root page, and ipinfo.io, return 403 here, while `storage.googleapis.com` works. It looks like a region block, not an auth problem.
  - The user runs a local proxy (xray on 127.0.0.1:10808). Routing through it is the user's call; don't do it unasked.
  - **Lesson:** the job script now echoes result files up to about 2 MB (gzip+base64) into the log, and `python -m src.remote.kaggle log <slug>` restores them. `output` falls back to this automatically. Large artifacts (for example QTT caches, 32 MB each) can't come back this way, so build them locally.
- **2026-12-03 · On Kaggle, peft failed to import:** "Found an incompatible version of torchao: 0.10.0". The Kaggle image ships an old torchao, and peft refuses it.
  - **Lesson:** the job script uninstalls torchao first (`--pip-uninstall`, default `torchao`). Check whether a fresh `pip install` changes what the preinstalled image already imports.
- **2026-12-03 · Two pushes of the same job queued and then ran fine.** "QUEUED" for a while is normal on free Kaggle GPUs. One job per account runs in parallel. `kernels logs` was empty while running; read the log after completion through the API instead.
- **2026-12-03 · `.env` has CRLF line endings.** `source .env` in bash breaks with `$'\r': command not found`.
  - **Lesson:** read it with `dotenv_values` and `.strip()` the values.

- **2026-12-02 · Kaggle setup.**
  - The `kaggle` CLI 2.2.5 imports `six` without declaring it, so `pip install six` is needed too.
  - New-style tokens (`KGAT_...`) are read from `~/.kaggle/access_token` or `KAGGLE_API_TOKEN`.
  - **Accounts:** the primary is `aviraantiyousadegh`; the fallback is `sadeghpoolaee`, for when the primary's GPU quota runs out. Both tokens are in `.env` as `KAGGLE_API_TOKEN` and `KAGGLE_API_TOKEN_FALLBACK`.
  - **Lesson:** run GPU jobs with `python -m src.remote.kaggle push <slug> <module> -- <args>`. It ships a code snapshot inside the script, never `.env`.
  - `--accelerator NvidiaTeslaT4` gives T4 x2. P100 is retired.
- **2026-12-02 · Colab has no official API for running notebooks remotely; Kaggle does** (`kernels push` / `status` / `output`).
  - **Lesson:** Kaggle is the GPU target I can drive myself. Colab is manual only.
- **2026-12-02 · The venv was empty.** `.venv` contained only pip, although `requirements.txt` existed. The fix was CPU torch from the PyTorch CPU index, then the rest from `pyproject.toml`.
  - **Lesson:** check `.venv/bin/pip list` before assuming anything is installed.
- **2026-12-02 · No `gh` CLI, and the GitHub API returned "Moved Permanently".** The Quick-Tune repo had been renamed (`releaunifreiburg/QuickTune` → `machinelearningnuremberg/QuickTune`).
  - **Lesson:** use `curl -sL`.
- **2026-12-02 · A script in the scratchpad failed with `No module named 'src'`.**
  - **Lesson:** run it with `PYTHONPATH=.` from the repo root.
- **2026-12-02 · The full test suite took 9 min instead of 35 s.** A 10-process benchmark was running at the same time.
  - **Lesson:** don't overlap CPU-heavy jobs.

## Repo and git

- **2026-12-02 · `src/data/` had never been committed.** The unanchored `.gitignore` rule `data/` matched it.
  - **Lesson:** anchor ignore rules to the repo root, and check `git status` for directories that should appear but don't.
- **2026-12-02 · Two Groq API keys were in `Thesis.ipynb`** (in the source and in saved outputs). The notebook is gitignored, so they were never in git. They were redacted; the user chose not to revoke them.
  - **Lesson:** notebooks read keys from env vars or Colab secrets, and outputs are cleared before saving.

## Code correctness (the Phase 0 audit)

- **2026-12-02 · Substring-matching module names was the root of most training bugs.**
  - `"fc" in name` unfroze ViT `mlp.fc1/fc2` under "head only".
  - The LoRA targets were torchvision names, so nothing matched on timm models, and it fell back to head-only silently.
  - **Lesson:** use timm metadata: `pretrained_cfg["classifier"]` for the head, and `group_matcher` with `timm.models.group_parameters` for depth.
- **2026-12-02 · The last timm coarse group contains more than the head** (final norm, `conv_head`). Gradual unfreezing therefore has to unfreeze the whole last group at stage 0.
  - **Lesson:** a test across all 9 families caught this. Keep testing every family.
- **2026-12-02 · `torch.optim` schedulers break when param groups are added mid-training** (`base_lrs` length mismatch).
  - **Lesson:** use a per-step LR multiplier over each group's `initial_lr`. Gradual unfreezing then just calls `add_param_group`.
- **2026-12-02 · `model.train()` re-enables BatchNorm.** Freezing BN once before training does nothing.
  - **Lesson:** call `set_frozen_norm_eval` after every `model.train()`.
- **2026-12-02 · My first test was wrong, not the code.** It compared two forward passes on different random inputs.
  - **Lesson:** seed test inputs with a fixed `torch.Generator`.
- **2026-12-02 · pydantic-ai 2.x raises `ModelRateLimitError` / `ModelHTTPError(429)`, not `openai.RateLimitError`.** Providers are per agent through `OpenAIProvider(base_url, api_key)`, and settings go through `ModelSettings`.
  - **Lesson:** never set `OPENAI_*` env vars process-wide.

## Research and benchmark

- **2026-12-03 · Two pilot bugs that would have flattered the LLM:**
  - gpt-oss used all 2,048 default completion tokens on hidden reasoning and returned an empty answer.
  - The parser then filled the ranking in **alphabetical** order, which puts `beit_large`, the best backbone, first. That gave regret 0 for every level.
  - **Lesson:** set `max_completion_tokens` high for reasoning models, append missing names in *random* order, and always report the share of valid replies. Delete cached replies after a fix like this.

- **2026-12-03 · The user challenged novelty and bias, rightly.** I had kept the LLM central because the proposal title says "agent-based", not because of data. The trust-weighting component was already published (CALIPER, LLINBO, πBO).
  - **Lesson:** search for the closest prior work *before* naming a component as novel. Run a cheap pilot before building.
- **2026-12-03 · One epoch is a weak signal.** Spearman between the epoch-k score and the final score, Quick-Tune micro/mini: k=1 gives 0.3, k=2 gives 0.6, k=5 gives 0.8. Low-fidelity evidence needs 2–5 epochs.
- **2026-12-03 · Backbone quality is mostly task-independent on Meta-Album micro.** The mean rank on other tasks reaches ρ=0.58 and top-1 regret 0.018, matching or beating the meta-prior forest. Quick-Tune (0.098) lost to the simple meta-prior (0.057) on micro, which contradicts its paper and needs checking.
- **2026-12-03 · Groq (api.groq.com) returns 403 from this network for any key, invalid or not.** It's a region block, so the keys are untested. The user allowed the local proxy (127.0.0.1:10808) **only for Kaggle downloads** (`KAGGLE_DOWNLOAD_PROXY` in `.env`).

- **2026-12-03 · TPE ties with random and rf_bo on micro** (final regret 0.344 for all three). A full-fidelity method with 5 random initial picks gets only about 5 model-guided picks in 1 h. BOHB ≈ Hyperband (0.138), with a better anytime regret (0.579 vs 0.605).
  - **Lesson:** at Quick-Tune budgets, multi-fidelity or a prior decides the result, not the surrogate.
- **2026-12-03 · QTT cache: Kaggle GPU took about 2.5 min per dataset; local CPU took about 45 min per batch of 6** (4 h for micro). The user flagged local as too slow.
  - **Lesson:** heavy work runs on Kaggle. Bring back only small results through the log, and mount earlier outputs with `--kernel-sources`. QTT stores its training device in the predictor, so loading resets it (`_to_local_device`).

- **2026-12-02 · The Quick-Tune budgets are in its repo scripts:** `--budget_limit` 3600 / 14400 / 57600 s for micro / mini / extended.
  - **Lesson:** take protocol constants from primary sources, not from memory.
- **2026-12-02 · The meta-dataset includes smoke-test runs** (`test_mode`, 1 epoch): 1,058 in micro and 623 in mini. They are dropped. Diverged runs (`invalid_loss_value`) are kept as real outcomes.
- **2026-12-02 · First micro results.** The zero-shot `meta_prior` (forest trained on the other datasets) is the strongest baseline, with final regret 0.057. Adding Hyperband to it *hurt*. `rf_bo` equals `random` in anytime regret because its 5 initial picks are the same random picks, and a 1h budget only fits about 10 full trainings.
  - **Lesson:** the LLM prior must add information a learned prior lacks. A decent default is not enough.
- **2026-12-02 · No license is declared for the Quick-Tune meta-dataset**, and Meta-Album licenses vary per dataset.
  - **Lesson:** download at runtime and never redistribute. Say this in the paper.

## Third-party packages

- **2026-12-02 · QTT (`quicktunetool` 0.0.4) has bad dependency metadata.** It pins `scikit-learn==1.5.0` and `numpy<2`, and lists `fimm`, which its code never imports (probably a typo for `timm`, possibly a typosquat).
  - **Lesson:** `pip install --no-deps quicktunetool gpytorch ConfigSpace pandas`. Read a package's dependencies before installing it.
- **2026-12-02 · QTT has two runtime bugs.** Both are fixed in `src/benchmark/baselines/_qtt_compat.py`:
  1. It passes `force_int_remainder_cols=False` to `ColumnTransformer`, which scikit-learn 1.9 removed.
  2. In `CostPredictor`, `print_freq = len(loader)//10` is 0 with fewer than 10 batches, which raises `ZeroDivisionError`.
- **2026-12-02 · QTT meta-training is slow on CPU.** It took about 9 min per held-out micro dataset when the CPU was otherwise idle, and over 20 min while the test suite competed for it (deep-kernel GP, `max_iter=100`, 4096 training points). That is about 13 CPU-hours for all 86 datasets. Each Quick-Tune optimisation run also takes minutes, because the GP scores the whole pool at every `ask`.
  - **Lesson:** meta-train once per held-out dataset, cache it with `torch.save`, and load it with `map_location="cpu"` (GPU-trained caches then load on CPU). Build the cache on Kaggle: `python -m src.benchmark.build_quicktune_cache --split micro`.
- **2026-12-02 · QTT draws its random initial configs with an unseeded `set.pop()`.**
  - **Lesson:** shuffle the pool with our seeded rng before `setup_pandas` so that seeds matter.
