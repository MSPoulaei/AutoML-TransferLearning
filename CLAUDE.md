# CLAUDE.md: working rules for this repo

Master's thesis project, **GroundedTune**: an evidence-grounded hybrid LLM agent that selects a pretrained vision model and its fine-tuning strategy.

- **Before starting work, read:**
  - [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md): the plan and its phase status table.
  - [docs/LESSONS.md](docs/LESSONS.md): what went wrong before, and why.
- **When a phase moves:** update the status table in RESEARCH_PLAN.md.
- **Research journal:** keep [docs/journal/](docs/journal/) current *as work happens*. It is the source for the paper and the thesis.
  - Daily file `YYYY-MM-DD.md`: what was done, why, exact results and where they are, decisions, and lessons including negative results.
  - Running files: `decisions.md` and `results-index.md`. Each result gets its file and the command that reproduces it.
  - Analysis scripts that produce reported numbers belong in `scripts/analysis/`, never only in the scratchpad.
- **When you learn something non-obvious:** add a dated entry to LESSONS.md. That includes a tool quirk, a bug in a dependency, a wrong assumption, or a correction from the user.

## Environment

- **Python:** always use the project venv, `.venv/bin/python`. System Python has no torch. `uv` lives in the venv: `.venv/bin/uv lock`.
- **Torch:** this machine has no GPU and uses CPU torch from `https://download.pytorch.org/whl/cpu`. GPU work runs on Kaggle/Colab only.
- **Scripts outside the repo** (e.g. in the scratchpad) that import `src.*` need `PYTHONPATH=.`.
- **GitHub:** there is no `gh` CLI. Use `curl -sL https://api.github.com/...`; the `-L` matters because renamed repos redirect.
- **GPU jobs** run on Kaggle:
  - Start a job: `python -m src.remote.kaggle push <slug> <module> -- <args>`.
  - Check it with `status <slug>`, and get results with `output <slug>` or `log <slug>`.
    - Direct downloads return 403 from this network, so results come back through the log (files up to about 2 MB). Build large artifacts locally.
  - Add `--account fallback` to use the second account.
  - Colab cannot be driven remotely; prepare notebooks for the user instead.
- **Markdown to PDF:** `.venv/bin/python scripts/md2pdf.py FILE.md [-o out.pdf] [--dir auto|rtl|ltr]` works for any Markdown file, Persian or English. `scripts/render_report.py` is a thin wrapper around it, kept for the report commands.
- **Long jobs:** anything that may exceed about 5 minutes (benchmarks, QTT meta-training) runs in the background. Don't run the test suite at the same time as a benchmark: CPU contention turned a 35 s run into 9 min.

## Code rules

- **Check library APIs in the installed source or with a quick script before coding against them.** Don't rely on memory: timm, peft, pydantic-ai and QTT all differed from what I remembered.
- **Strategies never silently fall back.** If a strategy can't apply, raise `StrategyNotApplicableError`.
- **Selection uses validation only.** The test split is read once, at the end of a trial.
- **Every trial is seeded** through `TrainingConfig.seed`.
- **Shared test fixtures** go in `tests/conftest.py`. Slow tests get `@pytest.mark.slow`. Full suite: `.venv/bin/python -m pytest -q`.
- **Downloaded data** goes in `data/` (gitignored). Inspect it with scripts kept in the scratchpad, run under `python -I`. Never redistribute the Quick-Tune or Meta-Album files.

## Git

- Work on feature branches, never commit to `main` directly.
- **Pushing:** the `origin` remote is HTTPS, which has no stored credentials here, so push over SSH: `git push git@github.com:MSPoulaei/AutoML-TransferLearning.git <branch>`.
- Commit only when the user asks. Leave `proposal.pdf` out: it is the user's personal document.
- `.gitignore` rules must be anchored (`/data/`, not `data/`). The unanchored rule hid `src/data/` for months.

## Working with the user

- **Every two weeks:** write a progress report for the supervisors.
  - Persian, one to two pages: what was done, why, and the results.
  - Save it as `reports/NN_<jalali-date>.md` and render it with `.venv/bin/python scripts/render_report.py <md>`.
  - Report 01 was dated 12 Azar 1405, so report 02 is due around 26 Azar 1405.
  - Write the Persian with the `persian-writer` skill (`.claude/skills/persian-writer`): academic register, connected paragraphs, linted with its `fa_check.py`.
  - **Never mention the two Kaggle accounts in reports**; the professor doesn't know about them.

- "just answer" means answer in text, without taking actions.
- Don't push on decisions the user has already made, for example not revoking the old Groq keys.
- **Compute is Colab/Kaggle only** and the timeline is 9+ months, so prefer designs that run on the zero-GPU replay benchmark.
