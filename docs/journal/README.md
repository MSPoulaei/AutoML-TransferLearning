# Research journal

This is a dated record of what was done, why, what came out, and what we learned. It is the
source material for the paper and the master's thesis. Write it as it happens, not afterwards.

**How to use it:**
- **One file per day:** `YYYY-MM-DD.md`. Add to it during the day.
- **In each entry, record:**
  - what was done and *why*;
  - results with exact numbers and the file that holds them;
  - decisions, and who made them (the user or Claude);
  - lessons, including negative results and mistakes.
- **Keep the running files current:**
  - [decisions.md](decisions.md): every direction-changing decision with its reason.
  - [results-index.md](results-index.md): every result in one place, with the file it lives in and the command that reproduces it.
- Engineering pitfalls (tools, libraries, environment) go in [../LESSONS.md](../LESSONS.md). The journal links to them instead of repeating them.
- **Privacy:** the journal may mention internal details, such as the two Kaggle accounts. **Never copy those into reports or the paper.**

## Entries

| Date | Summary |
| --- | --- |
| [2026-12-02](2026-12-02.md) | Audit of the old system. Literature review and the GroundedTune plan. Phase 0 (correctness) and Phase 1 (replay benchmark, first baselines). Quick-Tune and the Kaggle setup. |
| [2026-12-03](2026-12-03.md) | GPU sanity results. All 8 baselines on micro, 7 on mini. First supervisor report. Novelty challenge: CALIPER/LLINBO found. Pilot on LLM priors. Specialist zoo and expert playbook. |
