# Decision log

Every decision that changed direction, with its reason and who made it. Newest at the bottom.

| Date | Decision | Why | By |
| --- | --- | --- | --- |
| 2026-12-02 | Rebuild the project around an evidence-grounded hybrid agent ("GroundedTune") instead of a pure LLM loop | Pure-LLM HPO loses to classical methods (Ferreira 2026); hybrids win; Quick-Tune already does LLM-free selection | User chose from the proposed options |
| 2026-12-02 | Compute: Colab/Kaggle only. Timeline: 9+ months (paper plus thesis). Enterprise scope: Langfuse, FastAPI and a Postgres queue | The user's resources and goals | User |
| 2026-12-02 | Rewrite the trainer on timm metadata; strategies raise errors instead of falling back silently; the test split is read once | The audit found silent LoRA fallback, test-set selection and inverted LR | Claude, approved with the plan |
| 2026-12-02 | Evaluate first on a GPU-free replay of the Quick-Tune meta-dataset | Thousands of fair, budget-matched runs without GPUs; matches the survey's protocol | Claude, approved with the plan |
| 2026-12-02 | Don't revoke the old Groq keys | User's choice | User |
| 2026-12-03 | Use BOHB instead of DEHB | Differential evolution is ill-defined on a pool of conditional, categorical configurations | Claude |
| 2026-12-03 | Put GroundedTune on hold and run a pilot first | No GroundedTune result existed; its conflict-resolution component is already published (CALIPER, LLINBO); the LLM was central for the title's sake, not because of data | User challenged; agreed |
| 2026-12-03 | Prefer small, cheap LLMs; strong models at most as a reference | "If someone has a strong model they can solve it with a coding-agent harness and big budget; not our way" | User |
| 2026-12-03 | Give the LLM the domain description, never the dataset name | A domain is known in practice; a name lets the model recall published results. L1 vs L2 measures contamination | User raised it ("X-ray is not a name") |
| 2026-12-03 | Build a specialist zoo (BioCLIP, BiomedCLIP, RemoteCLIP + 8 general models, 10 datasets) | Pilot 1 found domain information useless on Quick-Tune's all-general zoo; we need a setting where domain knowledge *can* matter | Claude, user said go on |
| 2026-12-03 | Add selection "skills": an expert playbook (frozen before results), then LLM-distilled rules | The user's idea; text rules may transfer conditional knowledge that averaged experience can't | User |
| 2026-12-03 | GPT-5.4 nano is only a floor reference; Gemini 3.6 Flash takes its place | "Too small to even chat, not to manage a deep learning task" | User |
| 2026-12-03 | Supervisor reports: Persian, 1–2 pages, every two weeks, dated, signed, readable for a proposal reader, never mention the second Kaggle account | User's requirements | User |
