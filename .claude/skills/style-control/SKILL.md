---
name: style-control
description: Refit Bradley-Terry style control and refresh the report figure. Use when changing the estimator, the Arena sample, or the style covariates. Do not use for judge API calls or for editing pre-registered signs.
---

# Style control

1. Read `AGENTS.md` and `docs/hypotheses.md`. Do not change a pre-registered sign to match a new fit.
2. Fit through `llm_judge_causal_eval.bradley_terry`. Keep the design matrix explicit.
3. Do not commit `data/` except `data/README.md`. Do not call a paid judge API. Use `MockJudge`.
4. Run `uv run pytest` and `uv run ruff check .`.
5. Refresh `docs/figures/style_coefficients.png` and the numbers in `README.md` and `docs/data.md` from the same run. If the run is synthetic, say so in the figure title and the prose.
