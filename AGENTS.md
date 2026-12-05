# AGENTS.md

This file is the source of truth for coding agents in this repo. Keep it short.

## Purpose

`llm-judge-causal-eval` checks whether observational style corrections for LLM-as-a-judge recover the effect of actually changing length or markdown, then uses a small set of human labels for a valid win-rate interval.

The question, the method, and the roadmap are in `README.md`. Pre-registered hypotheses are in `docs/hypotheses.md`. Do not edit a predicted sign to match a new fit.

## Setup, run, test

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
uv run llm-judge-causal-eval
```

`.pre-commit-config.yaml` runs ruff.

## Code style

- Ruff is the linter and formatter (line length 88, Python 3.12).
- Product code stays in `src/llm_judge_causal_eval/`. The judge prompt stays in `prompts/`.
- Prefer a small change over a new framework. Match the file you are editing.
- The Bradley-Terry design matrix stays explicit. Do not hide it behind a model class hierarchy.

## Folder map

- `src/llm_judge_causal_eval/` — estimator, Arena loader, judge interface
- `prompts/` — versioned judge prompt (not sent by the mock backend)
- `docs/hypotheses.md` — pre-registration
- `docs/data.md` — data card
- `docs/figures/` — figures used in the README and the data card
- `data/` — local downloads; gitignored except `data/README.md`
- `tests/` — pytest
- `.claude/skills/` — canonical skills (see the README there)
- `.agents/skills/` — same skills for Codex, via symlink
- `.claude/agents/` — canonical subagent definitions
- `.codex/` — Codex project config and agent pointers
- `.cursor/rules/` — Cursor rule that points back here
- `.mcp.json.example` — example MCP server, no keys
- `.env.example` — placeholder API key names, unused by the mock judge

This repo does not keep exploratory notebooks.

## Rules

- No secrets in git, prompts, or commit messages. Copy `.env.example` to `.env` and keep `.env` local.
- Public or synthetic data only. Source and license go in `docs/data.md`. Do not commit the Arena download or the 5k subset.
- No paid LLM API calls. Judges go through `llm_judge_causal_eval.judge`. `MockJudge` is the offline backend. `RealAPIJudge` raises.
- Do not name an employer in docs, commits, or the README.
- Small diffs. Do not rewrite unrelated files.
- Run `uv run pytest` and `uv run ruff check .` before you finish.
- Commit messages in English.
- If a fit uses synthetic battles, say so in the figure title and in the README. Do not describe that run as Arena.

## Skills and subagents

Add a skill at `.claude/skills/<name>/SKILL.md`. Do not paste a second copy. See `.claude/skills/README.md` and `.agents/skills/README.md`.

The reviewer is `.claude/agents/reviewer.md`. See `.claude/agents/README.md`.

## Codex

Codex reads this file from the repo root. Project config is `.codex/config.toml` (an example MCP server, disabled, with no keys). Codex loads that file only when you trust the project.

Repo skills are `.agents/skills/`. `style-control` symlinks to `.claude/skills/style-control`. Codex follows symlinked skill folders.

Custom agents are `.codex/agents/*.toml`. `reviewer.toml` points at `.claude/agents/reviewer.md` because a symlink would not parse as TOML.
