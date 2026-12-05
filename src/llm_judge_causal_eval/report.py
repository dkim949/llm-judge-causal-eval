"""Fit week-1 style control and write the two report figures.

The coefficient figure is the result. The histograms are the support check for
the style differences the regression uses. Neither figure is an exploratory dump.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm_judge_causal_eval.bradley_terry import (
    STYLE_COVARIATES,
    fit_bradley_terry,
    style_matrix,
)
from llm_judge_causal_eval.data import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_REVISION,
    MIN_APPEARANCES,
    SAMPLE_SEED,
    SAMPLE_SIZE,
    decisive,
    filter_rare_models,
    load_arena_sample,
    outcome_counts,
    shard_paths,
    simulate_battles,
    style_balance,
)

_STYLE_LABELS = {
    "length_per_100_tokens": "Length",
    "headers": "Headers",
    "lists": "Lists",
    "bold": "Bold",
}
_DIFF_LABELS = (
    ("length_tokens", "Length (tokens, A−B)"),
    ("headers", "Headers (A−B)"),
    ("lists", "Lists (A−B)"),
    ("bold", "Bold markers (A−B)"),
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fit style-controlled Bradley-Terry and write the report figures."
    )
    parser.add_argument(
        "--shard-dir",
        type=Path,
        default=None,
        help=(
            "Directory of Arena parquet shards. "
            "Downloads the pinned revision if omitted."
        ),
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Skip Arena and fit the labeled synthetic battles.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/figures"),
    )
    args = parser.parse_args(argv)
    summary = run(
        shard_dir=args.shard_dir,
        synthetic=args.synthetic,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))


def run(
    *,
    shard_dir: Path | None = None,
    synthetic: bool = False,
    out_dir: Path = Path("docs/figures"),
) -> dict:
    """Fit the sample and write both figures. Arena failures fall back to synthetic."""
    download_error = None
    if synthetic:
        frame, source = _synthetic_frame(), "synthetic"
    else:
        try:
            frame = load_arena_sample(shard_dir) if shard_dir else _arena_frame()
            source = "arena"
        except Exception as exc:
            download_error = f"{type(exc).__name__}: {exc}"
            frame, source = _synthetic_frame(), "synthetic"

    counts = outcome_counts(frame)
    estimation = decisive(frame)
    estimation, dropped = filter_rare_models(estimation, MIN_APPEARANCES)
    models = set(estimation["model_a"]).union(estimation["model_b"])
    if len(models) < 2:
        raise RuntimeError("not enough models left after the rarity filter")

    outcome = estimation["y"].to_numpy()
    diffs = style_matrix(estimation)
    plain = fit_bradley_terry(estimation["model_a"], estimation["model_b"], outcome)
    controlled = fit_bradley_terry(
        estimation["model_a"], estimation["model_b"], outcome, diffs
    )
    scales = np.std(diffs, axis=0, ddof=0)
    scales = np.where(scales < 1e-12, 1.0, scales)
    per_sd = fit_bradley_terry(
        estimation["model_a"], estimation["model_b"], outcome, diffs / scales
    )
    balance = style_balance(estimation)
    spearman = _spearman(plain, controlled)
    gap = _max_gap_change(plain, controlled)

    out_dir.mkdir(parents=True, exist_ok=True)
    coef_path = out_dir / "style_coefficients.png"
    dist_path = out_dir / "style_diff_distributions.png"
    _plot_coefficients(per_sd, coef_path, source=source, n=per_sd.n)
    _plot_distributions(estimation, dist_path, source=source)

    summary = {
        "source": source,
        "download_error": download_error,
        "dataset": DATASET_ID if source == "arena" else None,
        "license": DATASET_LICENSE if source == "arena" else None,
        "revision": DATASET_REVISION if source == "arena" else None,
        "seed": SAMPLE_SEED if source == "arena" else 0,
        "n_sample": counts["n"],
        "outcomes": counts,
        "n_fit": int(len(estimation)),
        "n_self_comparisons": int(
            (estimation["model_a"] == estimation["model_b"]).sum()
        ),
        "n_models": len(plain.strengths),
        "dropped_models": dropped,
        "reference": controlled.reference,
        "converged": {
            "plain": plain.converged,
            "style": controlled.converged,
            "per_sd": per_sd.converged,
        },
        "style_coef_raw": controlled.style_coef,
        "style_se_raw": controlled.style_se,
        "style_coef_per_sd": per_sd.style_coef,
        "style_se_per_sd": per_sd.style_se,
        "style_column_sd": {
            name: float(scale)
            for name, scale in zip(STYLE_COVARIATES, scales, strict=True)
        },
        "spearman_strengths": spearman,
        "max_abs_strength_gap_change": gap,
        "balance": balance,
        "figures": {"coefficients": str(coef_path), "distributions": str(dist_path)},
    }
    return summary


def _arena_frame():
    cache = Path("data/arena") / f"n{SAMPLE_SIZE}_seed{SAMPLE_SEED}.parquet"
    if cache.is_file():
        import pandas as pd

        return pd.read_parquet(cache)
    frame = load_arena_sample(shard_paths())
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    return frame


def _synthetic_frame():
    return simulate_battles(n=SAMPLE_SIZE, seed=0).frame


def _spearman(plain, controlled) -> float:
    names = sorted(plain.strengths)
    left = [plain.strengths[name] for name in names]
    right = [controlled.strengths[name] for name in names]
    rank_left = np.argsort(np.argsort(left)).astype(np.float64)
    rank_right = np.argsort(np.argsort(right)).astype(np.float64)
    if np.std(rank_left) == 0 or np.std(rank_right) == 0:
        return float("nan")
    return float(np.corrcoef(rank_left, rank_right)[0, 1])


def _max_gap_change(plain, controlled) -> float:
    names = sorted(plain.strengths)
    largest = 0.0
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            before = plain.strengths[left] - plain.strengths[right]
            after = controlled.strengths[left] - controlled.strengths[right]
            largest = max(largest, abs(after - before))
    return float(largest)


def _plot_coefficients(fit, path: Path, *, source: str, n: int) -> None:
    names = list(STYLE_COVARIATES)
    coef = np.array([fit.style_coef[name] for name in names])
    se = np.array([fit.style_se[name] for name in names])
    labels = [_STYLE_LABELS[name] for name in names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.axvline(0.0, color="#8a8a8a", linewidth=1)
    ax.errorbar(
        coef,
        y,
        xerr=1.96 * se,
        fmt="o",
        color="#1f1f1f",
        ecolor="#1f1f1f",
        capsize=3,
        markersize=5,
    )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Log-odds per 1 SD of the A−B difference")
    title = "Style-controlled Bradley-Terry"
    if source != "arena":
        title = "Synthetic data. " + title
    ax.set_title(f"{title}\n{n:,} decisive battles, 95% Wald intervals")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_distributions(frame, path: Path, *, source: str) -> None:
    diffs = {
        "length_tokens": frame["length_a"] - frame["length_b"],
        "headers": frame["headers_a"] - frame["headers_b"],
        "lists": frame["lists_a"] - frame["lists_b"],
        "bold": frame["bold_a"] - frame["bold_b"],
    }
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8))
    for ax, (key, label) in zip(axes.ravel(), _DIFF_LABELS, strict=True):
        series = diffs[key]
        lo, hi = series.quantile(0.01), series.quantile(0.99)
        shown = series[(series >= lo) & (series <= hi)]
        ax.hist(shown, bins=40, color="#4c4c4c")
        ax.set_title(label, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    title = "Style differences on the estimation sample"
    if source != "arena":
        title = "Synthetic data. " + title
    fig.suptitle(f"{title}\naxes show the 1st–99th percentile", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
