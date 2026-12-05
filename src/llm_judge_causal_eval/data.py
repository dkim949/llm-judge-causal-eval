"""Arena subset and the synthetic battles used when the download is unavailable.

The committed sample rule is 5,000 rows, seed 20251205, from dataset revision
6322995ab34d7c2693e3f47dd13fa5caa0789a74. Shards are concatenated in filename
order before the draw, so the seed refers to positions in that frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from llm_judge_causal_eval.style import counts_from_metadata

DATASET_ID = "lmarena-ai/arena-human-preference-140k"
DATASET_REVISION = "6322995ab34d7c2693e3f47dd13fa5caa0789a74"
DATASET_LICENSE = "CC-BY-4.0"
SAMPLE_SIZE = 5000
SAMPLE_SEED = 20251205
MIN_APPEARANCES = 30
SHARDS = tuple(f"data/train-{i:05d}-of-00007.parquet" for i in range(7))
BATTLE_COLUMNS = (
    "model_a",
    "model_b",
    "winner",
    "length_a",
    "length_b",
    "headers_a",
    "headers_b",
    "lists_a",
    "lists_b",
    "bold_a",
    "bold_b",
)
_RAW_COLUMNS = ("model_a", "model_b", "winner", "conv_metadata")
_DECISIVE = {"model_a", "model_b"}


@dataclass(frozen=True)
class SimulatedBattles:
    frame: pd.DataFrame
    strengths: dict[str, float]
    style_coef: dict[str, float]


def sample_indices(n_rows: int, n: int, seed: int) -> np.ndarray:
    """Sorted sample of ``n`` positions, without replacement."""
    if n > n_rows:
        raise ValueError(f"asked for {n} rows, frame has {n_rows}")
    if n < 0:
        raise ValueError("n must be non-negative")
    draw = np.random.default_rng(seed).choice(n_rows, size=n, replace=False)
    return np.sort(draw)


def shard_paths(shard_dir: Path | None = None) -> list[Path]:
    """Local shard directory, or the Hugging Face cache for the pinned revision."""
    if shard_dir is not None:
        paths = [Path(shard_dir) / Path(name).name for name in SHARDS]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing Arena shards: {missing}")
        return paths

    from huggingface_hub import hf_hub_download

    downloaded = []
    for name in SHARDS:
        downloaded.append(
            Path(
                hf_hub_download(
                    repo_id=DATASET_ID,
                    filename=name,
                    repo_type="dataset",
                    revision=DATASET_REVISION,
                )
            )
        )
    return downloaded


def load_arena_sample(
    shard_paths_or_dir: Path | list[Path],
    *,
    n: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
) -> pd.DataFrame:
    """Read style columns, then draw the seeded subset. Conversations are not read."""
    if isinstance(shard_paths_or_dir, Path):
        paths = shard_paths(shard_paths_or_dir)
    else:
        paths = list(shard_paths_or_dir)
    frames = [
        pq.read_table(path, columns=list(_RAW_COLUMNS)).to_pandas() for path in paths
    ]
    raw = pd.concat(frames, ignore_index=True)
    chosen = raw.iloc[sample_indices(len(raw), n, seed)].reset_index(drop=True)
    return battles_from_arena_frame(chosen)


def battles_from_arena_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten Arena rows to model ids, the raw winner, and style counts."""
    records = []
    for row in frame.to_dict(orient="records"):
        meta = row.get("conv_metadata")
        side_a = counts_from_metadata(meta, "a")
        side_b = counts_from_metadata(meta, "b")
        records.append(
            {
                "model_a": row.get("model_a"),
                "model_b": row.get("model_b"),
                "winner": _winner(row.get("winner")),
                "length_a": side_a["length"],
                "length_b": side_b["length"],
                "headers_a": side_a["headers"],
                "headers_b": side_b["headers"],
                "lists_a": side_a["lists"],
                "lists_b": side_b["lists"],
                "bold_a": side_a["bold"],
                "bold_b": side_b["bold"],
            }
        )
    battles = pd.DataFrame.from_records(records, columns=list(BATTLE_COLUMNS))
    return battles


def outcome_counts(frame: pd.DataFrame) -> dict[str, int]:
    winner = frame["winner"].fillna("other")
    known = ["model_a", "model_b", "tie", "both_bad"]
    counts = {"n": int(len(frame))}
    for label in known:
        counts[label] = int((winner == label).sum())
    counts["other"] = int((~winner.isin(known)).sum())
    return counts


def decisive(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep model_a / model_b wins and add y = 1 when A wins."""
    kept = frame[frame["winner"].isin(_DECISIVE)].copy()
    kept["y"] = (kept["winner"] == "model_a").astype(int)
    return kept.reset_index(drop=True)


def filter_rare_models(
    frame: pd.DataFrame, min_appearances: int = MIN_APPEARANCES
) -> tuple[pd.DataFrame, list[str]]:
    """Drop models below ``min_appearances``, repeating until the set is stable."""
    kept = frame
    dropped: list[str] = []
    while True:
        counts = pd.concat([kept["model_a"], kept["model_b"]], ignore_index=True)
        tally = counts.value_counts()
        rare = sorted(tally[tally < min_appearances].index.tolist())
        if not rare:
            return kept.reset_index(drop=True), dropped
        dropped.extend(rare)
        kept = kept[~kept["model_a"].isin(rare) & ~kept["model_b"].isin(rare)]
        if kept.empty:
            return kept.reset_index(drop=True), dropped


def style_balance(frame: pd.DataFrame) -> list[dict[str, float | str]]:
    """Means of A-minus-B style differences, overall and by who won.

    ``frame`` must already be decisive and carry ``y``.
    """
    diffs = {
        "length_tokens": frame["length_a"] - frame["length_b"],
        "headers": frame["headers_a"] - frame["headers_b"],
        "lists": frame["lists_a"] - frame["lists_b"],
        "bold": frame["bold_a"] - frame["bold_b"],
    }
    rows: list[dict[str, float | str]] = []
    a_wins = frame["y"] == 1
    for name, series in diffs.items():
        rows.append(
            {
                "covariate": name,
                "mean": float(series.mean()),
                "sd": float(series.std(ddof=0)),
                "mean_when_a_wins": float(series[a_wins].mean()),
                "mean_when_b_wins": float(series[~a_wins].mean()),
            }
        )
    return rows


def simulate_battles(n: int = 8000, seed: int = 0) -> SimulatedBattles:
    """Battles where a weak model writes long, markdown-heavy answers.

    Strength and style are both in the logit, so plain Bradley-Terry loads the
    style advantage onto the weak model. Style control should hand it back.
    """
    rng = np.random.default_rng(seed)
    models = ["plain_strong", "plain_mid", "verbose_mid", "verbose_weak"]
    theta = {
        "plain_strong": 0.55,
        "plain_mid": 0.05,
        "verbose_mid": 0.0,
        "verbose_weak": -0.45,
    }
    order = np.array(models)
    mean = np.array(
        [
            [180.0, 0.8, 0.6, 0.5],
            [220.0, 1.0, 0.8, 0.7],
            [520.0, 3.0, 3.2, 3.4],
            [780.0, 5.0, 5.2, 6.0],
        ]
    )
    scale = np.array([40.0, 0.3, 0.3, 0.4])
    gamma = {
        "length_per_100_tokens": 0.30,
        "headers": 0.20,
        "lists": 0.12,
        "bold": 0.08,
    }
    gamma_vec = np.array([gamma[name] for name in gamma])

    left_i = rng.integers(0, len(models), n)
    right_i = rng.integers(0, len(models), n)
    right_i = np.where(left_i == right_i, (right_i + 1) % len(models), right_i)
    style_a = np.clip(rng.normal(mean[left_i], scale), 0.0, None)
    style_b = np.clip(rng.normal(mean[right_i], scale), 0.0, None)
    diff = style_a - style_b
    diff[:, 0] /= 100.0
    theta_vec = np.array([theta[name] for name in models])
    logit = theta_vec[left_i] - theta_vec[right_i] + diff @ gamma_vec
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob)
    frame = pd.DataFrame(
        {
            "model_a": order[left_i],
            "model_b": order[right_i],
            "winner": np.where(y == 1, "model_a", "model_b"),
            "length_a": style_a[:, 0],
            "length_b": style_b[:, 0],
            "headers_a": style_a[:, 1],
            "headers_b": style_b[:, 1],
            "lists_a": style_a[:, 2],
            "lists_b": style_b[:, 2],
            "bold_a": style_a[:, 3],
            "bold_b": style_b[:, 3],
        }
    )
    return SimulatedBattles(frame=frame, strengths=theta, style_coef=gamma)


def _winner(value: object) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "other"
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "model_a": "model_a",
        "modela": "model_a",
        "model_b": "model_b",
        "modelb": "model_b",
        "tie": "tie",
        "both_bad": "both_bad",
        "bothbad": "both_bad",
    }
    return aliases.get(text, "other")
