import numpy as np
import pandas as pd

from llm_judge_causal_eval.data import (
    battles_from_arena_frame,
    decisive,
    filter_rare_models,
    outcome_counts,
    sample_indices,
    style_balance,
)


def test_sample_indices_are_seeded_sorted_and_unique():
    first = sample_indices(1000, 50, seed=20251205)
    second = sample_indices(1000, 50, seed=20251205)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 50
    assert len(np.unique(first)) == 50
    assert list(first) == sorted(first)
    assert sample_indices(1000, 50, seed=1).tolist() != first.tolist()


def test_arena_rows_flatten_and_ties_stay_out_of_the_likelihood():
    frame = pd.DataFrame(
        [
            {
                "model_a": "alpha",
                "model_b": "beta",
                "winner": "model_a",
                "conv_metadata": {
                    "sum_assistant_a_tokens": 200,
                    "sum_assistant_b_tokens": 100,
                    "header_count_a": {"h1": 2},
                    "header_count_b": {"h1": 0},
                    "list_count_a": {"unordered": 1},
                    "list_count_b": {"unordered": 0},
                    "bold_count_a": {"**": 2},
                    "bold_count_b": {"**": 0},
                },
            },
            {
                "model_a": "alpha",
                "model_b": "beta",
                "winner": "tie",
                "conv_metadata": {},
            },
            {
                "model_a": "alpha",
                "model_b": "gamma",
                "winner": "both_bad",
                "conv_metadata": None,
            },
        ]
    )
    battles = battles_from_arena_frame(frame)
    assert battles.loc[0, "length_a"] == 200
    assert battles.loc[0, "headers_a"] == 2
    assert outcome_counts(battles) == {
        "n": 3,
        "model_a": 1,
        "model_b": 0,
        "tie": 1,
        "both_bad": 1,
        "other": 0,
    }
    kept = decisive(battles)
    assert len(kept) == 1
    assert int(kept.loc[0, "y"]) == 1


def test_rare_model_filter_repeats_until_stable():
    frame = pd.DataFrame(
        {
            "model_a": ["a", "a", "b", "rare"],
            "model_b": ["b", "b", "a", "a"],
            "y": [1, 0, 1, 1],
        }
    )
    kept, dropped = filter_rare_models(frame, min_appearances=3)
    assert dropped == ["rare"]
    assert set(kept["model_a"]).union(kept["model_b"]) == {"a", "b"}
    assert len(kept) == 3


def test_balance_reports_mean_difference_by_winner():
    frame = pd.DataFrame(
        {
            "length_a": [10.0, 1.0],
            "length_b": [0.0, 5.0],
            "headers_a": [0.0, 0.0],
            "headers_b": [0.0, 0.0],
            "lists_a": [0.0, 0.0],
            "lists_b": [0.0, 0.0],
            "bold_a": [0.0, 0.0],
            "bold_b": [0.0, 0.0],
            "y": [1, 0],
        }
    )
    rows = {row["covariate"]: row for row in style_balance(frame)}
    assert rows["length_tokens"]["mean_when_a_wins"] == 10.0
    assert rows["length_tokens"]["mean_when_b_wins"] == -4.0
