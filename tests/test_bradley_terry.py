import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from llm_judge_causal_eval.bradley_terry import (
    STYLE_COVARIATES,
    build_design,
    fit_bradley_terry,
    fit_logistic,
    style_matrix,
)
from llm_judge_causal_eval.data import decisive, simulate_battles


def _unpenalized() -> LogisticRegression:
    """Same design, no intercept, no penalty. Matches the hand-rolled MLE."""
    kwargs = dict(solver="lbfgs", fit_intercept=False, max_iter=500, tol=1e-12)
    try:
        model = LogisticRegression(C=np.inf, **kwargs)
    except ValueError:
        model = LogisticRegression(penalty=None, **kwargs)
    return model


def test_design_codes_model_contrast_and_style_diff():
    model_a = np.array(["a", "a", "c"])
    model_b = np.array(["b", "c", "b"])
    style = np.array(
        [
            [10.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 3.0],
        ]
    )
    design, names = build_design(model_a, model_b, style, ["a", "b", "c"], "c")
    assert names == ("a", "b", *STYLE_COVARIATES)
    np.testing.assert_allclose(
        design[:, :2],
        [[1.0, -1.0], [1.0, 0.0], [0.0, -1.0]],
    )
    np.testing.assert_allclose(design[:, 2:], style)


def test_logistic_matches_sklearn_and_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    n_rows, n_cols = 5000, 6
    design = rng.normal(size=(n_rows, n_cols))
    beta = np.array([0.4, -0.3, 0.5, 0.2, -0.6, 0.1])
    probability = 1.0 / (1.0 + np.exp(-(design @ beta)))
    outcome = rng.binomial(1, probability)
    fit = fit_logistic(design, outcome)
    reference = _unpenalized().fit(design, outcome)

    assert fit.converged
    np.testing.assert_allclose(fit.coef, reference.coef_.ravel(), atol=1e-4)
    np.testing.assert_allclose(fit.coef, beta, atol=0.12)
    assert fit.coef[2] - 1.96 * fit.se[2] > 0


def test_bradley_terry_matches_sklearn_on_the_same_design():
    simulated = simulate_battles(n=4000, seed=2)
    frame = decisive(simulated.frame)
    diffs = style_matrix(frame)
    fit = fit_bradley_terry(
        frame["model_a"], frame["model_b"], frame["y"].to_numpy(), diffs
    )
    names = sorted(set(frame["model_a"]).union(frame["model_b"]))
    design, _ = build_design(
        frame["model_a"], frame["model_b"], diffs, names, names[-1]
    )
    reference = _unpenalized().fit(design, frame["y"].to_numpy())

    assert fit.converged
    np.testing.assert_allclose(fit.coef, reference.coef_.ravel(), atol=1e-4)
    for name, truth in simulated.style_coef.items():
        assert fit.style_coef[name] > 0
        assert abs(fit.style_coef[name] - truth) < 0.15


def test_style_control_lowers_the_verbose_weak_model():
    simulated = simulate_battles(n=8000, seed=0)
    frame = decisive(simulated.frame)
    outcome = frame["y"].to_numpy()
    diffs = style_matrix(frame)
    plain = fit_bradley_terry(frame["model_a"], frame["model_b"], outcome)
    controlled = fit_bradley_terry(frame["model_a"], frame["model_b"], outcome, diffs)
    assert plain.converged and controlled.converged
    for name in STYLE_COVARIATES:
        assert controlled.style_coef[name] > 0

    def gap(fit):
        return fit.strengths["verbose_weak"] - fit.strengths["plain_strong"]

    assert gap(controlled) < gap(plain)


def test_same_model_on_both_sides_has_zero_model_contrast():
    model_a = np.array(["a"])
    model_b = np.array(["a"])
    style = np.array([[1.5, 0.0, 0.0, 2.0]])
    design, _ = build_design(model_a, model_b, style, ["a", "b"], "b")
    np.testing.assert_allclose(design, [[0.0, 1.5, 0.0, 0.0, 2.0]])


def test_style_matrix_scales_length_per_100_tokens():
    frame = pd.DataFrame(
        {
            "length_a": [250.0],
            "length_b": [50.0],
            "headers_a": [3.0],
            "headers_b": [1.0],
            "lists_a": [4.0],
            "lists_b": [1.0],
            "bold_a": [2.0],
            "bold_b": [2.0],
        }
    )
    np.testing.assert_allclose(style_matrix(frame), [[2.0, 2.0, 3.0, 0.0]])
