"""Bradley-Terry as an unpenalized logistic MLE.

A battle contributes one row. The design column for a model is +1 when that
model is A, -1 when it is B, and 0 otherwise. The reference model's column is
omitted, which fixes its strength at 0. Style covariates are A-minus-B
differences on the same row. There is no intercept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STYLE_COVARIATES = (
    "length_per_100_tokens",
    "headers",
    "lists",
    "bold",
)


@dataclass(frozen=True)
class LogisticFit:
    coef: np.ndarray
    se: np.ndarray
    n_iter: int
    converged: bool


@dataclass(frozen=True)
class BradleyTerryFit:
    feature_names: tuple[str, ...]
    coef: np.ndarray
    se: np.ndarray
    strengths: dict[str, float]
    strength_se: dict[str, float]
    style_coef: dict[str, float]
    style_se: dict[str, float]
    reference: str
    n: int
    converged: bool


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_iter: int = 40,
    tol: float = 1e-9,
) -> LogisticFit:
    """Newton fit of an unpenalized logistic regression, no intercept.

    Standard errors are Wald standard errors from the observed information.
    """
    design = np.asarray(X, dtype=np.float64)
    outcome = np.asarray(y, dtype=np.float64)
    if design.ndim != 2:
        raise ValueError("X must be 2-D")
    if outcome.shape != (design.shape[0],):
        raise ValueError("X and y have different lengths")
    if design.shape[1] == 0:
        raise ValueError("X has no columns")
    unexpected = set(np.unique(outcome)) - {0.0, 1.0}
    if unexpected:
        raise ValueError("y must be 0 or 1")

    beta = np.zeros(design.shape[1], dtype=np.float64)
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        eta = np.clip(design @ beta, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        weight = prob * (1.0 - prob)
        grad = design.T @ (outcome - prob)
        info = design.T @ (design * weight[:, None])
        try:
            delta = np.linalg.solve(info, grad)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("logistic design is singular") from exc

        loss = _neg_loglik(design, outcome, beta)
        step = 1.0
        accepted = beta
        while step >= 1e-8:
            candidate = beta + step * delta
            if _neg_loglik(design, outcome, candidate) <= loss + 1e-10:
                accepted = candidate
                break
            step *= 0.5
        move = accepted - beta
        beta = accepted
        if max(np.max(np.abs(grad)), np.max(np.abs(move))) < tol:
            converged = True
            break

    info = _information(design, beta)
    try:
        covariance = np.linalg.inv(info)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("logistic information matrix is singular") from exc
    se = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    return LogisticFit(coef=beta, se=se, n_iter=n_iter, converged=converged)


def build_design(
    model_a: np.ndarray,
    model_b: np.ndarray,
    style_diff: np.ndarray | None,
    model_names: list[str],
    reference: str,
    style_names: tuple[str, ...] = STYLE_COVARIATES,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return the logistic design and the name of each column."""
    left = np.asarray(model_a)
    right = np.asarray(model_b)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("model_a and model_b must be 1-D and the same length")
    if reference not in model_names:
        raise ValueError(f"reference {reference!r} is not a model name")
    # A row with the same model on both sides has model contrast 0.
    # Style differences on that row still enter the likelihood.

    free = [name for name in model_names if name != reference]
    columns = np.zeros((len(left), len(free)), dtype=np.float64)
    for index, name in enumerate(free):
        columns[:, index] += (left == name).astype(np.float64)
        columns[:, index] -= (right == name).astype(np.float64)
    names = list(free)

    if style_diff is None:
        if not free:
            raise ValueError("need at least two models")
        return columns, tuple(names)

    diffs = np.asarray(style_diff, dtype=np.float64)
    if diffs.ndim != 2 or diffs.shape[0] != len(left):
        raise ValueError("style_diff must have one row per battle")
    if diffs.shape[1] != len(style_names):
        raise ValueError("style_diff columns do not match style_names")
    design = np.concatenate([columns, diffs], axis=1)
    return design, tuple(names + list(style_names))


def fit_bradley_terry(
    model_a: np.ndarray,
    model_b: np.ndarray,
    y: np.ndarray,
    style_diff: np.ndarray | None = None,
    *,
    style_names: tuple[str, ...] = STYLE_COVARIATES,
    reference: str | None = None,
) -> BradleyTerryFit:
    """Fit plain or style-controlled Bradley-Terry on decisive battles."""
    left = np.asarray(model_a)
    right = np.asarray(model_b)
    names = sorted(set(left).union(set(right)))
    if len(names) < 2:
        raise ValueError("need at least two models")
    chosen = names[-1] if reference is None else reference
    design, feature_names = build_design(
        left, right, style_diff, names, chosen, style_names
    )
    fit = fit_logistic(design, np.asarray(y))
    n_style = 0 if style_diff is None else len(style_names)
    n_models = len(feature_names) - n_style

    strengths = {chosen: 0.0}
    strength_se = {chosen: 0.0}
    for name, coef, se in zip(
        feature_names[:n_models], fit.coef[:n_models], fit.se[:n_models], strict=True
    ):
        strengths[name] = float(coef)
        strength_se[name] = float(se)

    style_coef: dict[str, float] = {}
    style_se: dict[str, float] = {}
    if n_style:
        style_slice = slice(n_models, None)
        for name, coef, se in zip(
            feature_names[style_slice],
            fit.coef[style_slice],
            fit.se[style_slice],
            strict=True,
        ):
            style_coef[name] = float(coef)
            style_se[name] = float(se)

    return BradleyTerryFit(
        feature_names=feature_names,
        coef=fit.coef,
        se=fit.se,
        strengths=strengths,
        strength_se=strength_se,
        style_coef=style_coef,
        style_se=style_se,
        reference=chosen,
        n=int(len(left)),
        converged=fit.converged,
    )


def style_matrix(frame) -> np.ndarray:
    """A-minus-B style differences in regression units.

    Length is assistant tokens per 100. The other columns are count differences.
    """
    length = (frame["length_a"].to_numpy() - frame["length_b"].to_numpy()) / 100.0
    headers = frame["headers_a"].to_numpy() - frame["headers_b"].to_numpy()
    lists = frame["lists_a"].to_numpy() - frame["lists_b"].to_numpy()
    bold = frame["bold_a"].to_numpy() - frame["bold_b"].to_numpy()
    return np.column_stack([length, headers, lists, bold]).astype(np.float64)


def _neg_loglik(design: np.ndarray, outcome: np.ndarray, beta: np.ndarray) -> float:
    eta = np.clip(design @ beta, -30.0, 30.0)
    return float(np.sum(np.logaddexp(0.0, eta) - outcome * eta))


def _information(design: np.ndarray, beta: np.ndarray) -> np.ndarray:
    eta = np.clip(design @ beta, -30.0, 30.0)
    prob = 1.0 / (1.0 + np.exp(-eta))
    weight = np.maximum(prob * (1.0 - prob), 1e-15)
    return design.T @ (design * weight[:, None])
