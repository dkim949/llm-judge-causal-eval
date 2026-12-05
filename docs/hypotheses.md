# Pre-registered hypotheses

Registered before the week-1 fit. Do not edit a predicted sign to match the sample.

## Estimator

On decisive battles, `y = 1` when model A wins and `y = 0` when model B wins. Ties and both-bad votes are dropped. They are not coded as half wins.

```text
logit P(y = 1) = θ_A − θ_B
    + γ_length  * (tokens_A − tokens_B) / 100
    + γ_headers * (headers_A − headers_B)
    + γ_lists   * (lists_A − lists_B)
    + γ_bold    * (bold_A − bold_B)
```

There is no intercept. The reference model is the last name in sorted order, and its θ is fixed at 0. Tokens, headers, lists, and bold are the sums already stored in Arena `conv_metadata`, not a second parse of the text. Header counts add h1 through h6. List counts add ordered and unordered. Bold counts add the `**` and `__` marker totals.

Models with fewer than 30 appearances in the estimation sample are dropped, along with any battle that includes them. Repeat until every remaining model has at least 30 appearances. The estimator is the unpenalized logistic MLE. If it does not converge, report that. Do not switch to a penalty after seeing the coefficients.

The report figure divides each style column by its own standard deviation and does not center it. A plotted coefficient is the change in log-odds per 1 SD of that A−B difference. Its sign matches the raw coefficient.

Sample: 5,000 rows, `numpy` Generator seed `20251205`, dataset revision `6322995ab34d7c2693e3f47dd13fa5caa0789a74`. Shards are concatenated in filename order, then rows are drawn without replacement.

Position and self-preference are part of the question and are not covariates in this fit.

## Observational predictions

These are associations after model indicators, not effects of a rewrite.

- H1. `γ_length > 0`.
- H2. `γ_headers > 0`, `γ_lists > 0`, and `γ_bold > 0`.
- H3. At least one style Wald interval excludes 0. If none does, say so. Do not change the estimator to make one exclude 0.
- H4. Report the Spearman correlation of model strengths before and after style control, and the largest absolute change in a pairwise strength gap. Movement is expected because models do not write with the same length and markdown. No numeric cutoff is pre-registered for this 5k subset.

## Week-2 interventions

The unit is one prompt and one baseline answer.

Two rewrites, each aimed at one factor:

- Length. Insert restatements of sentences already in the answer until length rises by about 30%. Add no new entities, numbers, citations, or markdown.
- Markdown. Add one header, one list, and bold markers on existing phrases. Do not add or delete words except the markup. Record the accidental length change.

The outcome is a pairwise vote between the original and the rewrite, with order randomized. `MockJudge` is the offline stand-in. A paid API is not part of the design and is not called.

For a same-model pair the observational prediction is `γ · δ`, with `δ` in the regression's units (length per 100 tokens, plus the three counts). The interventional target is the paired log-odds that the rewrite wins. Week 5 estimates the difference. The pre-registered null is that the two numbers are equal. No sign is predicted for the gap.

An accidental markdown change counts as "held fixed" only if it is smaller than 0.1 SD of that Arena difference, using the SD from the week-1 estimation sample. That threshold is not retuned after the votes.

## Week 6, PPI++

The target is a human win rate on a set of pairs. The labeled set is 200 to 500 human votes. The unlabeled set is judge votes on the remaining pairs. The estimator is PPI++ from `ppi_py` (MIT), power-tuned. The interval is for the human win rate. A judge-only interval may be shown beside it and is not claimed to cover the human rate.

## Week 7, gate

A judge win-rate gain is not a ship decision unless the PPI++ interval for the human contrast excludes zero and the week-5 length and markdown interventions move the judge by less than that human gain. This is a plan, not a result.
