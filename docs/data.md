# Data card

## Arena human preferences

- Source: [lmarena-ai/arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k).
- License: CC-BY-4.0. The rows are not committed, and the MIT license on this repo does not cover them.
- Revision: `6322995ab34d7c2693e3f47dd13fa5caa0789a74`.
- Population: 135,634 rows in seven parquet shards, concatenated in filename order (`train-00000` through `train-00006`).
- Sample: 5,000 rows drawn without replacement with `numpy` Generator seed `20251205`.
- Columns read: `model_a`, `model_b`, `winner`, `conv_metadata`. Conversation text was not loaded.
- Length is `sum_assistant_*_tokens`. Headers add h1–h6, lists add ordered and unordered, and bold adds the `**` and `__` marker counts, all as released.

## What enters the fit

| Winner | Rows |
| --- | ---: |
| model A | 1,800 |
| model B | 1,843 |
| tie | 772 |
| both bad | 585 |

Ties and both-bad votes are 1,357 rows (27%) and stay out of the likelihood. Four models had fewer than 30 appearances and were dropped, which removes 49 decisive battles: `gemini-2.0-flash-thinking-exp-01-21`, `gpt-4o-2024-11-20`, `gpt-4o-mini-2024-07-18`, `qwen3-235b-a22b-instruct-2507`. One decisive battle has the same model on both sides. Its model contrast is 0; its style difference stays in the fit. The estimation sample is 3,594 battles and 48 models. The reference strength, fixed at 0, is `qwq-32b`.

## Style differences

On the estimation sample the A−B means are close to zero (length +0.7 tokens, headers −0.12, lists +0.16, bold −0.18), which is what exchangeable side labels should look like. The winner's side is not exchangeable. When A wins, A is longer by about 280 tokens and has more headers (+0.59), lists (+3.2), and bold markers (+5.7). When B wins, those signs flip.

| Covariate | SD of A−B | Mean when A wins | Mean when B wins |
| --- | ---: | ---: | ---: |
| Length (tokens) | 1,635 | +280 | −272 |
| Headers | 7.7 | +0.59 | −0.82 |
| Lists | 30.8 | +3.21 | −2.82 |
| Bold markers | 42.0 | +5.66 | −5.88 |

Header differences are exactly zero in 40% of estimation battles, lists in 15%, bold in 13%. The header coefficient is identified from the battles where the counts differ. Length differences spread over thousands of tokens, so that term has common support. In the regression columns, lists correlate 0.56 with length and 0.65 with bold. The partial list coefficient can move away from the raw list gap, and in this sample it does.

![A−B style differences on the estimation sample](figures/style_diff_distributions.png)

Axes are clipped to the 1st–99th percentile. The table above uses every estimation battle.

## Also used later

[lmsys/mt_bench_human_judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) is CC-BY-4.0. It is not loaded in week 1. It is the planned source of human labels for the PPI++ weeks.

Downloads cache under `data/arena/` and are gitignored.
