from llm_judge_causal_eval.report import run


def test_synthetic_report_is_labeled_and_writes_figures(tmp_path):
    summary = run(synthetic=True, out_dir=tmp_path)
    assert summary["source"] == "synthetic"
    assert summary["dataset"] is None
    assert (tmp_path / "style_coefficients.png").is_file()
    assert (tmp_path / "style_diff_distributions.png").is_file()
    assert summary["style_coef_per_sd"]["length_per_100_tokens"] > 0
    assert summary["converged"]["style"] is True
