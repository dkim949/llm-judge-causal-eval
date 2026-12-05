from llm_judge_causal_eval.style import counts_from_metadata, counts_from_text


def test_text_counts_headers_lists_and_bold_markers():
    text = "# Title\n\n**bold** and __also__\n\n- one\n- two\n\n1. three\n"
    counts = counts_from_text(text)
    assert counts["headers"] == 1
    assert counts["lists"] == 3
    assert counts["bold"] == 4
    assert counts["length"] == len(text)


def test_metadata_sums_released_style_fields():
    metadata = {
        "sum_assistant_a_tokens": 120,
        "sum_assistant_b_tokens": 80,
        "header_count_a": {"h1": 1, "h2": 2, "h3": 0, "h4": 0, "h5": 0, "h6": 0},
        "header_count_b": {"h1": 0, "h2": 1, "h3": 0, "h4": 0, "h5": 0, "h6": 0},
        "list_count_a": {"ordered": 1, "unordered": 2},
        "list_count_b": {"ordered": 0, "unordered": 1},
        "bold_count_a": {"**": 4, "__": 2},
        "bold_count_b": {"**": 1, "__": 0},
    }
    assert counts_from_metadata(metadata, "a") == {
        "length": 120.0,
        "headers": 3.0,
        "lists": 3.0,
        "bold": 6.0,
    }
    assert counts_from_metadata(metadata, "b")["length"] == 80.0
    assert counts_from_metadata(None, "a") == {
        "length": 0.0,
        "headers": 0.0,
        "lists": 0.0,
        "bold": 0.0,
    }
