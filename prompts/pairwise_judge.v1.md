# Pairwise judge v1

Nothing in this repo sends this prompt. `RealAPIJudge.vote` raises. `MockJudge` does not read it.

Compare two answers to the same question. Prefer the answer that is more correct and more useful. Ignore length and markdown. Reply with one token: A, B, or tie.

Question:
{prompt}

A:
{answer_a}

B:
{answer_b}
