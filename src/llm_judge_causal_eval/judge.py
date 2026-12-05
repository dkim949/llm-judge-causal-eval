"""Judge interface.

``MockJudge`` is the offline backend. It scores length and markdown and does
not use the network. ``RealAPIJudge`` is the seam for a later API and refuses
to run.
"""

from __future__ import annotations

from typing import Protocol

from llm_judge_causal_eval.style import counts_from_text


class Judge(Protocol):
    def vote(self, prompt: str, answer_a: str, answer_b: str) -> str:
        """Return ``A``, ``B``, or ``tie``."""


class MockJudge:
    """Deterministic offline judge. Weights are on the text counters."""

    def __init__(
        self,
        *,
        length_weight: float = 0.002,
        header_weight: float = 0.3,
        list_weight: float = 0.2,
        bold_weight: float = 0.15,
    ) -> None:
        self.length_weight = length_weight
        self.header_weight = header_weight
        self.list_weight = list_weight
        self.bold_weight = bold_weight

    def vote(self, prompt: str, answer_a: str, answer_b: str) -> str:
        del prompt  # the real backend will use it; this one does not
        score_a = self._score(answer_a)
        score_b = self._score(answer_b)
        if abs(score_a - score_b) < 1e-9:
            return "tie"
        return "A" if score_a > score_b else "B"

    def _score(self, answer: str) -> float:
        counts = counts_from_text(answer)
        return (
            self.length_weight * counts["length"]
            + self.header_weight * counts["headers"]
            + self.list_weight * counts["lists"]
            + self.bold_weight * counts["bold"]
        )


class RealAPIJudge:
    """Paid APIs are not wired.

    Constructing this class does not read a key or open a connection.
    """

    def vote(self, prompt: str, answer_a: str, answer_b: str) -> str:
        del prompt, answer_a, answer_b
        raise NotImplementedError(
            "Real judge APIs are not implemented. Use MockJudge. "
            "The prompt that a backend would send is prompts/pairwise_judge.v1.md."
        )
