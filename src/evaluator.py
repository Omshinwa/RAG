"""Recall@k of search results against a ground-truth dataset.

For one question, recall@k is the share of its reference sources found
in the top k retrieved ones. A reference source is found when a
retrieved source is in the same file and their character spans have an
IoU of at least MIN_IOU:

    IoU = |A ∩ B| / |A ∪ B|

The score is the mean over the dataset's questions that have sources.
This mirrors the moulinette, which gives the official score.
"""

from collections.abc import Iterable
from typing import NamedTuple

from src.models import (AnsweredQuestion, MinimalSource, RagDataset,
                        StudentSearchResults)

# The moulinette's overlap bar.
MIN_IOU = 0.05


class Evaluation(NamedTuple):
    """Result of evaluate()."""

    recalls: dict[int, float]  # k -> mean recall@k
    evaluated: int  # questions with reference sources
    missing: int  # of those, how many have no search result


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Intersection over union of two spans, 0 across different files."""
    if a.file_path != b.file_path:
        return 0.0
    inter = (min(a.last_character_index, b.last_character_index)
             - max(a.first_character_index, b.first_character_index))
    if inter <= 0:
        return 0.0
    union = (a.last_character_index - a.first_character_index
             + b.last_character_index - b.first_character_index - inter)
    return inter / union


def question_recall(expected: list[MinimalSource],
                    retrieved: list[MinimalSource], k: int) -> float:
    """Share of expected sources matched by one of the first k retrieved.

    expected must not be empty.
    """
    top = retrieved[:k]
    found = sum(any(iou(source, r) >= MIN_IOU for r in top)
                for source in expected)
    return found / len(expected)


def evaluate(dataset: RagDataset, results: StudentSearchResults,
             ks: Iterable[int]) -> Evaluation:
    """Mean recall@k over the dataset's questions, for each k in ks.

    A question with no search result scores 0. Questions without
    reference sources are skipped.
    """
    retrieved = {r.question_id: r.retrieved_sources
                 for r in results.search_results}
    questions = [q for q in dataset.rag_questions
                 if isinstance(q, AnsweredQuestion) and q.sources]
    missing = sum(q.question_id not in retrieved for q in questions)
    recalls: dict[int, float] = {}
    for k in ks:
        total = sum(question_recall(q.sources,
                                    retrieved.get(q.question_id, []), k)
                    for q in questions)
        recalls[k] = total / len(questions) if questions else 0.0
    return Evaluation(recalls, len(questions), missing)
