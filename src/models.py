"""Data exchanged between the stages, as specified by the subject.

A dataset (RagDataset) goes into search_dataset, which writes
StudentSearchResults; evaluate compares those against an answered
dataset.
"""

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A character span [first, last) of a corpus file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question, with no reference answer."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference answer and the sources holding it."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset file: data/datasets/*/dataset_*.json.

    An entry with sources and answer validates as AnsweredQuestion, one
    without as UnansweredQuestion. Extra fields ("difficulty") are
    ignored.
    """

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources retrieved for one question, best first."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results with the answer generated from them."""

    answer: str


class StudentSearchResults(BaseModel):
    """What search_dataset writes: one entry per dataset question."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """What answer_dataset writes: search results with answers."""

    search_results: list[MinimalAnswer]
    k: int
