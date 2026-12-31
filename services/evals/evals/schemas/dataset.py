"""Dataset schemas for evaluation questions and source-anchored evidence."""

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import re
from typing import Any


class QueryType(str, Enum):
    """Types of queries in evaluation datasets."""

    FACTOID = "factoid"  # Simple fact-based questions
    MULTI_HOP = "multi_hop"  # Requires reasoning across multiple sources
    SUMMARY = "summary"  # Long-form summary/report tasks
    UNANSWERABLE = "unanswerable"  # Questions that cannot be answered from context
    COMPARISON = "comparison"  # Compare/contrast questions
    PROCEDURAL = "procedural"  # How-to questions


class Difficulty(str, Enum):
    """Difficulty levels for evaluation questions."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class EvidenceLocator:
    """A stable ground-truth coordinate in the original source document."""

    document_hash: str
    source_format: str
    locator: dict[str, Any]
    normalized_text: str
    normalized_text_hash: str
    evidence_set_id: str | None = None

    def __post_init__(self) -> None:
        if not self.document_hash:
            raise ValueError("document_hash cannot be empty")
        if not self.source_format:
            raise ValueError("source_format cannot be empty")
        if not self.locator:
            raise ValueError("locator cannot be empty")
        normalized = re.sub(r"\s+", " ", self.normalized_text).strip()
        expected_hash = hashlib.sha256(normalized.encode()).hexdigest()
        if self.normalized_text_hash != expected_hash:
            raise ValueError("normalized_text_hash must match normalized_text")


@dataclass
class GoldPassage:
    """A gold (ground truth) passage that should be retrieved for a question.

    Attributes:
        doc_id: Unique identifier for the source document
        chunk_id: Unique identifier for the specific chunk within the document
        text: The actual text content of the passage
        relevance_score: Optional relevance score (1.0 = fully relevant)
    """

    doc_id: str
    chunk_id: str | None
    text: str
    relevance_score: float = 1.0

    def __post_init__(self):
        if not self.doc_id:
            raise ValueError("doc_id cannot be empty")


@dataclass
class EvalQuestion:
    """An evaluation question with expected answer and gold passages.

    Attributes:
        id: Unique identifier for this question
        question: The question text
        expected_answer: The ground truth answer (may be None for unanswerable)
        gold_passages: List of passages that contain the answer
        context_passages: Non-gold passages that accompany the question (distractors).
            Ingested alongside gold passages in END_TO_END tier and injected as
            context in GENERATION tier, but not counted as relevant by retrieval metrics.
        query_type: Type of query (factoid, multi_hop, etc.)
        difficulty: Difficulty level
        domain: Domain/category of the question (e.g., "legal", "technical")
        is_unanswerable: Whether this question is intentionally unanswerable
        metadata: Additional dataset-specific metadata
    """

    id: str
    question: str
    expected_answer: str | None
    # Atomic facts a complete answer must cover. These are derived once when the
    # dataset cache is built, never during an evaluation run.
    answer_nuggets: list[str] = field(default_factory=list)
    gold_passages: list[GoldPassage] = field(default_factory=list)
    evidence: list[EvidenceLocator] = field(default_factory=list)
    context_passages: list[GoldPassage] = field(default_factory=list)
    query_type: QueryType = QueryType.FACTOID
    difficulty: Difficulty = Difficulty.MEDIUM
    domain: str = "general"
    is_unanswerable: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id:
            raise ValueError("id cannot be empty")
        if not self.question:
            raise ValueError("question cannot be empty")
        if self.is_unanswerable and self.expected_answer:
            # Unanswerable questions shouldn't have expected answers
            pass  # Some datasets may include "unanswerable" as the answer


@dataclass
class EvalDataset:
    """A collection of evaluation questions from a specific source.

    Attributes:
        name: Dataset name (e.g., "ragbench", "squad_v2")
        version: Dataset version string
        questions: List of evaluation questions
        description: Human-readable description
        source_url: URL to the original dataset
        domains: List of domains covered by this dataset
        metadata: Additional dataset-level metadata
    """

    name: str
    version: str
    questions: list[EvalQuestion]
    description: str = ""
    source_url: str = ""
    domains: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.questions)

    def __iter__(self):
        return iter(self.questions)
