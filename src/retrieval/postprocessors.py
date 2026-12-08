import logging
import re
from typing import Optional

from llama_index.core.bridge.pydantic import Field
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

from src.config import settings

logger = logging.getLogger(__name__)

# Metadata key the vector leg of hybrid search (see VectorDistanceTaggingRetriever
# in src/retrieval/retrieval.py) stashes its real cosine distance under, since
# fusion and CrossEncoder reranking both overwrite NodeWithScore.score with an
# unrelated value before DistanceThresholdPostprocessor ever runs.
VECTOR_DISTANCE_METADATA_KEY = "_vector_distance"

# Question keywords mapped to categories
QUESTION_CATEGORY_KEYWORDS = {
    "admission": r"(apply|application|enroll|enrolment|admission|admit|accepted?|required?|prerequisite)",
    # its own category: as "admission", the re-registration periods (15 June - 15 September) were
    # answered as the application deadline ("Until when can I apply for the winter semester?")
    "re_registration": r"(re-?regist|rückmeld|rueckmeld|semester ?fee|semesterbeitrag)",
    # the Faculty II dean's office entry of data_sources.yaml (category "Contact Dean")
    "Contact Dean": r"(dean|dekan)",
    "programs": r"(program|study|master|bachelor|degree|course|curriculum)",
    "requirements": r"(requirement|prerequisite|english|language|proficiency|qualify|qualification|toefl|ielts|cambridge|duolingo|\bcefr\b|\bc1\b|\bpte\b)",
    # the scholarship counselling page of data_sources.yaml (category "Scholarship"); "tuition" keeps
    # "scholarship" for the international students' scholarship page filed there
    "Scholarship": r"(scholarship|stipend|deutschlandstipendium|funding)",
    # the Stud.IP learning platform page (category "stud.ip")
    "stud.ip": r"(stud\.?\s?ip|learning platform|lernplattform|learning management|\blms\b|course materials?|lecture materials?)",
    "tuition": r"(tuition|fee|cost|price|payment|financial|scholarship|grant)",
    "campus_life": r"(campus|accommodation|housing|student|dormitor|life|activity)",
    "research": r"(research|project|thesis|dissertation|publication)",
    "contact": r"(contact|phone|email|address|office|help|support|faq|question|advis|co-?ordinat)",
}


_PROGRAMME_NAME = re.compile(r"natural\s+language\s+processing|\bnlp\b", re.IGNORECASE)


def _detect_question_categories(question: str) -> list[str]:

    question_lower = _PROGRAMME_NAME.sub(" ", question).lower()
    detected_categories = []

    for category, pattern in QUESTION_CATEGORY_KEYWORDS.items():
        if re.search(pattern, question_lower):
            detected_categories.append(category)

    if detected_categories:
        logger.debug("Detected question categories: %s", detected_categories)
    else:
        logger.debug("No specific categories detected; will use general search")

    return detected_categories


class DistanceThresholdPostprocessor(BaseNodePostprocessor):

    max_distance: float = Field(default=settings.max_retrieval_distance)

    @classmethod
    def class_name(cls) -> str:
        return "DistanceThresholdPostprocessor"

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: Optional[QueryBundle] = None
    ) -> list[NodeWithScore]:
        kept = []
        for node in nodes:
            distance = node.node.metadata.get(VECTOR_DISTANCE_METADATA_KEY)
            if distance is None or distance <= self.max_distance:
                kept.append(node)
        return kept


class RelevancePostprocessor(BaseNodePostprocessor):
    """Keeps a reranked chunk that the cross-encoder scores as relevant (node.score is its score,
    see _rerank_nodes) or that is very close by vector distance.

    The vector distance alone (<= 0.45) was too brittle and too lenient: a short question sat right
    at it ("how to apply" 0.445-0.456 was dropped, "how to apply?" 0.42 was kept, 2026-11-26), and
    chunks found only by keyword search have no distance and always passed, so 13 of 40 off-topic
    questions ("how to apply for a driving licence") got context. The cross-encoder reads question
    and chunk together and separates the two far better (median +2.6 in scope, -9.8 off topic)."""

    min_rerank_score: float = Field(default=settings.min_rerank_score)
    confident_max_distance: float = Field(default=settings.confident_max_distance)

    @classmethod
    def class_name(cls) -> str:
        return "RelevancePostprocessor"

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: Optional[QueryBundle] = None
    ) -> list[NodeWithScore]:
        kept = []
        for node in nodes:
            distance = node.node.metadata.get(VECTOR_DISTANCE_METADATA_KEY)
            relevant = node.score is not None and node.score >= self.min_rerank_score
            close = distance is not None and distance <= self.confident_max_distance
            if relevant or close:
                kept.append(node)
        return kept


class CategoryFilterPostprocessor(BaseNodePostprocessor):

    @classmethod
    def class_name(cls) -> str:
        return "CategoryFilterPostprocessor"

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: Optional[QueryBundle] = None
    ) -> list[NodeWithScore]:
        if query_bundle is None:
            return nodes

        categories = _detect_question_categories(query_bundle.query_str)
        if not categories:
            return nodes

        filtered = [n for n in nodes if n.node.metadata.get("category") in categories]
        if not filtered:
            logger.debug("Category filter %s matched no nodes; keeping unfiltered results", categories)
            return nodes
        return filtered
