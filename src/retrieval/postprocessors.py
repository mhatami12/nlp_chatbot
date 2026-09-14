"""Custom LlamaIndex NodePostprocessors for the retrieval pipeline
(src/retrieval/retrieval.py): category filtering and distance-threshold
cutoff, since LlamaIndex's default query engine doesn't replicate either.
"""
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
    "programs": r"(program|study|master|bachelor|degree|course|curriculum)",
    "requirements": r"(requirement|prerequisite|english|language|proficiency|qualify|qualification)",
    "tuition": r"(tuition|fee|cost|price|payment|financial|scholarship|grant)",
    "campus_life": r"(campus|accommodation|housing|student|dormitor|life|activity)",
    "research": r"(research|project|thesis|dissertation|publication)",
    "contact": r"(contact|phone|email|address|office|help|support|faq|question)",
}


def _detect_question_categories(question: str) -> list[str]:
    """Detects relevant categories from the question text.

    Returns a list of categories in order of relevance.
    """
    question_lower = question.lower()
    detected_categories = []

    for category, pattern in QUESTION_CATEGORY_KEYWORDS.items():
        if re.search(pattern, question_lower):
            detected_categories.append(category)

    if detected_categories:
        logger.info("Detected question categories: %s", detected_categories)
    else:
        logger.info("No specific categories detected; will use general search")

    return detected_categories


class DistanceThresholdPostprocessor(BaseNodePostprocessor):
    """Drops nodes whose real cosine distance exceeds max_distance - the same
    cutoff settings.max_retrieval_distance enforces, so a poor semantic match
    doesn't get forced into context just to fill out top-k.

    Reads the distance from node.metadata[VECTOR_DISTANCE_METADATA_KEY] rather
    than node.score. ChromaVectorStore encodes similarity as exp(-distance)
    (see llama_index/vector_stores/chroma/base.py: `similarity_score =
    math.exp(-distance)`), but by the time a node reaches this postprocessor
    it has typically been through QueryFusionRetriever (overwrites .score with
    a fused relative-score) and CrossEncoder reranking (overwrites .score
    again with a relevance score) - neither is a distance, so the original
    value has to have been captured off VectorIndexRetriever's raw output
    ahead of time and carried through in metadata (see
    VectorDistanceTaggingRetriever in src/retrieval/retrieval.py) rather than
    read from .score here. A node with no stashed distance - a keyword-only
    match that never appeared in the vector leg - has nothing to threshold
    against and is kept rather than dropped.
    """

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


class CategoryFilterPostprocessor(BaseNodePostprocessor):
    """Keeps only nodes whose metadata["category"] matches a category
    detected in the question, falling back to the unfiltered node set if
    that would eliminate everything.

    Architectural note: this filters *after* retrieval (narrowing what was
    already found) rather than as a `where` clause during the ANN query
    itself. A category-relevant chunk that didn't make the top-k*2
    vector/keyword candidates won't be rescued by this postprocessor the
    way a category-scoped ANN query could surface it directly.
    """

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
            logger.info("Category filter %s matched no nodes; keeping unfiltered results", categories)
            return nodes
        return filtered
