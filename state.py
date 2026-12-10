from typing import Any, List, TypedDict


class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: The user's question
        documents: Retrieved documents
        graph_hits: Matching knowledge graph relations
        generation: LLM generated answer
        retry_count: Number of times we've retried
        is_relevant: Whether documents were graded as relevant
        is_grounded: Whether generation was graded as grounded
        answers_question: Whether generation was graded as answering the question
    """
    question: str
    documents: List[Any]
    graph_hits: List[dict]
    generation: str
    retry_count: int
    is_relevant: bool
    is_grounded: bool
    answers_question: bool
