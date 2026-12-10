import logging
from langgraph.graph import END, StateGraph, START

from state import GraphState
from config import MAX_RETRIES
from nodes import (
    retrieve,
    grade_documents,
    generate,
    grade_answer,
    rewrite_query,
    fallback_response
)

logger = logging.getLogger(__name__)

def check_document_relevance(state: GraphState):
    """
    Determines whether to generate an answer, rewrite the query, or fall back.
    """
    logger.info("---ROUTING: CHECK DOCUMENT RELEVANCE---")
    if state.get("is_relevant", False):
        logger.info("ROUTE -> GENERATE")
        return "generate"

    retry_count = state.get("retry_count", 0)
    if retry_count < MAX_RETRIES:
        logger.info(f"ROUTE -> REWRITE QUERY (Attempt {retry_count + 1}/{MAX_RETRIES})")
        return "rewrite_query"

    logger.info("ROUTE -> FALLBACK (No relevant documents and retries exhausted)")
    return "fallback"

def check_answer(state: GraphState):
    """
    Determines whether the generation is grounded and answers the question.
    """
    logger.info("---ROUTING: CHECK ANSWER---")
    is_grounded = state.get("is_grounded", False)
    answers_question = state.get("answers_question", False)
    retry_count = state.get("retry_count", 0)
    
    if is_grounded and answers_question:
        logger.info("ROUTE -> END (Success)")
        return "end"
    
    if retry_count < MAX_RETRIES:
        logger.info(f"ROUTE -> REWRITE QUERY (Attempt {retry_count + 1}/{MAX_RETRIES})")
        return "rewrite_query"
    else:
        logger.info("ROUTE -> FALLBACK (Retries exhausted)")
        return "fallback"

def build_graph():
    """Builds and compiles the LangGraph workflow."""
    workflow = StateGraph(GraphState)

    # Define the nodes
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("grade_answer", grade_answer)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("fallback_response", fallback_response)

    # Build graph
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    
    workflow.add_conditional_edges(
        "grade_documents",
        check_document_relevance,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "fallback": "fallback_response"
        }
    )
    
    workflow.add_edge("generate", "grade_answer")
    
    workflow.add_conditional_edges(
        "grade_answer",
        check_answer,
        {
            "end": END,
            "rewrite_query": "rewrite_query",
            "fallback": "fallback_response"
        }
    )
    
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("fallback_response", END)
    
    # Compile
    app = workflow.compile()
    return app
