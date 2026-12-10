import logging
import re
import time
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from state import GraphState
from document_store import get_retriever
from knowledge_graph import query_graph_facts
from config import GEMINI_API_KEY, LLM_MODEL, MAX_RETRIES, RATE_LIMIT_DELAY
from prompts import (
    GENERATE_PROMPT,
    DOC_GRADER_PROMPT,
    HALLUCINATION_GRADER_PROMPT,
    ANSWER_GRADER_PROMPT,
    REWRITE_QUERY_PROMPT
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Lazily initialized LLM client
_llm = None


def _get_llm():
    """Lazily initializes and caches the Gemini LLM client."""
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(model=LLM_MODEL, google_api_key=GEMINI_API_KEY, temperature=0)
    return _llm

def retrieve(state: GraphState):
    """
    Retrieve documents
    """
    question = state["question"]
    logger.info(f"---RETRIEVE---")
    logger.info(f"Question: {question}")
    
    retriever = get_retriever()
    documents = retriever.invoke(question)
    graph_hits = query_graph_facts(question)

    logger.info(f"Retrieved {len(documents)} documents ({len(graph_hits)} graph hits).")

    return {"documents": documents, "graph_hits": graph_hits, "question": question}

def _parse_relevant_indices(response: str, total_docs: int):
    """Parses 1-based document indices from the batched relevance grader output."""
    cleaned = response.strip().upper()
    if "NONE" in cleaned:
        return []
    seen = set()
    indices = []
    for match in re.findall(r"\d+", cleaned):
        idx = int(match)
        if 1 <= idx <= total_docs and idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


def grade_documents(state: GraphState):
    """
    Determines whether the retrieved documents are relevant to the question
    using a single batched LLM call to minimize quota usage.
    """
    logger.info("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    documents = state["documents"]
    question = state["question"]

    if not documents:
        logger.info("GRADE: No documents found")
        return {"documents": [], "is_relevant": False}

    docs_str = "\n\n".join(
        f"Document [{idx + 1}] (Source: {doc.metadata.get('source', 'Unknown')}):\n{doc.page_content}"
        for idx, doc in enumerate(documents)
    )

    doc_grader = DOC_GRADER_PROMPT | _get_llm() | StrOutputParser()
    time.sleep(RATE_LIMIT_DELAY)
    response = doc_grader.invoke({"documents": docs_str, "question": question})
    indices = _parse_relevant_indices(response, len(documents))
    filtered_docs = [documents[i - 1] for i in indices]

    if filtered_docs:
        logger.info(f"GRADE: {len(filtered_docs)}/{len(documents)} documents are relevant.")
        return {"documents": filtered_docs, "is_relevant": True}

    logger.info("GRADE: No retrieved documents are relevant to the question.")
    return {"documents": [], "is_relevant": False}

def generate(state: GraphState):
    """
    Generate answer
    """
    logger.info("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    
    # Format documents with sources
    context_str = ""
    for idx, doc in enumerate(documents):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        start_index = doc.metadata.get("start_index", "N/A")
        # Format the context so the LLM can cite it
        context_str += f"Document [{idx+1}] (Source: {source}, Page: {page}, Chunk Start: {start_index}):\n{doc.page_content}\n\n"
        
    rag_chain = GENERATE_PROMPT | _get_llm() | StrOutputParser()

    time.sleep(RATE_LIMIT_DELAY) # Respect free tier rate limits
    generation = rag_chain.invoke({"context": context_str, "question": question})
    logger.info("Generated answer.")
    
    return {"documents": documents, "question": question, "generation": generation}

def _is_yes(score: str) -> bool:
    """Returns True when a binary grader LLM response indicates 'yes'."""
    return score.strip().lower().rstrip(".") == "yes"


def grade_answer(state: GraphState):
    """
    Determines whether the generation is grounded in the document and answers question.
    """
    logger.info("---GRADE ANSWER---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]
    
    # Format documents for hallucination grader
    docs_str = "\n".join([d.page_content for d in documents])
    
    # Check groundedness
    hallucination_chain = HALLUCINATION_GRADER_PROMPT | _get_llm() | StrOutputParser()
    time.sleep(RATE_LIMIT_DELAY)
    score = hallucination_chain.invoke({"documents": docs_str, "generation": generation})
    is_grounded = _is_yes(score)
    
    if is_grounded:
        logger.info("GRADE: Generation is grounded in documents.")
        # Check if answers question
        answer_chain = ANSWER_GRADER_PROMPT | _get_llm() | StrOutputParser()
        time.sleep(RATE_LIMIT_DELAY)
        score = answer_chain.invoke({"question": question, "generation": generation})
        answers_question = _is_yes(score)
        
        if answers_question:
            logger.info("GRADE: Generation answers the question.")
        else:
            logger.info("GRADE: Generation does not answer the question.")
            
        return {"is_grounded": is_grounded, "answers_question": answers_question}
    else:
        logger.info("GRADE: Generation is NOT grounded in documents (Hallucinated).")
        return {"is_grounded": is_grounded, "answers_question": False}

def rewrite_query(state: GraphState):
    """
    Transform the query to produce a better question.
    """
    logger.info("---REWRITE QUERY---")
    question = state["question"]
    retry_count = state.get("retry_count", 0)
    
    # Rewrite question
    rewrite_chain = REWRITE_QUERY_PROMPT | _get_llm() | StrOutputParser()
    time.sleep(RATE_LIMIT_DELAY)
    better_question = rewrite_chain.invoke({"question": question})
    
    logger.info(f"Old Question: {question}")
    logger.info(f"New Question: {better_question}")
    
    return {"question": better_question, "retry_count": retry_count + 1}

def fallback_response(state: GraphState):
    """
    Provides a fallback response when retries are exhausted.
    """
    logger.info("---FALLBACK RESPONSE---")
    generation = "I don't have enough information to answer this question based on the provided documents."
    return {"generation": generation}
