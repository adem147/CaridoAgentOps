import os

import requests
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from schemas import ClinicalResponse
from state import CardioAgentState

VECTOR_DB_URL = os.getenv("VECTOR_DB_URL", "http://localhost:8000")


def audio_agent(state: CardioAgentState) -> dict:
    """Prepare the audio-engine result for the following agents.

    This is a placeholder for the future audio-engine HTTP call. For now,
    the classification and confidence are supplied when the graph is invoked.
    """
    classification = state.get("classification", "unknown")
    confidence = state.get("confidence")
    confidence_text = "unknown" if confidence is None else f"{confidence:.0%}"

    return {
        "audio_context": (
            f"Heart-sound classification: {classification}. "
            f"Model confidence: {confidence_text}."
        )
    }


def knowledge_rag_agent(state: CardioAgentState) -> dict:
    """Search Service 2 for guideline chunks relevant to the current case."""
    question = state.get("question", "").strip()

    if question:
        rag_query = question
    else:
        classification = state.get("classification", "unknown")
        rag_query = (
            "ESC clinical guidance after a "
            f"{classification} heart-sound screening result."
        )

    try:
        response = requests.post(
            f"{VECTOR_DB_URL}/search",
            json={"query": rag_query, "limit": 3},
            timeout=10,
        )
        response.raise_for_status()
        retrieved_chunks = response.json()["results"]
    except (requests.RequestException, KeyError, ValueError) as error:
        return {
            "rag_query": rag_query,
            "retrieved_chunks": [],
            "rag_error": str(error),
            "workflow_status": "rag_retrieval_failed",
        }

    return {
        "rag_query": rag_query,
        "retrieved_chunks": retrieved_chunks,
        "workflow_status": "rag_retrieval_complete",
    }


def reasoning_llm_agent(state: CardioAgentState) -> dict:
    """Mark the handoff point for the future local Ollama call."""
    return {"workflow_status": "ready_for_llm"}


def output_guardrail_agent(state: CardioAgentState) -> dict:
    """Validate the future LLM response before it leaves the workflow."""
    llm_response = state.get("llm_response")

    if llm_response is None:
        return {
            "guardrail_status": "pending",
            "workflow_status": "awaiting_llm_output",
        }

    try:
        validated_response = ClinicalResponse.model_validate(llm_response)
    except ValidationError as error:
        return {
            "guardrail_status": "failed",
            "validation_errors": error.errors(include_url=False),
            "workflow_status": "validation_failed",
        }

    return {
        "guardrail_status": "passed",
        "validated_response": validated_response.model_dump(),
        "workflow_status": "validated",
    }


def build_graph():
    """Build and compile the Audio -> RAG -> LLM -> Guardrail workflow."""
    workflow = StateGraph(CardioAgentState)

    workflow.add_node("audio_agent", audio_agent)
    workflow.add_node("knowledge_rag_agent", knowledge_rag_agent)
    workflow.add_node("reasoning_llm_agent", reasoning_llm_agent)
    workflow.add_node("output_guardrail_agent", output_guardrail_agent)

    workflow.add_edge(START, "audio_agent")
    workflow.add_edge("audio_agent", "knowledge_rag_agent")
    workflow.add_edge("knowledge_rag_agent", "reasoning_llm_agent")
    workflow.add_edge("reasoning_llm_agent", "output_guardrail_agent")
    workflow.add_edge("output_guardrail_agent", END)

    return workflow.compile()
