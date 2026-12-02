import os
import json

import requests
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from schemas import ClinicalResponse
from state import CardioAgentState

VECTOR_DB_URL = os.getenv("VECTOR_DB_URL", "http://localhost:8000")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "http://localhost:8001")
# Keep the local CPU-served model prompt small enough for a responsive API call.
MAX_EVIDENCE_CHARS = 700


def audio_agent(state: CardioAgentState) -> dict:
    """Send the uploaded recording to Service 3 and normalize its result."""
    audio_bytes = state.get("audio_bytes")
    audio_filename = state.get("audio_filename", "recording.wav")
    if not audio_bytes:
        return {
            "audio_error": "No audio recording was provided.",
            "workflow_status": "audio_analysis_failed",
        }

    try:
        response = requests.post(
            f"{AUDIO_ENGINE_URL}/predict",
            files={"file": (audio_filename, audio_bytes, "audio/wav")},
            timeout=60,
        )
        response.raise_for_status()
        audio_result = response.json()
        prediction = int(audio_result["prediction"])
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        return {
            "audio_error": str(error),
            "workflow_status": "audio_analysis_failed",
        }

    classification = {0: "normal", 1: "pathological"}.get(prediction, "unknown")
    return {
        "audio_result": audio_result,
        "classification": classification,
        "audio_context": (
            f"Heart-sound classification: {classification}. "
            "The deployed audio model does not provide a confidence score."
        ),
        "workflow_status": "audio_analysis_complete",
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
    """Ask the local Ollama model for a schema-constrained RAG response."""
    retrieved_chunks = state.get("retrieved_chunks", [])

    if not retrieved_chunks:
        return {
            "llm_error": "No guideline evidence was retrieved; skipping LLM generation.",
            "workflow_status": "llm_skipped_no_evidence",
        }

    evidence = [
        {
            "source": chunk.get("source"),
            "chunk_index": chunk.get("chunk_index"),
            "text": chunk.get("text", "")[:MAX_EVIDENCE_CHARS],
        }
        for chunk in retrieved_chunks
    ]
    case_context = {
        "audio_context": state.get("audio_context"),
        "question": state.get("question"),
        "guideline_evidence": evidence,
    }
    system_prompt = (
        "You are a clinical decision-support assistant. Use only the supplied "
        "guideline evidence. Do not diagnose, do not invent sources, and state "
        "limitations clearly. Be concise: use one or two sentences per text "
        "field. Return JSON that matches the requested schema."
    )

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "stream": False,
                "format": ClinicalResponse.model_json_schema(),
                "options": {"temperature": 0.2, "num_predict": 256},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(case_context)},
                ],
            },
            timeout=120,
        )
        response.raise_for_status()
        llm_response = json.loads(response.json()["message"]["content"])
    except (requests.RequestException, KeyError, ValueError) as error:
        return {
            "llm_error": str(error),
            "workflow_status": "llm_generation_failed",
        }

    return {
        "llm_response": llm_response,
        "workflow_status": "llm_generation_complete",
    }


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
