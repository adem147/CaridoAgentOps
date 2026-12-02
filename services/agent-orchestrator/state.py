from typing import TypedDict


class CardioAgentState(TypedDict, total=False):
    """Information passed from one LangGraph node to the next."""

    audio_bytes: bytes
    audio_filename: str
    audio_result: dict
    audio_error: str
    classification: str
    confidence: float
    question: str
    audio_context: str
    rag_query: str
    retrieved_chunks: list[dict]
    rag_error: str
    llm_response: dict
    llm_error: str
    validated_response: dict
    guardrail_status: str
    validation_errors: list[dict]
    workflow_status: str
