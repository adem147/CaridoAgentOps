from pydantic import BaseModel, ConfigDict, Field


class SourceCitation(BaseModel):
    """A traceable RAG source used in the final response."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)


class ClinicalResponse(BaseModel):
    """Required safe output shape for the future ReasoningLLM-Agent."""

    model_config = ConfigDict(extra="forbid")

    audio_assessment: str = Field(min_length=1)
    guideline_context: str = Field(min_length=1)
    recommendation: str = Field(min_length=1)
    limitations: str = Field(min_length=1)
    sources: list[SourceCitation] = Field(min_length=1)
