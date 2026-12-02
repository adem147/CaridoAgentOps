from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import uvicorn

from graph import build_graph


app = FastAPI(title="CardioAgent Orchestrator")
graph = build_graph()


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    question: str = Form(""),
):
    """Run one uploaded recording through Audio → RAG → LLM → Guardrail."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="An audio filename is required.")

    try:
        final_state = graph.invoke(
            {
                "audio_bytes": await file.read(),
                "audio_filename": file.filename,
                "question": question.strip(),
            }
        )
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"The analysis workflow could not be completed: {error}",
        ) from error

    if final_state.get("audio_error"):
        raise HTTPException(status_code=502, detail=final_state["audio_error"])

    return {
        "status": final_state.get("workflow_status", "completed"),
        "audio_result": final_state.get("audio_result"),
        "classification": final_state.get("classification"),
        "analysis": final_state.get("validated_response"),
        "rag_error": final_state.get("rag_error"),
        "llm_error": final_state.get("llm_error"),
        "guardrail_status": final_state.get("guardrail_status"),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
