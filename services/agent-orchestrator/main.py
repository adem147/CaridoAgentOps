import json

from graph import build_graph


def main():
    """Run the graph with sample input and display state after every node."""
    graph = build_graph()
    initial_state = {
        "classification": "pathological",
        "confidence": 0.87,
        "question": "What clinical follow-up is recommended?",
        "llm_response": {
            "audio_assessment": "The audio model classified the recording as pathological.",
            "guideline_context": "Relevant ESC guideline excerpts were retrieved.",
            "recommendation": "Clinical review by a qualified professional is recommended.",
            "limitations": "This decision-support result is not a diagnosis.",
            "sources": [{"source": "HAL.pdf", "chunk_index": 0}],
        },
    }

    print("Initial state and LangGraph updates:")
    for step, state in enumerate(graph.stream(initial_state, stream_mode="values")):
        print(f"\n--- Step {step} ---")
        print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
