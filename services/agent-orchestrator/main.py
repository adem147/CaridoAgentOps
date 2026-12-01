import json

from graph import build_graph


def main():
    """Run the graph with sample input and display state after every node."""
    graph = build_graph()
    initial_state = {
        "classification": "pathological",
        "confidence": 0.87,
        "question": "What clinical follow-up is recommended?",
    }

    print("Initial state and LangGraph updates:")
    for step, state in enumerate(graph.stream(initial_state, stream_mode="values")):
        print(f"\n--- Step {step} ---")
        print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
