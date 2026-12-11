from typing import Any, Dict

from graph.state import GraphState
from ingestion import retriever


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("---RETRIEVE---")
    question = state["question"]

    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}

state = {
    "question": "What is LangGraph?",
    "generation": "",
    "web_search": True,
    "documents": [
        "LangGraph is a framework for building stateful agents.",
        "LangGraph supports cyclic workflows."
    ]
}

retrieve(state)
