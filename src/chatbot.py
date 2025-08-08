import os
from dotenv import load_dotenv
from typing import Annotated
from typing_extensions import TypedDict
import json
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from langchain_core.messages import ToolMessage
from langchain_tavily import TavilySearch
from IPython.display import Image, display

# Load environment variables
load_dotenv(override=True)

class State(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state: State):
    """Main chatbot function that processes messages."""
    llm = init_chat_model(
        f"""azure_openai:{os.getenv("AZURE_OPENAI_MODEL_NAME")}""",
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    )
    return {"messages": [llm.invoke(state["messages"])]}


def stream_graph_updates(graph, user_input: str):
    """Stream updates from the graph for a given user input."""
    for event in graph.stream({"messages": [{"role": "user", "content": user_input}]}):
        for value in event.values():
            print("Assistant:", value["messages"][-1].content)


def create_graph():
    """Create and compile the LangGraph workflow."""
    # Create graph builder
    graph_builder = StateGraph(State)
    
    # Add nodes
    graph_builder.add_node("chatbot", chatbot)
    
    # Add edges
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_edge("chatbot", END)
    
    # Compile and return graph
    return graph_builder.compile()

def main():
    """Main function to run the chatbot."""
    graph = create_graph()
    
    # Interactive chat loop
    while True:
        try:
            user_input = input("User: ")
            if user_input.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break
            stream_graph_updates(graph, user_input)
        except:
            # fallback if input() is not available
            user_input = "What do you know about LangGraph?"
            print("User: " + user_input)
            stream_graph_updates(graph, user_input)
            break


if __name__ == "__main__":
    main()