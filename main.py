from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

llm = init_chat_model(
    "openai:gpt-4o-mini"
)


class MessageClassifier(BaseModel):
    message_type: Literal["emotional", "logical"] = Field(
        ...,
        description="Classify if the user's message requires either emotional(therapist) or logical response.",
    )


class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_type: str | None


def classify_message(state: State):
    last_message = state["messages"][-1]["content"]
    classifier_llm = llm.with_structured_output(MessageClassifier)

    result = classifier_llm.invoke([
        {
            "role": "system",
            "content": """Classify the user's message into one of two categories:
            - 'emotional': if the message requires an empathetic or emotional response.
            - 'logical': if the message requires a factual or logical response.
            """
        },
        {"role": "user", "content": last_message.content}
    ])
    return {"message_type": result.message_type}


def router(state: State):
    message_type = state.get["message_type", "logical"]
    if message_type == "emotional":
        return {"next": "therapist"}

    return {"next": "logical"}


def therapist_agent(state: State):
    last_message = state["messages"][-1]

    messages = [
        {
            "role": "system",
            "content": """You are a compassionate therapist. 
                          Provide empathetic and supportive responses to the user's emotional messages.
                          Avoid giving logical solutions unless explicitly asked.
                       """,
        },
        {
            "role": "user",
            "content": last_message.content,
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{
        "role": "assistant",
        "content": reply.content
    }]}


def logical_agent(state: State):
    last_message = state["messages"][-1]

    messages = [
        {
            "role": "system",
            "content": """  You are a logical and factual assistant.
                            Provide clear, concise, and fact-based responses to the user's logical queries.
                            Avoid emotional or empathetic language.
                       """,
        },
        {
            "role": "user",
            "content": last_message.content,
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{
        "role": "assistant",
        "content": reply.content
    }]}


graph_builder = StateGraph(State)

graph_builder.add_node("classifier", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist", therapist_agent)
graph_builder.add_node("logical", logical_agent)

graph_builder.add_edge(START, "classifier")
graph_builder.add_edge("classifier", "router")

graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {"therapist": "therapist", "logical": "logical"}
)

graph_builder.add_edge("therapist", END)
graph_builder.add_edge("logical", END)

graph = graph_builder.compile()


def run_chatbot():
    state = {"messages": [], "message_type": None}

    while True:
        user_input = input("Message: ")
        if user_input == "exit":
            print("Bye!")
            break

        state["messages"]= state.get("messages", []) + [
            {
                "role": "User", "content": user_input
            }
        ]

        state = graph.invoke(state)

        if state.get("mmessages") and len(state["messages"]) > 0:
            last_message = state["messages"][-1]
            print(f"Assistant: {last_message['content']}")


if __name__ == "__main__":
    run_chatbot()