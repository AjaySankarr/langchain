from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_course.llm import create_llm


def demo_in_memory_history() -> None:
    """Demonstrate storing and reading messages with InMemoryChatMessageHistory."""
    chat_history = InMemoryChatMessageHistory()
    chat_history.add_user_message("My transaction ID is TXN123.")
    chat_history.add_ai_message("How can I help you with this transaction?")

    print("=== 1. InMemoryChatMessageHistory ===")
    for message in chat_history.messages:
        print(f"{message.type}: {message.content}")


def build_conversation_chain() -> RunnableWithMessageHistory:
    """Create a session-aware LCEL conversation chain."""
    model = create_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful fintech customer support assistant. "
            "Use the conversation history to understand the user's questions.",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])

    chain = prompt | model
    store: dict[str, InMemoryChatMessageHistory] = {}

    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )


def chat(
    conversation_chain: RunnableWithMessageHistory,
    message: str,
    session_id: str,
) -> str:
    """Send a message for a given session ID and return the assistant reply."""
    response = conversation_chain.invoke(
        {"input": message},
        config={"configurable": {"session_id": session_id}},
    )
    return response.text


def main() -> None:
    """Demonstrate isolated multi-session chat history with RunnableWithMessageHistory."""
    demo_in_memory_history()

    conversation_chain = build_conversation_chain()

    print("\n=== 2. RunnableWithMessageHistory (customer_101) ===")
    print("User (customer_101): My transaction ID is TXN123.")
    print(
        "AI:",
        chat(conversation_chain, "My transaction ID is TXN123.", "customer_101"),
    )

    print("\nUser (customer_101): Can you check its status?")
    print(
        "AI:",
        chat(conversation_chain, "Can you check its status?", "customer_101"),
    )

    print("\n=== 3. Isolated Session (customer_202) ===")
    print("User (customer_202): Can you check its status?")
    print(
        "AI:",
        chat(conversation_chain, "Can you check its status?", "customer_202"),
    )


if __name__ == "__main__":
    main()
