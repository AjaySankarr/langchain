from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_course.llm import create_llm


def main() -> None:
    """Demonstrate injecting dynamic conversation history via MessagesPlaceholder."""
    llm = create_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful programming assistant."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    chat_history = [
        HumanMessage(content="What is Node.js?"),
        AIMessage(content="Node.js is a JavaScript runtime."),
        HumanMessage(content="What is Express.js?"),
        AIMessage(content="Express.js is a web framework for Node.js."),
    ]

    chain = prompt | llm
    response = chain.invoke({
        "chat_history": chat_history,
        "question": "How are they related?",
    })

    print(response.text)


if __name__ == "__main__":
    main()
