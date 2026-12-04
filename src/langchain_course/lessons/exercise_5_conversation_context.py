from langchain_core.messages import AIMessage, HumanMessage

from langchain_course.llm import create_llm


def main() -> None:
    """Maintain conversation context by passing Gemini's reply back as an AIMessage."""
    llm = create_llm()

    messages = [
        HumanMessage(content="Hi Gemini, my name is Ajay. Please greet me briefly."),
    ]

    first_response = llm.invoke(messages)
    print("First AI Response:")
    print(first_response.text)

    messages.append(AIMessage(content=first_response.text))
    messages.append(HumanMessage(content="What is my name?"))

    second_response = llm.invoke(messages)
    print("\nSecond AI Response:")
    print(second_response.text)


if __name__ == "__main__":
    main()
