from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
)

from langchain_course.config import get_settings


def main() -> None:

    settings = get_settings()

    # Initialize Gemini
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        temperature=0.7,
        google_api_key=settings.google_api_key.get_secret_value(),
    )

    # Define conversation messages
    messages = [
        SystemMessage(
            content="You are an experienced Python developer. "
                    "Explain concepts 3 to 4 points."
        ),

        HumanMessage(
            content="Explain inheritance in Python."
        )
    ]

    # Invoke Gemini
    response = llm.invoke(messages)

    # Display response
    print("\nAI Response:")
    print(response.content)


if __name__ == "__main__":
    main()