from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_course.config import get_settings


def main() -> None:
    """Initialize Gemini via LangChain and invoke a sample prompt."""
    settings = get_settings()

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        temperature=settings.temperature,
        google_api_key=settings.google_api_key,
    )

    response = llm.invoke("HI , What is the time now")

    print(type(response))

    print(response.content)

    print(response.response_metadata)

    print(response.usage_metadata)
    
    print(response.text)


if __name__ == "__main__":
    main()
