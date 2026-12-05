from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_course.config import get_settings


def main():

    settings = get_settings()

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        temperature=0.7,
        # top_p = 0.65,
        top_k = 3,
        max_output_tokens=20,
        google_api_key=settings.google_api_key.get_secret_value(),
    )

    response = llm.invoke(
        "Suggest five creative names for a software company. Just give 5 names"
    )

    print(response.usage_metadata)

    print(response.content)


if __name__ == "__main__":
    main()