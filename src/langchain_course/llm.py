from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_course.config import get_settings


def create_llm() -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI client from settings."""
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        temperature=settings.temperature,
        google_api_key=settings.google_api_key,
    )
