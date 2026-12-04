from langchain_course.llm import create_llm


def main() -> None:
    """Stream a Gemini response incrementally using llm.stream()."""
    llm = create_llm()

    prompt = "Explain how Python generators work with a concise example."
    print(f"Prompt: {prompt}\n\nStreaming response:\n")

    for chunk in llm.stream(prompt):
        if chunk.text:
            print(chunk.text, end="", flush=True)

    print()


if __name__ == "__main__":
    main()
