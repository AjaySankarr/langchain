from langchain_course.llm import create_llm


def main() -> None:
    """Execute five Python questions in a batch using llm.batch()."""
    llm = create_llm()

    questions = [
        "What is the difference between a list and a tuple in Python? Answer in 2 sentences.",
        "How do Python list comprehensions work? Give a short example.",
        "What is a Python decorator in simple terms?",
        "Explain the difference between '==' and 'is' in Python.",
        "What does the 'with' statement do when working with files in Python?",
    ]

    responses = llm.batch(questions)

    for index, (question, response) in enumerate(zip(questions, responses), start=1):
        print(f"\n--- Question {index}: {question} ---")
        print(response.text)


if __name__ == "__main__":
    main()
