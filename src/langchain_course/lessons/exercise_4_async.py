import asyncio

from langchain_course.llm import create_llm


async def run_async_questions() -> None:
    """Execute three questions concurrently using asyncio.gather() and llm.ainvoke()."""
    llm = create_llm()

    questions = [
        "What is asyncio in Python? Answer in 2 sentences.",
        "What is the difference between concurrency and parallelism?",
        "When should you use async/await in Python?",
    ]

    responses = await asyncio.gather(*(llm.ainvoke(question) for question in questions))

    for index, (question, response) in enumerate(zip(questions, responses), start=1):
        print(f"\n--- Question {index}: {question} ---")
        print(response.text)


def main() -> None:
    """Entry point for the async execution exercise."""
    asyncio.run(run_async_questions())


if __name__ == "__main__":
    main()
