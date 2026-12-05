from textwrap import dedent

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)

from langchain_course.llm import create_llm


def demo_format_messages() -> None:
    """Format system and human messages using ChatPromptTemplate."""
    chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful Python tutor."),
        ("human", "Explain {topic} with a practical example."),
    ])

    messages = chat_prompt.format_messages(topic="Inheritance")
    print("=== 1. Formatted Messages ===")
    for message in messages:
        print(f"{message.type}: {message.content}")


def demo_prompt_chain(llm: BaseChatModel) -> None:
    """Connect a ChatPromptTemplate directly to the model with the pipe operator."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an experienced software developer."),
        ("human", "Explain {topic} with a practical example."),
    ])

    chain = prompt | llm
    response = chain.invoke({"topic": "Dependency Injection"})

    print("\n=== 2. Prompt | LLM Chain ===")
    print(response.text)


def demo_system_and_human_templates(llm: BaseChatModel) -> None:
    """Separate static system instructions from dynamic human inputs."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            dedent("""\
                You are a customer support assistant.
                Always respond politely.
                Never invent transaction information.
                If information is missing, ask the customer."""),
        ),
        (
            "human",
            dedent("""\
                Customer question: {question}
                Transaction ID: {transaction_id}"""),
        ),
    ])

    chain = prompt | llm
    response = chain.invoke({
        "question": "Why is my transaction pending?",
        "transaction_id": "TXN-1001",
    })

    print("\n=== 3. System and Human Message Templates ===")
    print(response.text)


def demo_few_shot_system_prompt(llm: BaseChatModel) -> None:
    """Provide classification examples directly inside the system message."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            dedent("""\
                You are a transaction status classifier.
                Follow these examples:
                Transaction: Payment completed successfully.
                Classification: SUCCESS
                Transaction: Payment is waiting for bank confirmation.
                Classification: PENDING
                Transaction: Payment was rejected by the bank.
                Classification: FAILED
                Return only the classification."""),
        ),
        ("human", "{transaction_description}"),
    ])

    chain = prompt | llm
    response = chain.invoke({
        "transaction_description": "The bank has not yet confirmed the payment.",
    })

    print("\n=== 4. Few-Shot Prompting (System Message) ===")
    print(response.text)


def demo_few_shot_chat_template(llm: BaseChatModel) -> None:
    """Manage few-shot examples separately via FewShotChatMessagePromptTemplate."""
    examples = [
        {"input": "Payment completed successfully", "output": "SUCCESS"},
        {"input": "Waiting for bank confirmation", "output": "PENDING"},
        {"input": "Payment rejected by bank", "output": "FAILED"},
    ]

    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "{input}"),
        ("ai", "{output}"),
    ])

    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples,
    )

    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify the transaction status. Return only the classification."),
        few_shot_prompt,
        ("human", "{transaction}"),
    ])

    chain = final_prompt | llm
    response = chain.invoke({
        "transaction": "The payment is awaiting bank confirmation.",
    })

    print("\n=== 5. FewShotChatMessagePromptTemplate ===")
    print(response.text)


def main() -> None:
    """Run all ChatPromptTemplate and few-shot prompting demonstrations."""
    demo_format_messages()

    llm = create_llm()
    demo_prompt_chain(llm)
    demo_system_and_human_templates(llm)
    demo_few_shot_system_prompt(llm)
    demo_few_shot_chat_template(llm)


if __name__ == "__main__":
    main()
