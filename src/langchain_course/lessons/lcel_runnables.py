from pprint import pprint
from textwrap import dedent

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)

from langchain_course.llm import create_llm

SAMPLE_COMPLAINT = dedent("""\
    I made a payment yesterday, but the amount was deducted
    and the merchant has not received it.""")


def build_complaint_analysis_chain(llm: BaseChatModel) -> RunnableParallel:
    """Build a parallel LCEL chain for sentiment, classification, and summary."""
    parser = StrOutputParser()

    sentiment_prompt = ChatPromptTemplate.from_template(
        "Identify the sentiment of this complaint: {complaint}. "
        "Return only the sentiment."
    )
    classification_prompt = ChatPromptTemplate.from_template(
        "Classify this complaint into PAYMENT, REFUND, ACCOUNT, or OTHER: "
        "{complaint}. Return only the category."
    )
    summary_prompt = ChatPromptTemplate.from_template(
        "Summarize this customer complaint in one sentence: {complaint}"
    )

    return RunnableParallel(
        sentiment=sentiment_prompt | llm | parser,
        classification=classification_prompt | llm | parser,
        summary=summary_prompt | llm | parser,
    )


def demo_runnable_sequence(llm: BaseChatModel) -> None:
    """Execute a prompt, model, and parser sequentially via RunnableSequence."""
    prompt = ChatPromptTemplate.from_template(
        "Analyze this transaction description concisely: {description}"
    )
    parser = StrOutputParser()

    chain = RunnableSequence(first=prompt, middle=[llm], last=parser)
    result = chain.invoke({
        "description": "Payment of 5000 INR is pending bank confirmation.",
    })

    print("=== 1. RunnableSequence ===")
    print(result)


def demo_runnable_parallel(llm: BaseChatModel) -> None:
    """Run independent complaint analyses concurrently with RunnableParallel."""
    parallel_chain = build_complaint_analysis_chain(llm)
    result = parallel_chain.invoke({"complaint": SAMPLE_COMPLAINT})

    print("\n=== 2. RunnableParallel ===")
    pprint(result)


def demo_runnable_passthrough(llm: BaseChatModel) -> None:
    """Pass input through unchanged and enrich dictionaries via assign()."""
    passthrough = RunnablePassthrough()
    basic_result = passthrough.invoke({
        "name": "Alex",
        "role": "Software Developer",
    })

    summary_prompt = ChatPromptTemplate.from_template(
        "Summarize this complaint in one sentence: {complaint}"
    )
    summary_chain = summary_prompt | llm | StrOutputParser()
    enrich_chain = RunnablePassthrough.assign(summary=summary_chain)

    enriched_result = enrich_chain.invoke({
        "complaint": "My payment was deducted but the merchant did not receive it.",
        "customer_id": "CUS-1001",
    })

    print("\n=== 3. RunnablePassthrough ===")
    print("Basic passthrough:", basic_result)
    print("Enriched with assign():")
    pprint(enriched_result)


def convert_to_uppercase(text: str) -> str:
    """Transform input text to uppercase."""
    return text.upper()


def validate_transaction(data: dict) -> dict:
    """Validate that transaction amount is positive before invoking an LLM."""
    amount = data["amount"]
    if amount <= 0:
        raise ValueError("Transaction amount must be greater than zero")
    return data


def demo_runnable_lambda(llm: BaseChatModel) -> None:
    """Wrap custom Python functions as Runnables with RunnableLambda."""
    uppercase_chain = RunnableLambda(convert_to_uppercase)
    uppercase_result = uppercase_chain.invoke("hello langchain")

    transaction_prompt = ChatPromptTemplate.from_template(
        "Provide a brief risk note for transaction {transaction_id} of amount {amount}."
    )
    validated_chain = (
        RunnableLambda(validate_transaction)
        | transaction_prompt
        | llm
        | StrOutputParser()
    )
    validated_result = validated_chain.invoke({
        "transaction_id": "TXN-1001",
        "amount": 5000,
    })

    print("\n=== 4. RunnableLambda ===")
    print("Uppercase:", uppercase_result)
    print("Validated transaction chain:", validated_result)


def refund_chain(data: dict) -> str:
    """Handle refund-related customer questions."""
    return "Processing refund-related query: " + data["question"]


def payment_chain(data: dict) -> str:
    """Handle payment-related customer questions."""
    return "Processing payment-related query: " + data["question"]


def general_chain(data: dict) -> str:
    """Handle general customer questions."""
    return "Processing general query: " + data["question"]


def demo_runnable_branch() -> None:
    """Route inputs conditionally across Runnables using RunnableBranch."""
    branch = RunnableBranch(
        (
            lambda x: "refund" in x["question"].lower(),
            RunnableLambda(refund_chain),
        ),
        (
            lambda x: "payment" in x["question"].lower(),
            RunnableLambda(payment_chain),
        ),
        RunnableLambda(general_chain),
    )

    result = branch.invoke({"question": "Where is my refund?"})

    print("\n=== 5. RunnableBranch ===")
    print(result)


def demo_combined_workflow(llm: BaseChatModel) -> None:
    """Combine RunnablePassthrough.assign() with RunnableParallel."""
    analysis_chain = build_complaint_analysis_chain(llm)
    final_chain = RunnablePassthrough.assign(analysis=analysis_chain)

    result = final_chain.invoke({
        "customer_id": "CUS-1001",
        "complaint": (
            "My payment of 5000 INR was deducted yesterday, "
            "but the merchant has not received it."
        ),
    })

    print("\n=== 6. Combined LCEL Workflow ===")
    pprint(result)


def main() -> None:
    """Run all LCEL Runnable demonstrations."""
    llm = create_llm()
    # demo_runnable_sequence(llm)
    # demo_runnable_parallel(llm)
    # demo_runnable_passthrough(llm)
    # demo_runnable_lambda(llm)
    # demo_runnable_branch()
    # demo_combined_workflow(llm)


if __name__ == "__main__":
    main()
