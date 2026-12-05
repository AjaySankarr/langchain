from textwrap import dedent
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, ValidationError

from langchain_course.llm import create_llm

SAMPLE_MESSAGE = dedent("""\
    Transaction TXN-1001 for 5000 INR is pending
    because the bank has not confirmed the payment.""")


class TransactionAnalysis(BaseModel):
    """Validated schema for extracted transaction details."""

    transaction_id: str = Field(description="Unique transaction identifier")
    amount: float = Field(description="Transaction amount")
    currency: str = Field(description="Transaction currency")
    status: Literal["SUCCESS", "PENDING", "FAILED"] = Field(
        description="Current transaction status"
    )
    reason: str = Field(description="Explanation of the transaction status")


def print_transaction(analysis: TransactionAnalysis) -> None:
    """Display the type, model representation, and individual validated fields."""
    print(f"Type: {type(analysis)}")
    print(analysis)
    print("Transaction ID:", analysis.transaction_id)
    print("Amount:", analysis.amount)
    print("Currency:", analysis.currency)
    print("Status:", analysis.status)
    print("Reason:", analysis.reason)


def build_transaction_chain(llm: BaseChatModel) -> Runnable:
    """Build a prompt | llm | PydanticOutputParser chain for TransactionAnalysis."""
    parser = PydanticOutputParser(pydantic_object=TransactionAnalysis)

    prompt = PromptTemplate.from_template(
        dedent("""\
            Analyze the following transaction message.

            Message:
            {message}

            Extract the transaction information.
            {format_instructions}""")
    ).partial(format_instructions=parser.get_format_instructions())

    return prompt | llm | parser


def demo_pydantic_output_parser(llm: BaseChatModel) -> None:
    """Parse and validate Gemini output using PydanticOutputParser."""
    chain = build_transaction_chain(llm)
    response = chain.invoke({"message": SAMPLE_MESSAGE})

    print("=== 1. PydanticOutputParser ===")
    print_transaction(response)


def demo_with_structured_output(llm: BaseChatModel) -> None:
    """Return a TransactionAnalysis instance directly via with_structured_output()."""
    structured_llm = llm.with_structured_output(TransactionAnalysis)
    response = structured_llm.invoke(SAMPLE_MESSAGE)

    print("\n=== 2. llm.with_structured_output() ===")
    print_transaction(response)


def demo_error_handling(llm: BaseChatModel) -> None:
    """Handle parsing and Pydantic validation errors explicitly."""
    chain = build_transaction_chain(llm)

    print("\n=== 3. Handling Parsing and Validation Errors ===")
    try:
        response = chain.invoke({"message": "Some transaction information"})
        print_transaction(response)
    except (OutputParserException, ValidationError) as error:
        print("Unable to parse or validate the response:", error)
    except Exception as error:
        print("Unexpected error:", error)


def main() -> None:
    """Run PydanticOutputParser, structured output, and error-handling demonstrations."""
    llm = create_llm()
    demo_pydantic_output_parser(llm)
    demo_with_structured_output(llm)
    demo_error_handling(llm)


if __name__ == "__main__":
    main()
