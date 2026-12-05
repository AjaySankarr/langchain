from textwrap import dedent

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from langchain_course.llm import create_llm


def demo_str_output_parser(llm: BaseChatModel) -> None:
    """Convert an AIMessage response directly into a plain Python string."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful Python tutor."),
        ("human", "Explain {topic} briefly."),
    ])
    parser = StrOutputParser()

    chain = prompt | llm | parser
    response = chain.invoke({"topic": "Python decorators"})

    print("=== 1. StrOutputParser ===")
    print(f"Type: {type(response)}")
    print(response)


def demo_json_output_parser(llm: BaseChatModel) -> None:
    """Parse structured transaction details from text into a Python dictionary."""
    parser = JsonOutputParser()

    prompt = PromptTemplate.from_template(
        dedent("""\
            Extract the transaction information from the following message.
            Include keys: transaction_id, amount, currency, status.

            Message:
            {message}

            Return the result as JSON.
            {format_instructions}""")
    ).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser
    response = chain.invoke({
        "message": dedent("""\
            My payment of 5000 INR is still pending.
            Transaction ID: TXN-1001."""),
    })

    print("\n=== 2. JsonOutputParser ===")
    print(f"Type: {type(response)}")
    print(response)
    print("Transaction ID:", response.get("transaction_id"))
    print("Status:", response.get("status"))


def main() -> None:
    """Run StrOutputParser and JsonOutputParser demonstrations."""
    llm = create_llm()
    demo_str_output_parser(llm)
    demo_json_output_parser(llm)


if __name__ == "__main__":
    main()
