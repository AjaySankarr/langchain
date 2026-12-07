from pprint import pprint

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError

TRANSACTIONS = {
    "TXN123": "SUCCESS",
    "TXN456": "PENDING",
    "TXN789": "FAILED",
}

CUSTOMERS = {
    "CUS101": {"name": "John", "status": "ACTIVE"},
    "CUS102": {"name": "David", "status": "INACTIVE"},
}


@tool
def get_transaction_status(transaction_id: str) -> str:
    """
    Get the current status of a transaction.

    Args:
        transaction_id: Unique transaction identifier.
    """
    return TRANSACTIONS.get(transaction_id, "TRANSACTION_NOT_FOUND")


@tool
def calculate_transaction_fee(amount: float) -> float:
    """Calculate a transaction fee using a 2 percent fee rate."""
    if amount < 0:
        raise ValueError("Transaction amount cannot be negative.")
    return round(amount * 0.02, 2)


@tool
def get_customer_details(customer_id: str) -> dict:
    """Retrieve customer details using a customer ID."""
    return CUSTOMERS.get(customer_id, {"error": "Customer not found"})


class RefundRequest(BaseModel):
    """Validated input schema for refund requests."""

    transaction_id: str = Field(
        description="Unique transaction ID",
    )
    amount: float = Field(
        gt=0,
        description="Refund amount must be greater than zero",
    )
    reason: str = Field(
        min_length=5,
        description="Reason for the refund",
    )


@tool(args_schema=RefundRequest)
def request_refund(
    transaction_id: str,
    amount: float,
    reason: str,
) -> str:
    """Submit a refund request for a transaction."""
    return (
        f"Refund request submitted for {transaction_id}. "
        f"Amount: {amount}. Reason: {reason}"
    )


def demo_plain_function() -> None:
    """Demonstrate calling a normal Python function directly."""

    def get_transaction_status_fn(transaction_id: str) -> str:
        transactions = {
            "TXN123": "SUCCESS",
            "TXN456": "PENDING",
            "TXN789": "FAILED",
        }
        return transactions.get(transaction_id, "TRANSACTION_NOT_FOUND")

    result = get_transaction_status_fn("TXN123")

    print("=== 1. Normal Python Function ===")
    print(result)


def demo_tool_creation() -> None:
    """Demonstrate invoking a function converted into a LangChain tool via @tool."""
    result = get_transaction_status.invoke({"transaction_id": "TXN123"})

    print("\n=== 2. Creating Tools Using @tool ===")
    print("Tool type:", type(get_transaction_status))
    print("Invocation result:", result)


def demo_tool_metadata() -> None:
    """Inspect a LangChain tool's name, description, args, and JSON schema."""
    print("\n=== 3. Understanding Tool Metadata ===")
    print("Name:", get_transaction_status.name)
    print("Description:", get_transaction_status.description)
    print("Args:", get_transaction_status.args)
    print("Args JSON Schema:")
    pprint(get_transaction_status.args_schema.model_json_schema())


def demo_pydantic_validation() -> None:
    """Demonstrate Pydantic schema constraints on tool arguments via args_schema."""
    print("\n=== 4. Pydantic Tool Input Validation ===")
    print("RefundRequest JSON Schema:")
    pprint(request_refund.args_schema.model_json_schema())

    valid_result = request_refund.invoke({
        "transaction_id": "TXN123",
        "amount": 500,
        "reason": "Duplicate charge",
    })
    print("Valid invocation:", valid_result)

    try:
        request_refund.invoke({
            "transaction_id": "TXN123",
            "amount": -500,
            "reason": "Duplicate charge",
        })
    except ValidationError as error:
        print("Validation failed for negative amount:", error)


def main() -> None:
    """Run all LangChain tool creation and metadata demonstrations."""
    demo_plain_function()
    demo_tool_creation()
    demo_tool_metadata()
    demo_pydantic_validation()


if __name__ == "__main__":
    main()

