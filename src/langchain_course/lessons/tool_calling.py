from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from langchain_course.lessons.tools import (
    calculate_transaction_fee,
    get_customer_details,
    get_transaction_status,
    request_refund,
)
from langchain_course.llm import create_llm


def build_tool_registry(tools: list[BaseTool]) -> dict[str, BaseTool]:
    """Map each LangChain tool by its name for manual execution lookup."""
    return {tool.name: tool for tool in tools}


def execute_tool_calls(
    response: AIMessage,
    tools_by_name: dict[str, BaseTool],
) -> list[ToolMessage]:
    """Execute requested tool calls with argument validation and wrap results."""
    tool_messages: list[ToolMessage] = []

    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]
        selected_tool = tools_by_name.get(tool_name)

        if selected_tool is None:
            tool_result = f"Unknown tool: {tool_name}"
        else:
            try:
                tool_result = selected_tool.invoke(tool_call["args"])
            except (ValidationError, ValueError) as error:
                tool_result = f"Tool validation error for {tool_name}: {error}"

        print(f"Executed {tool_name}({tool_call['args']}) -> {tool_result}")
        tool_messages.append(
            ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"],
            )
        )

    return tool_messages


def demo_manual_tool_calling(
    model: BaseChatModel,
    tools: list[BaseTool],
    user_query: str,
) -> None:
    """Run one complete manual tool-calling round and print each step."""
    model_with_tools = model.bind_tools(tools)
    tools_by_name = build_tool_registry(tools)

    messages: list[BaseMessage] = [HumanMessage(content=user_query)]
    response = model_with_tools.invoke(messages)

    print(f"User Query: {user_query}")
    print("=== 1. bind_tools() & AIMessage.tool_calls ===")
    if not response.tool_calls:
        print("The model returned a normal response:")
        print(response.text)
        return

    print("The model requested a tool call:")
    print(response.tool_calls)

    print("\n=== 2. Manual Tool Execution & ToolMessage ===")
    messages.append(response)
    tool_messages = execute_tool_calls(response, tools_by_name)
    messages.extend(tool_messages)

    print("\n=== 3. Final Model Response ===")
    final_response = model_with_tools.invoke(messages)
    print(final_response.text)


def demo_multiple_tools(model: BaseChatModel) -> None:
    """Bind multiple tools and let the model select the right tool per query."""
    tools = [
        get_transaction_status,
        calculate_transaction_fee,
        get_customer_details,
        request_refund,
    ]
    sample_queries = [
        "Check TXN123 status",
        "Calculate fee for ₹5,000",
        "Get customer CUS101",
        "Submit a refund of 500 for TXN123 due to duplicate payment",
    ]

    print("\n=== 4. Registering Multiple Tools ===")
    for query in sample_queries:
        print()
        demo_manual_tool_calling(
            model=model,
            tools=tools,
            user_query=query,
        )


def main() -> None:
    """Demonstrate single-tool and multi-tool binding and manual execution."""
    model = create_llm()
    tools = [get_transaction_status]

    demo_manual_tool_calling(
        model=model,
        tools=tools,
        user_query="Check the status of transaction TXN123",
    )
    demo_multiple_tools(model)


if __name__ == "__main__":
    main()

