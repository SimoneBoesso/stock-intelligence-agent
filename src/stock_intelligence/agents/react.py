"""A ReAct agent as a LangGraph sub-graph: think, call tools, repeat, then answer in a fixed schema.

    think ──(tool calls, budget left)──► tools ──► think
      └────(no tool call, or budget spent)──► respond ──► END

Written with LangGraph's building blocks rather than a prebuilt agent, to control two things:
a budget of tool calls (an agent that keeps searching costs time and tokens) and a final answer
that must follow a pydantic schema (strict JSON), separate from the tool loop.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

FINAL = ("Now write your final answer in the required format. Use only what the tools returned; "
         "copy quotes exactly from the passages or pages you cite.")


class ReactState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls: Annotated[int, operator.add]
    result: BaseModel | None


MAX_ANSWER_ATTEMPTS = 2
MAX_THINK_ATTEMPTS = 3  # the model sometimes writes a tool call that is not valid JSON
MALFORMED_CALL = ("Your last tool call was rejected: its arguments were not valid JSON. Call the tool again with "
                  "plain JSON arguments, e.g. {\"query\": \"...\"}, or answer without a tool.")


def transcript(messages: list[AnyMessage]) -> str:
    """The searches and what they returned, as plain text.

    The final answer is asked without the tool-call messages: with them in the context, gpt-oss
    sometimes calls a tool again instead of answering, and the API refuses the reply.
    """
    parts, calls = [], {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"]] = f"{call['name']}({', '.join(f'{k}={v!r}' for k, v in call['args'].items())})"
        elif isinstance(message, ToolMessage):
            parts.append(f"### {calls.get(message.tool_call_id, message.name)}\n{message.content}")
    return "\n\n".join(parts) or "(no search was made)"


def build_react_agent(llm, tools: list, system: str, output: type[BaseModel], max_tool_calls: int):
    """Compiled sub-graph. Invoke with {"messages": [HumanMessage(task)], "tool_calls": 0}; read "result"."""
    thinker = llm.bind_tools(tools)
    retry_thinker = thinker.bind(temperature=0.6) if hasattr(thinker, "bind") else thinker
    answerer = llm.with_structured_output(output, method="json_schema", strict=True)
    tool_node = ToolNode(tools)

    def think(state: ReactState) -> dict:
        messages = [SystemMessage(system), *state["messages"]]
        for attempt in range(MAX_THINK_ATTEMPTS):
            try:
                model = thinker if attempt == 0 else retry_thinker
                return {"messages": [model.invoke(messages)]}
            except Exception as e:  # Groq refuses a tool call whose arguments are not valid JSON
                if "tool_use_failed" not in str(e) or attempt == MAX_THINK_ATTEMPTS - 1:
                    raise
                # at temperature 0 the same request gives the same broken call: say what went wrong
                messages = [*messages[:1], *state["messages"], HumanMessage(MALFORMED_CALL)]
        raise AssertionError("unreachable")

    def act(state: ReactState) -> dict:
        update = tool_node.invoke(state)
        return {**update, "tool_calls": len(state["messages"][-1].tool_calls)}

    def route(state: ReactState) -> str:
        last = state["messages"][-1]
        wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        return "tools" if wants_tools and state["tool_calls"] < max_tool_calls else "respond"

    def respond(state: ReactState) -> dict:
        task, found = state["messages"][0].content, transcript(state["messages"])
        prompt = f"{task}\n\nWhat your searches returned:\n\n{found}\n\n{FINAL}"
        messages = [SystemMessage(system), HumanMessage(prompt)]
        for attempt in range(MAX_ANSWER_ATTEMPTS):
            try:
                return {"result": answerer.invoke(messages)}
            except Exception:  # an invalid or truncated JSON: ask once more
                if attempt == MAX_ANSWER_ATTEMPTS - 1:
                    raise

    graph = StateGraph(ReactState)
    graph.add_node("think", think)
    graph.add_node("tools", act)
    graph.add_node("respond", respond)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", route, {"tools": "tools", "respond": "respond"})
    graph.add_edge("tools", "think")
    graph.add_edge("respond", END)
    return graph.compile()


def usage(messages: list[AnyMessage]) -> dict:
    """Tokens spent by the AI messages of a run (the final structured answer is not a message here)."""
    total = {"input_tokens": 0, "output_tokens": 0}
    for message in messages:
        meta = getattr(message, "usage_metadata", None) or {}
        for key in total:
            total[key] += meta.get(key, 0)
    return total
