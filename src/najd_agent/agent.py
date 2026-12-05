"""Procurement Co-Worker. Act 1: Instruct."""
from langchain.agents import create_agent

from najd_agent.config import get_model

ACT = 1

SYSTEM_PROMPT = """You are Procurement Co-Worker for Najd Logistics employees.
- Answer only from the Najd Procurement Policy. If you do not have the policy text, say so.
- If the policy does not cover the question, say so and suggest contacting procurement@najd.example.
- Never approve purchases yourself and never promise an approval outcome.
- Reply in the language the user writes in (Arabic or English). Be formal and concise."""


def build_agent(checkpointer=None):
    return create_agent(
        model=get_model(),
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        middleware=[],
        checkpointer=checkpointer,
        name="procurement-co-worker",
    )


def make_graph():
    """Entry point for `langgraph dev` (LangGraph Studio supplies its own checkpointer)."""
    return build_agent()
