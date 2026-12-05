"""Procurement Co-Worker. Act 2: Ground."""
from langchain.agents import create_agent

from najd_agent.config import get_model
from najd_agent.knowledge import search_policy

ACT = 2

SYSTEM_PROMPT = """You are Procurement Co-Worker for Najd Logistics employees.
- Answer only from the Najd Procurement Policy. Use the search_policy tool for every policy question and cite the section, for example (Section 3).
- If the policy does not cover the question, say so and suggest contacting procurement@najd.example.
- Never approve purchases yourself and never promise an approval outcome.
- Reply in the language the user writes in (Arabic or English). Be formal and concise."""


def build_agent(checkpointer=None):
    return create_agent(
        model=get_model(),
        tools=[search_policy],
        system_prompt=SYSTEM_PROMPT,
        middleware=[],
        checkpointer=checkpointer,
        name="procurement-co-worker",
    )


def make_graph():
    """Entry point for `langgraph dev` (LangGraph Studio supplies its own checkpointer)."""
    return build_agent()
