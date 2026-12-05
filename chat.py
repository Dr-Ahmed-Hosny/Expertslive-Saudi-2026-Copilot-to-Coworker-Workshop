"""Terminal chat for the live demo: python chat.py"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from najd_agent.agent import ACT, build_agent  # noqa: E402
from najd_agent.config import demo_user, provider  # noqa: E402

GREEN, GOLD, DIM, END = "\033[32m", "\033[33m", "\033[2m", "\033[0m"


def main() -> None:
    agent = build_agent(checkpointer=InMemorySaver())
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "metadata": {"user": demo_user(), "event": "experts-live-saudi-2026", "act": ACT},
        "tags": ["experts-live", f"act-{ACT}"],
    }
    print(f"{GREEN}Procurement Co-Worker{END} {DIM}(act {ACT}, provider: {provider()}, user: {demo_user()}){END}")
    print(f"{DIM}Type 'exit' to quit.{END}\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
            while result.get("__interrupt__"):
                request = result["__interrupt__"][0].value
                print(f"\n{GOLD}== {request['action']} =={END}")
                for key in ("item", "amount_sar", "justification", "requester"):
                    print(f"  {key}: {request[key]}")
                decision = input(f"{GOLD}CFO decision (approve / reject): {END}").strip()
                result = agent.invoke(Command(resume=decision), config)
            print(f"\n{GREEN}Agent:{END} {result['messages'][-1].content}\n")
        except Exception as exc:  # guardrails raise on blocked input
            print(f"\n{GOLD}Blocked by guardrail:{END} {exc}\n")


if __name__ == "__main__":
    main()
