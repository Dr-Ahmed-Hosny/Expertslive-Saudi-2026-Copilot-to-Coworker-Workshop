"""Act 4 (Govern): guardrails that every agent in the platform inherits."""
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    PIIMiddleware,
    ToolCallLimitMiddleware,
)


def guardrail_middleware() -> list:
    return [
        # Never let card numbers reach the model or the trace.
        PIIMiddleware("credit_card", strategy="block", apply_to_input=True),
        # Mask email addresses in model input (they still reach the tool from config, not the prompt).
        PIIMiddleware("email", strategy="mask", apply_to_input=True),
        # One purchase request per turn: stops loops and order splitting.
        ToolCallLimitMiddleware(tool_name="create_purchase_request", run_limit=1),
        # Cost guardrail: cap model calls per turn.
        ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
    ]
