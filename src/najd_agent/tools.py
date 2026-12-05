"""Act 3 (Act): raise a purchase request, with a human approval step above SAR 50,000."""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain.tools import tool
from langgraph.types import interrupt

from najd_agent.config import demo_user

REQUESTS_PATH = Path(__file__).resolve().parents[2] / "data" / "purchase_requests.json"
APPROVAL_THRESHOLD_SAR = 50_000
FORBIDDEN_WORDS = ("gift card", "gift", "personal")  # Policy section 6, as code


def _save(record: dict) -> None:
    rows = json.loads(REQUESTS_PATH.read_text()) if REQUESTS_PATH.exists() else []
    rows.append(record)
    REQUESTS_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False))


@tool
def create_purchase_request(item: str, amount_sar: float, justification: str) -> str:
    """Create a purchase request in the procurement system.
    Only call this after collecting the item, the total amount in SAR including VAT,
    and a business justification from the user."""
    if any(word in item.lower() for word in FORBIDDEN_WORDS):
        return "Blocked: this item is not allowed under policy section 6 (personal items, gifts and gift cards)."
    if amount_sar <= 0:
        return "Blocked: the amount must be a positive number in SAR."

    status = "Submitted for line manager approval"
    if amount_sar > APPROVAL_THRESHOLD_SAR:
        # Human in the loop: the run pauses here until a person decides.
        decision = interrupt(
            {
                "action": "CFO approval required (policy section 3)",
                "item": item,
                "amount_sar": amount_sar,
                "justification": justification,
                "requester": demo_user(),
                "options": ["approve", "reject"],
            }
        )
        if str(decision).strip().lower() != "approve":
            status = "Rejected by CFO"
        else:
            status = "Approved by CFO, 3 quotations required"

    record = {
        "id": f"PR-{uuid.uuid4().hex[:6].upper()}",
        "item": item,
        "amount_sar": amount_sar,
        "justification": justification,
        "requester": demo_user(),
        "status": status,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _save(record)
    return f"Request {record['id']} recorded. Status: {status}."
