import json

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import najd_agent.agent as agent_module
from najd_agent.knowledge import get_store, load_sections, search_policy
from najd_agent.tools import create_purchase_request
from tests.conftest import ScriptedModel


def test_policy_has_all_sections():
    titles = [d.metadata["section"] for d in load_sections()]
    assert len(titles) == 8
    assert titles[2].startswith("Section 3")


def test_search_policy_returns_cited_sections():
    get_store(DeterministicFakeEmbedding(size=64))
    out = search_policy.invoke({"query": "approval thresholds"})
    assert out.count("[") >= 3 and "Section" in out


def test_forbidden_item_is_blocked(isolated_requests):
    out = create_purchase_request.invoke({"item": "Gift cards for the team", "amount_sar": 500, "justification": "Thanks"})
    assert out.startswith("Blocked")
    assert not isolated_requests.exists()


def test_small_request_saved_without_approval(isolated_requests):
    out = create_purchase_request.invoke({"item": "3 laptops", "amount_sar": 18000, "justification": "New analysts"})
    assert "Submitted" in out
    assert json.loads(isolated_requests.read_text())[0]["amount_sar"] == 18000


def _agent_with(messages, monkeypatch):
    monkeypatch.setattr(agent_module, "get_model", lambda: ScriptedModel(messages=iter(messages)))
    return agent_module.build_agent(checkpointer=InMemorySaver())


def test_large_request_pauses_for_cfo_and_resumes(monkeypatch, isolated_requests):
    call = {"name": "create_purchase_request", "args": {"item": "Forklift", "amount_sar": 120000, "justification": "Replace broken unit"}, "id": "c1"}
    agent = _agent_with([AIMessage(content="", tool_calls=[call]), AIMessage(content="Request recorded.")], monkeypatch)
    cfg = {"configurable": {"thread_id": "t1"}}
    result = agent.invoke({"messages": [{"role": "user", "content": "Forklift, 120,000 SAR"}]}, cfg)
    assert result["__interrupt__"][0].value["amount_sar"] == 120000
    assert not isolated_requests.exists()  # nothing written before a human decides
    result = agent.invoke(Command(resume="approve"), cfg)
    assert "Approved by CFO" in json.loads(isolated_requests.read_text())[0]["status"]


def test_card_number_is_blocked_by_guardrail(monkeypatch):
    agent = _agent_with([AIMessage(content="ok")], monkeypatch)
    with pytest.raises(Exception):
        agent.invoke({"messages": [{"role": "user", "content": "Pay with card 4111 1111 1111 1111"}]}, {"configurable": {"thread_id": "t2"}})
