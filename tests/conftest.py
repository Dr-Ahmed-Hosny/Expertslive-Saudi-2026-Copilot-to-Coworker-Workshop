import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel


class ScriptedModel(GenericFakeChatModel):
    """A fake chat model that replays scripted messages (including tool calls)."""

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture(autouse=True)
def isolated_requests(tmp_path, monkeypatch):
    import najd_agent.tools as tools

    monkeypatch.setattr(tools, "REQUESTS_PATH", tmp_path / "purchase_requests.json")
    return tools.REQUESTS_PATH
