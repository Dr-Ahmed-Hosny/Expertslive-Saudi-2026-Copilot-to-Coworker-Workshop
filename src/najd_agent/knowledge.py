"""Act 2 (Ground): the agent may only know what is in the approved policy."""
from pathlib import Path

from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "policy.md"


def load_sections(path: Path = POLICY_PATH) -> list[Document]:
    """Split the policy into one document per section, keeping the section title for citations."""
    docs, title, lines = [], None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if title:
                docs.append(Document(page_content="\n".join(lines).strip(), metadata={"section": title}))
            title, lines = line[3:].strip(), []
        elif title:
            lines.append(line)
    if title:
        docs.append(Document(page_content="\n".join(lines).strip(), metadata={"section": title}))
    return docs


_STORE: InMemoryVectorStore | None = None


def get_store(embeddings=None) -> InMemoryVectorStore:
    """Build the policy index once. Tests pass fake embeddings; the demo uses the configured model."""
    global _STORE
    if _STORE is None or embeddings is not None:
        if embeddings is None:
            from najd_agent.config import get_embeddings

            embeddings = get_embeddings()
        _STORE = InMemoryVectorStore(embeddings)
        _STORE.add_documents(load_sections())
    return _STORE


@tool
def search_policy(query: str) -> str:
    """Search the Najd Procurement Policy. Use it for every policy question.
    Returns matching policy sections with their section titles for citation."""
    hits = get_store().similarity_search(query, k=4)  # k=3 missed Section 5 in the first eval run
    return "\n\n".join(f"[{d.metadata['section']}]\n{d.page_content}" for d in hits)
