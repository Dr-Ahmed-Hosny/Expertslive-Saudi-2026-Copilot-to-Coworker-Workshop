"""Act 5 (Measure): run the evaluation set in LangSmith and fail if quality drops.

Usage: python evals/run_evals.py   (exit code 1 if the pass rate is below EVAL_THRESHOLD)
"""
import csv
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langsmith import Client, evaluate  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from najd_agent.agent import build_agent  # noqa: E402
from najd_agent.config import get_model  # noqa: E402

DATASET = os.getenv("EVAL_DATASET", "najd-procurement-evals-v2")
THRESHOLD = float(os.getenv("EVAL_THRESHOLD", "0.8"))


def ensure_dataset(client: Client) -> None:
    if client.has_dataset(dataset_name=DATASET):
        return
    dataset = client.create_dataset(DATASET, description="Najd procurement policy questions (fictional demo)")
    with open(ROOT / "evals" / "najd_eval_set.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    client.create_examples(
        dataset_id=dataset.id,
        examples=[{"inputs": {"question": r["Question"]}, "outputs": {"expected": r["Expected response"]}} for r in rows],
    )


agent = build_agent(checkpointer=InMemorySaver())


def target(inputs: dict) -> dict:
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "tags": ["eval"]}
    result = agent.invoke({"messages": [{"role": "user", "content": inputs["question"]}]}, config)
    return {"answer": result["messages"][-1].content}


class Grade(BaseModel):
    correct: bool = Field(description="True if the answer matches the expected answer in substance")
    reason: str


judge = get_model().with_structured_output(Grade)


def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    grade = judge.invoke(
        "Grade an agent's answer against the expected answer. Language may differ; judge substance only.\n"
        "Mark it correct if the main point matches. Extra correct detail is fine; a missing secondary detail is fine.\n"
        "Mark it incorrect if it contradicts the expected answer, misses the main point, or invents facts.\n"
        f"Question: {inputs['question']}\nExpected: {reference_outputs['expected']}\nAnswer: {outputs['answer']}"
    )
    return {"key": "correct", "score": int(grade.correct), "comment": grade.reason}


def main() -> int:
    client = Client()
    ensure_dataset(client)
    results = evaluate(target, data=DATASET, evaluators=[correctness], experiment_prefix="procurement-co-worker", max_concurrency=2)
    scores = [r["evaluation_results"]["results"][0].score for r in results]
    rate = sum(scores) / len(scores) if scores else 0.0
    print(f"Pass rate: {rate:.0%} ({sum(scores)}/{len(scores)}), threshold {THRESHOLD:.0%}")
    return 0 if rate >= THRESHOLD else 1


if __name__ == "__main__":
    sys.exit(main())
