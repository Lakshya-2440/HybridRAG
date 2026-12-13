from __future__ import annotations

import pytest
from langchain_core.documents import Document


@pytest.mark.asyncio
async def test_local_dataset_generation_and_eval_runner(tmp_path, monkeypatch):
    import evaluation.dataset_generator as dg
    import evaluation.eval_runner as er
    from config import settings

    monkeypatch.setattr(settings, "use_remote_models", False)
    golden_file = tmp_path / "golden.json"
    monkeypatch.setattr(dg, "GOLDEN_PATH", golden_file)

    docs = [
        Document(
            page_content=(
                "Edge Gateway Model XR-402 handles TLS 1.3 termination at 45,000 requests per second. "
                "Backup Power Unit BPU-99 provides 48 minutes of runtime at full rack load."
            ),
            metadata={"source": "handbook.pdf", "page": 1, "doc_id": "d1"},
        )
    ]

    dataset = await dg.generate_golden_dataset(docs)
    assert dataset["num_questions"] >= 2
    assert golden_file.exists()

    async def fake_rag(question: str) -> dict:
        return {
            "answer": (
                "Edge Gateway Model XR-402 handles TLS 1.3 termination at 45,000 requests per second. "
                "[Source: handbook.pdf, Page: 1, Chunk: 0]"
            ),
            "chunks_used": [{"text": docs[0].page_content, "metadata": docs[0].metadata}],
            "has_sufficient_context": True,
        }

    eval_result = await er.run_evaluation(fake_rag)
    assert eval_result["num_questions"] == dataset["num_questions"]
    assert eval_result["faithfulness"] >= 0.8
    assert eval_result["answer_relevancy"] > 0.0


@pytest.mark.asyncio
async def test_live_single_response_scores_grounding_and_refusal(monkeypatch):
    import evaluation.eval_runner as er
    from config import settings

    monkeypatch.setattr(settings, "use_remote_models", False)

    grounded = await er.evaluate_single_response(
        "What is XR-402 rate limit?",
        "XR-402 handles 45,000 requests per second. [Source: handbook.pdf, Page: 1, Chunk: 0]",
        ["Edge Gateway Model XR-402 handles TLS 1.3 termination and rate-limiting at 45,000 requests per second."],
    )
    assert grounded["faithfulness"] >= 0.8
    assert grounded["answer_relevancy"] > 0.4
    assert grounded["mode"] == "local_empirical"

    refusal = await er.evaluate_single_response(
        "What is the penguin population in Antarctica?",
        "INSUFFICIENT_CONTEXT: The provided documents do not contain enough information to answer this question.",
        ["Edge Gateway Model XR-402 handles 45,000 requests per second."],
    )
    assert refusal["faithfulness"] == 1.0
    assert refusal["answer_relevancy"] == 0.0
