from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path

from langchain_core.documents import Document

try:
    from config import settings
except ImportError:  # pragma: no cover
    from ..config import settings

logger = logging.getLogger(__name__)
GOLDEN_PATH = Path(__file__).parent / "golden_dataset.json"
TARGET_SIZE = 50


def get_ragas_llm():
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper

    return LangchainLLMWrapper(ChatOpenAI(
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        model=settings.llm_model,
        default_headers={
            "HTTP-Referer": "https://rag-system.app",
            "X-Title": "RAG System",
        }
    ))


def get_ragas_embeddings():
    from langchain_openai import OpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        openai_api_key=settings.openrouter_api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        model=settings.embedding_model,
    ))


def build_langchain_docs_from_vector_store() -> list[Document]:
    try:
        from retrieval.vector_store import vector_store
    except ImportError:  # pragma: no cover
        from ..retrieval.vector_store import vector_store

    all_chunks = vector_store.get_all_chunks()
    return [
        Document(page_content=c["text"], metadata=c["metadata"])
        for c in all_chunks
    ]


STOPWORDS_QA = {
    "the", "and", "for", "with", "that", "this", "from", "into", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "all", "any", "use", "using",
    "each", "only", "when", "where", "which", "who", "what", "how", "more", "than",
}


def _extract_topic_phrase(sentence: str) -> str:
    codes = re.findall(r"\b[A-Z0-9]{2,}(?:[-_][A-Z0-9]+)+\b", sentence)
    if codes:
        return codes[0]
    words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9.-]*", sentence) if len(w) > 3 and w.lower() not in STOPWORDS_QA]
    if len(words) >= 3:
        return " ".join(words[:3])
    return " ".join(words) if words else "key requirements"


def _generate_local_qa_pairs(langchain_docs: list[Document], target_size: int = TARGET_SIZE) -> dict:
    questions: list[dict] = []
    seen_sentences: set[str] = set()

    for doc in langchain_docs:
        for raw_line in doc.page_content.splitlines():
            line = raw_line.strip(" -•\t|")
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                clean = sentence.strip()
                if len(clean) < 28 or len(clean) > 320 or clean.lower() in seen_sentences:
                    continue
                seen_sentences.add(clean.lower())
                topic = _extract_topic_phrase(clean)
                questions.append(
                    {
                        "id": f"q{len(questions) + 1:03d}",
                        "question": f"What are the specifications or details for {topic}?",
                        "answer": clean,
                        "context": doc.page_content[:500],
                        "verified": True,
                        "source": "local_synthetic",
                    }
                )
                if len(questions) >= target_size:
                    break
            if len(questions) >= target_size:
                break
        if len(questions) >= target_size:
            break

    return {
        "version": "1.0",
        "description": "Synthesized golden evaluation dataset from indexed documents",
        "num_questions": len(questions),
        "questions": questions,
    }


async def generate_golden_dataset(langchain_docs: list) -> dict:
    """
    Takes a list of LangChain Document objects (from already-ingested chunks).
    Generates synthetic QA pairs using RAGAS TestsetGenerator in remote mode,
    or deterministic extractive QA synthesis in local mode / Ragas fallback.
    Saves to golden_dataset.json and returns the dataset dict.
    """
    if not langchain_docs:
        logger.warning("No documents available in vector store to generate golden dataset")
        dataset = _empty_dataset()
        _save_dataset(dataset)
        return dataset

    if not settings.use_remote_models:
        dataset = _generate_local_qa_pairs(langchain_docs, TARGET_SIZE)
        _save_dataset(dataset)
        logger.info("Local golden dataset generated: %s QA pairs saved to %s", dataset["num_questions"], GOLDEN_PATH)
        return dataset

    if len(langchain_docs) < 5:
        logger.warning("Fewer than 5 chunks for Ragas TestsetGenerator; falling back to local synthesis")
        dataset = _generate_local_qa_pairs(langchain_docs, TARGET_SIZE)
        _save_dataset(dataset)
        return dataset

    try:
        try:
            from ragas.testset import TestsetGenerator
        except ImportError:  # pragma: no cover - ragas version compatibility
            from ragas.testset.synthesizers.generate import TestsetGenerator

        generator = TestsetGenerator(
            llm=get_ragas_llm(),
            embedding_model=get_ragas_embeddings(),
        )

        testset = await asyncio.to_thread(
            generator.generate_with_langchain_docs,
            langchain_docs,
            testset_size=TARGET_SIZE,
        )
        df = testset.to_pandas()
        questions = []
        for i, row in df.iterrows():
            questions.append({
                "id": f"q{str(i+1).zfill(3)}",
                "question": str(row.get("user_input", row.get("question", ""))),
                "answer": str(row.get("reference", row.get("ground_truth", ""))),
                "context": str(row.get("reference_contexts", "")),
                "verified": True,
                "source": "auto_generated_ragas",
            })

        dataset = {
            "version": "1.0",
            "description": "Auto-generated golden dataset via RAGAS TestsetGenerator",
            "num_questions": len(questions),
            "questions": questions,
        }

        _save_dataset(dataset)
        logger.info(f"Golden dataset generated: {len(questions)} QA pairs saved to {GOLDEN_PATH}")
        return dataset

    except Exception as e:
        logger.warning(f"Ragas dataset generation fallback to local synthesis: {e}")
        dataset = _generate_local_qa_pairs(langchain_docs, TARGET_SIZE)
        _save_dataset(dataset)
        return dataset


async def generate_golden_dataset_from_store() -> dict:
    return await generate_golden_dataset(build_langchain_docs_from_vector_store())


def generate_golden_dataset_sync(langchain_docs: list) -> dict:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(generate_golden_dataset(langchain_docs))
    return loop.create_task(generate_golden_dataset(langchain_docs))  # type: ignore[return-value]


def _save_dataset(dataset: dict) -> None:
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GOLDEN_PATH, "w") as f:
        json.dump(dataset, f, indent=2)


def _empty_dataset() -> dict:
    return {"version": "1.0", "description": "Empty", "num_questions": 0, "questions": []}


def load_golden_dataset() -> dict:
    if GOLDEN_PATH.exists():
        with open(GOLDEN_PATH) as f:
            return json.load(f)
    return _empty_dataset()
