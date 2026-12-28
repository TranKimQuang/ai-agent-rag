import json

import httpx
import numpy as np
import pymupdf
import pytest

from app.agent.service import DocumentQuestionAgent
from app.ontology.service import OntologyService
from app.rag.retriever import InMemoryHybridRetriever


@pytest.fixture(autouse=True)
def lightweight_document_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep API behavior tests independent from downloaded embedding models."""
    from app import main as main_module

    class TinyEncoder:
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    def build_runtime():
        ontology = OntologyService()
        retriever = InMemoryHybridRetriever(
            semantic_encoder=TinyEncoder(),
            ontology_service=ontology,
        )
        return ontology, retriever, DocumentQuestionAgent(retriever)

    monkeypatch.setattr(main_module, "build_document_runtime", build_runtime)
    main_module.active_document = None
    main_module.document_store.clear()
    main_module.answer_cache.clear()


def make_pdf(text: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


@pytest.mark.anyio
async def test_experimental_multihop_rejects_missing_or_stale_document(client: httpx.AsyncClient) -> None:
    response = await client.post("/experiments/multihop/ask", json={"question": "What is BM25?"})
    assert response.status_code == 409
    indexed = await client.post("/documents", content=make_pdf("BM25 ranks passages."),
        headers={"content-type": "application/pdf", "x-filename": "test.pdf"})
    assert indexed.status_code == 201
    stale = await client.post("/experiments/multihop/ask", json={"question": "What is BM25?", "document_id": "old-document"})
    assert stale.status_code == 409


@pytest.mark.anyio
async def test_ingest_and_search_pdf(client: httpx.AsyncClient) -> None:
    pdf = make_pdf("BM25 finds relevant keyword passages in a RAG system.")
    response = await client.post(
        "/documents",
        content=pdf,
        headers={"content-type": "application/pdf", "x-filename": "rag-guide.pdf"},
    )

    assert response.status_code == 201
    assert response.json()["filename"] == "rag-guide.pdf"
    assert response.json()["pages"] == 1
    assert response.json()["chunks"] == 1
    assert response.json()["concept_links"] >= 2

    pdf_response = await client.get(
        f"/documents/{response.json()['document_id']}/pdf"
    )
    assert pdf_response.status_code == 200
    assert pdf_response.headers["content-type"] == "application/pdf"
    assert pdf_response.headers["content-disposition"] == (
        'inline; filename="rag-guide.pdf"; filename*=UTF-8\'\'rag-guide.pdf'
    )
    assert pdf_response.content == pdf

    search_response = await client.get(
        "/search",
        params={"q": "BM25 keyword", "method": "bm25"},
    )
    assert search_response.status_code == 200
    assert search_response.json()["method"] == "bm25"
    assert search_response.json()["results"][0]["page"] == 1
    assert "KeywordSearch" in search_response.json()["results"][0]["chunk_concepts"]


@pytest.mark.anyio
async def test_rejects_non_pdf_filename(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/documents",
        content=b"not a PDF",
        headers={"content-type": "application/pdf", "x-filename": "notes.txt"},
    )

    assert response.status_code == 415


@pytest.mark.anyio
async def test_unknown_document_pdf_returns_404(client: httpx.AsyncClient) -> None:
    response = await client.get("/documents/missing/pdf")

    assert response.status_code == 404


@pytest.mark.anyio
async def test_new_upload_replaces_previous_active_document(client: httpx.AsyncClient) -> None:
    first = await client.post(
        "/documents",
        content=make_pdf("First document unique alpha text."),
        headers={"content-type": "application/pdf", "x-filename": "first.pdf"},
    )
    second = await client.post(
        "/documents",
        content=make_pdf("Second document unique beta text."),
        headers={"content-type": "application/pdf", "x-filename": "second.pdf"},
    )

    active = await client.get("/documents/active")
    assert active.status_code == 200
    assert active.json()["document_id"] == second.json()["document_id"]
    assert active.json()["filename"] == "second.pdf"
    assert (await client.get(f"/documents/{first.json()['document_id']}/pdf")).status_code == 404

    stale_search = await client.get(
        "/search",
        params={"q": "alpha", "method": "bm25", "document_id": first.json()["document_id"]},
    )
    assert stale_search.status_code == 409


@pytest.mark.anyio
async def test_streamed_answer_is_saved_to_history_and_accepts_feedback(
    client: httpx.AsyncClient,
) -> None:
    indexed = await client.post(
        "/documents",
        content=make_pdf(
            "Question answering uses supporting evidence from the indexed document."
        ),
        headers={"content-type": "application/pdf", "x-filename": "qa.pdf"},
    )

    response = await client.post(
        "/ask/stream",
        json={
            "question": "Question answering uses what evidence?",
            "document_id": indexed.json()["document_id"],
        },
    )
    events = [json.loads(line) for line in response.text.splitlines()]
    history_id = events[-1]["response"]["history_id"]

    assert response.status_code == 200
    assert [event["type"] for event in events[:3]] == [
        "progress",
        "progress",
        "progress",
    ]
    assert events[-1]["type"] == "result"

    history = await client.get(
        "/history",
        params={"document_id": indexed.json()["document_id"]},
    )
    assert history.status_code == 200
    assert history.json()["records"][0]["id"] == history_id

    feedback = await client.post(
        f"/history/{history_id}/feedback",
        json={"rating": "correct"},
    )
    assert feedback.status_code == 201
    assert feedback.json()["saved"] is True

    rejected = await client.delete("/history", params={"document_id": "stale"})
    assert rejected.status_code == 409
    cleared = await client.delete("/history", params={"document_id": indexed.json()["document_id"]})
    assert cleared.status_code == 200
    assert cleared.json()["count"] == 0
    assert cleared.json()["removed"] >= 2
    history = await client.get("/history", params={"document_id": indexed.json()["document_id"]})
    assert history.json() == {"count": 0, "records": []}
    new_answer = await client.post("/ask", json={
        "question": "Question answering uses what evidence?",
        "document_id": indexed.json()["document_id"],
    })
    assert new_answer.status_code == 200
    assert not any(step["name"] == "answer_cache" for step in new_answer.json()["trace"])


@pytest.mark.anyio
async def test_repeated_question_uses_verified_answer_cache(
    client: httpx.AsyncClient,
) -> None:
    indexed = await client.post(
        "/documents",
        content=make_pdf(
            "Question answering uses supporting evidence from the indexed document."
        ),
        headers={"content-type": "application/pdf", "x-filename": "cache.pdf"},
    )
    request = {
        "question": "Question answering uses what evidence?",
        "document_id": indexed.json()["document_id"],
    }

    first = await client.post("/ask", json=request)
    second = await client.post("/ask", json=request)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["answer"] == second.json()["answer"]
    assert first.json()["history_id"] != second.json()["history_id"]
    assert any(
        step["name"] == "answer_cache" for step in second.json()["trace"]
    )


@pytest.mark.anyio
async def test_question_review_stops_obvious_missing_prefix_before_retrieval(
    client: httpx.AsyncClient,
) -> None:
    review = await client.post(
        "/questions/review",
        json={"question": "ì sao RAG cần retrieval?"},
    )

    assert review.status_code == 200
    assert review.json()["needs_confirmation"] is True
    assert review.json()["suggested_question"] == "Vì sao RAG cần retrieval?"
