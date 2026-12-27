import json

from app.debug_history import QueryHistoryStore
from app.models import AgentStatus, AskRequest, AskResponse


def test_query_history_persists_success_and_error(tmp_path) -> None:
    store = QueryHistoryStore(tmp_path / "query-history.jsonl")
    request = AskRequest(question="Tác giả Jujutsu Kaisen là ai?", document_id="doc-1")
    response = AskResponse(
        question=request.question,
        status=AgentStatus.ANSWERED,
        answer="Gege Akutami [1]",
        confidence=1.0,
    )

    success = store.append_success(request, response, elapsed_ms=1234)
    error = store.append_error(
        AskRequest(question="Câu hỏi lỗi"),
        error_type="generation_error",
        detail="model unavailable",
        elapsed_ms=50,
    )

    records = store.recent()
    assert [record["id"] for record in records] == [error["id"], success["id"]]
    assert records[1]["request"]["document_id"] == "doc-1"
    assert records[1]["response"]["answer"] == "Gege Akutami [1]"
    assert records[0]["error"]["type"] == "generation_error"

    exported = [json.loads(line) for line in store.export_bytes().decode().splitlines()]
    assert len(exported) == 2


def test_query_history_skips_malformed_lines_and_honors_limit(tmp_path) -> None:
    path = tmp_path / "query-history.jsonl"
    path.write_text('{"id":"old"}\nnot-json\n{"id":"new"}\n', encoding="utf-8")

    assert QueryHistoryStore(path).recent(limit=1) == [{"id": "new"}]


def test_query_history_filters_document_and_appends_feedback(tmp_path) -> None:
    store = QueryHistoryStore(tmp_path / "query-history.jsonl")
    for document_id in ("doc-1", "doc-2"):
        request = AskRequest(question=f"Question for {document_id}", document_id=document_id)
        store.append_success(
            request,
            AskResponse(
                question=request.question,
                status=AgentStatus.INSUFFICIENT_EVIDENCE,
                answer="No evidence",
                confidence=0,
            ),
            elapsed_ms=10,
        )

    assert len(store.recent_for_document("doc-1")) == 1
    feedback = store.append_feedback(
        "answer-1",
        document_id="doc-1",
        rating="incorrect",
        note="Too verbose",
        expected_answer="Short answer",
    )
    assert feedback["record_type"] == "feedback"
    assert feedback["rating"] == "incorrect"


def test_clear_history_for_document_preserves_other_documents(tmp_path) -> None:
    store = QueryHistoryStore(tmp_path / "history.jsonl")
    for document_id in ("doc-1", "doc-2"):
        store.append_error(
            AskRequest(question="Test question", document_id=document_id),
            error_type="test", detail="test", elapsed_ms=1,
        )
        store.append_feedback("answer", document_id=document_id, rating="correct")
    with store.path.open("a", encoding="utf-8") as handle:
        handle.write("broken line\n")

    assert store.clear_for_document("doc-1") == 2
    assert store.clear_for_document("doc-1") == 0
    records = store.recent()
    assert len(records) == 2
    assert all((r.get("document_id") or r["request"]["document_id"]) == "doc-2" for r in records)
    assert "broken line" in store.path.read_text(encoding="utf-8")
