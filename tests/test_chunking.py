import pytest

from app.rag.chunking import chunk_pages, normalize_text


def test_normalize_text() -> None:
    assert normalize_text("AI\n  Agent\tRAG") == "AI Agent RAG"


def test_normalize_text_separates_short_heading_from_paragraph() -> None:
    text = (
        "Mô hình ngôn ngữ không có truy hồi\n"
        "Một mô hình ngôn ngữ có thể tạo câu trả lời từ tham số đã học."
    )

    assert normalize_text(text) == (
        "Mô hình ngôn ngữ không có truy hồi. "
        "Một mô hình ngôn ngữ có thể tạo câu trả lời từ tham số đã học."
    )


def test_normalize_text_separates_appendix_heading_from_paragraph() -> None:
    text = (
        "H Retrieval Collapse\n"
        "In preliminary experiments, the retriever learned to return the same documents."
    )

    assert normalize_text(text) == (
        "H Retrieval Collapse. "
        "In preliminary experiments, the retriever learned to return the same documents."
    )


def test_normalize_text_preserves_wrapped_sentence_and_capitalized_term() -> None:
    text = (
        "Trong ontology mẫu, Question Answering là một nhánh\n"
        "của Natural Language Processing; Information Retrieval có các nhánh Keyword\n"
        "Search, Semantic Search và Hybrid Search."
    )
    assert normalize_text(text) == (
        "Trong ontology mẫu, Question Answering là một nhánh "
        "của Natural Language Processing; Information Retrieval có các nhánh Keyword "
        "Search, Semantic Search và Hybrid Search."
    )


def test_chunks_keep_page_metadata_and_overlap() -> None:
    chunks = chunk_pages(
        [(2, "one two three four five six")],
        document_id="doc-1",
        filename="guide.pdf",
        chunk_size=4,
        overlap=2,
    )

    assert [chunk.text for chunk in chunks] == ["one two three four", "three four five six"]
    assert all(chunk.page == 2 for chunk in chunks)


def test_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_pages([], document_id="doc", filename="x.pdf", chunk_size=10, overlap=10)

