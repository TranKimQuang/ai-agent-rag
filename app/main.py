import json
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from queue import Queue
from threading import RLock, Thread
from urllib.parse import quote, unquote

from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agent.multihop import (
    MultiHopQuestionAgent,
    MultiHopRequest,
    MultiHopResponse,
    OllamaMultiHopSynthesis,
)
from app.agent.ollama import (
    GenerationError,
    OllamaAnswerGenerator,
    OllamaAnswerSupportVerifier,
    OllamaClaimSupportVerifier,
    RoutedOllamaAnswerGenerator,
    RoutedOllamaClaimSupportVerifier,
    preload_ollama_model,
)
from app.agent.service import DocumentQuestionAgent
from app.debug_history import QueryHistoryStore
from app.models import (
    ActiveDocumentResponse,
    AgentStep,
    AskRequest,
    AskResponse,
    ConceptLinkingMethod,
    ConceptLinkingResponse,
    FeedbackRequest,
    IngestResponse,
    OntologyExpansionResponse,
    OntologyQueryResponse,
    OntologySummary,
    QuestionReviewRequest,
    QuestionReviewResponse,
    SearchMethod,
    SearchResponse,
)
from app.ontology.nli import SentenceTransformerNliScorer
from app.ontology.service import OntologyService
from app.question_review import review_question
from app.rag.chunking import chunk_pages
from app.rag.multihop_runtime import MultiHopRetriever
from app.rag.pdf_reader import PdfReadError, extract_pdf_pages
from app.rag.query_decomposition import OllamaQueryDecomposer
from app.rag.reranker import (
    CrossEncoderModelError,
    SentenceTransformerCrossEncoderReranker,
)
from app.rag.retriever import (
    InMemoryHybridRetriever,
    SemanticModelError,
    SentenceTransformerEncoder,
)

embedding_encoder = SentenceTransformerEncoder()
ontology = OntologyService(
    semantic_encoder=embedding_encoder,
    linking_method=ConceptLinkingMethod.HYBRID,
    linking_threshold=0.65,
    query_linking_threshold=0.55,
    query_phrase_linking=True,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if (
        os.getenv("ANSWER_BACKEND", "ollama") == "ollama"
        and os.getenv("OLLAMA_PRELOAD", "true").lower() != "false"
    ):
        Thread(
            target=preload_ollama_model,
            args=(os.getenv("OLLAMA_SIMPLE_MODEL", "qwen3:4b"),),
            daemon=True,
            name="ollama-preload",
        ).start()
    yield


app = FastAPI(title="AI Agent + RAG", lifespan=lifespan)
document_store: dict[str, tuple[str, bytes]] = {}
active_document: IngestResponse | None = None
runtime_lock = RLock()
answer_cache: OrderedDict[tuple[str, str, int], AskResponse] = OrderedDict()
ANSWER_CACHE_LIMIT = 128
query_history = QueryHistoryStore(
    os.getenv(
        "QUERY_HISTORY_PATH",
        str(Path(__file__).resolve().parent.parent / "debug" / "query_history.jsonl"),
    )
)


def _answer_cache_key(request: AskRequest) -> tuple[str, str, int]:
    return (
        request.document_id or "",
        " ".join(request.question.lower().split()),
        request.limit,
    )


def _cached_answer(request: AskRequest) -> AskResponse | None:
    key = _answer_cache_key(request)
    with runtime_lock:
        cached = answer_cache.get(key)
        if cached is None:
            return None
        answer_cache.move_to_end(key)
    cache_step = AgentStep(
        name="answer_cache",
        status="completed",
        detail="Đã dùng lại câu trả lời đã kiểm chứng cho cùng PDF và câu hỏi.",
    )
    trace = list(cached.trace)
    insert_at = 1 if trace else 0
    trace.insert(insert_at, cache_step)
    return cached.model_copy(update={"trace": trace, "history_id": None})


def _store_cached_answer(request: AskRequest, response: AskResponse) -> None:
    key = _answer_cache_key(request)
    with runtime_lock:
        answer_cache[key] = response.model_copy(update={"history_id": None})
        answer_cache.move_to_end(key)
        while len(answer_cache) > ANSWER_CACHE_LIMIT:
            answer_cache.popitem(last=False)


def _require_complete_question(question: str) -> None:
    document_id = active_document.document_id if active_document else None
    review = review_question(question, retriever.document_terms(document_id))
    if review.needs_confirmation:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "question_confirmation_required",
                "message": review.reason,
                "suggested_question": review.suggested_question,
            },
        )
retriever = InMemoryHybridRetriever(
    semantic_encoder=embedding_encoder,
    ontology_service=ontology,
    ontology_weight=0.05,
    selective_ontology_threshold=0.85,
    cross_encoder_reranker=SentenceTransformerCrossEncoderReranker(
        os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"),
        device=os.getenv("RERANKER_DEVICE", "cpu"),
    ),
)
answer_backend = os.getenv("ANSWER_BACKEND", "ollama")
if answer_backend not in {"extractive", "ollama"}:
    raise ValueError("ANSWER_BACKEND must be extractive or ollama")
answer_support_check = os.getenv("ANSWER_SUPPORT_CHECK", "ollama_claim")
if answer_support_check not in {"off", "ollama", "ollama_claim"}:
    raise ValueError("ANSWER_SUPPORT_CHECK must be off, ollama or ollama_claim")
if answer_support_check != "off" and answer_backend != "ollama":
    raise ValueError("ANSWER_SUPPORT_CHECK requires ANSWER_BACKEND=ollama")
ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
ollama_simple_model = os.getenv("OLLAMA_SIMPLE_MODEL", "qwen3:4b")
ollama_verifier_model = os.getenv("OLLAMA_VERIFIER_MODEL", ollama_simple_model)
claim_nli_scorer = SentenceTransformerNliScorer(
    os.getenv(
        "CLAIM_NLI_MODEL",
        "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    ),
    device=os.getenv("CLAIM_NLI_DEVICE", "cpu"),
    label_names=("entailment", "neutral", "contradiction"),
    cache_folder=str(
        Path(__file__).resolve().parent.parent / "output" / "model-cache" / "hub"
    ),
)
claim_nli_threshold = float(os.getenv("CLAIM_NLI_THRESHOLD", "0.98"))
agent_retrieval_method = SearchMethod(
    os.getenv(
        "AGENT_RETRIEVAL_METHOD",
        SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value,
    )
)
question_agent = DocumentQuestionAgent(
    retriever,
    answer_generator=(
        RoutedOllamaAnswerGenerator(ollama_simple_model, ollama_model)
        if answer_backend == "ollama"
        else None
    ),
    answer_support_verifier=(
        OllamaAnswerSupportVerifier(ollama_verifier_model)
        if answer_support_check == "ollama"
        else None
    ),
    claim_support_verifier=(
        RoutedOllamaClaimSupportVerifier(ollama_simple_model, ollama_model)
        if answer_support_check == "ollama_claim"
        else None
    ),
    claim_entailment_scorer=claim_nli_scorer,
    claim_entailment_threshold=claim_nli_threshold,
    retrieval_method=agent_retrieval_method,
    generation_evidence_limit=5,
)


def build_document_runtime() -> tuple[
    OntologyService,
    InMemoryHybridRetriever,
    DocumentQuestionAgent,
]:
    """Build an isolated runtime so a new PDF can atomically replace the old index."""
    new_ontology = OntologyService(
        semantic_encoder=embedding_encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
        query_linking_threshold=0.55,
        query_phrase_linking=True,
    )
    new_retriever = InMemoryHybridRetriever(
        semantic_encoder=embedding_encoder,
        ontology_service=new_ontology,
        ontology_weight=0.05,
        selective_ontology_threshold=0.85,
        cross_encoder_reranker=SentenceTransformerCrossEncoderReranker(
            os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"),
            device=os.getenv("RERANKER_DEVICE", "cpu"),
        ),
    )
    new_agent = DocumentQuestionAgent(
        new_retriever,
        answer_generator=(
            RoutedOllamaAnswerGenerator(ollama_simple_model, ollama_model)
            if answer_backend == "ollama"
            else None
        ),
        answer_support_verifier=(
            OllamaAnswerSupportVerifier(ollama_verifier_model)
            if answer_support_check == "ollama"
            else None
        ),
        claim_support_verifier=(
            RoutedOllamaClaimSupportVerifier(ollama_simple_model, ollama_model)
            if answer_support_check == "ollama_claim"
            else None
        ),
        claim_entailment_scorer=claim_nli_scorer,
        claim_entailment_threshold=claim_nli_threshold,
        retrieval_method=agent_retrieval_method,
        generation_evidence_limit=5,
    )
    return new_ontology, new_retriever, new_agent
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
def user_interface() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", response_model=IngestResponse, status_code=201)
async def ingest_document(
    content: bytes = Body(media_type="application/pdf"),
    x_filename: str = Header(default="document.pdf"),
) -> IngestResponse:
    global active_document, ontology, question_agent, retriever
    filename = Path(unquote(x_filename)).name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    try:
        pages = extract_pdf_pages(content)
    except PdfReadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # A content-derived id reconnects the same PDF to its local question history
    # after it is indexed again, while still keeping the runtime single-document.
    document_id = sha256(content).hexdigest()[:32]
    chunks = chunk_pages(pages, document_id=document_id, filename=filename)
    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="The PDF contains no extractable text; it may be a scanned image",
        )

    new_ontology, new_retriever, new_agent = build_document_runtime()
    chunks, concept_links = new_ontology.index_chunks(chunks)
    new_retriever.add(chunks)
    response = IngestResponse(
        document_id=document_id,
        filename=filename,
        pages=len(pages),
        chunks=len(chunks),
        concept_links=concept_links,
    )
    with runtime_lock:
        ontology = new_ontology
        retriever = new_retriever
        question_agent = new_agent
        document_store.clear()
        document_store[document_id] = (filename, content)
        active_document = response
        answer_cache.clear()
    return response


@app.get("/documents/active", response_model=ActiveDocumentResponse)
def get_active_document() -> ActiveDocumentResponse:
    if active_document is None:
        raise HTTPException(status_code=404, detail="No document is currently indexed")
    return ActiveDocumentResponse(**active_document.model_dump(), ready=True)


@app.get("/documents/{document_id}/pdf", response_class=Response)
def view_document_pdf(document_id: str) -> Response:
    stored = document_store.get(document_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Document PDF is not available")
    filename, content = stored
    ascii_filename = filename.encode("ascii", "ignore").decode().replace('"', "")
    if not ascii_filename:
        ascii_filename = "document.pdf"
    disposition = (
        f'inline; filename="{ascii_filename}"; '
        f"filename*=UTF-8''{quote(filename)}"
    )
    return Response(
        content=content,
        media_type="application/pdf",
        headers={"Content-Disposition": disposition},
    )


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(min_length=2, description="Question or keywords to search for"),
    limit: int = Query(default=5, ge=1, le=20),
    method: SearchMethod = SearchMethod.HYBRID,
    document_id: str | None = Query(
        default=None,
        description="Optional document scope for an ambiguous paper-specific question.",
    ),
) -> SearchResponse:
    if active_document is None:
        raise HTTPException(status_code=409, detail="Index a PDF before searching")
    if document_id is not None and document_id != active_document.document_id:
        raise HTTPException(status_code=409, detail="The selected document is no longer active")
    document_id = active_document.document_id
    try:
        results = retriever.search(q, limit, method, document_id)
    except (SemanticModelError, CrossEncoderModelError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Embedding model is unavailable. Check the model download and try again.",
        ) from exc

    return SearchResponse(
        query=q,
        method=method,
        results=results,
    )


@app.post("/questions/review", response_model=QuestionReviewResponse)
def inspect_question(request: QuestionReviewRequest) -> QuestionReviewResponse:
    document_id = active_document.document_id if active_document else None
    review = review_question(
        request.question,
        retriever.document_terms(document_id),
    )
    return QuestionReviewResponse(
        needs_confirmation=review.needs_confirmation,
        original_question=request.question,
        suggested_question=review.suggested_question,
        reason=review.reason,
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    _require_complete_question(request.question)
    if active_document is None:
        raise HTTPException(status_code=409, detail="Index a PDF before asking a question")
    if request.document_id is not None and request.document_id != active_document.document_id:
        raise HTTPException(status_code=409, detail="The selected document is no longer active")
    request = request.model_copy(update={"document_id": active_document.document_id})
    started_at = query_history.start_timer()
    try:
        response = _cached_answer(request)
        if response is None:
            response = question_agent.ask(
                request.question,
                request.limit,
                request.document_id,
            )
            _store_cached_answer(request, response)
        record = query_history.append_success(
            request,
            response,
            elapsed_ms=query_history.elapsed_ms(started_at),
        )
        return response.model_copy(update={"history_id": record["id"]})
    except GenerationError as exc:
        query_history.append_error(
            request,
            error_type="generation_error",
            detail=str(exc),
            elapsed_ms=query_history.elapsed_ms(started_at),
        )
        raise HTTPException(
            status_code=503,
            detail="Local LLM unavailable or invalid output. Check Ollama and model.",
        ) from exc
    except (SemanticModelError, CrossEncoderModelError) as exc:
        query_history.append_error(
            request,
            error_type="retrieval_model_error",
            detail=str(exc),
            elapsed_ms=query_history.elapsed_ms(started_at),
        )
        raise HTTPException(
            status_code=503,
            detail="Embedding model is unavailable. Check the model download and try again.",
        ) from exc


@app.post("/experiments/multihop/ask", response_model=MultiHopResponse)
def ask_experimental_multihop(request: MultiHopRequest) -> MultiHopResponse:
    """Run the experimental method on the active PDF, separate from the locked agent."""
    _require_complete_question(request.question)
    with runtime_lock:
        if active_document is None:
            raise HTTPException(status_code=409, detail="Index a PDF before asking a question")
        document_id = active_document.document_id
        if request.document_id is not None and request.document_id != document_id:
            raise HTTPException(status_code=409, detail="The selected document is no longer active")
        scoped_retriever = retriever
    scorer = scoped_retriever.cross_encoder_reranker
    if scorer is None:
        raise HTTPException(status_code=503, detail="Cross-encoder reranker is unavailable")
    model = ollama_simple_model
    agent = MultiHopQuestionAgent(MultiHopRetriever(scoped_retriever, scorer, OllamaQueryDecomposer(model)),
        OllamaAnswerGenerator(model), OllamaClaimSupportVerifier(model, explicit_decision=True), OllamaMultiHopSynthesis(model))
    try:
        response = agent.ask(request.question, document_id, request.mode, request.limit)
    except (GenerationError, SemanticModelError, CrossEncoderModelError) as exc:
        raise HTTPException(status_code=503, detail="Experimental retrieval or local verification failed") from exc
    with runtime_lock:
        if active_document is None or active_document.document_id != document_id:
            raise HTTPException(status_code=409, detail="The selected document is no longer active")
    return response


@app.post("/ask/stream", response_class=StreamingResponse)
def ask_stream(request: AskRequest) -> StreamingResponse:
    _require_complete_question(request.question)
    if active_document is None:
        raise HTTPException(status_code=409, detail="Index a PDF before asking a question")
    if request.document_id is not None and request.document_id != active_document.document_id:
        raise HTTPException(status_code=409, detail="The selected document is no longer active")
    scoped_request = request.model_copy(update={"document_id": active_document.document_id})
    events: Queue[dict[str, object] | None] = Queue()

    def progress(stage: str, detail: str, percent: int) -> None:
        events.put(
            {
                "type": "progress",
                "stage": stage,
                "detail": detail,
                "percent": percent,
            }
        )

    def run() -> None:
        started_at = query_history.start_timer()
        try:
            response = _cached_answer(scoped_request)
            if response is None:
                response = question_agent.ask(
                    scoped_request.question,
                    scoped_request.limit,
                    scoped_request.document_id,
                    progress_callback=progress,
                )
                _store_cached_answer(scoped_request, response)
            else:
                progress(
                    "answer_cache",
                    "Đã tìm thấy câu trả lời đã được kiểm chứng.",
                    95,
                )
            record = query_history.append_success(
                scoped_request,
                response,
                elapsed_ms=query_history.elapsed_ms(started_at),
            )
            response = response.model_copy(update={"history_id": record["id"]})
            events.put(
                {
                    "type": "result",
                    "percent": 100,
                    "response": response.model_dump(mode="json"),
                }
            )
        except (GenerationError, SemanticModelError, CrossEncoderModelError) as exc:
            query_history.append_error(
                scoped_request,
                error_type=type(exc).__name__,
                detail=str(exc),
                elapsed_ms=query_history.elapsed_ms(started_at),
            )
            events.put(
                {
                    "type": "error",
                    "detail": "Không thể hoàn tất yêu cầu. Hãy kiểm tra model và thử lại.",
                }
            )
        finally:
            events.put(None)

    Thread(target=run, daemon=True).start()

    def stream():
        while True:
            event = events.get()
            if event is None:
                break
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/debug/history")
def debug_history(
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, object]:
    records = query_history.recent(limit)
    return {"count": len(records), "records": records}


@app.get("/history")
def user_history(
    document_id: str,
    limit: int = Query(default=30, ge=1, le=100),
) -> dict[str, object]:
    if active_document is None or document_id != active_document.document_id:
        return {"count": 0, "records": []}
    records = query_history.recent_for_document(document_id, limit)
    return {"count": len(records), "records": records}


@app.delete("/history")
def clear_user_history(document_id: str) -> dict[str, object]:
    with runtime_lock:
        if active_document is None or document_id != active_document.document_id:
            raise HTTPException(status_code=409, detail="The selected document is no longer active")
        removed = query_history.clear_for_document(document_id)
        answer_cache.clear()
    return {"count": 0, "removed": removed}


@app.post("/history/{history_id}/feedback", status_code=201)
def save_feedback(history_id: str, feedback: FeedbackRequest) -> dict[str, object]:
    if active_document is None:
        raise HTTPException(status_code=409, detail="No active document")
    record = query_history.append_feedback(
        history_id,
        document_id=active_document.document_id,
        rating=feedback.rating,
        note=feedback.note,
        expected_answer=feedback.expected_answer,
    )
    return {"saved": True, "feedback_id": record["id"]}


@app.get("/debug/history/download", response_class=Response)
def download_debug_history() -> Response:
    return Response(
        content=query_history.export_bytes(),
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": 'attachment; filename="ontorag-query-history.jsonl"'
        },
    )


@app.get("/ontology/summary", response_model=OntologySummary)
def ontology_summary() -> OntologySummary:
    return ontology.summary()


@app.get("/ontology/concepts/{concept}", response_model=OntologyQueryResponse)
def ontology_concept(concept: str) -> OntologyQueryResponse:
    relations = ontology.find_relations(concept)
    if not relations:
        raise HTTPException(status_code=404, detail="Concept not found in ontology")
    return OntologyQueryResponse(concept=concept, relations=relations)


@app.get("/ontology/expand", response_model=OntologyExpansionResponse)
def ontology_expand(
    q: str = Query(min_length=2, description="Question to expand with ontology concepts"),
) -> OntologyExpansionResponse:
    expansion = ontology.expand_query(q)
    return OntologyExpansionResponse(
        original_query=expansion.original_query,
        expanded_query=expansion.expanded_query,
        query_concepts=expansion.query_concepts,
        expansion_terms=expansion.expansion_terms,
    )


@app.get("/ontology/concept-linking", response_model=ConceptLinkingResponse)
def ontology_link(
    q: str = Query(min_length=2, description="Text to link to ontology concepts"),
    method: ConceptLinkingMethod = ConceptLinkingMethod.HYBRID,
    threshold: float = Query(default=0.40, ge=0, le=1),
    limit: int = Query(default=5, ge=1, le=20),
) -> ConceptLinkingResponse:
    try:
        links = ontology.link_concepts(
            q,
            method,
            threshold=threshold,
            limit=limit,
        )
    except SemanticModelError as exc:
        raise HTTPException(
            status_code=503,
            detail="Embedding model is unavailable. Check the model download and try again.",
        ) from exc
    return ConceptLinkingResponse(
        text=q,
        method=method,
        threshold=threshold,
        links=links,
    )
