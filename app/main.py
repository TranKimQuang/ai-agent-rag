import os
from pathlib import Path
from urllib.parse import unquote
from uuid import uuid4

from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent.ollama import (
    GenerationError,
    OllamaAnswerGenerator,
    OllamaAnswerSupportVerifier,
    OllamaClaimSupportVerifier,
)
from app.agent.service import DocumentQuestionAgent
from app.models import (
    AskRequest,
    AskResponse,
    ConceptLinkingMethod,
    ConceptLinkingResponse,
    IngestResponse,
    OntologyExpansionResponse,
    OntologyQueryResponse,
    OntologySummary,
    SearchMethod,
    SearchResponse,
)
from app.ontology.service import OntologyService
from app.rag.chunking import chunk_pages
from app.rag.pdf_reader import PdfReadError, extract_pdf_pages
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
app = FastAPI(title="AI Agent + RAG")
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
answer_backend = os.getenv("ANSWER_BACKEND", "extractive")
if answer_backend not in {"extractive", "ollama"}:
    raise ValueError("ANSWER_BACKEND must be extractive or ollama")
answer_support_check = os.getenv("ANSWER_SUPPORT_CHECK", "off")
if answer_support_check not in {"off", "ollama", "ollama_claim"}:
    raise ValueError("ANSWER_SUPPORT_CHECK must be off, ollama or ollama_claim")
if answer_support_check != "off" and answer_backend != "ollama":
    raise ValueError("ANSWER_SUPPORT_CHECK requires ANSWER_BACKEND=ollama")
ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:4b")
agent_retrieval_method = SearchMethod(
    os.getenv(
        "AGENT_RETRIEVAL_METHOD",
        SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value,
    )
)
question_agent = DocumentQuestionAgent(
    retriever,
    answer_generator=(
        OllamaAnswerGenerator(ollama_model)
        if answer_backend == "ollama"
        else None
    ),
    answer_support_verifier=(
        OllamaAnswerSupportVerifier(ollama_model)
        if answer_support_check == "ollama"
        else None
    ),
    claim_support_verifier=(
        OllamaClaimSupportVerifier(ollama_model)
        if answer_support_check == "ollama_claim"
        else None
    ),
    retrieval_method=agent_retrieval_method,
)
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
    filename = Path(unquote(x_filename)).name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    try:
        pages = extract_pdf_pages(content)
    except PdfReadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    document_id = uuid4().hex
    chunks = chunk_pages(pages, document_id=document_id, filename=filename)
    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="The PDF contains no extractable text; it may be a scanned image",
        )

    chunks, concept_links = ontology.index_chunks(chunks)
    retriever.add(chunks)
    return IngestResponse(
        document_id=document_id,
        filename=filename,
        pages=len(pages),
        chunks=len(chunks),
        concept_links=concept_links,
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


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        return question_agent.ask(
            request.question,
            request.limit,
            request.document_id,
        )
    except GenerationError as exc:
        raise HTTPException(
            status_code=503,
            detail="Local LLM unavailable or invalid output. Check Ollama and model.",
        ) from exc
    except (SemanticModelError, CrossEncoderModelError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Embedding model is unavailable. Check the model download and try again.",
        ) from exc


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
