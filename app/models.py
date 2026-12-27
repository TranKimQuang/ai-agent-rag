from enum import Enum

from pydantic import BaseModel, Field


class SearchMethod(str, Enum):
    BM25 = "bm25"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    HYBRID_ONTOLOGY_EXPANSION = "hybrid_ontology_expansion"
    HYBRID_ONTOLOGY_RERANK = "hybrid_ontology_rerank"
    HYBRID_ONTOLOGY = "hybrid_ontology"
    HYBRID_SELECTIVE_ONTOLOGY = "hybrid_selective_ontology"
    RESULT_GRAPH = "result_graph"
    HYBRID_RESULT_GRAPH = "hybrid_result_graph"
    HYBRID_ONTOLOGY_GRAPH = "hybrid_ontology_graph"
    HYBRID_CONFIDENCE_ONTOLOGY_GRAPH = "hybrid_confidence_ontology_graph"
    HYBRID_CONFIDENCE_RESULT_GRAPH = "hybrid_confidence_result_graph"
    HYBRID_CROSS_ENCODER = "hybrid_cross_encoder"
    HYBRID_EVIDENCE_ONTOLOGY = "hybrid_evidence_ontology"
    HYBRID_ROLE_EVIDENCE = "hybrid_role_evidence"
    HYBRID_ONTOLOGY_CROSS_ENCODER = "hybrid_ontology_cross_encoder"


class AgentStatus(str, Enum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ConceptLinkingMethod(str, Enum):
    ALIAS = "alias"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class Chunk(BaseModel):
    id: str
    document_id: str
    filename: str
    page: int
    text: str
    retrieval_text: str | None = None
    concepts: list[str] = Field(default_factory=list)


class OntologyRelation(BaseModel):
    subject: str
    predicate: str
    object: str


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
    concept_links: int = 0


class ActiveDocumentResponse(IngestResponse):
    ready: bool = True


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page: int
    text: str
    method: SearchMethod
    score: float = Field(ge=0)
    bm25_score: float | None = Field(default=None, ge=0)
    semantic_score: float | None = Field(default=None, ge=0, le=1)
    ontology_score: float | None = Field(default=None, ge=0, le=1)
    ontology_confidence: float | None = Field(default=None, ge=0, le=1)
    ontology_gate_applied: bool | None = None
    effective_ontology_weight: float | None = Field(default=None, ge=0, le=1)
    ontology_gate_features: dict[str, float] = Field(default_factory=dict)
    evidence_path: list[OntologyRelation] = Field(default_factory=list)
    query_concepts: list[str] = Field(default_factory=list)
    chunk_concepts: list[str] = Field(default_factory=list)
    expanded_query: str | None = None
    ontology_explanation: str | None = None


class SearchResponse(BaseModel):
    query: str
    method: SearchMethod
    results: list[SearchResult]


class OntologySummary(BaseModel):
    classes: int
    object_properties: int
    data_properties: int
    individuals: int


class OntologyQueryResponse(BaseModel):
    concept: str
    relations: list[OntologyRelation]


class OntologyExpansionResponse(BaseModel):
    original_query: str
    expanded_query: str
    query_concepts: list[str]
    expansion_terms: list[str]


class ConceptLink(BaseModel):
    concept: str
    label: str
    score: float = Field(ge=0, le=1)
    source: ConceptLinkingMethod


class ConceptLinkingResponse(BaseModel):
    text: str
    method: ConceptLinkingMethod
    threshold: float = Field(ge=0, le=1)
    links: list[ConceptLink]


class AskRequest(BaseModel):
    question: str = Field(min_length=2)
    limit: int = Field(default=5, ge=1, le=10)
    document_id: str | None = Field(
        default=None,
        min_length=1,
        description="Optional document scope for questions about a specific PDF or paper.",
    )


class QuestionReviewRequest(BaseModel):
    question: str = Field(min_length=2)


class QuestionReviewResponse(BaseModel):
    needs_confirmation: bool
    original_question: str
    suggested_question: str | None = None
    reason: str = ""


class Citation(BaseModel):
    filename: str
    page: int = Field(ge=1)
    chunk_id: str
    quote: str


class AgentStep(BaseModel):
    name: str
    status: str
    detail: str


class AskResponse(BaseModel):
    question: str
    status: AgentStatus
    answer: str
    confidence: float = Field(ge=0, le=1)
    citations: list[Citation] = Field(default_factory=list)
    query_concepts: list[str] = Field(default_factory=list)
    expanded_query: str | None = None
    evidence: list[SearchResult] = Field(default_factory=list)
    trace: list[AgentStep] = Field(default_factory=list)
    history_id: str | None = None


class FeedbackRequest(BaseModel):
    rating: str = Field(pattern="^(correct|incomplete|incorrect)$")
    note: str = Field(default="", max_length=1000)
    expected_answer: str = Field(default="", max_length=2000)
