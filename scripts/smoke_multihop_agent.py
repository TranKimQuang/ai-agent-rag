"""Live Qwen3:4b diagnostic of end-to-end condition verification."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from rdflib import Graph

from app.agent.multihop import MultiHopQuestionAgent, OllamaMultiHopSynthesis
from app.agent.ollama import OllamaAnswerGenerator, OllamaClaimSupportVerifier
from app.models import Chunk, ConceptLinkingMethod
from app.ontology.multihop_results import validated_result_graph
from app.ontology.result_extraction import ExtractedResult, ResultExtraction
from app.ontology.service import OntologyService
from app.rag.multihop import EvidenceCondition
from app.rag.multihop_runtime import MultiHopRetriever
from app.rag.query_decomposition import OllamaQueryDecomposer
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation/multihop_agent_smoke_v1"
DEV = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
QUESTION = "Does Model A outperform Model B on Dataset X in accuracy?"


class FixtureDecomposer:
    def decompose(self, question):
        return [EvidenceCondition("a", "What accuracy does Model A obtain on Dataset X?"),
                 EvidenceCondition("b", "What accuracy does Model B obtain on Dataset X?")], "fixed_fixture"


def fixture(include_b):
    chunks = [Chunk(id="fixture-a", document_id="fixture", filename="fixture.pdf", page=1, text="Model A achieves 91% accuracy on Dataset X.")]
    if include_b:
        chunks.append(Chunk(id="fixture-b", document_id="fixture", filename="fixture.pdf", page=2, text="Model B achieves 88% accuracy on Dataset X."))
    graph = Graph()
    for chunk in chunks:
        model, value = ("Model A", "91%") if chunk.id == "fixture-a" else ("Model B", "88%")
        graph += validated_result_graph(chunk, ResultExtraction(results=[ExtractedResult(model=model, dataset="Dataset X", metric="accuracy", value=value, evidence_quote=chunk.text)]),
            ROOT / "ontology/result_extraction_shapes.ttl")
    # An unrelated paper provides a leakage trap when Model B is missing.
    chunks.append(Chunk(id="outside", document_id="other", filename="other.pdf", page=1, text="Model B achieves 99% accuracy on Dataset X."))
    return chunks, graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--explicit-decision", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--fixtures-only", action="store_true")
    scope.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=False)
    encoder = SentenceTransformerEncoder()
    scorer = SentenceTransformerCrossEncoderReranker()
    generator = OllamaAnswerGenerator("qwen3:4b")
    verifier = OllamaClaimSupportVerifier("qwen3:4b", explicit_decision=args.explicit_decision)
    synthesis = OllamaMultiHopSynthesis("qwen3:4b")
    cases = []
    if not args.development_only:
        for include_b in (True, False):
            chunks, graph = fixture(include_b)
            cases.append(("synthetic_complete" if include_b else "synthetic_missing", QUESTION, "fixture", chunks, graph, FixtureDecomposer(), []))
    if not args.fixtures_only:
        chunks, questions = load_dataset(DEV)
        q = next(q for q in questions if q.query == "Does the new objective perform better than the original objective bert is trained on?")
        cases.append(("development_comparison", q.query, q.document_id, [c for c in chunks if c.document_id == q.document_id], None, OllamaQueryDecomposer(), sorted(q.relevant_chunk_ids)))
    records = []
    for name, question, paper, chunks, graph, decomposer, gold in cases:
        started = perf_counter()
        ontology = OntologyService(semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID, linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True)
        indexed, _ = ontology.index_chunks(chunks)
        retriever = InMemoryHybridRetriever(semantic_encoder=encoder, ontology_service=ontology)
        retriever.add(indexed)
        agent = MultiHopQuestionAgent(MultiHopRetriever(retriever, scorer, decomposer, validated_graph=graph), generator, verifier, synthesis)
        row = {"case": name, "question": question, "paper": paper, "gold_ids": gold}
        try:
            response = agent.ask(question, paper)
            row["response"] = response.model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001 - preserve smoke errors separately
            row["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        row["elapsed_seconds"] = perf_counter() - started
        records.append(row)
        (output / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}: {row.get('response', {}).get('status', row.get('error'))} ({row['elapsed_seconds']:.1f}s)", flush=True)
    (output / "manifest.json").write_text(json.dumps({"model": "qwen3:4b", "cases": len(cases), "explicit_decision": args.explicit_decision,
        "note": "Synthetic fixed-decomposition fixtures; optional development comparison. No final or independent packet use."}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
