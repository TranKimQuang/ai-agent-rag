"""Development-only query-to-fact candidate retrieval over existing RDF provenance."""

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from rdflib import URIRef

from app.models import ConceptLinkingMethod
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, QA, OntologyService
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.benchmark_passage_seeded_ontology import BASE_DEPTH, EXTRA, summarize
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/qasper_document_scoped_development_v10"
OUT = ROOT / "evaluation/query_to_fact_development_v1"

RESULT_ROLES = {
    QA.resultUsesMethod: "experiment uses method",
    QA.resultUsesModel: "experiment uses model",
    QA.resultUsesDataset: "experiment uses dataset, data or corpus",
    QA.measuredBy: "experiment is evaluated using metric",
    QA.metricValue: "experiment reports numeric result",
}
MENTION_TYPES = {QA.Method: "method", QA.Model: "model", QA.Dataset: "dataset", QA.Metric: "metric"}


@dataclass(frozen=True)
class Fact:
    chunk_id: str
    paper: str
    kind: str
    text: str
    triples: tuple[tuple[str, str, str], ...]


def build_facts(chunks, ontology):
    graph = ontology.graph
    facts = []
    for chunk in chunks:
        passage = URIRef(f"{QA}chunk-{chunk.id}")
        for entity in sorted(set(graph.objects(passage, QA.mentionsConcept)), key=str):
            if not isinstance(entity, URIRef):
                continue
            label = ontology.preferred_label(entity)
            roles = [
                name
                for kind, name in MENTION_TYPES.items()
                if ontology._is_instance_of(entity, kind)
            ]
            kind = ", ".join(roles) if roles else "concept"
            # Mentions do not assert use, evaluation, or causality.
            facts.append(
                Fact(
                    chunk.id,
                    chunk.document_id,
                    "mention",
                    f"Passage mentions {kind}: {label}",
                    ((str(passage), str(QA.mentionsConcept), str(entity)),),
                )
            )
        for result in sorted(set(graph.subjects(QA.hasEvidence, passage)), key=str):
            values = []
            triples = [(str(result), str(QA.hasEvidence), str(passage))]
            for predicate, role in RESULT_ROLES.items():
                for item in sorted(set(graph.objects(result, predicate)), key=str):
                    label = (
                        ontology.preferred_label(item) if isinstance(item, URIRef) else str(item)
                    )
                    text = f"{role}: {label}"
                    triple = (str(result), str(predicate), str(item))
                    # A fact has both a role and an explicit evidence edge.
                    facts.append(
                        Fact(chunk.id, chunk.document_id, "result", text, (triple, triples[0]))
                    )
                    values.append(text)
                    triples.append(triple)
            if values:
                # The grouped record preserves co-occurring roles, without inventing metric-value pairings.
                facts.append(
                    Fact(chunk.id, chunk.document_id, "result", "; ".join(values), tuple(triples))
                )
    return facts


def main(dataset=None, output=OUT, expected_digest=None):
    if dataset is None:
        dataset = DATA / "qasper_development.json"
        config = json.loads((DATA / "query_threshold_055_config.json").read_text(encoding="utf-8"))
        expected_digest = config["dataset_sha256"]
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if digest != expected_digest:
        raise ValueError("Dataset hash mismatch")
    if output != OUT and (output / "results.json").exists():
        raise FileExistsError("Validation results already exist")
    chunks, questions = load_dataset(dataset)
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
        query_linking_threshold=0.55,
        query_phrase_linking=True,
    )
    chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder, ontology_service=ontology)
    retriever.add(chunks)
    reranker = SentenceTransformerCrossEncoderReranker()
    facts = build_facts(chunks, ontology)
    print(
        f"Indexed {len(chunks)} chunks and {len(facts)} source-linked factual records", flush=True
    )
    if not facts:
        raise ValueError("No factual records")
    vectors = encoder.encode([fact.text for fact in facts])
    queries = encoder.encode([q.query for q in questions])
    fact_indexes = defaultdict(list)
    for i, fact in enumerate(facts):
        fact_indexes[fact.paper].append(i)
    by_id = {chunk.id: chunk for chunk in chunks}
    rows = []
    started = perf_counter()
    for i, question in enumerate(questions):
        base = [
            x.chunk_id
            for x in retriever._rank_hybrid_candidates(
                question.query, BASE_DEPTH, question.document_id
            )
        ]
        text = [
            x.chunk_id
            for x in retriever._rank_hybrid_candidates(
                question.query, BASE_DEPTH + EXTRA, question.document_id
            )
        ]
        extra = [cid for cid in text if cid not in base]
        budget = min(BASE_DEPTH + EXTRA, len(base) + len(extra))
        pools = {"hybrid20": base, "hybrid25": (base + extra)[:budget]}
        matches = {}
        indexes = fact_indexes[question.document_id]
        similarities = vectors[indexes] @ queries[i]
        ranked = sorted(zip(indexes, similarities, strict=True), key=lambda x: (-float(x[1]), x[0]))
        for method in ("result_facts", "all_facts"):
            selected = {}
            for index, score in ranked:
                fact = facts[index]
                if (
                    fact.chunk_id in base
                    or fact.chunk_id in selected
                    or (method == "result_facts" and fact.kind != "result")
                ):
                    continue
                if len(selected) >= budget - len(base):
                    break
                selected[fact.chunk_id] = {**asdict(fact), "similarity": float(score)}
            matches[method] = selected
            pools[method] = list(dict.fromkeys(base + list(selected) + extra))[:budget]
        ids = list(dict.fromkeys(cid for pool in pools.values() for cid in pool))
        scores = dict(
            zip(
                ids,
                reranker.score_pairs([(question.query, by_id[cid].text) for cid in ids]),
                strict=True,
            )
        )
        rankings = {
            method: sorted(pool, key=lambda cid: -scores[cid])[:5] for method, pool in pools.items()
        }
        rows.append(
            {
                "question_id": question.question_id,
                "query": question.query,
                "paper": question.document_id,
                "gold": sorted(question.relevant_chunk_ids),
                "pools": pools,
                "rankings": rankings,
                "fact_matches": matches,
            }
        )
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(questions)}", flush=True)
    summary = {method: summarize(rows, method) for method in rows[0]["pools"]}
    result = {
        "dataset_sha256": digest,
        "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(),
        "config": {
            "embedding": encoder.model_name,
            "reranker": reranker.model_name,
            "base_depth": BASE_DEPTH,
            "extra": EXTRA,
            "aggregation": "max query cosine per fact-linked chunk",
        },
        "index": {
            "facts": len(facts),
            "result_records": sum(f.kind == "result" for f in facts),
            "mention_records": sum(f.kind == "mention" for f in facts),
            "covered_chunks": len({f.chunk_id for f in facts}),
        },
        "elapsed_seconds": perf_counter() - started,
        "summary": summary,
        "rows": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
