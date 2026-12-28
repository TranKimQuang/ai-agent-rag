"""Source-backed relative results kept separate from absolute metric values."""
import hashlib
import re

from rdflib import RDF, Graph, Literal, URIRef
from rdflib.namespace import SKOS

from app.models import Chunk
from app.ontology.result_extraction import QA, _sentence_spans


def relative_evidence_graph(chunk: Chunk, observation: dict) -> Graph:
    """Represent a reported delta and condition, without asserting an ambiguous model role."""
    quote = observation["quote"]
    value, condition, metric, dataset = (observation[key] for key in ("value", "condition", "metric", "dataset"))
    if observation["kind"] != "relative" or quote not in chunk.text or not condition:
        raise ValueError("relative observation lacks exact source")
    # Numeric value and its stated condition must be adjacent in the same sentence.
    binding = re.escape(value) + r"\s*(?:improvement\s+)?(?:on|in|for)\s+" + re.escape(condition)
    supported = any(
        re.search(binding, quote[start:end], re.IGNORECASE)
        and re.search(r"(?<!\w)" + re.escape(metric) + r"(?!\w)", quote[start:end], re.IGNORECASE)
        and re.search(r"\b(?:improvement|increase|decrease|gain|reduction)\b", quote[start:end], re.IGNORECASE)
        for start, end in _sentence_spans(quote)
    )
    if not supported or not re.search(r"(?<!\w)" + re.escape(dataset) + r"\s+(?:dataset|corpus|benchmark)\b", quote, re.IGNORECASE):
        raise ValueError("relative metric, condition or dataset lacks explicit source binding")
    graph = Graph()
    graph.bind("qa", QA)
    identity = hashlib.sha256(f"{chunk.id}|{value}|{condition}|{metric}".encode()).hexdigest()[:20]
    result = URIRef(f"{QA}relative-{chunk.document_id}-{identity}")
    passage = QA[f"chunk-{chunk.id}"]
    graph.add((result, RDF.type, QA.RelativeResult))
    graph.add((result, QA.hasEvidence, passage))
    graph.add((result, QA.resultNote, Literal(quote)))
    graph.add((result, QA.relativeValueText, Literal(value)))
    graph.add((result, QA.resultCondition, Literal(condition)))
    for predicate, rdf_type, label in ((QA.resultUsesDataset, QA.Dataset, dataset), (QA.measuredBy, QA.Metric, metric)):
        entity_key = hashlib.sha256(f"{rdf_type}|{label.casefold()}".encode()).hexdigest()[:20]
        entity = URIRef(f"{QA}relative-entity-{chunk.document_id}-{entity_key}")
        graph.add((entity, RDF.type, rdf_type))
        graph.add((entity, SKOS.prefLabel, Literal(label, lang="en")))
        graph.add((result, predicate, entity))
    return graph
