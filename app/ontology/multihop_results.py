"""Bridge validated Result extraction into the experimental evidence graph."""
from pathlib import Path

from pyshacl import validate
from rdflib import RDF, Graph, URIRef

from app.models import Chunk
from app.ontology.result_extraction import ResultExtraction, extraction_graph, load_shapes
from app.ontology.service import QA


def validated_result_graph(
    chunk: Chunk, extraction: ResultExtraction, shapes_path: Path
) -> Graph:
    """Reuse existing local source checks and SHACL, then align provenance IDs."""
    extraction.validated_for_context(chunk.text)
    standalone = extraction_graph(
        {"paper_id": chunk.document_id, "context_id": chunk.id, "text": chunk.text},
        extraction,
    )
    conforms, _, report = validate(standalone, shacl_graph=load_shapes(shapes_path))
    if not conforms:
        raise ValueError(f"Result extraction does not conform: {report}")

    remap = {
        node: URIRef(f"{QA}chunk-{chunk.id}")
        for node in standalone.subjects(RDF.type, QA.Chunk)
    }
    remap.update({
        node: URIRef(f"{QA}document-{chunk.document_id}")
        for node in standalone.subjects(RDF.type, QA.Paper)
    })
    # Keep entity identifiers paper-scoped so different experimental contexts
    # never get linked by a generic shared label across papers.
    for subject, _, _ in standalone:
        if isinstance(subject, URIRef) and subject not in remap:
            remap[subject] = URIRef(f"{QA}verified-{chunk.document_id}-{str(subject).split('#')[-1]}")
    graph = Graph()
    for subject, predicate, obj in standalone:
        graph.add((remap.get(subject, subject), predicate, remap.get(obj, obj)))
    return graph
