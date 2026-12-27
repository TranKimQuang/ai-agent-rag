"""Experimental paper-scoped dataset-role evidence, independent of Result indexing."""

import re
from dataclasses import dataclass
from urllib.parse import quote

from rdflib import RDF, Graph, Literal, URIRef
from rdflib.namespace import SKOS

from app.models import OntologyRelation, SearchResult
from app.ontology.service import QA

_ROLE = re.compile(r"\b(dataset(?:s)?|data sets?|corpus|corpora|models?|methods?|metrics?|"
                   r"architectures?|results?|performance|accuracy|size|number|count|languages?|parameters?|tasks?)\b", re.IGNORECASE)
_QUESTION = re.compile(r"\b(?:which|what)\b", re.IGNORECASE)
_DATASET_ROLE = re.compile(r"^(?:data\s*sets?|corpus|corpora)$", re.IGNORECASE)
_DATASET_SECTION = re.compile(r"^(?:data\s*sets?|corpus|corpora|data description)$", re.IGNORECASE)
_REFERENCE = re.compile(r"\bBIBREF\d+\b")
_NAME_PREFIX = re.compile(r"^([A-Z][A-Za-z0-9_-]*(?:\s+(?!BIBREF\d+\b)[A-Z][A-Za-z0-9_-]*){0,4})"
                          r"\s*(?=BIBREF\d+|\(|(?:is|are|consists|contains)\b)")
_CURRENT_USE = re.compile(
    r"\b(?:we|our (?:model|method|experiments?))\b[^.\n]{0,100}"
    r"\b(?:evaluate(?:d)?|test(?:ed)?|use(?:d)?|conduct(?:ed)? experiments?)\b"
    r"[^.\n]{0,150}\b(?:on|using|based on)\b[^.\n]{0,100}"
    r"\b(?:data\s*sets?|corpus|corpora)\b|"
    r"\bwe\s+(?:use|used)\b[^.\n]{0,120}\b(?:data\s*sets?|corpus|corpora)\b",
    re.IGNORECASE,
)
_NAMELY = re.compile(r"\bnamely\b\s*,?\s*([^.;\n]+)", re.IGNORECASE)
_NAMED_DATA = re.compile(r"\b([A-Z][A-Za-z0-9_-]*(?:\s+[A-Z][A-Za-z0-9_-]*){0,3})"
                         r"\s+(?:dataset|corpus|benchmark)\b")
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9-]{1,}\b")
_STOP = {"we", "the", "a", "an", "our", "this", "these", "six", "five", "four", "three", "two",
         "one", "dataset", "datasets", "benchmark", "data", "table", "results"}


def asks_for_dataset(query: str) -> bool:
    """The first requested role distinguishes a dataset target from model context."""
    question = _QUESTION.search(query)
    if question is None:
        return False
    first_role = _ROLE.search(query[question.end():])
    return first_role is not None and _DATASET_ROLE.fullmatch(first_role.group()) is not None


@dataclass(frozen=True)
class DatasetEvidence:
    names: tuple[str, ...]
    score: float
    path: tuple[OntologyRelation, ...]


def dataset_evidence(item: SearchResult) -> DatasetEvidence | None:
    """Build a small verified role path from named data in the source passage.

    A dataset section or current-paper use statement supplies provenance.
    The extraction is intentionally conservative; it does not assert Result
    or metric facts or mutate the shared ontology.
    """
    text = item.text.strip()
    heading, separator, body = text.partition(".")
    in_dataset_section = bool(separator and _DATASET_SECTION.fullmatch(heading.rsplit(":::", 1)[-1].strip()))
    current = _CURRENT_USE.search(text) is not None
    if not in_dataset_section and not current:
        return None
    names = []
    if in_dataset_section:
        prefix = _NAME_PREFIX.match(body.strip())
        if prefix:
            names.append(prefix.group(1).strip())
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", body if in_dataset_section else text):
        if not (in_dataset_section or _CURRENT_USE.search(sentence)):
            continue
        names.extend(match.group(1) for match in _NAMED_DATA.finditer(_REFERENCE.sub("", sentence)))
        items = _NAMELY.search(sentence)
        if items:
            for part in re.split(r",|\band\b", _REFERENCE.sub("", items.group(1))):
                part = re.sub(r"^\s*(?:the|a|an)\s+", "", part.strip(), flags=re.IGNORECASE).strip()
                if part and (part[0].isupper() or _ACRONYM.search(part)) and len(part.split()) <= 12:
                    names.append(part)
    names = list(dict.fromkeys(name for name in names if name.lower() not in _STOP))
    if not names:
        return None
    graph = Graph()
    paper = URIRef(f"{QA}document-{item.document_id}")
    chunk = URIRef(f"{QA}chunk-{item.chunk_id}")
    path = []
    for name in names:
        dataset = URIRef(f"{QA}paper-entity-{quote(item.document_id, safe='')}-Dataset-{quote(name.lower(), safe='')}")
        triples = [(dataset, RDF.type, QA.Dataset), (paper, QA.usesDataset, dataset),
                   (chunk, QA.mentionsConcept, dataset), (dataset, SKOS.prefLabel, Literal(name))]
        for triple in triples:
            graph.add(triple)
        path.extend(OntologyRelation(subject=str(s), predicate=str(p), object=str(o))
                    for s, p, o in triples if (s, p, o) in graph)
    return DatasetEvidence(tuple(names), 1.0 if in_dataset_section else 0.8, tuple(path))
