"""Use explicit scientific section headings as source-grounded discourse context."""

import re
from pathlib import Path

from rdflib import RDF, Graph, Literal, URIRef
from rdflib.namespace import SKOS

from app.ontology.service import QA

SCHEMA = Path(__file__).resolve().parents[2] / "ontology/discourse_roles_experimental.ttl"
ROLE_PATTERNS = (
    (QA.LimitationRole, r"\b(?:limitations?|future work)\b"),
    (QA.AnalysisRole, r"\b(?:error analysis|ablation|discussion|analysis|case stud(?:y|ies))\b"),
    (QA.BaselineRole, r"\b(?:baselines?|compared methods|comparison methods)\b"),
    (
        QA.DatasetRole,
        r"\b(?:data sets?|datasets?|data collection|corpus|corpora|data description|data)\b",
    ),
    (QA.ResultRole, r"\b(?:results?|performance|findings)\b"),
    (
        QA.EvaluationSetupRole,
        r"\b(?:evaluation|experimental setup|experiments?|settings|metrics?|implementation details)\b",
    ),
    (QA.PriorWorkRole, r"\b(?:related work|previous work|prior work|literature review)\b"),
    (
        QA.MethodRole,
        r"\b(?:methods?|methodology|architecture|approach|model|algorithm|framework|formalization)\b",
    ),
    (QA.ConclusionRole, r"\b(?:conclusions?|summary)\b"),
    (QA.BackgroundRole, r"\b(?:introduction|background|motivation|overview)\b"),
)


def classify_heading(heading):
    # A recognized subsection is more specific than its parent section.
    for part in reversed(heading.split(":::")):
        for role, pattern in ROLE_PATTERNS:
            if re.search(pattern, part, re.IGNORECASE):
                return role
    return None


class DiscourseIndex:
    def __init__(self, chunks):
        self.graph = Graph().parse(SCHEMA, format="turtle")
        self.sections = {}
        for chunk in chunks:
            cid = chunk["id"]
            section_id = cid.rsplit(":p", 1)[0]
            section = URIRef(f"{QA}discourse-section-{section_id}")
            passage = URIRef(f"{QA}chunk-{cid}")
            paper = URIRef(f"{QA}document-{chunk['document_id']}")
            self.graph.add((paper, QA.hasSection, section))
            self.graph.add((section, RDF.type, QA.Section))
            self.graph.add((section, QA.hasChunk, passage))
            self.sections[cid] = section
            heading, separator, _ = chunk["text"].partition(". ")
            if separator and len(heading.split()) <= 15:
                role = classify_heading(heading)
                if role is not None:
                    self.graph.add((section, QA.sectionHeading, Literal(heading)))
                    self.graph.add((section, QA.hasDiscourseRole, role))

    def roles(self, chunk_id):
        return sorted(
            {
                str(label)
                for role in self.graph.objects(self.sections[chunk_id], QA.hasDiscourseRole)
                for label in self.graph.objects(role, SKOS.prefLabel)
            }
        )

    def contextualize(self, chunk):
        labels = self.roles(chunk["id"])
        if not labels:
            return chunk["text"]
        return f"Section purpose: {'; '.join(labels)}.\n{chunk['text']}"
