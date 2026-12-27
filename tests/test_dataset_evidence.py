from app.models import SearchMethod, SearchResult
from app.ontology.dataset_evidence import asks_for_dataset, dataset_evidence
from app.rag.retriever import InMemoryHybridRetriever


def passage(text: str, chunk_id: str = "c", score: float = 0.9) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id, document_id="paper", filename="paper.pdf",
        page=1, text=text, method=SearchMethod.HYBRID_CROSS_ENCODER, score=score,
    )


def test_dataset_target_is_distinct_from_model_context():
    assert asks_for_dataset("Which datasets were used to evaluate the model?")
    assert asks_for_dataset("On what benchmark datasets is this model evaluated?")
    assert not asks_for_dataset("Which model performs best on this dataset?")
    assert not asks_for_dataset("What is the size of the dataset?")


def test_dataset_section_links_named_dataset_without_result_claim():
    item = passage("Experimental Setup ::: Datasets. CIFAR-10 BIBREF12 is an image dataset.")
    evidence = dataset_evidence(item)
    assert evidence is not None
    assert evidence.names == ("CIFAR-10",)
    assert evidence.score == 1.0
    assert any(edge.predicate.endswith("usesDataset") for edge in evidence.path)
    assert any(edge.predicate.endswith("mentionsConcept") for edge in evidence.path)
    assert not any(edge.predicate.endswith("hasEvidence") for edge in evidence.path)


def test_current_paper_dataset_use_and_generic_mentions():
    assert dataset_evidence(passage("We use the MNIST dataset to compare classifiers.")) is not None
    assert dataset_evidence(passage("Models such as CNN and RNN are used for classification.")) is None
    assert dataset_evidence(passage("Datasets. The dataset is split into training and test sets.")) is None
    assert dataset_evidence(passage("Prior work used the MNIST dataset.")) is None


def test_dataset_role_promotes_only_direct_evidence():
    baseline = [
        passage("We describe the model architecture and dataset augmentation.", "topic", 1.0),
        passage("Experiments ::: Datasets. MNIST BIBREF5 is a dataset of digits.", "answer", 0.95),
    ]
    result = InMemoryHybridRetriever.rank_dataset_role_evidence("Which dataset is used?", baseline, 2)
    assert [item.chunk_id for item in result] == ["answer", "topic"]
    unchanged = InMemoryHybridRetriever.rank_dataset_role_evidence("Which model is used?", baseline, 2)
    assert [item.chunk_id for item in unchanged] == ["topic", "answer"]
