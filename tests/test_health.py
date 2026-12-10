import httpx
import pytest


@pytest.mark.anyio
async def test_health(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_user_interface(client: httpx.AsyncClient) -> None:
    response = await client.get("/")

    assert response.status_code == 200
    assert "OntoRAG Workspace" in response.text
    assert "/static/styles.css" in response.text
    assert "Hỏi Answer Agent" in response.text
    assert 'id="agentAnswer"' in response.text
    assert "/debug/history/download" in response.text


@pytest.mark.anyio
async def test_ontology_summary(client: httpx.AsyncClient) -> None:
    response = await client.get("/ontology/summary")

    assert response.status_code == 200
    assert response.json()["classes"] >= 13


@pytest.mark.anyio
async def test_ontology_concept_relations(client: httpx.AsyncClient) -> None:
    response = await client.get("/ontology/concepts/QASPER")

    assert response.status_code == 200
    assert any(
        relation["subject"] == "SamplePaper"
        and relation["predicate"] == "usesDataset"
        and relation["object"] == "QASPER"
        for relation in response.json()["relations"]
    )


@pytest.mark.anyio
async def test_unknown_ontology_concept_returns_404(client: httpx.AsyncClient) -> None:
    response = await client.get("/ontology/concepts/unknown")

    assert response.status_code == 404


@pytest.mark.anyio
async def test_ontology_query_expansion_api(client: httpx.AsyncClient) -> None:
    response = await client.get("/ontology/expand", params={"q": "hỏi đáp"})

    assert response.status_code == 200
    assert response.json()["query_concepts"] == ["QuestionAnswering"]
    assert "QASPER" in response.json()["expansion_terms"]


@pytest.mark.anyio
async def test_alias_concept_linking_api(client: httpx.AsyncClient) -> None:
    response = await client.get(
        "/ontology/concept-linking",
        params={"q": "Hệ thống dùng RAG để hỏi đáp", "method": "alias"},
    )

    assert response.status_code == 200
    assert response.json()["method"] == "alias"
    assert any(
        link["concept"] == "RetrievalAugmentedGeneration" and link["source"] == "alias"
        for link in response.json()["links"]
    )
