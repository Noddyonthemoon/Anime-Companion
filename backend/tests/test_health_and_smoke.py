from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "mock"
    assert body["database_ok"] is True


def test_mock_analysis_smoke_endpoint(client: TestClient) -> None:
    res = client.post(
        "/api/analysis",
        json={
            "selection_type": "phrase",
            "selected_text": "仕方ない",
            "start_offset_utf16": 0,
            "end_offset_utf16": 4,
            "learner_level": "N3",
            "tier": "quick",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["provider"] == "mock"
    assert body["is_mock"] is True
    assert body["selection"]["text"] == "仕方ない"
    assert body["why_not_alternatives"] == []
    assert body["contextual_meaning"]
    assert body["natural_translation"]
    assert len(body["examples"]) >= 1
