"""Traffic admission must distinguish an alive process from a ready service."""

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    "records,checkpoint,query_enabled,runtime,expected,reason",
    [
        (0, "ready", False, "not_started", 503, "knowledge_base"),
        (1, "unavailable", False, "not_started", 503, "agent_checkpoint"),
        (1, "ready", True, "warming", 503, "query_runtime"),
        (1, "ready", True, "failed", 503, "query_runtime"),
        (1, "ready", True, "ready", 200, None),
        (1, "ready", False, "not_started", 200, None),
    ],
)
def test_readiness(monkeypatch, records, checkpoint, query_enabled, runtime, expected, reason):
    import career_multi_agent
    import query_service
    import rag_api

    monkeypatch.setenv("OFFERCLAW_QUERY_SERVICE", "1" if query_enabled else "0")
    monkeypatch.setattr(rag_api, "_kb_sqlite_stats", lambda _: (records, {}))
    monkeypatch.setattr(
        career_multi_agent, "agent_runtime_health",
        lambda: {"status": checkpoint, "detail": "internal checkpoint diagnostic"},
    )
    monkeypatch.setattr(query_service, "query_runtime_status", lambda: {"status": runtime})
    client = TestClient(rag_api.app)

    response = client.get("/ready")
    assert response.status_code == expected
    assert response.json() == {
        "status": "ready" if expected == 200 else "not_ready",
        "unready": [reason] if reason else [],
    }
    assert client.get("/health").status_code == 200

