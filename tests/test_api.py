import hashlib

import pytest
from fastapi.testclient import TestClient

from dbcm.service.app import create_app
from dbcm.service.config import ApiKeyEntry, Settings
from dbcm.service.store import JobStore
from dbcm.service.worker import Worker

from conftest import small_spec_dict

KEYS = {"free-key": ("acme", "free"), "pro-key": ("globex", "pro")}


@pytest.fixture
def env(db_url):
    entries = [ApiKeyEntry(hashlib.sha256(k.encode()).hexdigest(), t, p) for k, (t, p) in KEYS.items()]
    settings = Settings(database_url=db_url, api_keys=entries, log_json=False,
                        log_level="WARNING")
    store = JobStore(settings.database_url)
    client = TestClient(create_app(settings, store))
    return client, store


def H(key):
    return {"X-API-Key": key}


def test_ops_endpoints(env):
    client, _ = env
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").status_code == 200
    m = client.get("/metrics")
    assert m.status_code == 200 and "dbcm_queue_depth" in m.text
    assert "x-request-id" in m.headers


def test_auth_required(env):
    client, _ = env
    r = client.post("/v1/jobs", json=small_spec_dict())
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    assert client.get("/v1/account", headers=H("nope")).status_code == 401
    assert client.get("/v1/account", headers={"Authorization": "Bearer pro-key"}).status_code == 200


def test_submit_run_and_fetch_result(env):
    client, store = env
    r = client.post("/v1/jobs", json=small_spec_dict(), headers=H("pro-key"))
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "queued" and body["method"]["method"] == "projected_gradient"
    assert r.headers["Location"] == f"/v1/jobs/{body['id']}"
    assert client.get(f"/v1/jobs/{body['id']}/result", headers=H("pro-key")).status_code == 409
    assert Worker(store, "test-worker", heartbeat_interval=0.2).run_once()
    st = client.get(f"/v1/jobs/{body['id']}", headers=H("pro-key")).json()
    assert st["status"] == "succeeded" and st["compute_seconds"] > 0
    res = client.get(f"/v1/jobs/{body['id']}/result", headers=H("pro-key")).json()
    assert res["certification"] == "NOT_CERTIFIED" and res["candidates"]
    acct = client.get("/v1/account", headers=H("pro-key")).json()
    assert acct["usage_this_month"]["jobs"] == 1 and acct["plan"]["name"] == "pro"
    assert client.get("/v1/jobs?status=succeeded", headers=H("pro-key")).json()["jobs"][0]["id"] == body["id"]
    assert client.get(f"/v1/jobs/{body['id']}/spec", headers=H("pro-key")).json()["name"] == "unit-test-cantilever"


def test_tenant_isolation(env):
    client, _ = env
    job_id = client.post("/v1/jobs", json=small_spec_dict(), headers=H("pro-key")).json()["id"]
    r = client.get(f"/v1/jobs/{job_id}", headers=H("free-key"))
    assert r.status_code == 404
    assert client.post(f"/v1/jobs/{job_id}/cancel", headers=H("free-key")).status_code == 404
    assert client.get("/v1/jobs", headers=H("free-key")).json()["jobs"] == []


def test_plan_limits_and_concurrency(env):
    client, _ = env
    big = small_spec_dict()
    big["physics"]["grid"] = {"nelx": 100, "nely": 50}
    r = client.post("/v1/jobs", json=big, headers=H("free-key"))
    assert r.status_code == 403 and r.json()["error"]["code"] == "plan_limit_cells"
    ok = client.post("/v1/jobs", json=small_spec_dict(), headers=H("free-key"))
    assert ok.status_code == 202
    again = client.post("/v1/jobs", json=small_spec_dict(), headers=H("free-key"))
    assert again.status_code == 429 and again.json()["error"]["code"] == "concurrency_limit"


def test_idempotency_key(env):
    client, _ = env
    h = {**H("pro-key"), "Idempotency-Key": "abc-123"}
    a = client.post("/v1/jobs", json=small_spec_dict(), headers=h).json()
    b = client.post("/v1/jobs", json=small_spec_dict(), headers=h).json()
    assert a["id"] == b["id"] and a["created"] and not b["created"]


def test_validation_errors_are_structured(env):
    client, _ = env
    bad = small_spec_dict()
    bad["physics"]["grid"]["nelx"] = 2
    r = client.post("/v1/specs/validate", json=bad, headers=H("pro-key"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_spec"
    assert r.json()["error"]["details"]
    good = client.post("/v1/specs/validate", json=small_spec_dict(), headers=H("pro-key")).json()
    assert good["valid"] and len(good["spec_hash"]) == 64
    conflict = small_spec_dict(optimizer={"method": "minimax", "max_iter": 10})
    r = client.post("/v1/specs/validate", json=conflict, headers=H("pro-key"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_configuration"


def test_cancel_queued_job(env):
    client, store = env
    job_id = client.post("/v1/jobs", json=small_spec_dict(), headers=H("pro-key")).json()["id"]
    r = client.post(f"/v1/jobs/{job_id}/cancel", headers=H("pro-key"))
    assert r.status_code == 202 and r.json()["status"] == "cancelled"
    assert not Worker(store, "w").run_once()
