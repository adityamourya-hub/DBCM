import threading
from datetime import timedelta

from sqlalchemy import update

from dbcm.pipeline import JobSpec
from dbcm.service.store import JobStore, jobs, utcnow

from conftest import small_spec_dict


def _store(url):
    return JobStore(url)


def test_idempotent_create_and_tenant_scoping(db_url):
    st = _store(db_url)
    spec = JobSpec.model_validate(small_spec_dict())
    a, created_a = st.create_job("t1", spec, idempotency_key="k1")
    b, created_b = st.create_job("t1", spec, idempotency_key="k1")
    c, created_c = st.create_job("t2", spec, idempotency_key="k1")
    assert created_a and not created_b and created_c
    assert a.id == b.id != c.id
    assert st.get_job(a.id, "t2") is None
    assert st.count_active("t1") == 1


def test_concurrent_claims_never_double_assign(db_url):
    st = _store(db_url)
    spec = JobSpec.model_validate(small_spec_dict())
    ids = {st.create_job("t", spec)[0].id for _ in range(12)}
    claimed: list[str] = []
    lock = threading.Lock()

    def worker(n):
        while True:
            job = st.claim_next(f"w{n}")
            if job is None:
                return
            with lock:
                claimed.append(job.id)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(claimed) == sorted(ids)
    assert len(set(claimed)) == len(claimed)


def test_priority_order_and_lifecycle(db_url):
    st = _store(db_url)
    spec = JobSpec.model_validate(small_spec_dict())
    low, _ = st.create_job("t", spec, priority=0)
    high, _ = st.create_job("t", spec, priority=10)
    job = st.claim_next("w")
    assert job.id == high.id and job.status == "running" and job.attempts == 1
    assert st.heartbeat(job.id, "w", 0.5, "half") is False
    assert st.complete(job.id, "w", {"ok": True}, 1.5)
    assert not st.complete(job.id, "w", {"ok": True}, 1.5)  # cannot finish twice
    done = st.get_job(job.id)
    assert done.status == "succeeded" and done.progress == 1.0
    assert st.usage_summary("t", utcnow() - timedelta(days=1))["compute_seconds"] == 1.5
    # cancel queued job immediately; running job via flag
    assert st.request_cancel(low.id, "t").status == "cancelled"


def test_cancel_running_and_stale_recovery(db_url):
    st = _store(db_url)
    spec = JobSpec.model_validate(small_spec_dict())
    j, _ = st.create_job("t", spec)
    run = st.claim_next("w1")
    st.request_cancel(j.id, "t")
    assert st.heartbeat(run.id, "w1", 0.1, "x") is True
    j2, _ = st.create_job("t", spec)
    st.claim_next("w2")
    with st.engine.begin() as c:  # simulate a dead worker
        c.execute(update(jobs).where(jobs.c.id == j2.id).values(heartbeat_at=utcnow() - timedelta(hours=1)))
    assert st.requeue_stale(60, max_attempts=3) == 1
    assert st.get_job(j2.id).status == "queued"
    with st.engine.begin() as c:
        c.execute(update(jobs).where(jobs.c.id == j2.id).values(status="running", attempts=3,
                                                                  heartbeat_at=utcnow() - timedelta(hours=1)))
    st.requeue_stale(60, max_attempts=3)
    assert st.get_job(j2.id).status == "failed"
