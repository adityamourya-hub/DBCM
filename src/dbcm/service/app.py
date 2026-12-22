"""REST API: multi-tenant submission, status, results, cancellation, usage and ops endpoints."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from dbcm import DISCLAIMER, __version__
from dbcm.core.policy import PolicyError
from dbcm.pipeline.builder import decide_method
from dbcm.pipeline.spec import JobSpec
from dbcm.service import metrics as m
from dbcm.service.auth import KeyRing, Tenant, extract_key
from dbcm.service.config import Settings
from dbcm.service.logging import configure_logging, log, request_id_var, tenant_var
from dbcm.service.plans import AdmissionError, check_capacity, check_spec_against_plan
from dbcm.service.store import JobStore, month_start
from dbcm.service.worker import InlineWorkerPool

logger = logging.getLogger("dbcm.api")
STATUS_PATTERN = "^(queued|running|succeeded|failed|cancelled)$"


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


def _error(status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body: dict[str, Any] = {"error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status, content=body)


def tenant_dep(request: Request, x_api_key: Annotated[str | None, Header()] = None,
               authorization: Annotated[str | None, Header()] = None) -> Tenant:
    keyring: KeyRing = request.app.state.keyring
    t = keyring.authenticate(extract_key(x_api_key, authorization))
    if t is None:
        raise ApiError(401, "unauthorized", "Missing or invalid API key.")
    tenant_var.set(t.tenant_id)
    return t


TenantDep = Annotated[Tenant, Depends(tenant_dep)]


def create_app(settings: Settings | None = None, store: JobStore | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level, settings.log_json)
    store = store or JobStore(settings.database_url)
    keyring = KeyRing(settings.api_keys)
    pool = InlineWorkerPool(store, settings.inline_workers, settings) if settings.inline_workers > 0 else None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if pool:
            pool.start()
        log(logger, logging.INFO, "api started", version=__version__, environment=settings.environment,
            inline_workers=settings.inline_workers, tenants=len(settings.api_keys))
        yield
        if pool:
            pool.stop()

    app = FastAPI(
        title="DBCM Physics-Constrained Generative Design API",
        version=__version__,
        description="Submit design studies, retrieve constraint-satisfying candidates with screening-level "
                    "verification reports. Results are NOT certified. " + DISCLAIMER,
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.settings = settings
    app.state.keyring = keyring
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"],
                           allow_headers=["*"])

    # ------------------------------------------------------------- middleware
    @app.middleware("http")
    async def observability(request: Request, call_next: Any) -> Response:
        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        request_id_var.set(rid)
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > settings.max_request_bytes:
            resp: Response = _error(413, "payload_too_large",
                                    f"Request body exceeds {settings.max_request_bytes} bytes.")
        else:
            t0 = time.perf_counter()
            resp = await call_next(request)
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            m.HTTP_LATENCY.labels(request.method, path).observe(time.perf_counter() - t0)
            m.HTTP_REQUESTS.labels(request.method, path, str(resp.status_code)).inc()
        resp.headers["x-request-id"] = rid
        resp.headers["x-content-type-options"] = "nosniff"
        return resp

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return _error(422, "invalid_spec", "Request body failed validation.", details)

    def admission(spec: JobSpec, tenant: Tenant, capacity: bool) -> dict[str, Any]:
        try:
            check_spec_against_plan(spec, tenant.plan)
            if capacity:
                check_capacity(tenant.plan, store.count_active(tenant.tenant_id),
                               store.usage_seconds_since(tenant.tenant_id, month_start()))
            decision = decide_method(spec)
        except AdmissionError as e:
            m.JOBS_REJECTED.labels(e.code).inc()
            raise ApiError(e.status, e.code, e.message) from e
        except (PolicyError, ValueError) as e:
            m.JOBS_REJECTED.labels("policy").inc()
            raise ApiError(422, "unsupported_configuration", str(e)) from e
        return decision.as_dict()

    # ------------------------------------------------------------------- ops
    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["ops"])
    def readyz() -> JSONResponse:
        try:
            store.ping()
        except Exception as e:  # pragma: no cover
            return _error(503, "not_ready", f"database unavailable: {type(e).__name__}")
        return JSONResponse({"status": "ready"})

    @app.get("/metrics", tags=["ops"])
    def metrics() -> Response:
        try:
            counts = store.status_counts()
            m.QUEUE_DEPTH.set(counts.get("queued", 0))
            m.JOBS_RUNNING.set(counts.get("running", 0))
        except Exception:  # pragma: no cover
            logger.exception("metrics refresh failed")
        return Response(generate_latest(m.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    # ---------------------------------------------------------------- account
    @app.get("/v1/account", tags=["account"])
    def account(tenant: TenantDep) -> dict[str, Any]:
        since = month_start()
        used = store.usage_summary(tenant.tenant_id, since)
        return {"tenant_id": tenant.tenant_id, "plan": tenant.plan.as_dict(),
                "active_jobs": store.count_active(tenant.tenant_id),
                "usage_this_month": {**used, "period_start": since.isoformat() + "Z"}}

    # ------------------------------------------------------------------- jobs
    @app.post("/v1/specs/validate", tags=["jobs"])
    def validate_spec(spec: JobSpec, tenant: TenantDep) -> dict[str, Any]:
        decision = admission(spec, tenant, capacity=False)
        return {"valid": True, "spec_hash": spec.spec_hash(), "cells": spec.cells, "method": decision}

    @app.post("/v1/jobs", status_code=202, tags=["jobs"])
    def submit(spec: JobSpec, tenant: TenantDep, response: Response,
               idempotency_key: Annotated[str | None, Header(max_length=128)] = None) -> dict[str, Any]:
        decision = admission(spec, tenant, capacity=idempotency_key is None or
                             store._by_idempotency(tenant.tenant_id, idempotency_key) is None)
        rec, created = store.create_job(tenant.tenant_id, spec, tenant.plan.priority, idempotency_key)
        if created:
            m.JOBS_SUBMITTED.labels(spec.physics.type, tenant.plan.name).inc()
            log(logger, logging.INFO, "job submitted", job_id=rec.id, physics=spec.physics.type, cells=spec.cells)
        response.headers["Location"] = f"/v1/jobs/{rec.id}"
        return {**rec.summary(), "method": decision, "created": created}

    @app.get("/v1/jobs", tags=["jobs"])
    def list_jobs(tenant: TenantDep, status: Annotated[str | None, Query(pattern=STATUS_PATTERN)] = None,
                  limit: Annotated[int, Query(ge=1, le=200)] = 50,
                  offset: Annotated[int, Query(ge=0)] = 0) -> dict[str, Any]:
        recs = store.list_jobs(tenant.tenant_id, status, limit, offset)
        return {"jobs": [r.summary() for r in recs], "limit": limit, "offset": offset}

    def _get(job_id: str, tenant: Tenant) -> Any:
        rec = store.get_job(job_id, tenant.tenant_id)
        if rec is None:  # same response for "missing" and "other tenant's" job
            raise ApiError(404, "not_found", f"Job {job_id} not found.")
        return rec

    @app.get("/v1/jobs/{job_id}", tags=["jobs"])
    def get_job(job_id: str, tenant: TenantDep) -> dict[str, Any]:
        return _get(job_id, tenant).summary()

    @app.get("/v1/jobs/{job_id}/spec", tags=["jobs"])
    def get_spec(job_id: str, tenant: TenantDep) -> dict[str, Any]:
        return json.loads(_get(job_id, tenant).spec_json)

    @app.get("/v1/jobs/{job_id}/result", tags=["jobs"])
    def get_result(job_id: str, tenant: TenantDep) -> Response:
        rec = _get(job_id, tenant)
        if rec.status != "succeeded":
            raise ApiError(409, "result_not_available", f"Job is {rec.status}; results exist only for succeeded jobs.",
                           {"status": rec.status, "error": rec.error})
        return Response(rec.result_json or "{}", media_type="application/json")

    @app.post("/v1/jobs/{job_id}/cancel", status_code=202, tags=["jobs"])
    def cancel(job_id: str, tenant: TenantDep) -> dict[str, Any]:
        _get(job_id, tenant)
        rec = store.request_cancel(job_id, tenant.tenant_id)
        assert rec is not None
        return rec.summary()

    return app
