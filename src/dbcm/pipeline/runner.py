"""The design pipeline: generate → refine (physics-coupled optimization) → deduplicate →
verify → rank. Pure function of the JobSpec (deterministic given the seed)."""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import numpy as np
import scipy

from dbcm import DISCLAIMER, __version__
from dbcm.core.policy import Method
from dbcm.optim.base import Evaluation, OptimizationResult
from dbcm.pipeline.builder import BuiltJob, build, make_optimizer
from dbcm.pipeline.results import encode_field
from dbcm.pipeline.spec import JobSpec
from dbcm.verification.report import STATUS_ORDER, VerificationStatus

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


class JobCancelled(Exception):
    pass


def _downsample(values: list[float], max_points: int = 200) -> list[float]:
    if len(values) <= max_points:
        return [float(v) for v in values]
    idx = np.linspace(0, len(values) - 1, max_points).round().astype(int)
    return [float(values[i]) for i in idx]


def _budget(built: BuiltJob, spec: JobSpec) -> float:
    if built.decision.method is Method.AUGMENTED_LAGRANGIAN:
        return float(max(5, min(30, spec.optimizer.max_iter // 10)) * 40)
    return float(spec.optimizer.max_iter)


def run_job(spec: JobSpec, progress: ProgressFn | None = None, should_cancel: CancelFn | None = None) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    report = progress or (lambda f, m: None)
    built = build(spec)
    gen = spec.generation
    rng = np.random.default_rng(gen.seed)
    X0 = built.initial_designs(gen.n_candidates, rng)
    optimizer = make_optimizer(built.decision.method, spec.optimizer, spec.verification.constraint_tol)
    n = X0.shape[0]
    budget = _budget(built, spec)
    report(0.01, f"method={built.decision.method.value}; optimizing {n} candidate(s)")

    results: list[OptimizationResult] = []
    for i in range(n):
        last = {"t": 0.0}

        def cb(it: int, x: np.ndarray, ev: Evaluation, i: int = i, last: dict[str, float] = last) -> bool:
            now = time.perf_counter()
            if now - last["t"] > 0.5:
                last["t"] = now
                report(0.02 + 0.73 * (i + min(it / budget, 1.0)) / n, f"candidate {i + 1}/{n}, iteration {it}")
            return bool(should_cancel and should_cancel())

        res = optimizer.run(built.problem, X0[i], cb)
        if res.stopped:
            raise JobCancelled
        results.append(res)
        report(0.02 + 0.73 * (i + 1) / n, f"candidate {i + 1}/{n} optimized (f={res.f:.4g})")

    # deduplicate by mean absolute difference of physical fields
    order = np.argsort([r.f for r in results])
    unique: list[tuple[int, np.ndarray, int]] = []   # (result index, field, duplicates)
    for idx in order:
        fld = built.physical_field(results[idx].x)
        dup = None
        for j, (uidx, ufld, _) in enumerate(unique):
            # process parameters are compared in normalized [0,1] coordinates
            a, b = (results[idx].x, results[uidx].x) if built.kind == "process" else (fld, ufld)
            if float(np.mean(np.abs(a - b))) < gen.diversity_threshold:
                dup = j
                break
        if dup is None:
            unique.append((int(idx), fld, 0))
        else:
            u = unique[dup]
            unique[dup] = (u[0], u[1], u[2] + 1)

    candidates: list[dict[str, Any]] = []
    for k, (idx, fld, dups) in enumerate(unique):
        if should_cancel and should_cancel():
            raise JobCancelled
        report(0.75 + 0.23 * k / max(len(unique), 1), f"verifying candidate {k + 1}/{len(unique)}")
        res = results[idx]
        rep = built.verify(res.x, gen.seed + k)
        g = built.grid
        if built.kind == "process":
            field_payload: dict[str, Any] = {"parameters": dict(zip(built.extras["parameter_names"],
                                                                    [float(v) for v in fld], strict=True))}
        else:
            assert g is not None
            field_payload = encode_field(fld, (g.nelx, g.nely), order="element_id = ex*nely + ey")
        candidates.append({
            "source_index": idx,
            "objective_normalized": float(res.f),
            "objective_name": built.objective_name,
            "objective_physical": built.physical_objective(res.x),
            "verification": rep.to_dict(),
            "duplicates_merged": dups,
            "optimization": {
                "method": res.method, "converged": res.converged, "message": res.message,
                "iterations": res.n_iter, "evaluations": res.n_evals,
                "max_linear_violation": res.max_violation,
                "history_f": _downsample([h["f"] for h in res.history]),
                "extras": {k2: v for k2, v in res.extras.items() if k2 != "multipliers"},
            },
            "field_name": built.field_name,
            "field": field_payload,
        })

    candidates.sort(key=lambda c: (STATUS_ORDER[VerificationStatus(c["verification"]["status"])],
                                   c["objective_normalized"]))
    for r, c in enumerate(candidates, start=1):
        c["rank"] = r
    counts = {s.value: sum(1 for c in candidates if c["verification"]["status"] == s.value)
              for s in VerificationStatus}
    elapsed = time.perf_counter() - t0
    report(1.0, "done")
    return {
        "job_name": spec.name,
        "schema_version": spec.schema_version,
        "physics": spec.physics.type,
        "design_kind": built.kind,
        "method": built.decision.as_dict(),
        "grid": None if built.grid is None else {"nelx": built.grid.nelx, "nely": built.grid.nely,
                                                  "element_size": built.grid.h},
        "summary": {
            "candidates_requested": n,
            "candidates_unique": len(candidates),
            "status_counts": counts,
            "best_objective_physical": candidates[0]["objective_physical"] if candidates else None,
            "elapsed_seconds": elapsed,
        },
        "candidates": candidates,
        "certification": "NOT_CERTIFIED",
        "disclaimer": DISCLAIMER,
        "provenance": {
            "spec_hash": spec.spec_hash(),
            "platform_version": __version__,
            "git_sha": os.environ.get("DBCM_GIT_SHA", "unknown"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "seed": gen.seed,
            "started_at": started.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "extras": built.extras,
        },
    }
