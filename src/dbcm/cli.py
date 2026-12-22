"""Command-line interface: ``dbcm validate | run | serve | worker | keys | version``."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from dbcm import __version__

if TYPE_CHECKING:
    from dbcm.pipeline.spec import JobSpec


def _load_spec(path: str) -> JobSpec:
    from dbcm.pipeline.spec import JobSpec

    return JobSpec.model_validate_json(Path(path).read_text())


def cmd_validate(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from dbcm.pipeline.builder import build

    try:
        spec = _load_spec(args.spec)
    except ValidationError as exc:
        print(exc, file=sys.stderr)
        return 2
    built = build(spec)
    print(json.dumps({
        "valid": True,
        "name": spec.name,
        "physics": spec.physics.type,
        "cells": spec.cells,
        "spec_hash": spec.spec_hash(),
        "method": built.decision.as_dict(),
    }, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from dbcm.pipeline.runner import run_job

    spec = _load_spec(args.spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def progress(frac: float, msg: str) -> None:
        if not args.quiet:
            print(f"[{frac * 100:5.1f}%] {msg}", file=sys.stderr)

    result = run_job(spec, progress)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(f"\n{result['job_name']}  method={result['method']['method']}  "
          f"elapsed={result['summary']['elapsed_seconds']:.1f}s")
    print(f"{'rank':>4}  {'status':<17} {'objective':>14}  iters  converged")
    for c in result["candidates"]:
        print(f"{c['rank']:>4}  {c['verification']['status']:<17} {c['objective_physical']:>14.6g}  "
              f"{c['optimization']['iterations']:>5}  {c['optimization']['converged']}")
    print(f"\ncertification: {result['certification']} — {result['disclaimer']}")
    if args.plot and result["grid"] is not None:
        from dbcm.viz import plot_candidates, plot_history

        plot_candidates(result, out / "candidates.png")
        plot_history(result, out / "history.png")
        print(f"plots written to {out}/candidates.png and {out}/history.png")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("dbcm.service.app:create_app", factory=True, host=args.host, port=args.port,
                workers=args.workers, log_config=None, proxy_headers=True)
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    from dbcm.service.config import Settings
    from dbcm.service.worker import Worker

    settings = Settings.from_env()
    worker = Worker.from_settings(settings)
    if args.metrics_port:
        from prometheus_client import start_http_server

        from dbcm.service.metrics import REGISTRY

        start_http_server(args.metrics_port, registry=REGISTRY)
    if args.once:
        worker.run_once()
    else:
        worker.run_forever()
    return 0


def cmd_keys(args: argparse.Namespace) -> int:
    key = "dbcm_" + secrets.token_urlsafe(32)
    entry = {"sha256": hashlib.sha256(key.encode()).hexdigest(), "tenant_id": args.tenant, "plan": args.plan}
    print(json.dumps({"api_key": key, "keys_file_entry": entry}, indent=2))
    print("Store the api_key securely; only the sha256 entry belongs in the keys file.", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dbcm", description="DBCM physics-constrained generative design")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate a job spec and show the selected method")
    v.add_argument("spec")
    v.set_defaults(fn=cmd_validate)
    r = sub.add_parser("run", help="run a job spec locally")
    r.add_argument("spec")
    r.add_argument("-o", "--out", default="dbcm-output")
    r.add_argument("--plot", action="store_true")
    r.add_argument("-q", "--quiet", action="store_true")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("serve", help="start the REST API")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--workers", type=int, default=1)
    s.set_defaults(fn=cmd_serve)
    w = sub.add_parser("worker", help="start a job worker")
    w.add_argument("--once", action="store_true", help="process at most one job and exit")
    w.add_argument("--metrics-port", type=int, default=0)
    w.set_defaults(fn=cmd_worker)
    k = sub.add_parser("keys", help="API key management")
    ksub = k.add_subparsers(dest="keys_cmd", required=True)
    kc = ksub.add_parser("create", help="generate a new API key")
    kc.add_argument("--tenant", required=True)
    kc.add_argument("--plan", choices=["free", "pro", "enterprise"], default="free")
    kc.set_defaults(fn=cmd_keys)
    ver = sub.add_parser("version")
    ver.set_defaults(fn=lambda a: print(__version__) or 0)
    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
