"""Minimal API client: submit a spec, poll, download the result.

Usage:
    DBCM_URL=http://localhost:8000 DBCM_API_KEY=... \
        python examples/06_api_client.py examples/specs/cantilever_bracket.json
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

import httpx

url = os.environ.get("DBCM_URL", "http://localhost:8000")
headers = {"X-API-Key": os.environ["DBCM_API_KEY"], "Idempotency-Key": str(uuid.uuid4())}
spec = json.loads(Path(sys.argv[1]).read_text())

with httpx.Client(base_url=url, headers=headers, timeout=30) as client:
    v = client.post("/v1/specs/validate", json=spec)
    v.raise_for_status()
    print("method:", v.json()["method"]["method"], "-", v.json()["method"]["rationale"])
    job = client.post("/v1/jobs", json=spec).json()
    print("submitted", job["id"])
    while True:
        st = client.get(f"/v1/jobs/{job['id']}").json()
        print(f"  {st['status']:<10} {st['progress'] * 100:5.1f}%  {st.get('progress_message') or ''}")
        if st["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(2)
    if st["status"] == "succeeded":
        result = client.get(f"/v1/jobs/{job['id']}/result").json()
        Path("result.json").write_text(json.dumps(result, indent=1))
        for c in result["candidates"]:
            print(f"#{c['rank']} {c['verification']['status']} {c['objective_name']}={c['objective_physical']:.4g}")
        print("certification:", result["certification"])
