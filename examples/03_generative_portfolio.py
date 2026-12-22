"""Run a job spec through the full pipeline: generate → refine → verify → rank."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import _style  # noqa: F401

from dbcm.pipeline import JobSpec, run_job
from dbcm.viz import plot_candidates

name = sys.argv[1] if len(sys.argv) > 1 else "cantilever_bracket"
spec = JobSpec.model_validate_json((ROOT / "examples" / "specs" / f"{name}.json").read_text())
result = run_job(spec, lambda f, m: print(f"[{f * 100:5.1f}%] {m}"))
print(json.dumps(result["summary"], indent=2))
for c in result["candidates"]:
    failed = [ch["name"] for ch in c["verification"]["checks"] if not ch["passed"]]
    print(f"#{c['rank']} {c['verification']['status']:<17} {c['objective_name']}={c['objective_physical']:.4g} "
          f"flags={failed}")
out = plot_candidates(result, ROOT / "docs" / "images" / f"{name}_candidates.png")
print("figure →", out)
