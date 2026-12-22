# Contributing

1. `pip install -e ".[all]"` and `pre-commit install`
2. Branch from `main`; keep PRs focused.
3. `make check` must pass: ruff, mypy and pytest.
4. **New physics responses need an adjoint test** in `tests/test_adjoints.py` (directional
   finite-difference check, rel. error < 5e-4).
5. **New constraint-enforcement methods** go through `dbcm.core.policy`. Never apply a Dirac
   correction outside second-class Hamiltonian systems (ADR-0002).
6. **Verification semantics** follow ADR-0004. Nothing may emit a "certified" status.
7. Changes to the JobSpec schema need a `schema_version` bump plan and API docs.
8. Update `CHANGELOG.md`.
