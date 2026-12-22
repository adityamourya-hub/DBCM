# ADR-0001: NumPy/SciPy core with hand-derived adjoints

* Status: accepted
* Date: 2026-12

## Context
The solvers need exact, cheap gradients for design fields with 10³–10⁵ variables. The options
were an autodiff framework (JAX, PyTorch) or hand-derived discrete adjoints on top of SciPy
sparse linear algebra.

## Decision
Use NumPy/SciPy with discrete adjoints. Each response's gradient costs at most one extra solve
with a reused LU factorization. Every adjoint is verified against finite differences in CI.

## Consequences
* + Small dependency footprint and deterministic CPU results that are easy to audit for
  engineering QA; images stay small.
* + The cost of one gradient is explicit and predictable.
* − Each new response needs a derived adjoint and a test.
* − No GPU yet. A JAX/CuPy backend behind the same solver interface is on the roadmap for 3-D.
