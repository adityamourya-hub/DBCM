# ADR-0004: Verification semantics are "screening", never "certified"

* Status: accepted
* Date: 2026-12

## Context
Customers in regulated industries may over-trust automated results. Certification depends on
independent validation, test-based allowables, standards and authorities outside the platform's
control.

## Decision
Three statuses only (`PASSED_SCREENING`, `NEEDS_REVIEW`, `FAILED`); a constant
`certification: NOT_CERTIFIED`; the disclaimer embedded in every report and job result;
`required_next_steps` in every report. HARD checks fail the candidate, SOFT checks require review.

## Consequences
* + Legal and reputational risk reduced; the reports are useful as triage evidence in a V&V
  package.
* − Some candidates show `NEEDS_REVIEW` even when an expert would accept them. This is
  deliberate: acceptance is a human decision.
