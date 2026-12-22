# Product and business plan

> Planning document. Prices, conversion rates and market statements below are **hypotheses to
> validate in customer discovery**, not measured facts, unless a source is linked.

## 1. Product

**What the platform sells:** *constraint-satisfying design candidates*. Each candidate comes with
a screening-level verification report that tells the engineer how far to trust it and what must
happen next. It is not a CAD tool and not a certification engine. It sits in front of the
customer's own high-fidelity tools and shrinks their design loop: concept generation in minutes,
then validation in the tools they already qualify against.

| Capability | Customer value |
|---|---|
| Portfolio of diverse candidates per study | real design choice (manufacturability, aesthetics, supply chain), not one "optimal" blob |
| Exact constraint enforcement (projection / ALM) | candidates respect mass and volume budgets and stress limits by construction, at platform fidelity |
| Robust minimax over load scenarios | designs that hold up under the worst case, not the average |
| Independent verification report | triage before expensive FEA/CFD: `FAILED` candidates never reach engineers |
| Provenance (spec hash, versions, seed) | reproducibility and traceability for engineering QA |
| API-first, HPC burst | fits existing PLM/CI pipelines; large studies run on the customer's cluster |

## 2. Target use cases (beachheads)

| Segment | Study type in this platform | Buyer |
|---|---|---|
| **Aerospace & defense tier-2/3 suppliers**, AM service bureaus | bracket and fitting lightweighting with bolt bosses (passive regions), stress limits, multi-load worst case | design engineering lead, AM program manager |
| **Battery packs (EV, stationary storage)** | cold-plate and spreader conductor layouts (heat conduction), hot-spot (`max_field`) objective | thermal engineering lead |
| **Composite structures** | fiber steering for AFP/ATL panels (orthotropic) | composites/stress engineering |
| **Metamaterials / architected materials** | unit-cell stiffness and conduction targets (roadmap: periodic BCs, homogenization) | R&D |
| **Manufacturing processes** | additive manufacturing or curing parameter windows from historical runs (surrogate + trust region + uncertainty) | process / manufacturing engineering |
| **Electromagnetics (electrostatics today)** | permittivity layouts, electrode and capacitor geometry (`energy_max`) | electronics packaging |

## 3. Market landscape (as of December 2026)

* **Incumbent CAE vendors have consolidated.** Siemens completed its acquisition of Altair, the
  maker of the OptiStruct/Inspire topology-optimization tools, on 26 March 2025 at an enterprise
  value of about USD 10 billion, with simulation and industrial AI as the stated rationale.
  Synopsys closed its Ansys acquisition on 17 July 2025. Expect topology optimization and AI
  surrogates to be bundled into large platform suites.
* **AI-native engineering platforms are well funded.** Neural Concept raised USD 100 million in
  December 2025 after reporting four-fold revenue growth over the preceding 18 months, and
  launched an "AI Design Copilot". PhysicsX (London) describes its platform in terms of a
  Simulation Workbench, an AI Workbench and Engineering Applications. One research report counts
  more than 120 startups building AI for CAE, backed by roughly USD 2.3 billion of venture
  capital, as of 2026.
* **Implication for positioning:** do not compete on "AI generates geometry". Compete on
  **trustworthy constraint handling and honest verification**. That means feasible-by-construction
  candidates, explicit refusal of unjustified methods (the Dirac policy), mesh/threshold/uncertainty
  checks and a report a certifying engineer can act on. The second lever is **deployment
  flexibility** (VPC/on-prem/HPC) for export-controlled customers who cannot use multi-tenant SaaS.

## 4. Revenue model

Open core (Apache-2.0 solver and pipeline), with revenue from the service and the enterprise layer.

| Stream | Mechanism | Hypothesis |
|---|---|---|
| **SaaS subscription** | plan tiers enforce grid size, candidates, Monte Carlo depth, concurrency and a monthly compute allowance (`dbcm.service.plans`) | Free → Pro → Enterprise |
| **Metered HPC jobs** | `usage_records` (compute-seconds × cells × candidates) billed above the allowance | per compute-hour, with margin over cloud cost |
| **Verification services** | partner network re-analyzes shortlisted candidates in the customer's qualified solver and produces a V&V package | fixed fee per design family |
| **Enterprise / sovereign deployment** | single-tenant VPC or on-prem, SSO, audit export, support SLA | annual license |

Illustrative tiers to test in discovery:

| Plan | Limits (as implemented) | Illustrative price |
|---|---|---|
| Free | 3 600 cells, 2 candidates, 8 MC samples, 1 concurrent job, 30 compute-min/month | $0 (lead generation, education) |
| Pro | 40 000 cells, 8 candidates, 64 MC samples, 4 concurrent, 10 compute-h/month | $300–800 per seat per month |
| Enterprise | 250 000 cells, 64 candidates, 1 024 MC samples, 32 concurrent, metered | $50k–250k per year + usage |

## 5. Unit economics (measured compute, assumed prices)

Measured on 2 vCPU with single-threaded BLAS (`docs/architecture.md`): a complete 80×40,
4-candidate study with verification takes about 29 vCPU-seconds. At an **assumed** $0.05 per
vCPU-hour (substitute your negotiated rate), that is about $0.0004 of compute per study. A fully
used Pro allowance (10 compute-hours) costs about $0.50 per month.

Implications:

1. In 2-D, compute is negligible. Cost of goods is dominated by support, storage and the
   verification services. Gross margin is driven by the software, not the cloud bill.
2. Moving to 3-D production problems (roadmap) multiplies compute cost by orders of magnitude.
   At that point metered HPC pricing and KEDA scale-to-demand become material to margin. That
   is why the metering and the queue-depth autoscaling exist from day one.

## 6. Go-to-market

1. **Design partners (months 0–6):** three to five suppliers across two beachheads (aerospace
   brackets, battery cold plates). Free Enterprise pilot in exchange for benchmark data and a
   case study. Success metric: number of candidates per study that pass the customer's own FEA,
   and engineering hours saved per design iteration.
2. **Product-led funnel:** a free tier plus public example specs and notebooks; the open-core
   repository builds credibility with technical buyers.
3. **Channel:** AM service bureaus and engineering consultancies resell studies and verification.
4. **Integrations:** CAD export (STL/STEP via level-set smoothing, roadmap), PLM connectors and
   CI-style "design regression" runs through the API.

## 7. Claims policy (marketing and sales)

* Never market results as "physics-certified", "certified", "validated" or "flight-ready".
  Approved wording: *"constraint-satisfying at platform fidelity; screening-level verification
  included; certification requires independent validation."*
* Do not call design optimization "Dirac-bracket optimization". Dirac corrections are applied
  only to Hamiltonian dynamics with second-class constraints, such as constrained MD, and the API
  reports `dirac_correction: false` everywhere else.
* Every customer deliverable carries the disclaimer embedded in the result JSON.

## 8. Key risks

| Risk | Mitigation |
|---|---|
| Incumbents bundle "good-enough" topology optimization | lead on verification transparency, deployment flexibility and API/HPC integration |
| Customers over-trust screening results | conservative status semantics, `required_next_steps` in every report, claims policy, contract language |
| 2-D scope limits enterprise value | 3-D roadmap (hexahedral FEM, matrix-free multigrid, GPU) with the same spec and verification contract |
| Export control (ITAR/EAR) blocks SaaS for defense work | single-tenant VPC/on-prem deployment, data-residency options (see `security.md`) |

## Sources

* [Siemens: completion of the Altair acquisition (press release, 26 March 2025)](https://news.siemens.com/es-es/siemens-altair-engineering-closing/)
* [Synopsys: completion of the Ansys acquisition (press release, 17 July 2025)](https://news.synopsys.com/2025-07-17-Synopsys-Completes-Acquisition-of-ANSYS)
* [ABI Research: investments in AI-native simulation (Neural Concept funding)](https://www.abiresearch.com/market-research/insight/7788656-investments-in-ai-native-simulation-unveil?hsLang=en)
* [engineering.com: Neural Concept launches AI Design Copilot](https://www.engineering.com/neural-concept-launches-ai-design-copilot-for-engineers/)
* [Contrary Research: PhysicsX report](https://research.contrary.com/report/physicsx)
* [Contrary Research: PhysicsX company profile (AI-for-CAE startup count)](https://research.contrary.com/company/physicsx)
