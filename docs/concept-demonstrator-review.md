# Concept Demonstrator Colleague Review and Freeze Record

- Review status: ready for Methodologically Sympathetic Colleague
- Reviewed revision: `3b11548` (demo code and report generator; later commits
  touch only this record)
- Reviewer: pending
- Scope: Guided Demo Path and generated Concept Demo Bundle

## Review guide

From the repository root, run:

```bash
graphnamlss demo --output outputs/concept-demo
```

Open `outputs/concept-demo/report/tracer_bullet_evaluation_report.md` and read
it in the order the README's Guided Demo Path lists, inspecting the linked
local-shape and graph-contribution artifacts. The report's Spillover Contrasts
section points to `graphnamlss demo-robustness --output
outputs/concept-demo-robustness`, which shows the same contrasts across the
declared Demo Fixture seeds. Then explain, without copying the report:

1. What the local additive predictor contributes.
2. How graph information contributes separately to `mu` and `sigma`.
3. Why is the `sigma` spillover contrast not pure heteroskedasticity?
4. What a Graph Contribution Gate does and does not establish.
5. What conclusions are permitted by the Concept Demo Evidence Boundary.

The review passes when the reader can explain all five points, can distinguish
the `mu` and `sigma` paths, and does not treat synthetic metrics or the
deterministic Tracer-Bullet Fit as Merit Probe evidence.

The review is one feedback round: the colleague gives the five explanations in
their own words and any further observations, the facilitator records them
here, and the bounded action set is decided from that round alone.

## Facilitator preflight

On 2026-11-29, at revision `3b11548`:

- The test suite passed (146 tests).
- `graphnamlss demo` completed and produced all four model runs, the generated
  report, local-shape plots, graph-contribution maps, graph gates, metrics,
  predictions, training histories and resolved configurations.
- The report contains, in order: Model Decomposition, Demo Data-Generating
  Story, Local Shape Contributions, Graph Contributions with the Spillover
  Contrasts table and the weak-`mu`-path and Scale Absorption disclosure, Graph
  Gate Diagnostics, Metrics, the Concept Demo Evidence Boundary, Current Concept
  Demonstrator Scope and the Tracer-Bullet Fit Disclosure.
- Default-seed values the colleague will see: gates `mu` 0.8598 and `sigma`
  2.221; spillover-minus-routine gated `mu` contrast −0.177 and gated `sigma`
  contrast +0.510; `gated_mu_share_of_slowdown` 0.083.
- `graphnamlss demo-robustness` completed on the ten declared seeds. Target
  slowdown, target variability and gated `sigma` hold on 10/10 seeds; gated
  `mu` holds on 8/10 (not on 20250217 or 20250218).
  `gated_mu_share_of_slowdown` ranges from −0.017 to 0.084.

An earlier preflight on 2026-08-24, before the training-statistic centering and
the Scale Absorption disclosure, also completed successfully.

## Facilitator observations

Noted while preparing the review, before any colleague feedback. They are
candidate actions for the bounded action set, decided alongside the colleague's
observations; they are not colleague feedback.

- **F1, tutorial notebook `mu` wording.** In
  `notebooks/01_graphnamlss_concept_walkthrough.ipynb`, cell 16 says the `mu`
  graph correction is more negative during spillover, and cell 21 says the
  scenario produces a visible location and scale path. The first holds on the
  default seed and on 8 of 10 declared seeds; neither carries the Scale
  Absorption disclosure the report and README now give. The notebook sits
  outside the review scope, but the README links it.
- **F2, flat local `sigma` shape plot.** Both the Deterministic NAMLSS and the
  Tracer-Bullet GraphNAMLSS use a constant local scale, so
  `report/assets/local_shape_sigma.svg` shows only flat `constant_scale` lines.
  The Local Shape Contributions text presents feature-wise contributions for
  `mu` and `sigma` without saying the local `sigma` predictor is
  intercept-only. This bears on review points 1 and 3: under the Tracer-Bullet
  Fit, scale varies only through the `sigma` graph path.
- **F3, map and contrast populations differ.** The Graph Contribution Maps
  average the test split only, while the Spillover Contrasts table pools train,
  validation and test. The report does not say so, and the two sections sit
  next to each other.

## Colleague review record

- Reviewer and date: pending
- Local predictor teach-back: pending
- `mu`/`sigma` graph-path teach-back: pending
- Scale Absorption teach-back: pending
- Graph Contribution Gate interpretation: pending
- Concept Demo Evidence Boundary teach-back: pending
- Concrete observations: pending
- Suggested communication actions: pending

## Bounded action set

- **Pending:** accept or explicitly reject one bounded set of actions after the
  colleague review, covering the colleague's suggestions and facilitator
  observations F1–F3. Any accepted communication change must preserve the
  Concept Demo Evidence Boundary and Tracer-Bullet Fit Disclosure.

## Freeze outcome

Pending. The Concept Demonstrator is not frozen until the colleague review and
bounded action decision are recorded.
