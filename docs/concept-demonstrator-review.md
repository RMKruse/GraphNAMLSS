# Concept Demonstrator Colleague Review and Freeze Record

- Review status: reviewed on 2026-11-29; frozen for the Merit Probe phase
- Reviewed revision: `3b11548` (demo code and report generator; later commits
  before the review touch only this record)
- Reviewer: a Methodologically Sympathetic Colleague (name withheld)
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

- Reviewer and date: a Methodologically Sympathetic Colleague (name withheld),
  2026-11-29, at revision `3b11548`. One feedback round.
- Verdict: **Passes all five points.** The colleague explains each point in
  their own words, keeps the `mu` and `sigma` paths apart, and treats neither
  the synthetic metrics nor the deterministic Tracer-Bullet Fit as Merit Probe
  evidence.

The colleague's answers are quoted verbatim below, in four paragraphs; the
second covers review points 2 and 3. Only the link targets were changed: they
pointed to absolute paths on the machine the review ran on and now point to
repo-relative paths. The colleague read this record, including the facilitator
observations, before answering.

### Local predictor teach-back (point 1)

> The local predictor asks what speed we would expect from this sensor’s own
> readings and the calendar. It starts with a baseline and adds one
> contribution per feature, so we can inspect how much a recent speed reading
> moved the forecast. One point the report could make clearer is that the
> demo’s local sigma is constant. Its flat plot is expected. All changes in
> predicted spread come through the graph path.
> [Local-shape review (line 76)](#facilitator-observations)

### `mu`/`sigma` graph-path and Scale Absorption teach-back (points 2 and 3)

> The mu and sigma graph paths use the same summary of neighboring traffic to
> answer two questions. The mu path adjusts the expected speed. The sigma path
> adjusts how widely speeds are predicted to vary around it. In the default
> run, the mu graph adjustment accounted for only about 8% of the downstream
> slowdown. If the forecast stays too fast during congestion, widening its
> spread makes the unexpectedly slow readings less surprising. The sigma
> adjustment can therefore reflect both genuine variability and a missed
> slowdown. The project calls that second effect Scale Absorption.
> [Spillover results (line 44)](../outputs/concept-demo/report/tracer_bullet_evaluation_report.md)

### Graph Contribution Gate interpretation (point 4)

> A Graph Contribution Gate is a multiplier for one parameter’s graph
> adjustment. A zero gate switches that path off. In this deterministic demo,
> the gate is the length of the fitted graph coefficient vector, with its
> direction carried by the normalized graph head. The gate tells us how
> strongly the fit scales that path. To see whether it raises or lowers a
> particular forecast, we need the signed contribution for that observation.
> Gate size alone establishes neither causation nor improved prediction or
> calibration.
> [Gate diagnostics (line 59)](../outputs/concept-demo/report/tracer_bullet_evaluation_report.md)

### Concept Demo Evidence Boundary teach-back (point 5)

> The Concept Demo Evidence Boundary limits the conclusion we can draw. I
> reran the default synthetic demo and could trace a forecast from local
> inputs through both graph adjustments to the reported metrics. That
> demonstrates a working, inspectable model. Whether adding the graph improves
> forecasts on real traffic remains an open empirical question. The METR-LA
> Merit Probe tests it by training matched models with and without the graph
> and comparing their held-out results. This review covered the synthetic demo
> only.
> [Merit Probe comparison (line 5)](adr/0005-use-graph-ablated-graphnamlss-as-merit-probe-reference.md)

### Observations

- **C1, constant local `sigma`.** The report could make clearer that the
  demo's local `sigma` is constant, so its flat plot is expected and all
  changes in predicted spread come through the graph path. This repeats
  facilitator observation F2, and the colleague cites F2's line in this
  record, so it is not independent of the facilitator.
- **Facilitator remark, no action.** The colleague quotes the default run's
  `mu` share of the slowdown (about 8%) but does not mention that the `mu`
  path is seed-dependent: it points the other way on 2 of the 10 declared
  Demo Fixture seeds. That is not one of the five pass criteria, and the
  report already says so and points to `graphnamlss demo-robustness`.

## Bounded action set

Decided on 2026-11-29 from the one feedback round. Every accepted change is a
wording change; none alters the Demo Fixture, the Tracer-Bullet Fit, any
fitted value or the Concept Demo Evidence Boundary and Tracer-Bullet Fit
Disclosure sections.

- **C1 and F2, accepted.** The report's Local Shape Contributions section now
  says that both models use an intercept-only local `sigma` predictor, so the
  `sigma` plot is flat by design: Deterministic NAMLSS predicts one constant
  scale, and Tracer-Bullet GraphNAMLSS varies its predicted scale only through
  the `sigma` graph path.
- **F1, accepted.** Tutorial notebook cells 16 and 21 now say that the `mu`
  graph path is weak and seed-dependent under the Tracer-Bullet Fit, that the
  `sigma` contrast can include Scale Absorption, and that `graphnamlss
  demo-robustness` shows the spread across the declared seeds. The claim of "a
  visible location and scale path" is gone.
- **F3, accepted, wording only.** The Graph Contribution Maps now name their
  population, the test split only; the Spillover Contrasts already state that
  they pool train, validation and test. The maps' population is unchanged.
  `report_summary.json` records it as `graph_contribution_map_splits`.
- **Rejected:** aligning the map and contrast populations, which would change
  the reviewed artifacts; any action on the unmentioned seed dependence; a
  second feedback round.

## Freeze outcome

The Concept Demonstrator is frozen for the Merit Probe phase as of
2026-11-29, at the commit that applies the bounded action set above. Under the
Concept Demonstrator Freeze (`CONTEXT.md`), the Demo Fixture and its declared
seeds (`20250214`–`20250223`), the Tracer-Bullet Fit and the evidence wording
of the Concept Demo Bundle report change only through fixes logged below. Any
other change needs a new colleague review round.

### Post-freeze fixes

None.
