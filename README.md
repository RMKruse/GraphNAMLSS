# GraphNAMLSS

GraphNAMLSS is a research project for distributional regression on graph-structured observations. The core idea is to preserve the local interpretability of NAMLSS-style additive predictors while adding graph-derived information to the distributional parameters.

For a detailed collaborator-facing explanation of the research and development plan, see `RESEARCH_PLAN.md`.

## Plain Pyproject Workflow

GraphNAMLSS uses a plain `pyproject.toml` workflow with editable installs. It does not require Poetry, uv, or another tool-specific environment manager.

From a clean checkout:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
```

The repo includes `.python-version` with `3.12` so Python version managers use the PyTorch-compatible development runtime by default. If `python3.12` is not available, install Python 3.12 first rather than creating the environment with a newer interpreter.

The mandatory runtime dependencies stay minimal for package imports. PyYAML backs the Simple Experiment Config loader, and the `dev` extra installs the test runner plus PyTorch so graph-model tests run in the standard development environment.

## Guided Demo Path

The Guided Demo Path gives a Methodologically Sympathetic Colleague one command
and one primary report for understanding the Concept Demonstrator. From the
repository root with the development environment active, run:

```bash
graphnamlss demo --output outputs/concept-demo
```

The command writes the complete Concept Demo Bundle under
`outputs/concept-demo`. When it finishes, open the primary generated report at
`outputs/concept-demo/report/tracer_bullet_evaluation_report.md`.

Read that report in this order:

1. **Model Decomposition** — start with how the local additive predictor and
   graph contribution combine for each distributional parameter.
2. **Local Shape Contributions** — inspect
   `report/assets/local_shape_mu.svg` and
   `report/assets/local_shape_sigma.svg` to see the local additive effects for
   location and scale.
3. **Graph Contributions** — compare
   `report/assets/graph_contribution_mu.svg` and
   `report/assets/graph_contribution_sigma.svg`, then use
   `runs/tracer-bullet-graph-namlss/graph_contributions.json` for the underlying
   values. Its Spillover Contrasts table shows this run's spillover-minus-routine
   contrasts: under the Tracer-Bullet Fit the `mu` graph path is weak and
   seed-dependent, the `sigma` contrast may include Scale Absorption, and
   `graphnamlss demo-robustness` shows the spread across seeds.
4. **Graph Gate Diagnostics** — inspect
   `runs/tracer-bullet-graph-namlss/graph_gates.json` to see the
   parameter-specific graph reliance diagnostic. In the deterministic
   Tracer-Bullet Fit, each gate is the fitted graph coefficient-vector magnitude
   after the corresponding graph head is normalized to unit L2 norm. This makes
   the head/gate decomposition identifiable, but it is not an end-to-end
   optimizer-trained gate.
5. **Metrics** — use the report table for the compact comparison and each
   model's `metrics.json` under `runs/` for its recorded values.
6. **Concept Demo Evidence Boundary** — finish with the limits on what the
   synthetic run can establish before interpreting any result.

The Concept Demo Bundle uses a synthetic Demo Fixture and a lightweight
deterministic Tracer-Bullet Fit so colleagues can inspect the full modeling idea
without downloading benchmark data. Synthetic demo metrics are sanity checks:
they show that the experiment contract, model paths, artifacts, and report run
end to end. They are not evidence that GraphNAMLSS outperforms baselines or
improves calibration on real traffic data.

This Concept Demonstrator is not the METR-LA Merit Probe. Its Tracer-Bullet Fit
does not satisfy the Merit Probe Training Standard, which requires an
optimizer-trained GraphNAMLSS evaluated on the real METR-LA benchmark. Use the
demo to judge whether the decomposition is coherent and inspectable, not to
make an empirical merit claim.

### Current Concept Demonstrator Scope

The Concept Demonstrator does not implement Bayesian graph streams, structural
uncertainty experiments, or medical application results. GAMLSS and BAMLSS
remain future Statistical Baseline integrations through External Code Adapters;
they are not completed Concept Demo Bundle requirements.

The colleague review guide and freeze record live in
`docs/concept-demonstrator-review.md`.

## Tutorial Notebook

The reader-facing tutorial notebook at
`notebooks/01_graphnamlss_concept_walkthrough.ipynb` develops the Concept
Demonstrator from the synthetic traffic story through the local and graph
predictor components to numerical checks and visual results. It calls the
package's demo path and consumes saved artifacts instead of reimplementing model
logic in notebook cells.

Install the notebook dependencies and open it from the repository root:

```bash
python -m pip install -e ".[notebook]"
python -m jupyter lab notebooks/01_graphnamlss_concept_walkthrough.ipynb
```

For a reproducibility check, execute the notebook top-to-bottom:

```bash
python -m jupyter nbconvert --execute --to notebook --inplace \
  notebooks/01_graphnamlss_concept_walkthrough.ipynb
```

## Concept Demo Robustness Probe

The Concept Demo Robustness Probe reruns the Concept Demo Bundle over a declared
set of ten Demo Fixture seeds (20250214 through 20250223). For each seed it
checks whether the Localized Congestion Spillover Demo Scenario reads the same
way. Downstream targets should be slower and more variable during spillover,
and the gated `sigma` graph contribution more positive than in routine traffic.
The probe also records whether the gated `mu` graph contribution is more
negative, and `gated_mu_share_of_slowdown`: the share of the standardized
slowdown that the gated `mu` contrast carries, per seed and as a minimum and
maximum across seeds. Both are reported, not enforced, because the `mu` graph
path is weak and seed-dependent under the Tracer-Bullet Fit.

```bash
graphnamlss demo-robustness --output outputs/concept-demo-robustness
```

Each seed's bundle is written to `seeds/seed-<n>/`, and the single summary is
`concept_demo_robustness_summary.json`. Failed seeds and checks that do not hold
are kept in the summary, never dropped. Multi-seed synthetic robustness is a
teaching sanity check: it is not METR-LA Merit Probe evidence and cannot
support the Further-Investment Gate.

## Simple Experiment Config Dry Run

The first tracer-bullet experiment contract is a YAML-backed Simple Experiment Config. The sample config validates the METR-LA tracer setup without downloading METR-LA or starting training:

```bash
graphnamlss dry-run --config configs/tracer_bullet.yaml
```

The dry run prints the resolved dataset, temporal split, feature, model, optimizer, and output settings. It also creates the configured output directory and writes `resolved_config.json` there so the run settings are auditable.

## Synthetic Traffic Fixture

Fast tests can use `graphnamlss.testing.load_synthetic_traffic_fixture()` for a tiny deterministic traffic-style fixture. It contains multiple sensors, multiple five-minute time points, lagged local covariates, neighbor traffic summaries, missingness cases, and a small physical adjacency structure.

This fixture is test data, not a scientific benchmark. It exists to exercise splitting, lagging, adjacency handling, likelihood, model, metric, and smoke-run code paths without downloading METR-LA or using network access.

## Explicit PyG Dependency Policy

PyTorch and PyTorch Geometric dependencies stay explicit. They are optional for the initial package import, but graph experiments should install the PyG extra in the project environment:

```bash
python -m pip install -e ".[dev,pyg]"
```

The plain development path uses Python 3.12 and expects `torch>=2.5`. The PyG path adds `torch-geometric>=2.6`. If your platform needs a CPU- or CUDA-specific PyTorch wheel, install the matching PyTorch wheel first using the official PyTorch instructions, then install the editable PyG extra above. Record the exact Python, PyTorch, PyTorch Geometric, and accelerator versions with any experiment output.

The package is intentionally self-contained under `src/graphnamlss`. Reuse from existing NAMLSS or BANDS code should happen only through a narrow, documented external-code adapter boundary.

In standard NAMLSS, each distributional parameter has an additive predictor:

```text
eta_k(i) = beta_k0 + sum_j f_kj(x_ij)
```

GraphNAMLSS extends this family by letting graph information affect the predictors for parameters such as location and scale:

```text
eta_k(i) = local_NAMLSS_k(x_i) + graph_k(i)
```

The project treats GraphNAMLSS as a model family, not one fixed architecture. The goal is to compare how graph information should enter the distributional model and whether graph structure helps some distributional parameters more than others.

## Main Research Questions

1. Does graph information improve distributional calibration beyond a strong local NAMLSS baseline?
2. Does graph information help scale or dispersion differently than location or mean?
3. How much interpretability is preserved compared with a non-additive distributional GNN?
4. Is a shared graph representation sufficient, or do distributional parameters need separate graph representations?
5. Are simple graph-derived covariates enough, or is learned graph representation useful?

## Primary Experiment Matrix

The primary matrix crosses three experimental factors under one canonical base configuration:

```text
Graph Representation Sharing:
- shared graph representation
- per-parameter graph representations

Graph Injection Strategy:
- additive graph contribution
- graph-aware shape functions

Graph Stream Self-Feature Access:
- neighbor-focused graph information
- self-inclusive graph information
```

This gives a 2x2x2 comparison. The first report should include a same-recipe comparison and a parameter-matched check so larger per-parameter or self-inclusive models are not mistaken for inherently better architectures.

## First Milestone

The first implementation is intentionally narrower than the final matrix:

```text
dataset: METR-LA
task: 15-minute-ahead traffic speed prediction
distribution: Gaussian location-scale
split: temporal train/validation/test
graph: dataset-provided physical traffic adjacency
model: deterministic shared-encoder additive GraphNAMLSS
encoder: GraphSAGE-style message passing
```

This tracer-bullet slice validates the data pipeline, likelihood, metrics, contribution plots, and calibration outputs before adding Bayesian graph weights or the full primary matrix.

The first GraphNAMLSS cell is:

```text
eta_k(i,t) =
  intercept_k
  + sum_j centered_local_shape_kj(x_ij,t)
  + alpha_k * centered_graph_contribution_k(i,t)
```

where `alpha_k` is a learned per-parameter graph contribution gate. The scale parameter uses a positive link:

```text
sigma = softplus(eta_sigma) + epsilon
```

## Traffic Benchmark

The traffic benchmark starts with METR-LA and then replicates on PEMS-BAY.

### METR-LA Merit Probe Evidence Contract

The METR-LA Merit Probe is the first real-data evidence gate after the Concept
Demonstrator. Its machine-readable contract lives at
`configs/metr_la_merit_probe.yaml` and is validated by
`load_merit_probe_evidence_contract`.

The primary comparison is Graph-Ablated GraphNAMLSS versus optimizer-trained
Tracer-Bullet GraphNAMLSS (ADR 0005): the reference is the candidate with its
graph stream removed, trained by the identical recipe and paired by seed.
Deterministic NAMLSS serves only as a training sanity floor in the qualifying
run, never as Merit Probe evidence.
Distributional GNN is secondary distributional context; Point GNN is a
point-accuracy guardrail rather than a distributional peer. The
Further-Investment Gate looks first for an NLL or CRPS signal while treating
coverage, PIT, MAE, and RMSE as guardrails.

The Merit Probe candidate must come from an optimizer-trained GraphNAMLSS path.
The deterministic Tracer-Bullet Fit is limited to the Concept Demonstrator and
cannot supply evidence for the Further-Investment Gate. The named follow-up path
is `optimizer_trained_graph_namlss_training`; ADR 0004 records the rationale and
scope limits.

If that signal is unclear, the next step is diagnosis—not PEMS-BAY replication,
the full Primary Experiment Matrix, Bayesian graph streams, or medical
applications. PEMS-BAY becomes the Replication Gate only after a promising
METR-LA Merit Probe.

### METR-LA Merit Probe Primary Comparison

One command trains both primary arms for one seed under one protocol:

```bash
graphnamlss primary-comparison --config configs/metr_la_primary_comparison.yaml \
  --seed 0 --test-partition sealed
```

`configs/metr_la_primary_comparison.yaml` holds everything the arms share:
the METR-LA artifacts, temporal split, features, missingness and scaling
policies, horizon and run recipe. It has no model section. The evidence
contract names the two arms, and both train through
`optimizer_trained_graph_namlss_training` with the same seed. The METR-LA
artifacts are loaded once for both arms, scaling is fit on the training
partition, and each arm selects its own checkpoint by its own validation NLL.
The command stops before training when a required artifact is missing.
Reading the canonical `metr-la.h5` needs pandas and PyTables from the
traffic extra: `python -m pip install -e ".[dev,traffic]"`.

`--test-partition sealed` keeps the Sealed Test Partition: each arm prepares,
scores and writes only the train and validation partitions, and its provenance
records that the test partition stayed sealed. `--test-partition evaluated`
also scores the test partition, after each arm's checkpoint is selected. Only
a seed in the Gate Seed Set may do that. The Qualification Seed (`0`) and any
undeclared seed run sealed only.

Artifacts go to `<output.directory>/seed-<seed>/`, and a comparison never
overwrites an earlier one. There is one complete optimizer-trained run per arm
(`graph_ablated_graph_namlss/` and `tracer_bullet_graph_namlss/`). Each has its
resolved configuration, Selected Checkpoint, training history, metrics,
predictions, and interpretability artifacts regenerated from the reloaded
checkpoint. Each also has `primary_comparison_arm.json`, which names its role,
seed and evidence contract. Alongside the arms, `primary_comparison.json`
records the seed and its role, the test-partition status, the SHA-256 of the
evidence contract and the comparison config, and the protocol both arms were
verified to share. A single comparison is not a Further-Investment Gate
decision.

### Optimizer-Trained Secondary Context

The Distributional GNN Baseline and the Point GNN Reference train by the
primary arms' run recipe (ADR 0005). They use the same Adam settings, data
order per seed, batching, gradient clipping, stopping rule and epoch budget.
A config selects this with `training.path`:

- `optimizer_trained_distributional_gnn_training` minimizes Gaussian
  location-scale NLL and selects its checkpoint by validation NLL.
- `optimizer_trained_point_gnn_training` minimizes squared error and selects
  its checkpoint by validation MSE.

Only the training partition updates parameters, and the test partition is
read after the checkpoint is selected. Each sensor's node features are its own
local features followed by its neighbor features
(`graph_stream_self_feature_access: self_inclusive`), so both models see what
Tracer-Bullet GraphNAMLSS sees. `graphnamlss train --config <config>` writes
the resolved configuration, training history, metrics, predictions and
`selected_checkpoint.pt`, with its SHA-256 in `train_summary.json`.

The Concept Demonstrator keeps its closed-form, neighbor-only secondary fits,
and so do `configs/metr_la_distributional_gnn.yaml` and
`configs/metr_la_point_gnn.yaml`. Neither is Merit Probe evidence.

### PEMS-BAY Replication Dataset

The PEMS-BAY replication config lives at `configs/pems_bay.yaml` and uses the
same experiment schema, temporal split, covariate set, scaling policy,
missingness policy, and dataset-provided graph contract as the METR-LA tracer
config.

Required local artifacts:

- `data/raw/pems-bay/pems-bay.h5` for wide sensor readings.
- `data/raw/pems-bay/adj_mx_bay.pkl` for the dataset-provided DCRNN adjacency.

The local covariate set contains:

- current speed or flow
- 5, 10, 15, 30, and 60 minute lags
- time-of-day features
- day-of-week features
- weekend indicator

The neighbor covariate set contains neighboring-sensor traffic lags over the physical traffic graph. Calendar features are kept out of the graph stream at first so the graph contribution reflects neighboring traffic state rather than global time context.

Targets and features are scaled using statistics fit on the training period only. Means, scales, likelihoods, intervals, and calibration plots must be reported in clearly labeled standardized or original units, with original traffic units preferred for interpretability.

## Baselines

The research plan includes both statistical and neural comparisons:

- deterministic NAMLSS
- GAMLSS
- BAMLSS
- GAMLSS plus graph-derived neighbor-summary covariates
- BAMLSS plus graph-derived neighbor-summary covariates
- distributional GNN with direct location and scale heads
- mean-only point GNN as a point-accuracy reference

The current Concept Demo Bundle runs deterministic NAMLSS, the Tracer-Bullet
GraphNAMLSS, the Distributional GNN Baseline, and the Point GNN Reference.
GAMLSS, BAMLSS, and their graph-feature variants remain planned Statistical
Baseline adapter context. When implemented, they will test whether learned graph
representations add value beyond simple neighbor summaries.

## Evaluation

The main claim is distributional calibration, not just point accuracy.

Primary metrics:

- negative log-likelihood
- CRPS
- prediction interval coverage
- PIT histogram

Guardrail metrics:

- MAE
- RMSE

Interpretability outputs for the tracer-bullet slice:

- local shape plots by distributional parameter
- graph contribution maps over sensors by distributional parameter
- learned graph contribution gates for location and scale
- calibration plots

## Bayesian and Structural Uncertainty Scope

The first implementation is deterministic. The next milestone adds a Bayesian graph stream by placing a variational posterior over graph-stream weights while keeping the local NAMLSS stream point-estimated.

Structural uncertainty is a later experiment. The project should not claim structural uncertainty from ordinary edge dropout alone. That claim is reserved for experiments that explicitly model or perturb graph topology.

## Medical Application Track

Traffic is the controlled benchmark. The medical application track should focus on spatial health graphs:

```text
nodes = regions or hospital catchment areas
edges = geographic, mobility, referral, or adjacency relationships
target = overdispersed event counts
exposure = population, patient volume, or person-time
distribution = Negative Binomial or another exposure-aware count family
```

This keeps the medical contribution aligned with graph neural networks in medicine while preserving a natural distributional-regression motivation.

## Architecture Decision Records

Architectural decisions are recorded in `docs/adr/`. The first ADR explains why the project starts with a deterministic METR-LA tracer-bullet slice before expanding to the full primary matrix and later Bayesian graph-stream experiments.
