# GraphNAMLSS

GraphNAMLSS is a research context for distributional regression on graph-structured observations while preserving the interpretability of neural additive distributional models.

## Language

**GraphNAMLSS**:
A model family that augments NAMLSS-style local additive predictors with graph-derived contributions to one or more distributional parameters.
_Avoid_: using GraphNAMLSS to mean only the shared-encoder architecture

**Shared-Encoder GraphNAMLSS**:
A GraphNAMLSS variant where one graph encoder produces node representations that are projected into parameter-specific graph contributions.
_Avoid_: full GraphNAMLSS, default GraphNAMLSS

**Per-Parameter GraphNAMLSS**:
A GraphNAMLSS variant where separate graph encoders or graph streams contribute to different distributional parameters.
_Avoid_: separate GraphNAMLSS

**Graph Representation Sharing**:
The experimental factor that determines whether distributional parameters receive graph information from one shared graph representation or from parameter-specific graph representations.
_Avoid_: graph sharing, shared GNN

**Graph Injection Strategy**:
The experimental factor that determines whether graph information enters as a separate additive contribution or inside the local shape functions.
_Avoid_: graph approach, graph method

**Additive Graph Contribution**:
A graph-derived term added to a distributional predictor alongside the local NAMLSS additive predictor.
_Avoid_: graph residual unless residualization is explicitly enforced

**Graph Contribution Gate**:
A learned per-parameter scalar that controls how strongly an additive graph contribution enters a distributional predictor. In optimizer-trained GraphNAMLSS the contribution it scales is standardized on training-split statistics, so the gate's magnitude is the training-split standard deviation of the gated contribution.
_Avoid_: graph weight when referring to the scalar gate rather than graph edge weights; reading the magnitude of a gate whose head can rescale it

**Graph Gate Diagnostic**:
The interpretation of Graph Contribution Gate values as visible diagnostics of parameter-specific graph reliance in a fitted model or demo, not as causal attributions or standalone proof of empirical merit.
_Avoid_: treating gate magnitude alone as evidence that graph information improves a distributional parameter

**Scale Absorption**:
A fitted location-scale model explaining a location shift that its location path misses as increased scale instead.
_Avoid_: reading a `sigma` graph contrast as pure heteroskedasticity; Location-Shift Absorption

**Centered Graph Contribution**:
An additive graph contribution centered per distributional parameter on training-split statistics, so it does not absorb the predictor intercept and a held-out prediction depends only on its own row and the fitted model.
_Avoid_: raw graph contribution; split-centered or batch-centered graph contribution

**Neighbor-Focused Graph Stream**:
An additive graph stream that emphasizes neighboring-node information while limiting direct reuse of the target node's own local features.
_Avoid_: neighbor-only graph stream unless self-information is completely removed

**Self-Inclusive Graph Stream**:
An additive graph stream that can use both the target node's own features and neighboring-node information.
_Avoid_: standard GNN unless self-feature access is the relevant distinction

**Graph Stream Self-Feature Access**:
The experimental factor that determines whether the additive graph stream can directly use the target node's own local features.
_Avoid_: self-loop setting when the modeling implication is broader than graph-loop construction

**Graph-Aware Shape Function**:
A local shape function that depends on both a node's own feature value and graph-derived context for that feature.
_Avoid_: graph shape function, contextual NAM term

**Feature-Wise Neighbor Summary**:
A graph-derived summary of neighboring nodes for one feature, such as a weighted neighbor mean or weighted neighbor standard deviation.
_Avoid_: graph embedding when interpreting graph-aware shape functions

**Shape Context Effect**:
The graph-aware shape-function component that models how a feature-wise neighbor summary changes a distributional predictor beyond the local shape function.
_Avoid_: local shape function when referring to graph-derived context

**Neighbor-Only Shape Context**:
A Shape Context Effect that depends on a feature-wise neighbor summary but not directly on the target node's own value for that feature.
_Avoid_: neighbor-only shape function

**Self-Conditioned Shape Context**:
A Shape Context Effect that depends on both the target node's own feature value and the corresponding feature-wise neighbor summary.
_Avoid_: 2D shape function unless the self/context axes are clear

**Context Effect Centering**:
The constraint or regularization that keeps a Shape Context Effect from absorbing the local main effect already represented by the local shape function.
_Avoid_: identifiability trick

**Canonical Base Configuration**:
The fixed experimental setup used to compare GraphNAMLSS variants while changing only the named experimental factors.
_Avoid_: default setup, baseline setup

**Primary Experiment Matrix**:
The first planned comparison grid crossing graph representation sharing, graph injection strategy, and graph stream self-feature access under one canonical base configuration.
_Avoid_: 2x2 matrix

**Same-Recipe Comparison**:
The primary comparison view where GraphNAMLSS variants use the same hidden dimensions and training recipe.
_Avoid_: fair comparison when parameter counts differ materially

**Parameter-Matched Check**:
A secondary comparison view where variant capacities are adjusted to roughly match parameter counts.
_Avoid_: capacity ablation unless the parameter budget is actually controlled

**Statistical Baseline**:
A non-neural distributional regression baseline used to compare GraphNAMLSS against established statistical models.
_Avoid_: classical baseline when the model family is distributional

**GAMLSS Baseline**:
A Statistical Baseline using generalized additive models for location, scale, and shape.
_Avoid_: NAMLSS baseline when the intended comparison is the established statistical model

**BAMLSS Baseline**:
A Statistical Baseline using Bayesian additive models for location, scale, and shape.
_Avoid_: Bayesian NAMLSS when the intended comparison is the established statistical model

**Graph-Feature Statistical Baseline**:
A Statistical Baseline that receives simple graph-derived covariates such as feature-wise neighbor summaries.
_Avoid_: graph baseline when no learned graph representation is used

**Distributional GNN Baseline**:
A non-additive neural graph baseline whose graph encoder predicts distributional parameters directly.
_Avoid_: GraphNAMLSS baseline because it does not preserve local additive shape functions

**Point GNN Reference**:
A graph neural network that predicts only the conditional mean and is used as a point-accuracy reference rather than a distributional baseline.
_Avoid_: distributional baseline

**Tracer-Bullet Slice**:
The first end-to-end implementation milestone that validates the data pipeline, likelihood, metrics, and plots with a minimal set of models before expanding to the full primary matrix.
_Avoid_: prototype when the end-to-end experiment contract is the important point

**Tracer-Bullet Fit**:
A lightweight deterministic fitting path used to make the Concept Demonstrator runnable and inspectable before the full research-grade optimizer-trained GraphNAMLSS path is required.
_Avoid_: presenting the Tracer-Bullet Fit as equivalent to a full PyTorch/PyG trained GraphNAMLSS when discussing empirical merit

**Tracer-Bullet Fit Disclosure**:
The Concept Demo Bundle report note that the demo uses a lightweight deterministic tracer-bullet fit to make the model decomposition and artifacts inspectable, while empirical claims require the Merit Probe Training Standard.
_Avoid_: letting colleagues infer that the Concept Demonstrator already uses the final research-grade training path

**Concept Demonstrator**:
A project phase where the repo is expected to make the GraphNAMLSS idea understandable and runnable for colleagues, including the local additive predictor, graph contribution, parameter-specific gates, distributional metrics, and report artifacts.
_Avoid_: treating the Concept Demonstrator as empirical proof that the approach outperforms baselines

**Methodologically Sympathetic Colleague**:
The first audience for the Concept Demonstrator: a colleague who understands enough statistics or machine learning to judge whether the modeling idea is coherent, but who does not yet require publication-grade benchmark evidence.
_Avoid_: optimizing the Concept Demonstrator for skeptical reviewer standards before the idea is clearly communicable

**Concept Demonstrator Freeze**:
The state the Concept Demonstrator enters after one colleague review round and its bounded action set: for the Merit Probe phase, the Demo Fixture and its declared seeds, the Tracer-Bullet Fit and the evidence wording of the Concept Demo Bundle report stay fixed, changing only through fixes logged in the review record. Any other change needs a new colleague review round.
_Avoid_: reshaping the demo story or Demo Fixture while Merit Probe work reads it; reading the freeze as a claim that the demonstrator is finished research

**Concept Demonstrator Takeaway**:
The intended conclusion for a Methodologically Sympathetic Colleague: GraphNAMLSS is a coherent modeling idea that preserves local additive distributional interpretability while adding graph-derived, parameter-specific contributions, and the repo demonstrates the decomposition and experiment contract before claiming empirical merit.
_Avoid_: presenting the Concept Demonstrator as proof that GraphNAMLSS outperforms baselines

**Concept Demo Bundle**:
A single-command demonstration run that produces the core Concept Demonstrator artifacts from synthetic traffic data by default: deterministic NAMLSS, Tracer-Bullet GraphNAMLSS, Distributional GNN Baseline, Point GNN Reference, report markdown, local shape plots, graph contribution maps, graph gates, resolved configs, and metrics.
_Avoid_: asking first-time colleagues to manually orchestrate separate model runs before they can inspect the idea

**Guided Demo Path**:
The colleague-facing path through the Concept Demonstrator: one command, one generated report, and a short reading order that explains the local additive predictor, graph contribution, parameter-specific gates, metrics, and evidence boundary.
_Avoid_: adding more model breadth before first-time readers can follow the existing tracer-bullet idea end to end

**Concept Demo Report Order**:
The reading order for the Concept Demo Bundle report: model decomposition first, then local shape contributions, graph contributions, graph gates, metrics, and finally the evidence boundary.
_Avoid_: leading the Concept Demonstrator with benchmark tables before readers understand the modeling idea

**Localized Congestion Spillover Demo Scenario**:
The synthetic Concept Demo Bundle scenario where local lags explain ordinary traffic behavior, while upstream congestion makes the downstream target both slower and more variable. How a fitted model splits that effect between its `mu` and `sigma` graph paths is a Graph Gate Diagnostic, not part of the scenario.
_Avoid_: promising that the fitted demo shows the slowdown through the location parameter; using a generic synthetic fixture that runs the pipeline but does not make the parameter-specific graph contribution understandable

**Heteroskedastic Spillover Uncertainty**:
The Demo Fixture behavior where downstream target variability increases during graph-neighbor congestion spillover windows, giving the data a scale signal that is distinct from the location slowdown. A fitted `sigma` graph contrast can mix this signal with Scale Absorption of the slowdown.
_Avoid_: demonstrating the scale head only as a mechanically positive parameter without a scenario-level uncertainty signal; reading a fitted `sigma` contrast as this signal alone

**Demo Fixture**:
A synthetic traffic fixture built for the Concept Demo Bundle narrative rather than for broad contract testing, with a clear Localized Congestion Spillover Demo Scenario.
_Avoid_: mutating the general synthetic traffic fixture until contract tests become dependent on the demo story

**Demo Data-Generating Story**:
The explicit synthetic scenario description included in the Concept Demo Bundle report, explaining that upstream congestion propagates through the graph, local lags explain routine behavior, and neighbor lag features expose spillover for distributional inspection.
_Avoid_: making colleagues infer the synthetic scenario only from plotted artifacts

**Contract Fixture**:
A small synthetic traffic fixture used to test data, split, lag, missingness, scaling, model, and report contracts without needing a colleague-facing scenario.
_Avoid_: judging concept clarity from a fixture whose purpose is only pipeline coverage

**Concept Demo Evidence Boundary**:
The rule that Concept Demo Bundle metrics are sanity checks for a runnable and inspectable experiment contract, not evidence that GraphNAMLSS outperforms baselines or improves calibration.
_Avoid_: interpreting synthetic demo metrics as support for the Distributional Calibration Claim or Parameter-Specific Graph Effect

**Concept Demo Robustness Probe**:
A rerun of the Concept Demo Bundle over a declared set of Demo Fixture seeds that records, seed by seed, whether the Localized Congestion Spillover Demo Scenario's target contrasts and gated `mu` and `sigma` graph contributions point the expected way. It is a teaching sanity check inside the Concept Demo Evidence Boundary.
_Avoid_: robustness evidence, multi-seed Merit Probe, calling its seeds a Gate Seed Set

**Merit Probe**:
A project phase where real benchmark evidence is strong enough to decide whether GraphNAMLSS deserves further research investment.
_Avoid_: using synthetic fixture results or runnable scaffolding as the Merit Probe

**METR-LA Merit Probe**:
The first real-data Merit Probe for GraphNAMLSS, using the METR-LA Traffic Network Benchmark to decide whether the approach shows enough signal to justify deeper research investment.
_Avoid_: requiring PEMS-BAY replication before deciding whether the first real benchmark is promising

**Merit Probe Training Standard**:
The training standard for real benchmark evidence: every model whose metrics enter the METR-LA Merit Probe is optimizer-trained, starting with a GraphNAMLSS path that matches the conceptual architecture. The deterministic Tracer-Bullet Fit remains a Concept Demonstrator simplification and cannot satisfy the Further-Investment Gate.
_Avoid_: basing the Further-Investment Gate on a simplified implementation whose relationship to the claimed model is unclear

**Deterministic NAMLSS**:
The NAMLSS fitted by the Tracer-Bullet Fit, with linear location shapes and a constant scale. It is a Concept Demonstrator model; in the Merit Probe it serves only as a training sanity floor, never as evidence.
_Avoid_: NAMLSS reference, Merit Probe reference

**Graph-Ablated GraphNAMLSS**:
The Merit Probe reference model: Tracer-Bullet GraphNAMLSS trained by the identical recipe with the Additive Graph Contribution removed for every distributional parameter, so it differs from the candidate only by the graph stream.
_Avoid_: deterministic NAMLSS, NAMLSS baseline, gates-off GraphNAMLSS

**Seed-Paired Comparison**:
A comparison in which each declared seed trains both arms from the same local-component initialization and data order, so per-seed differences isolate the factor under test.
_Avoid_: comparing the best seed of one arm with the best seed of another

**Gate Seed Set**:
The declared seeds whose Seed-Paired Comparisons the Further-Investment Gate evaluates, fixed before any real test comparison is seen.
_Avoid_: adding, dropping or swapping seeds after results are visible

**Qualification Seed**:
The seed reserved for the qualifying run that freezes the Merit Probe run recipe. It is never part of the Gate Seed Set, because the recipe was shaped by inspecting it.
_Avoid_: counting the qualifying run as gate evidence

**Selected Checkpoint**:
The saved state of an optimizer-trained model at the epoch its validation NLL selected, together with the provenance that rebuilds and audits it: resolved configuration, seed, run recipe, selection, training history and environment.
_Avoid_: final checkpoint, last-epoch weights, best seed

**Checkpoint Restore Verification**:
The check that a Selected Checkpoint, reloaded without any optimization, reproduces its run's saved predictions within a declared numerical tolerance, so the interpretability artifacts regenerated from it describe the model whose predictions were scored.
_Avoid_: interpretability artifacts taken from in-memory training state; verifying a checkpoint by retraining it

**Completed Gate Seed**:
A gate seed on which both arms trained, selected a checkpoint by validation NLL, were evaluated, and produced their interpretability artifacts from the reloaded checkpoint. A seed that fails is reported, may be rerun with the identical seed and recipe only after an infrastructure failure, and is never replaced by another seed.
_Avoid_: rerunning a diverged seed until it trains, or substituting a fresh seed for a failed one

**Sealed Test Partition**:
The rule that no real METR-LA test-partition metric is computed before the multi-seed Merit Probe evidence run; the qualifying run judges the recipe from training and validation evidence only.
_Avoid_: freezing a run recipe after looking at a real test comparison

**METR-LA Merit Probe Primary Comparison**:
The first real-data comparison that matters for the research investment decision: a Seed-Paired Comparison of Graph-Ablated GraphNAMLSS versus optimizer-trained Tracer-Bullet GraphNAMLSS on METR-LA.
_Avoid_: making the first go/no-go decision depend on the full baseline suite

**METR-LA Merit Probe Secondary Context**:
The supporting baseline context for the first real-data Merit Probe: Distributional GNN Baseline as a less interpretable graph distributional model, and Point GNN Reference as a point-accuracy guardrail. Both are optimizer-trained under the primary arms' run recipe and read the same information as Tracer-Bullet GraphNAMLSS: each sensor's own local features alongside its neighbor features. So they differ from the candidate in additivity, not in what they see.
_Avoid_: treating the Point GNN Reference as a distributional peer; secondary context models that see less than the candidate

**Further-Investment Gate**:
The first go/no-go standard for spending more research time on GraphNAMLSS: on the METR-LA Merit Probe, Tracer-Bullet GraphNAMLSS should show a Clear Distributional Signal in NLL or CRPS versus Graph-Ablated GraphNAMLSS, with the other primary signal not clearly worse, no Serious Guardrail Degradation, and interpretable local shape and graph contribution artifacts preserved. Its rules are declared before the run and evaluated over the Gate Seed Set.
_Avoid_: requiring publication-grade dominance across every metric before deciding whether the idea deserves more work

**Clear Distributional Signal**:
An NLL or CRPS improvement of Tracer-Bullet GraphNAMLSS over Graph-Ablated GraphNAMLSS that is both large enough on the mean paired difference and consistent across the Gate Seed Set. Only NLL and CRPS can supply it; coverage and PIT are calibration guardrails, not skill signals.
_Avoid_: passing the gate on a coverage or PIT improvement alone

**Serious Guardrail Degradation**:
A mean paired worsening, versus Graph-Ablated GraphNAMLSS, of interval-coverage error, PIT calibration distance, MAE or RMSE beyond the tolerance the evidence contract declares. Miscalibration shared equally by both arms is a diagnostic note, not a degradation.
_Avoid_: judging guardrails against absolute targets or against secondary context models

**Further-Investment Gate Outcome**:
One of three classifications of the Merit Probe. **Pass**: the Further-Investment Gate is met. **Fail**: neither NLL nor CRPS shows a meaningful improvement, so the evidence points against graph value. **Inconclusive**: anything else, including a favourable but unclear signal, a Clear Distributional Signal blocked by Serious Guardrail Degradation, primary signals pointing in opposite directions, too few completed gate seeds, or missing interpretability artifacts.
_Avoid_: forcing an ambiguous result into pass or fail

**Merit Probe Failure Rule**:
If the METR-LA Merit Probe does not pass the Further-Investment Gate, the project should pause architecture expansion and diagnose the data, baseline, fitting method, graph stream, scale predictor, and horizon choice before adding PEMS-BAY replication, the full Primary Experiment Matrix, Bayesian graph streams, or medical applications.
_Avoid_: responding to an unclear first signal by adding more model variants

**PEMS-BAY Replication Gate**:
The follow-up replication check after the METR-LA Merit Probe, used to test whether promising results on METR-LA generalize to another public traffic network.
_Avoid_: treating PEMS-BAY portability work as the first evidence gate

**Tracer-Bullet GraphNAMLSS**:
The first GraphNAMLSS implementation cell: shared graph representation, additive graph contribution, neighbor-focused graph stream, and deterministic graph weights before adding Bayesian graph weights.
_Avoid_: first model unless the exact cell is clear

**Tracer-Bullet Graph Encoder**:
The first graph encoder used in the tracer-bullet model, a simple GraphSAGE-style message-passing encoder before attention-based encoders are added.
_Avoid_: GAT-first encoder

**Implementation Milestone Sequence**:
The planned order of implementation: deterministic GraphNAMLSS first, Bayesian graph stream second, and structural uncertainty experiments after the core models work.
_Avoid_: Bayesian-first implementation plan

**Self-Contained Experiment Package**:
A local PyTorch/PyG package that owns the GraphNAMLSS data pipeline, models, training loops, evaluation, and plotting.
_Avoid_: wrapper repo

**External Code Adapter**:
A narrow reuse boundary for bringing ideas or small components from prior NAMLSS or BANDS code into the Self-Contained Experiment Package.
_Avoid_: copying external code without an explicit boundary

**Initial Package Structure**:
The first source layout for the Self-Contained Experiment Package, separating data, models, training, evaluation, experiments, configs, scripts, and tests.
_Avoid_: clever architecture before the experiment contract is stable

**Plain Pyproject Workflow**:
The dependency-management convention that uses `pyproject.toml` and editable installs without requiring a Poetry- or uv-specific workflow.
_Avoid_: tool-specific install path unless the project later standardizes on that tool

**Explicit PyG Dependency Policy**:
The installation convention that keeps PyTorch Geometric dependencies visible and documents the tested Torch/PyG installation path.
_Avoid_: hiding graph dependencies behind undocumented environment state

**Simple Experiment Config**:
A YAML-backed experiment configuration loaded into small typed Python objects for dataset, split, features, model, optimizer, and output settings.
_Avoid_: heavyweight orchestration framework for the tracer-bullet slice

**Traffic Network Benchmark**:
The first canonical benchmark domain for evaluating GraphNAMLSS on public node-level graph regression data with plausible distributional structure.
_Avoid_: traffic dataset unless referring to a specific dataset

**METR-LA Tracer Dataset**:
The first traffic dataset used to validate the tracer-bullet experiment harness.
_Avoid_: traffic benchmark when referring to the first implementation dataset

**PEMS-BAY Replication Dataset**:
The second traffic dataset used to check whether results from the METR-LA tracer dataset generalize to another public traffic network.
_Avoid_: first traffic dataset

**Traffic Location-Scale Outcome**:
A traffic speed or flow target modeled with a Gaussian distribution whose location and scale are both predicted.
_Avoid_: traffic distribution unless referring to a specific distribution family

**Positive Scale Link**:
The transformation that maps an unconstrained scale predictor to a strictly positive scale parameter using softplus plus a small floor.
_Avoid_: raw sigma output

**Traffic Sensor-Time Observation**:
A traffic benchmark observation defined by one sensor at one prediction time, using lagged traffic and calendar features to predict a future traffic outcome.
_Avoid_: spatiotemporal sequence unless a temporal sequence model is explicitly part of the architecture

**Fifteen-Minute Traffic Horizon**:
The first traffic prediction horizon, using current and past traffic features to predict traffic speed or flow 15 minutes ahead.
_Avoid_: multi-horizon target for the tracer-bullet slice

**Traffic Local Covariate Set**:
The interpretable local features for a Traffic Sensor-Time Observation, including recent traffic lags and calendar features.
_Avoid_: all available features unless they are explicitly part of the local covariate set

**Traffic Neighbor Covariate Set**:
The graph-stream traffic features drawn from neighboring sensors, using recent traffic lags over the physical traffic graph without calendar features.
_Avoid_: graph covariates when calendar or target-node features are included

**Traffic Missingness Policy**:
The benchmark rule for handling absent traffic readings without future leakage, including target masking, documented imputation, and missingness indicators when lag features require imputation.
_Avoid_: silent forward fill

**Traffic Scaling Policy**:
The benchmark rule for fitting normalization on the training period only and reporting distributional predictions in clearly labeled standardized or original traffic units.
_Avoid_: unlabeled scaled likelihood

**Physical Traffic Graph**:
A traffic sensor graph whose edges and weights come from road-network proximity or dataset-provided physical adjacency rather than learned target correlations.
_Avoid_: learned traffic graph for the canonical benchmark

**Dataset-Provided Traffic Adjacency**:
The standard physical traffic adjacency or distance matrix distributed with a traffic benchmark's preprocessing artifacts.
_Avoid_: reconstructed adjacency for the canonical benchmark unless the standard artifact is unavailable

**Traffic Edge Weight Policy**:
The rule for using dataset-provided traffic edge weights in graph aggregation when supported cleanly, with an unweighted-edge fallback if needed.
_Avoid_: ignoring edge weights without documenting the reason

**Temporal Traffic Split**:
A traffic benchmark split where earlier time blocks train the model and later time blocks validate and test it while the sensor graph remains fixed.
_Avoid_: random sensor-time split for the canonical benchmark

**Distributional Calibration Claim**:
The primary evaluation claim that graph-aware predictors improve the quality of the predictive distribution rather than only point accuracy.
_Avoid_: performance claim unless the metric target is specified

**Tracer-Bullet Interpretability Bundle**:
The first set of interpretability outputs: local shape plots, graph contribution maps, graph contribution gates, and calibration plots.
_Avoid_: full explanation suite

**Parameter-Specific Graph Effect**:
The hypothesis that graph information can improve some distributional parameters, such as scale or dispersion, differently than others, such as location or mean.
_Avoid_: graph helps uncertainty unless the affected parameter is specified

**Bayesian Graph Stream**:
A GraphNAMLSS graph stream whose weights are modeled variationally while the local additive NAMLSS stream remains point-estimated.
_Avoid_: Bayesian GraphNAMLSS unless the Bayesian scope is specified

**Structural Uncertainty Experiment**:
A later experiment that explicitly models or perturbs graph topology to assess uncertainty from missing, noisy, or incomplete edges.
_Avoid_: claiming structural uncertainty from ordinary graph regularization alone

**Centered Local Shape Function**:
A one-dimensional NAMLSS feature contribution centered so intercepts, local effects, and graph-derived effects remain interpretable.
_Avoid_: raw shape contribution

**Local Shape Contribution**:
What a Centered Local Shape Function adds to one distributional parameter's predictor, read across the feature's training values.
_Avoid_: local effect without naming the parameter; feature importance

**Medical Application Track**:
A secondary empirical track that motivates GraphNAMLSS through medical graph learning problems where distributional uncertainty is substantively important.
_Avoid_: medical benchmark unless the dataset is fixed

**Spatial Health Graph**:
A medical application graph whose nodes are regions or care sites and whose edges represent geographic, mobility, referral, or adjacency relationships relevant to health burden.
_Avoid_: patient graph, medical graph when this more precise term applies

**Spatial Health Count Outcome**:
An overdispersed event count observed on a Spatial Health Graph together with an exposure term such as population, patient volume, or person-time.
_Avoid_: risk score, disease rate unless the modeling target is explicitly a rate

## Relationships

- **GraphNAMLSS** includes both **Shared-Encoder GraphNAMLSS** and **Per-Parameter GraphNAMLSS**
- **Shared-Encoder GraphNAMLSS** and **Per-Parameter GraphNAMLSS** are contrasted empirically rather than treated as separate research problems
- **Graph Representation Sharing** is the primary controlled contrast between **Shared-Encoder GraphNAMLSS** and **Per-Parameter GraphNAMLSS**
- **Graph Injection Strategy** includes **Additive Graph Contribution** and **Graph-Aware Shape Function**
- **Additive Graph Contribution** variants use a **Graph Contribution Gate** to stabilize and interpret graph reliance per distributional parameter
- **Additive Graph Contribution** variants use **Centered Graph Contribution** components so graph effects do not absorb intercepts
- **Additive Graph Contribution** variants distinguish **Neighbor-Focused Graph Stream** from **Self-Inclusive Graph Stream** through **Graph Stream Self-Feature Access**
- **Graph-Aware Shape Function** variants use **Feature-Wise Neighbor Summary** inputs before learned graph embeddings
- **Graph-Aware Shape Function** variants express graph context through a **Shape Context Effect** alongside the local shape function
- **Graph Stream Self-Feature Access** maps to **Neighbor-Only Shape Context** versus **Self-Conditioned Shape Context** in the graph-aware shape-function branch
- **Context Effect Centering** preserves the distinction between local shape functions and **Shape Context Effect** components
- **Graph Representation Sharing** and **Graph Injection Strategy** are separate experimental factors
- The **Primary Experiment Matrix** crosses **Graph Representation Sharing**, **Graph Injection Strategy**, and **Graph Stream Self-Feature Access** under one **Canonical Base Configuration**
- The **Primary Experiment Matrix** is evaluated first with a **Same-Recipe Comparison** and then checked with a **Parameter-Matched Check**
- GraphNAMLSS is compared against **Statistical Baseline** models, including the **GAMLSS Baseline** and **BAMLSS Baseline**
- **Graph-Feature Statistical Baseline** variants test whether learned graph representations improve over simple graph-derived covariates
- The **Distributional GNN Baseline** tests whether GraphNAMLSS preserves interpretability without giving up too much predictive distribution quality
- The **Point GNN Reference** checks point accuracy against common GNN practice but is not a peer distributional method
- The **METR-LA Merit Probe Primary Comparison** pits **Tracer-Bullet GraphNAMLSS** against its **Graph-Ablated GraphNAMLSS** under a **Same-Recipe Comparison** and a **Seed-Paired Comparison**, so a gate signal can only come from the graph stream
- The **Deterministic NAMLSS** belongs to the **Concept Demonstrator**; the Merit Probe uses it only as a training sanity floor
- The **Concept Demo Robustness Probe** stays inside the **Concept Demo Evidence Boundary**: its Demo Fixture seeds are never a **Gate Seed Set**, and it cannot support the **Further-Investment Gate**
- The **Concept Demonstrator Freeze** precedes the Merit Probe phase: Merit Probe work that reads the **Demo Fixture**, such as a synthetic spillover diagnostic, reads it as frozen, and its results stay inside the **Concept Demo Evidence Boundary**
- A **Graph Gate Diagnostic** of the `sigma` path can include **Scale Absorption**, so neither graph path alone shows how a fitted model splits a graph effect between location and scale
- The **Further-Investment Gate** evaluates the **Gate Seed Set** only; the **Qualification Seed** freezes the run recipe under a **Sealed Test Partition** and never counts toward the gate
- The **Further-Investment Gate** yields one **Further-Investment Gate Outcome**; secondary context informs the human decision but has no gate rule
- A **Selected Checkpoint** passes **Checkpoint Restore Verification** before its **Local Shape Contributions**, **Additive Graph Contributions** and **Graph Gate Diagnostics** are read; all three are regenerated from the reloaded checkpoint
- The **Tracer-Bullet Slice** precedes the full **Primary Experiment Matrix**
- The **Tracer-Bullet Slice** uses **Tracer-Bullet GraphNAMLSS** as its first GraphNAMLSS variant
- The **Tracer-Bullet GraphNAMLSS** uses the **Tracer-Bullet Graph Encoder** before attention-based graph encoders
- The **Implementation Milestone Sequence** keeps variational inference out of the first tracer-bullet implementation
- GraphNAMLSS is implemented as a **Self-Contained Experiment Package**, with prior NAMLSS or BANDS reuse isolated behind **External Code Adapter** boundaries
- The **Self-Contained Experiment Package** begins with the **Initial Package Structure**
- The **Self-Contained Experiment Package** uses a **Plain Pyproject Workflow** and follows an **Explicit PyG Dependency Policy**
- The **Tracer-Bullet Slice** uses a **Simple Experiment Config** before adopting heavier experiment orchestration
- The **Traffic Network Benchmark** is the first **Canonical Base Configuration** domain
- The **METR-LA Tracer Dataset** anchors the first **Tracer-Bullet Slice**
- The **PEMS-BAY Replication Dataset** follows after the **METR-LA Tracer Dataset**
- The **Traffic Network Benchmark** first uses a **Traffic Location-Scale Outcome** before adding heavier-tailed or asymmetric traffic distributions
- **Traffic Location-Scale Outcome** models use a **Positive Scale Link** for the Gaussian scale parameter
- The **Traffic Network Benchmark** uses **Traffic Sensor-Time Observations** before introducing temporal graph sequence models
- The **Traffic Network Benchmark** begins with a **Fifteen-Minute Traffic Horizon** before adding longer or multi-horizon targets
- The **Traffic Network Benchmark** starts with a **Traffic Local Covariate Set** containing current, 5-minute, 10-minute, 15-minute, 30-minute, and 60-minute traffic lags plus calendar features
- The **Traffic Network Benchmark** starts with a **Traffic Neighbor Covariate Set** containing neighboring-sensor traffic lags but not calendar features
- The **Traffic Network Benchmark** follows a **Traffic Missingness Policy** that masks missing targets and prevents future leakage during feature imputation
- The **Traffic Network Benchmark** follows a **Traffic Scaling Policy** so means, scales, likelihoods, and intervals are interpreted in the correct units
- The **Traffic Network Benchmark** uses a **Physical Traffic Graph** before learned or correlation-based adjacency variants
- The **Traffic Network Benchmark** uses **Dataset-Provided Traffic Adjacency** before reconstructing adjacency from sensor distances
- The **Traffic Network Benchmark** follows a **Traffic Edge Weight Policy** for weighted versus unweighted message passing
- The **Traffic Network Benchmark** uses a **Temporal Traffic Split** as the primary generalization setting
- The **Distributional Calibration Claim** is evaluated primarily with NLL, CRPS, and interval/PIT calibration, with point accuracy as a guardrail
- The **Tracer-Bullet Interpretability Bundle** is produced before attention or post-hoc GNN explanation methods
- A **Parameter-Specific Graph Effect** is tested by allowing graph contributions to location/mean only, scale/dispersion only, or both
- The first Bayesian implementation uses a **Bayesian Graph Stream** while keeping the local NAMLSS stream point-estimated
- A **Structural Uncertainty Experiment** comes after the primary GraphNAMLSS variants are working
- Local NAMLSS predictors use **Centered Local Shape Function** components before adding graph-derived effects
- The **Medical Application Track** motivates applied relevance after the **Traffic Network Benchmark** establishes the controlled method comparison
- The **Medical Application Track** should focus on a **Spatial Health Graph** rather than molecular or generic patient-similarity graphs
- A **Spatial Health Count Outcome** should be modeled with exposure-aware count distributions such as Negative Binomial

## Example Dialogue

> **Dev:** "When we say **GraphNAMLSS**, are we committing to one shared graph encoder?"
> **Domain expert:** "No — **GraphNAMLSS** is the family; the shared-encoder and per-parameter variants are both members we compare."
>
> **Dev:** "If the per-parameter variant performs better, can we claim separate graph structure matters?"
> **Domain expert:** "Only after controlling for capacity — the main contrast is **Graph Representation Sharing**, not model size."
>
> **Dev:** "Are we only adding a graph term after the local NAMLSS predictor?"
> **Domain expert:** "No — we compare **Additive Graph Contribution** and **Graph-Aware Shape Function** as distinct **Graph Injection Strategy** choices."
>
> **Dev:** "How does the additive graph term enter the predictor?"
> **Domain expert:** "Use a **Graph Contribution Gate** per distributional parameter so graph reliance is learnable and inspectable."
>
> **Dev:** "Can the graph contribution carry the intercept?"
> **Domain expert:** "No — use **Centered Graph Contribution** components so positive or negative graph effects have a stable interpretation."
>
> **Dev:** "What graph context goes into a graph-aware shape function?"
> **Domain expert:** "Use a **Feature-Wise Neighbor Summary** so each shape function remains interpretable as a low-dimensional surface."
>
> **Dev:** "Can the additive graph stream see the node's own features?"
> **Domain expert:** "Compare both in the **Primary Experiment Matrix**, but make **Graph Stream Self-Feature Access** explicit so the graph term is not mistaken for purely neighborhood information."
>
> **Dev:** "What does self-feature access mean for graph-aware shape functions?"
> **Domain expert:** "It distinguishes **Neighbor-Only Shape Context** from **Self-Conditioned Shape Context**, with **Context Effect Centering** to protect the local shape functions."
>
> **Dev:** "Can we compare all primary architecture cells directly?"
> **Domain expert:** "Yes, if they share one **Canonical Base Configuration** so the only intended differences are the three experimental factors."
>
> **Dev:** "If a per-parameter model wins, do we know the architecture is better?"
> **Domain expert:** "Not from the **Same-Recipe Comparison** alone — use a **Parameter-Matched Check** to see whether capacity explains the win."
>
> **Dev:** "Should the Bayesian local baseline be Bayesian NAMLSS?"
> **Domain expert:** "No — compare against **GAMLSS Baseline** and **BAMLSS Baseline** as established statistical distributional models."
>
> **Dev:** "Do statistical baselines get graph information?"
> **Domain expert:** "Report both plain statistical baselines and **Graph-Feature Statistical Baseline** variants with neighbor-summary covariates."
>
> **Dev:** "Why not just use a GNN with a distributional head?"
> **Domain expert:** "That is the **Distributional GNN Baseline**; GraphNAMLSS must justify its additive interpretability against it."
>
> **Dev:** "Should we compare against a mean-only GNN?"
> **Domain expert:** "Yes, but only as the **Point GNN Reference**, because it does not address the distributional task."
>
> **Dev:** "Should we implement all eight primary matrix cells first?"
> **Domain expert:** "No — start with a **Tracer-Bullet Slice** to validate the experiment harness end to end."
>
> **Dev:** "Which GraphNAMLSS cell goes into the tracer-bullet slice?"
> **Domain expert:** "Use **Tracer-Bullet GraphNAMLSS**: shared representation, additive contribution, neighbor-focused stream, deterministic first."
>
> **Dev:** "Should the first graph encoder be GAT for attention visualizations?"
> **Domain expert:** "No — use the **Tracer-Bullet Graph Encoder** first, then add attention after the harness works."
>
> **Dev:** "Should Bayesian graph weights be in the first implementation?"
> **Domain expert:** "No — follow the **Implementation Milestone Sequence** so deterministic GraphNAMLSS validates the harness before Bayesian graph weights are added."
>
> **Dev:** "Should this repo wrap an older NAMLSS or BANDS codebase?"
> **Domain expert:** "No — make it a **Self-Contained Experiment Package** and use **External Code Adapter** boundaries only where reuse is genuinely worth it."
>
> **Dev:** "Should we design a sophisticated framework up front?"
> **Domain expert:** "No — start with the **Initial Package Structure** so the experiment contract stays visible."
>
> **Dev:** "Should setup depend on Poetry or uv?"
> **Domain expert:** "No — use a **Plain Pyproject Workflow** and document the **Explicit PyG Dependency Policy**."
>
> **Dev:** "Should we use Hydra, W&B, or Sacred from the start?"
> **Domain expert:** "No — begin with a **Simple Experiment Config** so the tracer-bullet remains transparent."
>
> **Dev:** "Should self-feature access wait for a secondary ablation?"
> **Domain expert:** "No — **Graph Stream Self-Feature Access** belongs in the **Primary Experiment Matrix**."
>
> **Dev:** "Should the first benchmark be traffic, molecules, energy, or medicine?"
> **Domain expert:** "Use the **Traffic Network Benchmark** first because it is public, graph-native, and already legible to GNN reviewers."
>
> **Dev:** "Which traffic dataset comes first?"
> **Domain expert:** "Use the **METR-LA Tracer Dataset** first, then use the **PEMS-BAY Replication Dataset** to check generalization."
>
> **Dev:** "Should the first traffic model use a flexible non-Gaussian family?"
> **Domain expert:** "No — begin with a **Traffic Location-Scale Outcome** so calibration improvements are easy to interpret."
>
> **Dev:** "Can the model output sigma directly?"
> **Domain expert:** "No — use a **Positive Scale Link** so Gaussian scale stays strictly positive and numerically stable."
>
> **Dev:** "Are we building a spatiotemporal GNN?"
> **Domain expert:** "Not first — the first traffic setup uses **Traffic Sensor-Time Observations** with lagged features and a spatial graph."
>
> **Dev:** "Should the first traffic model predict many future horizons?"
> **Domain expert:** "No — begin with the **Fifteen-Minute Traffic Horizon** and add longer horizons after the harness works."
>
> **Dev:** "What local features should the traffic NAMLSS stream see?"
> **Domain expert:** "Use the **Traffic Local Covariate Set**: recent lags plus calendar features, so local shape plots stay interpretable."
>
> **Dev:** "Should the graph stream also receive calendar features?"
> **Domain expert:** "Not first — use the **Traffic Neighbor Covariate Set** so the graph contribution reflects neighboring traffic state."
>
> **Dev:** "Can we just forward-fill missing sensor readings?"
> **Domain expert:** "Only within the **Traffic Missingness Policy** — never silently and never using future information across split boundaries."
>
> **Dev:** "Can we compute NLL on normalized targets and report it directly?"
> **Domain expert:** "Only if the **Traffic Scaling Policy** labels the units clearly; original-unit calibration is preferred for interpretability."
>
> **Dev:** "Should the first traffic graph be learned from speed correlations?"
> **Domain expert:** "No — use a **Physical Traffic Graph** first so the graph effect is not a hidden target-derived shortcut."
>
> **Dev:** "Should we reconstruct the traffic graph ourselves?"
> **Domain expert:** "No — use **Dataset-Provided Traffic Adjacency** first for comparability, then reconstruct only as a fallback or robustness check."
>
> **Dev:** "Should the graph encoder use traffic edge weights?"
> **Domain expert:** "Use the **Traffic Edge Weight Policy**: prefer dataset-provided weights when cleanly supported, with an unweighted fallback."
>
> **Dev:** "Can we randomly split sensor-time observations?"
> **Domain expert:** "Not for the canonical benchmark — use a **Temporal Traffic Split** so test performance reflects future-time generalization."
>
> **Dev:** "Should the main claim be lower RMSE?"
> **Domain expert:** "No — the main claim is the **Distributional Calibration Claim**; RMSE or MAE is a guardrail."
>
> **Dev:** "What interpretability outputs come first?"
> **Domain expert:** "Use the **Tracer-Bullet Interpretability Bundle** before adding attention or post-hoc GNN explanations."
>
> **Dev:** "Do we just show that graph information helps?"
> **Domain expert:** "No — test the **Parameter-Specific Graph Effect** by asking which distributional parameters actually need graph information."
>
> **Dev:** "Is the entire model Bayesian from the start?"
> **Domain expert:** "No — start with a **Bayesian Graph Stream** and keep the local additive stream point-estimated."
>
> **Dev:** "Can DropEdge alone justify a structural uncertainty claim?"
> **Domain expert:** "No — reserve that for a **Structural Uncertainty Experiment** that explicitly models or perturbs the graph topology."
>
> **Dev:** "Can local shape functions be uncentered?"
> **Domain expert:** "Not in the canonical implementation — use **Centered Local Shape Function** components so contribution plots remain meaningful."
>
> **Dev:** "Should medicine replace traffic as the first experiment?"
> **Domain expert:** "No — medicine is the **Medical Application Track**, while traffic remains the controlled first benchmark."
>
> **Dev:** "What kind of medical graph do we mean?"
> **Domain expert:** "A **Spatial Health Graph**: regions or care sites linked by geography, mobility, referral, or adjacency."
>
> **Dev:** "What should we predict in the medical application?"
> **Domain expert:** "A **Spatial Health Count Outcome**, because overdispersed counts make the distributional part of GraphNAMLSS substantively meaningful."

## Flagged Ambiguities

- "GraphNAMLSS" was used both for the model family and for the shared-encoder architecture — resolved: **GraphNAMLSS** names the family.
- "shared vs separate GNNs" could mean many architectural differences — resolved: the controlled factor is **Graph Representation Sharing**.
- "inject graph structure" was used for both adding a separate graph term and conditioning shape functions on graph context — resolved: the controlled factor is **Graph Injection Strategy**.
- "graph contribution weight" could mean edge weights, graph head weights, or a scalar predictor gate — resolved: use **Graph Contribution Gate** for the scalar.
- "gate magnitude" could be read as graph reliance even when a learned gate and its head can rescale each other — resolved: optimizer-trained GraphNAMLSS standardizes the graph contribution on training statistics, so a **Graph Contribution Gate**'s magnitude is the training-split standard deviation of its gated contribution.
- "graph contribution" could include arbitrary intercept offsets — resolved: use **Centered Graph Contribution** components.
- "centered" could mean centered on whichever split or batch is being predicted — resolved: a **Centered Graph Contribution** is centered on training-split statistics, so held-out predictions never depend on the other rows they are scored with.
- "GNN graph term" could mean neighbor-focused information or unrestricted local-feature reuse — resolved: treat **Graph Stream Self-Feature Access** as an explicit factor.
- "graph context for shape functions" could mean simple neighbor summaries or dense learned embeddings — resolved: start with **Feature-Wise Neighbor Summary**.
- "self-feature access" was clear for additive graph streams but ambiguous for graph-aware shape functions — resolved: distinguish **Neighbor-Only Shape Context** from **Self-Conditioned Shape Context**.
- "graph-aware shape function" could absorb ordinary local effects — resolved: use **Context Effect Centering** to preserve the local/context distinction.
- "2x2 comparison" excluded graph stream self-feature access — resolved: the **Primary Experiment Matrix** is a 2x2x2 comparison under one **Canonical Base Configuration**.
- "fair comparison" could mean same hyperparameters or same parameter count — resolved: report both a **Same-Recipe Comparison** and a **Parameter-Matched Check**.
- "Bayesian local baseline" could mean Bayesian NAMLSS or established Bayesian distributional regression — resolved: use **BAMLSS Baseline** for the Bayesian statistical comparison.
- "statistical baseline" could mean with or without graph-derived covariates — resolved: include plain and **Graph-Feature Statistical Baseline** variants.
- "GNN baseline" could mean point prediction or distributional prediction — resolved: use a **Distributional GNN Baseline** for the main neural graph comparison.
- "point GNN" could be mistaken for a distributional competitor — resolved: treat it as a **Point GNN Reference**.
- "the GNN baseline sees the graph" could mean neighbor features only, as in the Concept Demonstrator, or the sensor's own local features as well — resolved: the **METR-LA Merit Probe Secondary Context** models read both, so a gap to GraphNAMLSS reflects additivity, not missing inputs; the Concept Demonstrator keeps its neighbor-only secondary fits.
- "NAMLSS reference" could mean the closed-form **Deterministic NAMLSS** or a model matched to the candidate except for its graph stream — resolved: the Merit Probe reference is **Graph-Ablated GraphNAMLSS**.
- "clear distributional signal, preferably NLL or CRPS" left room for a pass on coverage or PIT alone — resolved: only NLL or CRPS can supply a **Clear Distributional Signal**.
- "fail" and "inconclusive" were both used for any non-pass — resolved: see **Further-Investment Gate Outcome**.
- "robustness" could mean a multi-seed rerun of the synthetic demo or a real-data check such as reconstructing the traffic graph — resolved: the multi-seed synthetic rerun is the **Concept Demo Robustness Probe**, a teaching sanity check; real-data robustness checks keep their own names.
- "slowdown through the location parameter" could describe the Demo Fixture's data or the fitted demo — resolved: the **Localized Congestion Spillover Demo Scenario** describes the data; how a fitted model splits it between `mu` and `sigma` is a **Graph Gate Diagnostic**, and a `sigma` contrast may include **Scale Absorption**.
- "interpretability artifacts from the reloaded checkpoint" could mean artifacts written from the model still in memory after training — resolved: they are regenerated from the **Selected Checkpoint** reloaded from disk, after **Checkpoint Restore Verification**.
- "qualifying run" could mean one of the gate seeds or a separate recipe-freezing run — resolved: it uses the **Qualification Seed** under a **Sealed Test Partition**.
- "guardrail" could mean a gate rule against any model — resolved: gate guardrails are coverage, PIT, MAE and RMSE judged against **Graph-Ablated GraphNAMLSS** (**Serious Guardrail Degradation**); the **Point GNN Reference**'s point-accuracy guardrail role is context for the human decision and has no gate rule.
- "first implementation" could mean the full primary matrix or a minimal end-to-end experiment — resolved: begin with a **Tracer-Bullet Slice**.
- "first GraphNAMLSS model" could refer to any primary matrix cell — resolved: use **Tracer-Bullet GraphNAMLSS**.
- "first graph encoder" could be GraphSAGE or GAT — resolved: use the **Tracer-Bullet Graph Encoder** first.
- "Bayesian-first implementation" would mix architecture debugging with variational inference debugging — resolved: follow the **Implementation Milestone Sequence**.
- "implementation repo" could mean a wrapper around existing NAMLSS/BANDS code or a local experiment package — resolved: build a **Self-Contained Experiment Package**.
- "package structure" could become over-abstracted early — resolved: begin with the **Initial Package Structure**.
- "dependency management" could require a tool-specific workflow — resolved: use a **Plain Pyproject Workflow** with an **Explicit PyG Dependency Policy**.
- "experiment config" could become a framework decision early — resolved: start with a **Simple Experiment Config**.
- "first traffic dataset" could mean METR-LA or PEMS-BAY — resolved: start with the **METR-LA Tracer Dataset** and then use the **PEMS-BAY Replication Dataset**.
- "first benchmark domain" was open across traffic, molecules, energy, and medicine — resolved: start with the **Traffic Network Benchmark**.
- "traffic response distribution" was open across Gaussian, heavy-tailed, and asymmetric families — resolved: begin with a **Traffic Location-Scale Outcome**.
- "Gaussian scale output" could be unconstrained or positive by construction — resolved: use a **Positive Scale Link**.
- "traffic modeling task" could mean full spatiotemporal sequence forecasting or graph-structured distributional regression — resolved: begin with **Traffic Sensor-Time Observations**.
- "traffic horizon" could mean next step, 15 minutes, or multi-horizon forecasting — resolved: start with the **Fifteen-Minute Traffic Horizon**.
- "traffic features" could mean every engineered signal or a controlled local set — resolved: begin with the **Traffic Local Covariate Set**.
- "graph-stream traffic features" could include calendar and local time context — resolved: begin with the **Traffic Neighbor Covariate Set**.
- "missing traffic readings" could be imputed in ways that leak future information — resolved: define and report a **Traffic Missingness Policy**.
- "traffic likelihood units" could be standardized or original — resolved: follow the **Traffic Scaling Policy** and label units explicitly.
- "traffic graph" could mean physical adjacency or learned correlation — resolved: begin with a **Physical Traffic Graph**.
- "physical traffic adjacency" could mean standard dataset artifacts or a reconstructed graph — resolved: use **Dataset-Provided Traffic Adjacency** first.
- "traffic edge weights" could be mandatory or ignored — resolved: follow the **Traffic Edge Weight Policy**.
- "traffic split" could mean random observations, unseen sensors, or future times — resolved: use a **Temporal Traffic Split** first.
- "performance" could mean point accuracy or distribution quality — resolved: prioritize the **Distributional Calibration Claim**.
- "interpretability outputs" could sprawl into attention and GNNExplainer early — resolved: start with the **Tracer-Bullet Interpretability Bundle**.
- "graph helps uncertainty" could mean several things — resolved: test the **Parameter-Specific Graph Effect** at the distributional-parameter level.
- "Bayesian GraphNAMLSS" could imply the whole model is Bayesian — resolved: the first implementation uses a **Bayesian Graph Stream**.
- "structural uncertainty" could be overclaimed from generic edge dropout — resolved: reserve it for a later **Structural Uncertainty Experiment**.
- "shape function contribution" could include arbitrary offsets — resolved: use **Centered Local Shape Function** components.
- "medical GNN motivation" could displace the method benchmark — resolved: medicine is the **Medical Application Track**, not the first canonical benchmark.
- "medical graph" could mean molecules, patients, anatomy, or regions — resolved: the **Medical Application Track** focuses on a **Spatial Health Graph**.
- "medical response variable" could mean risk score, rate, or count — resolved: target a **Spatial Health Count Outcome** with an exposure term.
