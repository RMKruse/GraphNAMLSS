"""The optimizer_trained_graph_namlss_training path on synthetic traffic.

Both Merit Probe arms train through it: Tracer-Bullet GraphNAMLSS and its
Graph-Ablated GraphNAMLSS reference (ADR 0004, ADR 0005).
"""

import json
import math
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from graphnamlss.config import load_experiment_config  # noqa: E402
from graphnamlss.training import train_namlss_on_traffic  # noqa: E402


DEMO_SEED = 20250214
TRAINING_PATH = "optimizer_trained_graph_namlss_training"

GRAPH_MODEL = """
model:
  family: GraphNAMLSS
  variant: tracer_bullet
  distribution: gaussian_location_scale
  graph_representation: shared
  graph_injection: additive_graph_contribution
  graph_stream_self_feature_access: neighbor_focused
  graph_encoder: graphsage
"""

GRAPH_ABLATED_MODEL = """
model:
  family: GraphNAMLSS
  variant: graph_ablated
  distribution: gaussian_location_scale
  graph_representation: none
  graph_injection: none
  graph_stream_self_feature_access: none
  graph_encoder: none
"""

ARMS = {"graph": GRAPH_MODEL, "graph_ablated": GRAPH_ABLATED_MODEL}


def write_config(
    tmp_path,
    *,
    name,
    arm="graph",
    max_epochs=40,
    patience=10,
    learning_rate=0.01,
    training_extra="",
):
    output_dir = tmp_path / name
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(
        f"""
dataset:
  name: synthetic-concept-demo
  task: fifteen_minute_ahead_speed
  adjacency: synthetic_physical
split:
  strategy: temporal
  train: 0.5
  validation: 0.25
  test: 0.25
temporal:
  frequency_minutes: 5
  horizon_minutes: 15
  horizon_steps: 3
  lag_minutes: [0, 5, 10, 15, 30, 60]
features:
  local:
    - current_speed
    - current_speed_missing
    - lag_5m
    - lag_10m
    - lag_15m
    - lag_30m
    - lag_60m
    - time_of_day
    - day_of_week
    - weekend
  neighbor:
    - neighbor_current_speed
    - neighbor_lag_5m
    - neighbor_lag_10m
    - neighbor_lag_15m
    - neighbor_lag_30m
    - neighbor_lag_60m
missingness:
  target: mask_missing_targets
  covariates: past_observed_lag_imputation
  future_looking_imputation: false
scaling:
  mode: train_period_standardization
  fit_on: train
  target: standardize
  features: standardize_continuous
graph:
  source: synthetic_physical
  format: fixture_edges
  edge_weight: fixture_weight
  directed: true
{ARMS[arm].strip()}
optimizer:
  name: adam
  learning_rate: {learning_rate}
  max_epochs: {max_epochs}
training:
  path: {TRAINING_PATH}
  early_stopping_patience: {patience}
{training_extra.rstrip()}
output:
  directory: {output_dir}
  run_name: {name}
""".strip()
    )
    return config_path


def read_json(path):
    return json.loads(path.read_text())


def test_train_command_selects_the_optimizer_trained_path(tmp_path):
    config_path = write_config(tmp_path, name="optimizer-graph")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "graphnamlss",
            "train",
            "--config",
            str(config_path),
            "--seed",
            str(DEMO_SEED),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    run_dir = tmp_path / "optimizer-graph"
    summary = read_json(run_dir / "train_summary.json")
    assert summary["training"]["path"] == TRAINING_PATH
    assert summary["training"]["optimizer"]["name"] == "adam"
    assert read_json(run_dir / "resolved_config.json")["training"]["path"] == (
        TRAINING_PATH
    )

    history = read_json(run_dir / "training_history.json")
    assert [entry["epoch"] for entry in history] == list(range(len(history)))
    assert len(history) > 2
    train_nll = [entry["train_nll"] for entry in history]
    assert len(set(train_nll)) == len(train_nll), "every epoch moves the model"

    selection = summary["selection"]
    assert selection["criterion"] == "validation_nll"
    assert selection["selected_epoch"] >= 1
    checkpoint = run_dir / summary["checkpoint"]["path"]
    assert checkpoint.is_file()
    assert summary["checkpoint"]["epoch"] == selection["selected_epoch"]

    metrics = read_json(run_dir / "metrics.json")
    assert set(metrics) == {"train", "validation", "test"}
    assert (run_dir / "predictions.json").is_file()


def train(tmp_path, *, name, arm="graph", seed=DEMO_SEED, **kwargs):
    config = load_experiment_config(
        write_config(tmp_path, name=name, arm=arm, **kwargs)
    )
    summary = train_namlss_on_traffic(config, seed=seed)
    return summary, config.output.directory


@pytest.fixture(scope="module", params=sorted(ARMS))
def trained_arm(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp(request.param)
    summary, run_dir = train(tmp_path, name=request.param, arm=request.param)
    return request.param, summary, run_dir


def test_selected_candidate_improves_training_objective_over_initialization(
    trained_arm,
):
    _arm, summary, run_dir = trained_arm
    history = read_json(run_dir / "training_history.json")
    selected = history[summary["selection"]["selected_epoch"]]

    assert history[0]["epoch"] == 0
    assert selected["train_nll"] < history[0]["train_nll"]
    assert summary["selection"]["initial_train_nll"] == history[0]["train_nll"]


def test_every_prediction_satisfies_the_positive_scale_contract(trained_arm):
    _arm, _summary, run_dir = trained_arm
    predictions = read_json(run_dir / "predictions.json")
    metrics = read_json(run_dir / "metrics.json")

    for split_name, rows in predictions["splits"].items():
        assert rows, split_name
        for row in rows:
            for sigma in (row["sigma"], row["standardized"]["sigma"]):
                assert math.isfinite(sigma) and sigma > 0.0, (split_name, row)
            assert math.isfinite(row["mu"])
        assert math.isfinite(metrics[split_name]["nll"])


def test_graph_ablated_arm_removes_the_graph_stream_structurally(tmp_path):
    summary, run_dir = train(tmp_path, name="ablated", arm="graph_ablated")
    checkpoint = torch.load(run_dir / summary["checkpoint"]["path"])

    assert summary["model"]["graph_stream"] == "ablated"
    assert summary["training"]["parameter_count"]["graph_stream"] == 0
    assert "graph" not in summary
    assert not (run_dir / "graph_gates.json").exists()
    assert not (run_dir / "graph_contributions.json").exists()
    assert not [key for key in checkpoint["state_dict"] if key.startswith("graph")]
    assert all("gates" not in entry for entry in summary["training_history"])


def test_graph_arm_reports_non_negative_gates_and_training_centred_contributions(
    tmp_path,
):
    summary, run_dir = train(tmp_path, name="graph-gates")
    gates = read_json(run_dir / "graph_gates.json")
    contributions = read_json(run_dir / "graph_contributions.json")
    train_rows = contributions["splits"]["train"]

    assert summary["graph"]["graph_head_normalization"] == "unit_training_std"
    assert [row["parameter"] for row in gates] == ["mu", "sigma"]
    for gate_row in gates:
        name, gate = gate_row["parameter"], gate_row["gate"]
        assert gate >= 0.0
        gated = [row[f"gated_{name}"] for row in train_rows]
        mean = sum(gated) / len(gated)
        std = math.sqrt(sum((value - mean) ** 2 for value in gated) / len(gated))
        # unit_training_std: the gate is the training scale of its contribution.
        assert mean == pytest.approx(0.0, abs=1e-5)
        assert std == pytest.approx(gate, rel=1e-3)
        for row in train_rows:
            assert row[f"gated_{name}"] == pytest.approx(gate * row[name], abs=1e-5)


def test_unknown_training_path_is_a_config_error(tmp_path):
    config_path = write_config(tmp_path, name="unknown-path")
    config_path.write_text(
        config_path.read_text().replace(TRAINING_PATH, "closed_form_magic")
    )

    result = subprocess.run(
        [sys.executable, "-m", "graphnamlss", "train", "--config", str(config_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "training.path" in result.stderr


def demo_inputs(config, *, seed=DEMO_SEED):
    """Scaled Demo Fixture splits as model inputs, plus the graph metadata."""
    from graphnamlss.graph_encoder import GraphMetadata
    from graphnamlss.optimizer_training import graph_namlss_inputs
    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture
    from graphnamlss.traffic_scaling import fit_traffic_scaling_policy

    fixture = load_localized_congestion_spillover_demo_fixture(seed=seed)
    splits = fixture.temporal_split_observations(
        train=config.split.train,
        validation=config.split.validation,
        test=config.split.test,
    )
    policy = fit_traffic_scaling_policy(splits["train"])
    inputs = {
        split_name: graph_namlss_inputs(
            policy.transform_split(split).observations,
            node_ids=fixture.sensors,
            local_feature_names=config.features.local,
            graph_feature_names=config.features.neighbor,
        )
        for split_name, split in splits.items()
    }
    metadata = GraphMetadata.from_edges(
        node_ids=fixture.sensors, edges=fixture.adjacency
    )
    return inputs, metadata


def build(config, metadata, *, seed):
    from graphnamlss.optimizer_training import build_optimizer_trained_graph_namlss

    return build_optimizer_trained_graph_namlss(config, metadata, seed=seed)


def arm_configs(tmp_path, **kwargs):
    return {
        arm: load_experiment_config(
            write_config(tmp_path, name=f"build-{arm}", arm=arm, **kwargs)
        )
        for arm in ARMS
    }


def local_state(model):
    return {
        key: value
        for key, value in model.state_dict().items()
        if key.startswith(("local_components.", "intercepts"))
    }


def test_a_seed_initializes_the_local_components_identically_in_both_arms(tmp_path):
    configs = arm_configs(tmp_path)
    _inputs, metadata = demo_inputs(configs["graph"])

    graph_model = build(configs["graph"], metadata, seed=7)
    ablated_model = build(configs["graph_ablated"], metadata, seed=7)
    other_seed = build(configs["graph"], metadata, seed=8)

    graph_local, ablated_local = local_state(graph_model), local_state(ablated_model)
    assert graph_local.keys() == ablated_local.keys()
    assert graph_local
    for key in graph_local:
        assert torch.equal(graph_local[key], ablated_local[key]), key
    assert not torch.equal(
        graph_local["local_components.weights.0"],
        local_state(other_seed)["local_components.weights.0"],
    )


def test_both_arms_start_from_the_same_predictive_function(tmp_path):
    configs = arm_configs(tmp_path)
    inputs, metadata = demo_inputs(configs["graph"])
    models = {arm: build(config, metadata, seed=7) for arm, config in configs.items()}

    predictions = {
        arm: model.fit_reference(inputs["train"]).predict(inputs["validation"])
        for arm, model in models.items()
    }

    assert models["graph"].has_graph_stream
    assert not models["graph_ablated"].has_graph_stream
    for parameter in ("mu", "sigma"):
        assert torch.equal(
            predictions["graph"][parameter], predictions["graph_ablated"][parameter]
        )


LOCAL_PARTS = {
    "local additive components": "local_components.weights.",
    "local intercepts": "intercepts",
}
GRAPH_PARTS = {
    "shared graph representation": "graph_encoder.",
    "mu graph head": "graph_contribution.heads.mu.",
    "sigma graph head": "graph_contribution.heads.sigma.",
    "mu Graph Contribution Gate": "graph_contribution.gates.mu",
    "sigma Graph Contribution Gate": "graph_contribution.gates.sigma",
}


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_training_updates_every_part_of_the_model(tmp_path, arm):
    summary, run_dir = train(tmp_path, name="updates", arm=arm)
    config = load_experiment_config(tmp_path / "updates.yaml")
    _inputs, metadata = demo_inputs(config)
    initial = build(config, metadata, seed=DEMO_SEED).state_dict()
    trained = torch.load(run_dir / summary["checkpoint"]["path"])["state_dict"]

    parts = dict(LOCAL_PARTS, **(GRAPH_PARTS if arm == "graph" else {}))
    assert trained.keys() == initial.keys()
    for part, prefix in parts.items():
        keys = [key for key in initial if key.startswith(prefix)]
        assert keys, part
        assert any(not torch.equal(initial[key], trained[key]) for key in keys), part


def test_held_out_predictions_depend_only_on_their_own_row(tmp_path):
    configs = arm_configs(tmp_path, training_extra="  graph_gate_init: 0.5")
    inputs, metadata = demo_inputs(configs["graph"])
    model = build(configs["graph"], metadata, seed=7).fit_reference(inputs["train"])
    kept = [0, 3, 7]

    whole_split = model(inputs["validation"])
    fewer_rows = model(inputs["validation"].select_time_points(kept))

    torch.testing.assert_close(fewer_rows.eta, whole_split.eta[kept])
    torch.testing.assert_close(
        fewer_rows.graph.centered_contributions,
        whole_split.graph.centered_contributions[kept],
    )
    torch.testing.assert_close(
        fewer_rows.local_contributions, whole_split.local_contributions[kept]
    )


def fixture_with_shifted_targets(config, split_name, shift=40.0):
    """The Demo Fixture with only one partition's target labels changed."""
    from dataclasses import replace

    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    fixture = load_localized_congestion_spillover_demo_fixture(seed=DEMO_SEED)
    splits = fixture.temporal_split_observations(
        train=config.split.train,
        validation=config.split.validation,
        test=config.split.test,
    )
    shifted_times = {observation.time_index for observation in splits[split_name]}
    return replace(
        fixture,
        observations=tuple(
            replace(observation, target_speed=observation.target_speed + shift)
            if observation.time_index in shifted_times
            and observation.target_speed is not None
            else observation
            for observation in fixture.observations
        ),
    )


def train_on_fixture(tmp_path, *, name, fixture=None, shifted_split=None, **kwargs):
    from graphnamlss.optimizer_training import train_optimizer_trained_graph_namlss
    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    config = load_experiment_config(write_config(tmp_path, name=name, **kwargs))
    if shifted_split is not None:
        fixture = fixture_with_shifted_targets(config, shifted_split)
    elif fixture is None:
        fixture = load_localized_congestion_spillover_demo_fixture(seed=DEMO_SEED)
    summary = train_optimizer_trained_graph_namlss(config, fixture, seed=DEMO_SEED)
    checkpoint = torch.load(config.output.directory / summary["checkpoint"]["path"])
    return summary, checkpoint["state_dict"]


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_test_targets_never_reach_training_or_selection(tmp_path, arm):
    base, base_state = train_on_fixture(tmp_path, name="base", arm=arm)
    shifted, shifted_state = train_on_fixture(
        tmp_path, name="shifted-test", arm=arm, shifted_split="test"
    )

    assert shifted["training_history"] == base["training_history"]
    assert shifted["selection"] == base["selection"]
    for key in base_state:
        assert torch.equal(shifted_state[key], base_state[key]), key
    for split_name in ("train", "validation"):
        assert shifted["metrics"][split_name] == base["metrics"][split_name]
    assert shifted["metrics"]["test"]["nll"] != base["metrics"]["test"]["nll"]


EVALUATED_PARTITIONS = ["train", "validation"]


def train_fixture_run(tmp_path, *, name, fixture, seal_test_partition, arm="graph"):
    from graphnamlss.optimizer_training import train_optimizer_trained_graph_namlss

    config = load_experiment_config(
        write_config(tmp_path, name=name, arm=arm, max_epochs=8, patience=4)
    )
    summary = train_optimizer_trained_graph_namlss(
        config, fixture, seed=DEMO_SEED, seal_test_partition=seal_test_partition
    )
    return summary, config.output.directory


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_a_sealed_run_writes_no_test_metrics_or_predictions(tmp_path, arm):
    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    fixture = load_localized_congestion_spillover_demo_fixture(seed=DEMO_SEED)
    unsealed, unsealed_dir = train_fixture_run(
        tmp_path, name="unsealed", fixture=fixture, seal_test_partition=False, arm=arm
    )
    sealed, sealed_dir = train_fixture_run(
        tmp_path, name="sealed", fixture=fixture, seal_test_partition=True, arm=arm
    )

    metrics = read_json(sealed_dir / "metrics.json")
    predictions = read_json(sealed_dir / "predictions.json")
    restore = read_json(sealed_dir / "checkpoint_restore.json")
    assert sorted(metrics) == EVALUATED_PARTITIONS
    assert sorted(predictions["splits"]) == EVALUATED_PARTITIONS
    assert sorted(sealed["splits"]) == EVALUATED_PARTITIONS
    assert sorted(sealed["loss"]) == EVALUATED_PARTITIONS
    assert sorted(restore["verification"]["splits"]) == EVALUATED_PARTITIONS
    assert restore["verification"]["status"] == "passed"
    if arm == "graph":
        contributions = read_json(sealed_dir / "graph_contributions.json")
        assert sorted(contributions["splits"]) == EVALUATED_PARTITIONS
    assert sorted(read_json(unsealed_dir / "metrics.json")) == [
        "test",
        "train",
        "validation",
    ]
    # Even the missingness report describes only the partitions a run reads.
    rows = {name: split["prediction_count"] for name, split in unsealed["splits"].items()}
    assert unsealed["missingness"]["fixture"]["observation_count"] == sum(rows.values())
    assert sealed["missingness"]["fixture"]["observation_count"] == (
        rows["train"] + rows["validation"]
    )

    # Sealing changes what is scored after selection, never the training.
    assert sealed["training_history"] == unsealed["training_history"]
    assert sealed["selection"] == unsealed["selection"]
    sealed_state = torch.load(sealed_dir / "selected_checkpoint.pt")["state_dict"]
    unsealed_state = torch.load(unsealed_dir / "selected_checkpoint.pt")["state_dict"]
    for key in unsealed_state:
        assert torch.equal(sealed_state[key], unsealed_state[key]), key
    unsealed_predictions = read_json(unsealed_dir / "predictions.json")
    for split_name in EVALUATED_PARTITIONS:
        assert metrics[split_name] == unsealed["metrics"][split_name]
        assert predictions["splits"][split_name] == (
            unsealed_predictions["splits"][split_name]
        )


def test_a_sealed_run_records_the_sealed_test_partition_in_its_provenance(tmp_path):
    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    fixture = load_localized_congestion_spillover_demo_fixture(seed=DEMO_SEED)
    unsealed, _ = train_fixture_run(
        tmp_path, name="unsealed", fixture=fixture, seal_test_partition=False
    )
    sealed, sealed_dir = train_fixture_run(
        tmp_path, name="sealed", fixture=fixture, seal_test_partition=True
    )
    checkpoint = torch.load(sealed_dir / "selected_checkpoint.pt")

    for training in (
        sealed["training"],
        read_json(sealed_dir / "train_summary.json")["training"],
        checkpoint["provenance"]["training"],
    ):
        assert training["test_partition"] == "sealed"
        assert training["evaluated_partitions"] == EVALUATED_PARTITIONS
    assert unsealed["training"]["test_partition"] == "read_after_selection"
    assert unsealed["training"]["evaluated_partitions"] == [
        "train",
        "validation",
        "test",
    ]


def fixture_with_unpreparable_test_partition(config):
    """The Demo Fixture with test rows whose covariates cannot be scaled."""
    from dataclasses import replace

    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    fixture = load_localized_congestion_spillover_demo_fixture(seed=DEMO_SEED)
    splits = fixture.temporal_split_observations(
        train=config.split.train,
        validation=config.split.validation,
        test=config.split.test,
    )
    test_times = {observation.time_index for observation in splits["test"]}

    def unpreparable(covariates):
        return {name: "sealed" for name in covariates}

    return replace(
        fixture,
        observations=tuple(
            replace(
                observation,
                local_covariates=unpreparable(observation.local_covariates),
                neighbor_covariates=unpreparable(observation.neighbor_covariates),
            )
            if observation.time_index in test_times
            else observation
            for observation in fixture.observations
        ),
    )


def test_a_sealed_run_never_prepares_the_test_partition(tmp_path):
    config = load_experiment_config(write_config(tmp_path, name="probe"))
    fixture = fixture_with_unpreparable_test_partition(config)

    with pytest.raises((TypeError, ValueError)):
        train_fixture_run(
            tmp_path, name="unsealed", fixture=fixture, seal_test_partition=False
        )
    sealed, sealed_dir = train_fixture_run(
        tmp_path, name="sealed", fixture=fixture, seal_test_partition=True
    )

    assert sorted(read_json(sealed_dir / "metrics.json")) == EVALUATED_PARTITIONS
    assert sealed["training"]["test_partition"] == "sealed"


def selected_by_validation_nll(history):
    return min(range(1, len(history)), key=lambda epoch: history[epoch]["validation_nll"])


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_validation_targets_select_the_checkpoint_but_never_update_parameters(
    tmp_path, arm
):
    base, _ = train_on_fixture(tmp_path, name="base", arm=arm)
    shifted, _ = train_on_fixture(
        tmp_path, name="shifted-validation", arm=arm, shifted_split="validation"
    )
    base_history = base["training_history"]
    shifted_history = shifted["training_history"]
    shared_epochs = min(len(base_history), len(shifted_history))

    for epoch in range(shared_epochs):
        assert shifted_history[epoch]["train_nll"] == base_history[epoch]["train_nll"]
    assert shifted_history[1]["validation_nll"] != base_history[1]["validation_nll"]
    for summary in (base, shifted):
        history = summary["training_history"]
        assert summary["selection"]["selected_epoch"] == selected_by_validation_nll(
            history
        )


def test_seed_paired_arms_see_the_same_data_order(tmp_path):
    histories = {
        arm: train_on_fixture(
            tmp_path,
            name=f"order-{arm}",
            arm=arm,
            max_epochs=6,
            patience=6,
            training_extra="  batch_time_points: 8",
        )[0]["training_history"]
        for arm in ARMS
    }
    other_seed, _ = train(
        tmp_path,
        name="order-other-seed",
        seed=DEMO_SEED + 1,
        max_epochs=6,
        patience=6,
        training_extra="  batch_time_points: 8",
    )

    orders = {
        arm: [entry["batch_order_digest"] for entry in history[1:]]
        for arm, history in histories.items()
    }
    assert len(orders["graph"]) == 6
    assert orders["graph"] == orders["graph_ablated"]
    assert len(set(orders["graph"])) == 6, "time points are reshuffled every epoch"
    assert [
        entry["batch_order_digest"] for entry in other_seed["training_history"][1:]
    ] != orders["graph"]
