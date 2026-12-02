"""Optimizer-trained secondary context models on synthetic traffic.

The Distributional GNN Baseline and the Point GNN Reference train by the same
optimizer recipe as the Merit Probe's two primary arms (ADR 0005): the objective
on the training partition only, validation selecting the checkpoint and
stopping training, and the test partition read only after selection. Each
sensor's node features are its own local features followed by its neighbor
features.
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
DISTRIBUTIONAL_GNN_PATH = "optimizer_trained_distributional_gnn_training"
POINT_GNN_PATH = "optimizer_trained_point_gnn_training"

DISTRIBUTIONAL_GNN_MODEL = """
model:
  family: DistributionalGNN
  variant: baseline
  distribution: gaussian_location_scale
  graph_representation: shared
  graph_injection: direct_distributional_parameters
  graph_stream_self_feature_access: self_inclusive
  graph_encoder: graphsage
"""

POINT_GNN_MODEL = """
model:
  family: PointGNN
  variant: reference
  distribution: conditional_mean
  graph_representation: shared
  graph_injection: direct_mean
  graph_stream_self_feature_access: self_inclusive
  graph_encoder: graphsage
"""

MODELS = {
    "distributional_gnn": (DISTRIBUTIONAL_GNN_MODEL, DISTRIBUTIONAL_GNN_PATH),
    "point_gnn": (POINT_GNN_MODEL, POINT_GNN_PATH),
}

TRACER_BULLET_GRAPH_NAMLSS = (
    """
model:
  family: GraphNAMLSS
  variant: tracer_bullet
  distribution: gaussian_location_scale
  graph_representation: shared
  graph_injection: additive_graph_contribution
  graph_stream_self_feature_access: neighbor_focused
  graph_encoder: graphsage
""",
    "optimizer_trained_graph_namlss_training",
)


def write_config(
    tmp_path,
    *,
    name,
    model="distributional_gnn",
    max_epochs=40,
    patience=10,
    learning_rate=0.01,
    training_extra="",
):
    model_section, training_path = (
        TRACER_BULLET_GRAPH_NAMLSS if model == "primary_candidate" else MODELS[model]
    )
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
{model_section.strip()}
optimizer:
  name: adam
  learning_rate: {learning_rate}
  max_epochs: {max_epochs}
training:
  path: {training_path}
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


def test_train_command_optimizer_trains_the_distributional_gnn_baseline(tmp_path):
    config_path = write_config(tmp_path, name="distributional-gnn")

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
    run_dir = tmp_path / "distributional-gnn"
    summary = read_json(run_dir / "train_summary.json")
    assert summary["training"]["path"] == DISTRIBUTIONAL_GNN_PATH
    assert summary["training"]["objective"] == "gaussian_location_scale_nll"
    assert summary["training"]["objective_partition"] == "train"
    assert summary["training"]["optimizer"]["name"] == "adam"
    assert read_json(run_dir / "resolved_config.json")["training"]["path"] == (
        DISTRIBUTIONAL_GNN_PATH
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
    assert {"nll", "crps", "interval_coverage", "mae", "rmse"} <= set(metrics["test"])
    predictions = read_json(run_dir / "predictions.json")
    assert predictions["prediction_type"] == "distributional"


def train(tmp_path, *, name, model="distributional_gnn", seed=DEMO_SEED, **kwargs):
    config = load_experiment_config(
        write_config(tmp_path, name=name, model=model, **kwargs)
    )
    summary = train_namlss_on_traffic(config, seed=seed)
    return summary, config.output.directory


def test_point_gnn_reference_trains_by_squared_error_and_selects_by_validation_mse(
    tmp_path,
):
    summary, run_dir = train(tmp_path, name="point-gnn", model="point_gnn")
    history = read_json(run_dir / "training_history.json")

    assert summary["training"]["path"] == POINT_GNN_PATH
    assert summary["training"]["objective"] == "squared_error"
    assert summary["training"]["stopping_rule"]["criterion"] == "validation_mse"
    assert summary["selection"]["criterion"] == "validation_mse"
    assert all({"train_mse", "validation_mse"} <= set(entry) for entry in history)
    assert all("validation_nll" not in entry for entry in history)
    selected = summary["selection"]["selected_epoch"]
    assert selected == min(
        range(1, len(history)), key=lambda epoch: history[epoch]["validation_mse"]
    )
    assert summary["checkpoint"]["epoch"] == selected

    metrics = read_json(run_dir / "metrics.json")
    assert set(metrics) == {"train", "validation", "test"}
    for split_metrics in metrics.values():
        assert set(split_metrics) == {"unit", "observed_count", "mae", "rmse"}
    predictions = read_json(run_dir / "predictions.json")
    assert predictions["prediction_type"] == "point"
    for rows in predictions["splits"].values():
        assert all(row["sigma"] is None and math.isfinite(row["mu"]) for row in rows)


OBJECTIVES = {"distributional_gnn": "nll", "point_gnn": "mse"}


@pytest.fixture(scope="module", params=sorted(MODELS))
def trained_model(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp(request.param)
    summary, run_dir = train(tmp_path, name=request.param, model=request.param)
    return request.param, summary, run_dir


def test_selected_checkpoint_improves_training_objective_over_initialization(
    trained_model,
):
    model, summary, run_dir = trained_model
    objective = OBJECTIVES[model]
    history = read_json(run_dir / "training_history.json")
    selected = history[summary["selection"]["selected_epoch"]]

    assert history[0]["epoch"] == 0
    assert selected[f"train_{objective}"] < history[0][f"train_{objective}"]
    assert summary["selection"][f"initial_train_{objective}"] == (
        history[0][f"train_{objective}"]
    )


@pytest.mark.parametrize("trained_model", ["distributional_gnn"], indirect=True)
def test_every_distributional_gnn_prediction_satisfies_the_positive_scale_contract(
    trained_model,
):
    _model, _summary, run_dir = trained_model
    predictions = read_json(run_dir / "predictions.json")
    metrics = read_json(run_dir / "metrics.json")

    for split_name, rows in predictions["splits"].items():
        assert rows, split_name
        for row in rows:
            for sigma in (row["sigma"], row["standardized"]["sigma"]):
                assert math.isfinite(sigma) and sigma > 0.0, (split_name, row)
            assert math.isfinite(row["mu"])
        assert math.isfinite(metrics[split_name]["nll"])


MODEL_PARTS = {
    "distributional_gnn": {
        "graph encoder": "encoder.",
        "mu head": "heads.mu.",
        "sigma head": "heads.sigma.",
    },
    "point_gnn": {
        "graph encoder": "encoder.",
        "mean head": "mean_head.",
    },
}


def build(config, *, seed=DEMO_SEED):
    from graphnamlss.graph_encoder import GraphMetadata
    from graphnamlss.secondary_context_training import (
        build_optimizer_trained_secondary_context_model,
    )
    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    fixture = load_localized_congestion_spillover_demo_fixture(seed=seed)
    metadata = GraphMetadata.from_edges(node_ids=fixture.sensors, edges=fixture.adjacency)
    return build_optimizer_trained_secondary_context_model(config, metadata, seed=seed)


@pytest.mark.parametrize("model", sorted(MODELS))
def test_training_updates_every_part_of_the_model(tmp_path, model):
    summary, run_dir = train(tmp_path, name="updates", model=model)
    config = load_experiment_config(tmp_path / "updates.yaml")
    initial = build(config).state_dict()
    trained = torch.load(run_dir / summary["checkpoint"]["path"])["state_dict"]

    assert trained.keys() == initial.keys()
    for part, prefix in MODEL_PARTS[model].items():
        keys = [key for key in initial if key.startswith(prefix)]
        assert keys, part
        assert any(not torch.equal(initial[key], trained[key]) for key in keys), part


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


def train_on_fixture(tmp_path, *, name, model, shifted_split=None, **kwargs):
    from graphnamlss.secondary_context_training import (
        train_optimizer_trained_distributional_gnn,
        train_optimizer_trained_point_gnn,
    )
    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    trainers = {
        "distributional_gnn": train_optimizer_trained_distributional_gnn,
        "point_gnn": train_optimizer_trained_point_gnn,
    }
    config = load_experiment_config(
        write_config(tmp_path, name=name, model=model, **kwargs)
    )
    if shifted_split is None:
        fixture = load_localized_congestion_spillover_demo_fixture(seed=DEMO_SEED)
    else:
        fixture = fixture_with_shifted_targets(config, shifted_split)
    summary = trainers[model](config, fixture, seed=DEMO_SEED)
    checkpoint = torch.load(config.output.directory / summary["checkpoint"]["path"])
    return summary, checkpoint["state_dict"]


@pytest.mark.parametrize("model", sorted(MODELS))
def test_test_targets_never_reach_training_or_selection(tmp_path, model):
    base, base_state = train_on_fixture(tmp_path, name="base", model=model)
    shifted, shifted_state = train_on_fixture(
        tmp_path, name="shifted-test", model=model, shifted_split="test"
    )

    assert shifted["training_history"] == base["training_history"]
    assert shifted["selection"] == base["selection"]
    for key in base_state:
        assert torch.equal(shifted_state[key], base_state[key]), key
    for split_name in ("train", "validation"):
        assert shifted["metrics"][split_name] == base["metrics"][split_name]
    assert shifted["metrics"]["test"]["rmse"] != base["metrics"]["test"]["rmse"]
    assert base["training"]["test_partition"] == "read_after_selection"


@pytest.mark.parametrize("model", sorted(MODELS))
def test_validation_targets_select_the_checkpoint_but_never_update_parameters(
    tmp_path, model
):
    objective = OBJECTIVES[model]
    base, _ = train_on_fixture(tmp_path, name="base", model=model)
    shifted, _ = train_on_fixture(
        tmp_path, name="shifted-validation", model=model, shifted_split="validation"
    )
    base_history = base["training_history"]
    shifted_history = shifted["training_history"]
    shared_epochs = min(len(base_history), len(shifted_history))

    for epoch in range(shared_epochs):
        assert shifted_history[epoch][f"train_{objective}"] == (
            base_history[epoch][f"train_{objective}"]
        )
    assert shifted_history[1][f"validation_{objective}"] != (
        base_history[1][f"validation_{objective}"]
    )
    for summary in (base, shifted):
        history = summary["training_history"]
        assert summary["selection"]["selected_epoch"] == min(
            range(1, len(history)),
            key=lambda epoch: history[epoch][f"validation_{objective}"],
        )


def fixture_with_shifted_local_features(config, split_name, shift=25.0):
    """The Demo Fixture with one partition's own local speed features changed.

    Neighbor features and targets stay as they are.
    """
    from dataclasses import replace

    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    fixture = load_localized_congestion_spillover_demo_fixture(seed=DEMO_SEED)
    splits = fixture.temporal_split_observations(
        train=config.split.train,
        validation=config.split.validation,
        test=config.split.test,
    )
    shifted_times = {observation.time_index for observation in splits[split_name]}

    def shifted(covariates):
        return {
            name: value + shift if name == "current_speed" and value is not None else value
            for name, value in covariates.items()
        }

    return replace(
        fixture,
        observations=tuple(
            replace(observation, local_covariates=shifted(observation.local_covariates))
            if observation.time_index in shifted_times
            else observation
            for observation in fixture.observations
        ),
    )


@pytest.mark.parametrize("model", sorted(MODELS))
def test_each_sensor_reads_its_own_local_features_and_its_neighbor_features(
    tmp_path, model
):
    from graphnamlss.secondary_context_training import (
        train_optimizer_trained_distributional_gnn,
        train_optimizer_trained_point_gnn,
    )
    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture

    trainer = {
        "distributional_gnn": train_optimizer_trained_distributional_gnn,
        "point_gnn": train_optimizer_trained_point_gnn,
    }[model]
    config = load_experiment_config(write_config(tmp_path, name="base", model=model))
    shifted_config = load_experiment_config(
        write_config(tmp_path, name="shifted-local", model=model)
    )
    base = trainer(
        config,
        load_localized_congestion_spillover_demo_fixture(seed=DEMO_SEED),
        seed=DEMO_SEED,
    )
    shifted = trainer(
        shifted_config,
        fixture_with_shifted_local_features(shifted_config, "test"),
        seed=DEMO_SEED,
    )

    assert base["features"]["node"] == [*config.features.local, *config.features.neighbor]
    assert base["graph"]["self_feature_access"] == "self_inclusive"
    assert shifted["training_history"] == base["training_history"]
    base_test = read_json(tmp_path / "base" / "predictions.json")["splits"]["test"]
    shifted_test = read_json(tmp_path / "shifted-local" / "predictions.json")["splits"][
        "test"
    ]
    assert [row["mu"] for row in shifted_test] != [row["mu"] for row in base_test]


@pytest.mark.parametrize("model", sorted(MODELS))
def test_an_optimizer_trained_gnn_must_read_its_own_local_features(tmp_path, model):
    config_path = write_config(tmp_path, name="neighbor-only", model=model)
    config_path.write_text(
        config_path.read_text().replace("self_inclusive", "neighbor_focused")
    )

    result = subprocess.run(
        [sys.executable, "-m", "graphnamlss", "train", "--config", str(config_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "graph_stream_self_feature_access=self_inclusive" in result.stderr


RECIPE_ASPECTS = (
    "objective_partition",
    "optimizer",
    "batching",
    "gradient_clip_norm",
    "test_partition",
    "seeds",
)


def test_secondary_models_train_by_the_primary_arms_recipe_and_data_order(tmp_path):
    recipe = {
        "max_epochs": 6,
        "patience": 3,
        "training_extra": "  batch_time_points: 8\n  early_stopping_min_delta: 0.001",
    }
    runs = {
        model: train(tmp_path, name=model, model=model, **recipe)[0]
        for model in ("primary_candidate", *sorted(MODELS))
    }
    primary = runs.pop("primary_candidate")

    for model, summary in runs.items():
        for aspect in RECIPE_ASPECTS:
            assert summary["training"][aspect] == primary["training"][aspect], (
                model,
                aspect,
            )
        criterion = f"validation_{OBJECTIVES[model]}"
        assert summary["training"]["stopping_rule"] == dict(
            primary["training"]["stopping_rule"], criterion=criterion
        )
        shared_epochs = min(
            len(summary["training_history"]), len(primary["training_history"])
        )
        assert shared_epochs > 2, model

        def batch_order(run):
            return [
                entry["batch_order_digest"]
                for entry in run["training_history"][1:shared_epochs]
            ]

        assert batch_order(summary) == batch_order(primary), model
    assert primary["training"]["batching"]["batch_time_points"] == 8
    assert primary["training"]["stopping_rule"]["early_stopping_min_delta"] == 0.001
