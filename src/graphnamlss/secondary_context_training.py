"""Optimizer-trained METR-LA Merit Probe Secondary Context models.

The Distributional GNN Baseline and the Point GNN Reference train by the same
optimizer recipe as the Merit Probe's two primary arms (ADR 0005), through
``optimize_by_recipe``: Adam on a training-partition objective, the seed's data
order, the recipe's batching, gradient clipping, stopping rule and epoch budget.
The validation partition selects the checkpoint and stops training. The test
partition is read only after the checkpoint is selected.

The Distributional GNN Baseline minimizes Gaussian location-scale NLL and
selects by validation NLL. The Point GNN Reference minimizes squared error and
selects by validation MSE. Each sensor's node features are its own local
features followed by its neighbor features, so both models see what
Tracer-Bullet GraphNAMLSS sees.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from graphnamlss.config import ConfigError, ExperimentConfig
from graphnamlss.distributional_gnn import DistributionalGNNBaseline, PointGNNReference
from graphnamlss.graph_encoder import GraphMetadata
from graphnamlss.likelihood import gaussian_nll
from graphnamlss.optimizer_training import (
    CHECKPOINT_FILENAME,
    GraphNAMLSSInputs,
    _environment_provenance,
    _missingness_report,
    _observation_positions,
    derived_training_seeds,
    graph_namlss_inputs,
    graph_payload,
    optimize_by_recipe,
    recipe_record,
    scaling_policy_payload,
    validate_recipe_optimizer,
)
from graphnamlss.traffic_scaling import fit_traffic_scaling_policy
from graphnamlss.training import (
    _inverse_softplus,
    _is_supported_real_traffic_config,
    _is_synthetic_config,
    _load_traffic_fixture,
    _metric_report_dict,
    _metrics_for_split,
    _point_metric_report_dict,
    _point_metrics_for_split,
    _prediction_artifact,
    _scaling_summary,
    _split_summary,
    _validate_traffic_policy_config,
    _write_json,
    _write_training_artifacts,
)

OPTIMIZER_TRAINED_DISTRIBUTIONAL_GNN_TRAINING = (
    "optimizer_trained_distributional_gnn_training"
)
OPTIMIZER_TRAINED_POINT_GNN_TRAINING = "optimizer_trained_point_gnn_training"
CHECKPOINT_FORMAT = "graphnamlss.optimizer_trained_secondary_context.v1"
SELF_FEATURE_ACCESS = "self_inclusive"

__all__ = [
    "OPTIMIZER_TRAINED_DISTRIBUTIONAL_GNN_TRAINING",
    "OPTIMIZER_TRAINED_POINT_GNN_TRAINING",
    "SECONDARY_CONTEXT_TRAINING_PATHS",
    "build_optimizer_trained_secondary_context_model",
    "train_optimizer_trained_distributional_gnn",
    "train_optimizer_trained_point_gnn",
    "train_optimizer_trained_secondary_context_on_traffic",
    "validate_optimizer_trained_secondary_context_config",
]


@dataclass(frozen=True)
class _SecondaryContextModel:
    """What distinguishes one secondary context model under the shared recipe."""

    name: str
    training_path: str
    family: str
    variant: str
    distribution: str
    graph_injection: str
    prediction_type: str
    objective: str
    objective_name: str


_DISTRIBUTIONAL_GNN = _SecondaryContextModel(
    name="Distributional GNN Baseline",
    training_path=OPTIMIZER_TRAINED_DISTRIBUTIONAL_GNN_TRAINING,
    family="DistributionalGNN",
    variant="baseline",
    distribution="gaussian_location_scale",
    graph_injection="direct_distributional_parameters",
    prediction_type="distributional",
    objective="nll",
    objective_name="gaussian_location_scale_nll",
)
_POINT_GNN = _SecondaryContextModel(
    name="Point GNN Reference",
    training_path=OPTIMIZER_TRAINED_POINT_GNN_TRAINING,
    family="PointGNN",
    variant="reference",
    distribution="conditional_mean",
    graph_injection="direct_mean",
    prediction_type="point",
    objective="mse",
    objective_name="squared_error",
)
_MODELS = {model.training_path: model for model in (_DISTRIBUTIONAL_GNN, _POINT_GNN)}
SECONDARY_CONTEXT_TRAINING_PATHS = tuple(_MODELS)


def validate_optimizer_trained_secondary_context_config(
    config: ExperimentConfig,
) -> None:
    _secondary_context_model(config)


def _secondary_context_model(config: ExperimentConfig) -> _SecondaryContextModel:
    """The secondary context model the config trains, after checking the config."""

    path = None if config.training is None else config.training.path
    if path not in _MODELS:
        raise ConfigError(
            "Unknown training.path; supported: "
            f"{', '.join(SECONDARY_CONTEXT_TRAINING_PATHS)}."
        )
    model = _MODELS[path]
    if not _is_synthetic_config(config) and not _is_supported_real_traffic_config(
        config
    ):
        raise ConfigError(
            f"Optimizer-trained {model.name} supports synthetic traffic, METR-LA "
            "and PEMS-BAY."
        )
    settings = {
        "family": model.family,
        "variant": model.variant,
        "distribution": model.distribution,
        "graph_representation": "shared",
        "graph_injection": model.graph_injection,
        "graph_stream_self_feature_access": SELF_FEATURE_ACCESS,
        "graph_encoder": "graphsage",
    }
    if any(getattr(config.model, key) != value for key, value in settings.items()):
        raise ConfigError(
            f"{path} trains the {model.name} with "
            + ", ".join(f"model.{key}={value}" for key, value in settings.items())
            + "."
        )
    validate_recipe_optimizer(config, model_name=model.name)
    if config.graph is None or not config.features.local or not config.features.neighbor:
        raise ConfigError(
            f"Optimizer-trained {model.name} needs graph metadata, local features "
            "and neighbor graph features."
        )
    _validate_traffic_policy_config(config)
    return model


def build_optimizer_trained_secondary_context_model(
    config: ExperimentConfig, graph_metadata: GraphMetadata, *, seed: int
) -> DistributionalGNNBaseline | PointGNNReference:
    """Initialize the configured model from the seed's graph initialization stream.

    Like the primary arms' intercepts, the output biases start at the
    standardized training marginal: ``mu`` at 0 and ``sigma`` at 1.
    """

    model_spec = _secondary_context_model(config)
    recipe = config.training
    input_dim = len(config.features.local) + len(config.features.neighbor)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derived_training_seeds(seed)["graph_init_seed"])
        if model_spec is _DISTRIBUTIONAL_GNN:
            model = DistributionalGNNBaseline(
                input_dim=input_dim,
                embedding_dim=recipe.graph_embedding_dim,
                num_layers=recipe.graph_encoder_layers,
            )
            output_biases = (
                (model.heads["mu"].bias, 0.0),
                (model.heads["sigma"].bias, _inverse_softplus(1.0)),
            )
        else:
            model = PointGNNReference(
                input_dim=input_dim,
                embedding_dim=recipe.graph_embedding_dim,
                num_layers=recipe.graph_encoder_layers,
            )
            output_biases = ((model.mean_head.bias, 0.0),)
    with torch.no_grad():
        for bias, value in output_biases:
            bias.fill_(value)
    model.graph_metadata = graph_metadata
    return model


def train_optimizer_trained_secondary_context_on_traffic(
    config: ExperimentConfig, *, seed: int
) -> dict[str, Any]:
    validate_optimizer_trained_secondary_context_config(config)
    return _train(config, _load_traffic_fixture(config, seed=seed), seed=seed)


def train_optimizer_trained_distributional_gnn(
    config: ExperimentConfig, fixture: Any, *, seed: int
) -> dict[str, Any]:
    """Train the Distributional GNN Baseline on a traffic fixture and write its run."""

    _require(config, _DISTRIBUTIONAL_GNN)
    return _train(config, fixture, seed=seed)


def train_optimizer_trained_point_gnn(
    config: ExperimentConfig, fixture: Any, *, seed: int
) -> dict[str, Any]:
    """Train the Point GNN Reference on a traffic fixture and write its run."""

    _require(config, _POINT_GNN)
    return _train(config, fixture, seed=seed)


def _require(config: ExperimentConfig, expected: _SecondaryContextModel) -> None:
    if _secondary_context_model(config) is not expected:
        raise ConfigError(
            f"The {expected.name} trains with training.path={expected.training_path}."
        )


def _train(config: ExperimentConfig, fixture: Any, *, seed: int) -> dict[str, Any]:
    model_spec = _secondary_context_model(config)
    splits = fixture.temporal_split_observations(
        train=config.split.train,
        validation=config.split.validation,
        test=config.split.test,
    )
    scaling_policy = fit_traffic_scaling_policy(splits["train"])
    metadata = GraphMetadata.from_edges(
        node_ids=fixture.sensors, edges=fixture.adjacency, use_edge_weights=True
    )

    def prepared(split_name: str) -> tuple[Any, GraphNAMLSSInputs]:
        scaled = scaling_policy.transform_split(splits[split_name])
        return scaled, graph_namlss_inputs(
            scaled.observations,
            node_ids=fixture.sensors,
            local_feature_names=config.features.local,
            graph_feature_names=config.features.neighbor,
        )

    scaled_splits: dict[str, Any] = {}
    split_inputs: dict[str, GraphNAMLSSInputs] = {}
    for split_name in ("train", "validation"):
        scaled_splits[split_name], split_inputs[split_name] = prepared(split_name)

    seeds = derived_training_seeds(seed)
    model = build_optimizer_trained_secondary_context_model(config, metadata, seed=seed)
    objective = _OBJECTIVES[model_spec.objective]

    def evaluate(epoch: int) -> dict[str, Any]:
        model.eval()
        with torch.no_grad():
            return {
                "epoch": epoch,
                f"train_{model_spec.objective}": float(
                    objective(_forward(model, split_inputs["train"]), split_inputs["train"])
                ),
                f"validation_{model_spec.objective}": float(
                    objective(
                        _forward(model, split_inputs["validation"]),
                        split_inputs["validation"],
                    )
                ),
            }

    selection = optimize_by_recipe(
        model,
        split_inputs["train"],
        config,
        seeds,
        objective=model_spec.objective,
        batch_loss=lambda batch: objective(_forward(model, batch), batch),
        evaluate=evaluate,
    )
    model.load_state_dict(selection["state_dict"])

    # The test partition is read only now, after the checkpoint is selected.
    scaled_splits["test"], split_inputs["test"] = prepared("test")

    return _write_run(
        config,
        fixture,
        model_spec=model_spec,
        missingness=_missingness_report(fixture, splits, list(split_inputs)),
        model=model,
        seeds=seeds,
        selection=selection,
        scaled_splits=scaled_splits,
        split_inputs=split_inputs,
        scaling_policy=scaling_policy,
    )


def _forward(model: Any, inputs: GraphNAMLSSInputs) -> dict[str, Any]:
    """Predict from each sensor's local features followed by its neighbor features."""

    node_features = torch.cat((inputs.local_features, inputs.graph_features), dim=-1)
    return model(node_features, model.graph_metadata)


def _gaussian_nll(prediction: Mapping[str, Any], inputs: GraphNAMLSSInputs) -> Any:
    try:
        return gaussian_nll(
            mu=prediction["mu"],
            sigma=prediction["sigma"],
            target=inputs.target,
            mask=inputs.observed,
        )
    except ValueError as exc:
        raise ValueError(f"Optimizer-trained Distributional GNN diverged: {exc}") from exc


def _squared_error(prediction: Mapping[str, Any], inputs: GraphNAMLSSInputs) -> Any:
    observed = inputs.observed
    if not bool(observed.any()):
        raise ValueError("Squared error requires at least one observed target.")
    loss = ((prediction["mu"] - inputs.target)[observed] ** 2).mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError("Optimizer-trained Point GNN diverged: non-finite squared error.")
    return loss


_OBJECTIVES = {"nll": _gaussian_nll, "mse": _squared_error}


def _write_run(
    config: ExperimentConfig,
    fixture: Any,
    *,
    model_spec: _SecondaryContextModel,
    missingness: Mapping[str, Any],
    model: Any,
    seeds: Mapping[str, int],
    selection: Mapping[str, Any],
    scaled_splits: Mapping[str, Any],
    split_inputs: Mapping[str, GraphNAMLSSInputs],
    scaling_policy: Any,
) -> dict[str, Any]:
    output_directory = config.output.directory
    output_directory.mkdir(parents=True, exist_ok=True)
    resolved = config.to_resolved_dict()
    resolved["train"] = True
    resolved["training_seed"] = seeds["seed"]
    recipe = config.training
    node_features = [*config.features.local, *config.features.neighbor]
    training = {
        "path": model_spec.training_path,
        "objective": model_spec.objective_name,
        "objective_partition": "train",
        **recipe_record(config, criterion=f"validation_{model_spec.objective}"),
        "test_partition": "read_after_selection",
        "evaluated_partitions": list(split_inputs),
        "seeds": dict(seeds),
        "parameter_count": {
            "total": sum(parameter.numel() for parameter in model.parameters())
        },
    }
    checkpoint = _save_checkpoint(
        output_directory,
        model,
        model_spec=model_spec,
        provenance={
            "resolved_config": resolved,
            "seed": seeds["seed"],
            "training": training,
            "selection": dict(selection["summary"]),
            "training_history": selection["history"],
            "environment": _environment_provenance(),
        },
        fixture=fixture,
        scaling_policy=scaling_policy,
    )
    # The Selected Checkpoint is on disk before any partition is scored.
    predictions = {
        split_name: _observation_predictions(
            model, inputs, scaled_splits[split_name].observations
        )
        for split_name, inputs in split_inputs.items()
    }
    if model_spec.prediction_type == "distributional":
        reports = {
            split_name: _metrics_for_split(predictions[split_name], split.observations)
            for split_name, split in scaled_splits.items()
        }
        metrics = {name: _metric_report_dict(report) for name, report in reports.items()}
        loss = {name: report.nll for name, report in reports.items()}
    else:
        reports = {
            split_name: _point_metrics_for_split(
                predictions[split_name], split.observations
            )
            for split_name, split in scaled_splits.items()
        }
        metrics = {
            name: _point_metric_report_dict(report) for name, report in reports.items()
        }
        loss = {name: report.rmse**2 for name, report in reports.items()}

    output: dict[str, Any] = {
        "run_name": config.output.run_name,
        "model": {
            "family": config.model.family,
            "variant": config.model.variant,
            "distribution": config.model.distribution,
            "prediction_type": model_spec.prediction_type,
        },
        "training": training,
        "selection": dict(selection["summary"]),
        "checkpoint": checkpoint,
        "loss": loss,
        "metrics": metrics,
        "resolved_config": resolved,
        "scaling": _scaling_summary(config, scaling_policy),
        "missingness": {
            "target_policy": config.missingness.target,
            "covariate_policy": config.missingness.covariates,
            "fixture": dict(missingness),
        },
        "features": {
            "local": list(config.features.local),
            "neighbor": list(config.features.neighbor),
            "node": node_features,
        },
        "graph": {
            "representation": config.model.graph_representation,
            "encoder": config.model.graph_encoder,
            "injection": config.model.graph_injection,
            "self_feature_access": config.model.graph_stream_self_feature_access,
            "node_count": len(fixture.sensors),
            "edge_count": len(fixture.adjacency),
            "node_feature_names": node_features,
            "embedding_dim": recipe.graph_embedding_dim,
            "encoder_layers": recipe.graph_encoder_layers,
        },
        "splits": {
            split_name: _split_summary(split.observations)
            for split_name, split in scaled_splits.items()
        },
        "training_history": selection["history"],
        "prediction_artifact": "predictions.json",
    }
    _write_training_artifacts(output_directory, resolved, output)
    _write_json(
        output_directory / "predictions.json",
        _prediction_artifact(predictions, scaled_splits, scaling_policy),
    )
    return output


def _observation_predictions(
    model: Any, inputs: GraphNAMLSSInputs, observations: Sequence[Any]
) -> dict[str, tuple[float, ...]]:
    model.eval()
    with torch.no_grad():
        prediction = _forward(model, inputs)
    positions = _observation_positions(observations, inputs)
    return {
        name: tuple(float(values[time, node]) for _observation, time, node in positions)
        for name, values in prediction.items()
    }


def _save_checkpoint(
    output_directory: Any,
    model: Any,
    *,
    model_spec: _SecondaryContextModel,
    provenance: Mapping[str, Any],
    fixture: Any,
    scaling_policy: Any,
) -> dict[str, Any]:
    """Save the selected state with its provenance and what rebuilding it needs."""

    path = output_directory / CHECKPOINT_FILENAME
    selection = provenance["selection"]
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "training_path": model_spec.training_path,
            "seeds": dict(provenance["training"]["seeds"]),
            "selected_epoch": selection["selected_epoch"],
            "selection_criterion": selection["criterion"],
            "provenance": dict(provenance),
            "scaling_policy": scaling_policy_payload(scaling_policy),
            "graph": graph_payload(fixture),
            "state_dict": model.state_dict(),
        },
        path,
    )
    return {
        "path": CHECKPOINT_FILENAME,
        "format": CHECKPOINT_FORMAT,
        "epoch": selection["selected_epoch"],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
