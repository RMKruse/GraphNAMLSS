"""Optimizer-trained GraphNAMLSS: the Merit Probe Training Standard path.

``optimizer_trained_graph_namlss_training`` trains Tracer-Bullet GraphNAMLSS, or
its Graph-Ablated GraphNAMLSS reference, by Gaussian location-scale NLL on the
training partition (ADR 0004, ADR 0005). Adam updates every part of the model at
once: the local additive components, the shared graph representation, both
parameter heads and the Graph Contribution Gates. Validation NLL, evaluated after
every epoch, selects the checkpoint and stops training. The test partition is
read only after the checkpoint is selected.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import platform
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from graphnamlss.config import ConfigError, ExperimentConfig
from graphnamlss.graph_contribution import (
    CenteredGraphContribution,
    GraphContributionResult,
)
from graphnamlss.graph_encoder import GraphMetadata, TracerBulletGraphEncoder
from graphnamlss.likelihood import gaussian_nll, positive_scale
from graphnamlss.traffic_scaling import fit_traffic_scaling_policy
from graphnamlss.training import (
    _feature_value,
    _inverse_softplus,
    _is_supported_real_traffic_config,
    _is_synthetic_config,
    _is_tracer_bullet_graph_config,
    _load_traffic_fixture,
    _metric_report_dict,
    _metrics_for_split,
    _prediction_artifact,
    _scaling_summary,
    _split_summary,
    _validate_traffic_policy_config,
    _write_json,
    _write_training_artifacts,
)


OPTIMIZER_TRAINED_GRAPH_NAMLSS_TRAINING = "optimizer_trained_graph_namlss_training"
PARAMETER_NAMES = ("mu", "sigma")
SELECTION_CRITERION = "validation_nll"
CHECKPOINT_FILENAME = "selected_checkpoint.pt"
CHECKPOINT_FORMAT = "graphnamlss.optimizer_trained_graph_namlss.v2"
GRAPH_HEAD_NORMALIZATION = "unit_training_std"

__all__ = [
    "CHECKPOINT_FILENAME",
    "GraphNAMLSSDecomposition",
    "GraphNAMLSSInputs",
    "LocalAdditiveComponents",
    "OPTIMIZER_TRAINED_GRAPH_NAMLSS_TRAINING",
    "OptimizerTrainedGraphNAMLSS",
    "build_optimizer_trained_graph_namlss",
    "derived_training_seeds",
    "graph_namlss_inputs",
    "train_optimizer_trained_graph_namlss",
    "train_optimizer_trained_graph_namlss_on_traffic",
    "validate_optimizer_trained_graph_namlss_config",
]


@dataclass(frozen=True)
class GraphNAMLSSInputs:
    """One split as (time point, node, feature) tensors in a fixed node order."""

    time_indices: tuple[int, ...]
    node_ids: tuple[str, ...]
    local_features: Any
    graph_features: Any
    target: Any
    observed: Any

    @property
    def time_point_count(self) -> int:
        return len(self.time_indices)

    def select_time_points(self, positions: Sequence[int]) -> GraphNAMLSSInputs:
        """Return the rows of the given time-point positions, all nodes kept."""
        positions = tuple(positions)
        index = torch.as_tensor(positions, dtype=torch.long)
        return GraphNAMLSSInputs(
            time_indices=tuple(self.time_indices[position] for position in positions),
            node_ids=self.node_ids,
            local_features=self.local_features.index_select(0, index),
            graph_features=self.graph_features.index_select(0, index),
            target=self.target.index_select(0, index),
            observed=self.observed.index_select(0, index),
        )


def graph_namlss_inputs(
    observations: Sequence[Any],
    *,
    node_ids: Sequence[str],
    local_feature_names: Sequence[str],
    graph_feature_names: Sequence[str],
) -> GraphNAMLSSInputs:
    """Arrange Traffic Sensor-Time Observations as model inputs.

    Every sensor must be observed at every time point of the split, because the
    graph stream aggregates over all nodes at one time point.
    """

    node_ids = tuple(node_ids)
    by_key = {
        (observation.sensor_id, observation.time_index): observation
        for observation in observations
    }
    time_indices = tuple(sorted({observation.time_index for observation in observations}))
    if len(by_key) != len(time_indices) * len(node_ids):
        raise ConfigError(
            "Optimizer-trained GraphNAMLSS needs every sensor at every time point."
        )
    grid = [[by_key[(node_id, time_index)] for node_id in node_ids] for time_index in time_indices]

    def features(source: str, names: Sequence[str]) -> Any:
        values = [
            [
                [
                    _feature_value(getattr(observation, source).get(name), name)
                    for name in names
                ]
                for observation in row
            ]
            for row in grid
        ]
        return torch.tensor(values, dtype=torch.float32).reshape(
            len(time_indices), len(node_ids), len(names)
        )

    observed = [
        [
            (not observation.target_missing) and observation.target_speed is not None
            for observation in row
        ]
        for row in grid
    ]
    target = [
        [
            float(observation.target_speed) if is_observed else 0.0
            for observation, is_observed in zip(row, observed_row, strict=True)
        ]
        for row, observed_row in zip(grid, observed, strict=True)
    ]
    return GraphNAMLSSInputs(
        time_indices=time_indices,
        node_ids=node_ids,
        local_features=features("local_covariates", local_feature_names),
        graph_features=features("neighbor_covariates", graph_feature_names),
        target=torch.tensor(target, dtype=torch.float32),
        observed=torch.tensor(observed, dtype=torch.bool),
    )


class LocalAdditiveComponents(torch.nn.Module):
    """NAMLSS local stream: one feature network per local feature.

    Each feature network maps its feature value to one contribution per
    distributional parameter. Contributions are Centered Local Shape Functions:
    centered on the batch while training, and on training statistics stored by
    ``fit_reference`` otherwise.
    """

    def __init__(
        self, *, feature_count: int, parameter_count: int, hidden_dims: Sequence[int]
    ) -> None:
        super().__init__()
        sizes = (1, *hidden_dims, parameter_count)
        self.weights = torch.nn.ParameterList()
        self.biases = torch.nn.ParameterList()
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            bound = 1.0 / math.sqrt(fan_in)
            self.weights.append(
                torch.nn.Parameter(
                    torch.empty(feature_count, fan_in, fan_out).uniform_(-bound, bound)
                )
            )
            self.biases.append(
                torch.nn.Parameter(
                    torch.empty(feature_count, fan_out).uniform_(-bound, bound)
                )
            )
        self.register_buffer(
            "reference_center", torch.zeros(feature_count, parameter_count)
        )
        self.register_buffer("reference_fitted", torch.tensor(False))

    def forward(self, features: Any, *, centering: str) -> Any:
        """Return centered contributions shaped (..., feature, parameter)."""
        raw = self._raw(features)
        if centering == "batch":
            return raw - raw.mean(dim=tuple(range(raw.ndim - 2)))
        if centering != "reference":
            raise ValueError("centering must be batch or reference.")
        if not bool(self.reference_fitted):
            raise ValueError("Reference centering requires fit_reference(...).")
        return raw - self.reference_center

    def fit_reference(self, features: Any) -> LocalAdditiveComponents:
        with torch.no_grad():
            raw = self._raw(features)
            self.reference_center.copy_(raw.mean(dim=tuple(range(raw.ndim - 2))))
            self.reference_fitted.fill_(True)
        return self

    def _raw(self, features: Any) -> Any:
        hidden = features.unsqueeze(-1)
        last_layer = len(self.weights) - 1
        for layer_index, (weight, bias) in enumerate(
            zip(self.weights, self.biases, strict=True)
        ):
            hidden = torch.einsum("...fi,fio->...fo", hidden, weight) + bias
            if layer_index < last_layer:
                hidden = torch.relu(hidden)
        return hidden


@dataclass(frozen=True)
class GraphNAMLSSDecomposition:
    """Predictor-scale decomposition of one forward pass."""

    eta: Any
    local_contributions: Any
    graph: GraphContributionResult | None


class OptimizerTrainedGraphNAMLSS(torch.nn.Module):
    """Tracer-Bullet GraphNAMLSS, or Graph-Ablated GraphNAMLSS without a graph stream.

    ``eta = intercept + sum of local contributions + gated graph contribution``
    for ``mu`` and ``sigma``; the Positive Scale Link maps ``eta_sigma`` to
    ``sigma``. Graph contributions are standardized on training statistics, so a
    Graph Contribution Gate's magnitude is the training-split standard deviation
    of its gated contribution. Local components are built from ``local_init_seed``
    and the graph stream from ``graph_init_seed``, so a seed initializes the local
    components identically whether or not a graph stream exists.
    """

    parameter_names = PARAMETER_NAMES

    def __init__(
        self,
        *,
        local_feature_names: Sequence[str],
        graph_feature_names: Sequence[str],
        graph_metadata: GraphMetadata | None,
        local_hidden_dims: Sequence[int],
        graph_embedding_dim: int,
        graph_encoder_layers: int,
        graph_gate_init: float,
        local_init_seed: int,
        graph_init_seed: int,
    ) -> None:
        super().__init__()
        self.local_feature_names = tuple(local_feature_names)
        self.graph_feature_names = tuple(graph_feature_names)
        self.graph_metadata = graph_metadata
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(local_init_seed)
            self.local_components = LocalAdditiveComponents(
                feature_count=len(self.local_feature_names),
                parameter_count=len(PARAMETER_NAMES),
                hidden_dims=local_hidden_dims,
            )
            self.intercepts = torch.nn.Parameter(
                torch.tensor([0.0, _inverse_softplus(1.0)], dtype=torch.float32)
            )
            if graph_metadata is None:
                self.graph_encoder = None
                self.graph_contribution = None
            else:
                torch.manual_seed(graph_init_seed)
                self.graph_encoder = TracerBulletGraphEncoder(
                    input_dim=len(self.graph_feature_names),
                    embedding_dim=graph_embedding_dim,
                    num_layers=graph_encoder_layers,
                )
                self.graph_contribution = CenteredGraphContribution(
                    parameter_names=PARAMETER_NAMES,
                    embedding_dim=graph_embedding_dim,
                    gate_init={name: graph_gate_init for name in PARAMETER_NAMES},
                    centering="batch",
                    normalization="unit_std",
                )

    @property
    def has_graph_stream(self) -> bool:
        return self.graph_contribution is not None

    def forward(
        self, inputs: GraphNAMLSSInputs, *, centering: str = "reference"
    ) -> GraphNAMLSSDecomposition:
        local = self.local_components(inputs.local_features, centering=centering)
        local_eta = self.intercepts + local.sum(dim=-2)
        if not self.has_graph_stream:
            return GraphNAMLSSDecomposition(
                eta=local_eta, local_contributions=local, graph=None
            )
        graph = self.graph_contribution(
            self._embeddings(inputs), local_eta=local_eta, centering=centering
        )
        return GraphNAMLSSDecomposition(
            eta=graph.eta, local_contributions=local, graph=graph
        )

    def fit_reference(self, inputs: GraphNAMLSSInputs) -> OptimizerTrainedGraphNAMLSS:
        """Store training-split centering statistics for held-out predictions."""
        with torch.no_grad():
            self.local_components.fit_reference(inputs.local_features)
            if self.has_graph_stream:
                self.graph_contribution.fit_reference(self._embeddings(inputs))
        return self

    def predict(self, inputs: GraphNAMLSSInputs) -> dict[str, Any]:
        """Return ``mu`` and positive ``sigma`` shaped (time point, node)."""
        with torch.no_grad():
            eta = self(inputs, centering="reference").eta
        return {"mu": eta[..., 0], "sigma": positive_scale(eta[..., 1])}

    def _embeddings(self, inputs: GraphNAMLSSInputs) -> Any:
        return self.graph_encoder(inputs.graph_features, self.graph_metadata)


def derived_training_seeds(seed: int) -> dict[str, int]:
    """Independent seeds for local initialization, graph initialization and data order."""

    def derive(stream: str) -> int:
        digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
        return int.from_bytes(digest[:8], "big") >> 1

    return {
        "seed": seed,
        "local_init_seed": derive("local_components"),
        "graph_init_seed": derive("graph_stream"),
        "data_order_seed": derive("data_order"),
    }


def build_optimizer_trained_graph_namlss(
    config: ExperimentConfig, graph_metadata: GraphMetadata, *, seed: int
) -> OptimizerTrainedGraphNAMLSS:
    """Initialize the configured arm; the graph-ablated arm ignores the graph."""

    validate_optimizer_trained_graph_namlss_config(config)
    recipe = config.training
    seeds = derived_training_seeds(seed)
    has_graph = _has_graph_stream(config)
    return OptimizerTrainedGraphNAMLSS(
        local_feature_names=config.features.local,
        graph_feature_names=config.features.neighbor if has_graph else (),
        graph_metadata=graph_metadata if has_graph else None,
        local_hidden_dims=recipe.local_hidden_dims,
        graph_embedding_dim=recipe.graph_embedding_dim,
        graph_encoder_layers=recipe.graph_encoder_layers,
        graph_gate_init=recipe.graph_gate_init,
        local_init_seed=seeds["local_init_seed"],
        graph_init_seed=seeds["graph_init_seed"],
    )


def validate_optimizer_trained_graph_namlss_config(config: ExperimentConfig) -> None:
    if config.training is None or (
        config.training.path != OPTIMIZER_TRAINED_GRAPH_NAMLSS_TRAINING
    ):
        raise ConfigError(
            "Unknown training.path; supported: "
            f"{OPTIMIZER_TRAINED_GRAPH_NAMLSS_TRAINING}."
        )
    if not _is_synthetic_config(config) and not _is_supported_real_traffic_config(
        config
    ):
        raise ConfigError(
            "Optimizer-trained GraphNAMLSS supports synthetic traffic, METR-LA "
            "and PEMS-BAY."
        )
    if config.model.distribution != "gaussian_location_scale":
        raise ConfigError(
            "Optimizer-trained GraphNAMLSS requires gaussian_location_scale."
        )
    validate_recipe_optimizer(config, model_name="GraphNAMLSS")
    if _has_graph_stream(config):
        if config.graph is None or not config.features.neighbor:
            raise ConfigError(
                "Optimizer-trained Tracer-Bullet GraphNAMLSS needs graph metadata "
                "and neighbor graph features."
            )
    elif not _is_graph_ablated_config(config):
        raise ConfigError(
            "optimizer_trained_graph_namlss_training trains Tracer-Bullet "
            "GraphNAMLSS (model.variant=tracer_bullet) or Graph-Ablated "
            "GraphNAMLSS (model.variant=graph_ablated with every graph_* "
            "setting none)."
        )
    _validate_traffic_policy_config(config)


def train_optimizer_trained_graph_namlss_on_traffic(
    config: ExperimentConfig, *, seed: int
) -> dict[str, Any]:
    validate_optimizer_trained_graph_namlss_config(config)
    return train_optimizer_trained_graph_namlss(
        config, _load_traffic_fixture(config, seed=seed), seed=seed
    )


def train_optimizer_trained_graph_namlss(
    config: ExperimentConfig,
    fixture: Any,
    *,
    seed: int,
    seal_test_partition: bool = False,
) -> dict[str, Any]:
    """Train one arm on a traffic fixture and write its run artifacts.

    With ``seal_test_partition`` the run keeps the Sealed Test Partition: it
    prepares, scores and writes only the train and validation partitions, and
    its provenance records that the test partition stayed sealed. Training and
    selection never read the test partition either way.
    """

    validate_optimizer_trained_graph_namlss_config(config)
    splits = fixture.temporal_split_observations(
        train=config.split.train,
        validation=config.split.validation,
        test=config.split.test,
    )
    scaling_policy = fit_traffic_scaling_policy(splits["train"])
    metadata = GraphMetadata.from_edges(
        node_ids=fixture.sensors, edges=fixture.adjacency, use_edge_weights=True
    )
    has_graph = _has_graph_stream(config)

    def prepared(split_name: str) -> tuple[Any, GraphNAMLSSInputs]:
        scaled = scaling_policy.transform_split(splits[split_name])
        return scaled, graph_namlss_inputs(
            scaled.observations,
            node_ids=fixture.sensors,
            local_feature_names=config.features.local,
            graph_feature_names=config.features.neighbor if has_graph else (),
        )

    scaled_splits: dict[str, Any] = {}
    split_inputs: dict[str, GraphNAMLSSInputs] = {}
    for split_name in ("train", "validation"):
        scaled_splits[split_name], split_inputs[split_name] = prepared(split_name)

    seeds = derived_training_seeds(seed)
    model = build_optimizer_trained_graph_namlss(config, metadata, seed=seed)
    selection = _optimize(
        model, split_inputs["train"], split_inputs["validation"], config, seeds
    )
    model.load_state_dict(selection["state_dict"])
    model.fit_reference(split_inputs["train"])

    if not seal_test_partition:
        # The test partition is read only now, after the checkpoint is selected.
        scaled_splits["test"], split_inputs["test"] = prepared("test")

    return _write_run(
        config,
        fixture,
        missingness=_missingness_report(fixture, splits, list(split_inputs)),
        model=model,
        seeds=seeds,
        selection=selection,
        scaled_splits=scaled_splits,
        split_inputs=split_inputs,
        scaling_policy=scaling_policy,
    )


def _optimize(
    model: OptimizerTrainedGraphNAMLSS,
    train_inputs: GraphNAMLSSInputs,
    validation_inputs: GraphNAMLSSInputs,
    config: ExperimentConfig,
    seeds: Mapping[str, int],
) -> dict[str, Any]:
    """Adam on training NLL; validation NLL selects the epoch and stops training."""

    return optimize_by_recipe(
        model,
        train_inputs,
        config,
        seeds,
        objective="nll",
        batch_loss=lambda batch: _nll(model(batch, centering="batch").eta, batch),
        evaluate=lambda epoch: _evaluation_entry(
            model, epoch, train_inputs, validation_inputs
        ),
    )


def optimize_by_recipe(
    model: Any,
    train_inputs: GraphNAMLSSInputs,
    config: ExperimentConfig,
    seeds: Mapping[str, int],
    *,
    objective: str,
    batch_loss: Any,
    evaluate: Any,
) -> dict[str, Any]:
    """The Merit Probe run recipe, shared by every optimizer-trained model.

    Adam minimizes ``batch_loss`` over batches of training time points, drawn
    in an order fixed by the seed's ``data_order_seed``. After every epoch,
    ``evaluate(epoch)`` returns that epoch's history entry, holding
    ``train_<objective>`` and ``validation_<objective>``. The validation value
    selects the checkpoint and stops training early. Epoch 0 records the
    initialized model.
    """

    recipe = config.training
    criterion = f"validation_{objective}"
    optimizer = torch.optim.Adam(model.parameters(), lr=config.optimizer.learning_rate)
    data_order = torch.Generator().manual_seed(seeds["data_order_seed"])
    history = [evaluate(0)]
    best: dict[str, Any] | None = None
    epochs_without_improvement = 0
    stop_reason = "max_epochs"

    for epoch in range(1, config.optimizer.max_epochs + 1):
        model.train()
        schedule = _batch_schedule(
            train_inputs.time_point_count, recipe.batch_time_points, data_order
        )
        for positions in schedule:
            batch = (
                train_inputs
                if len(schedule) == 1
                else train_inputs.select_time_points(positions)
            )
            optimizer.zero_grad()
            loss = batch_loss(batch)
            loss.backward()
            if recipe.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), recipe.gradient_clip_norm
                )
            optimizer.step()

        entry = evaluate(epoch)
        entry["batch_order_digest"] = _schedule_digest(schedule)
        history.append(entry)
        if best is None or entry[criterion] < (
            best[criterion] - recipe.early_stopping_min_delta
        ):
            best = {
                "epoch": epoch,
                criterion: entry[criterion],
                "state_dict": copy.deepcopy(model.state_dict()),
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= recipe.early_stopping_patience:
                stop_reason = "early_stopping"
                break

    model.eval()
    selected = history[best["epoch"]]
    return {
        "state_dict": best["state_dict"],
        "history": history,
        "summary": {
            "criterion": criterion,
            "selected_epoch": best["epoch"],
            f"selected_validation_{objective}": selected[criterion],
            f"selected_train_{objective}": selected[f"train_{objective}"],
            f"initial_train_{objective}": history[0][f"train_{objective}"],
            f"initial_validation_{objective}": history[0][criterion],
            "epochs_run": len(history) - 1,
            "stop_reason": stop_reason,
        },
    }


def recipe_record(config: ExperimentConfig, *, criterion: str) -> dict[str, Any]:
    """How the run recipe trained a model, as its run summary records it."""

    recipe = config.training
    return {
        "optimizer": {
            "name": "adam",
            "learning_rate": config.optimizer.learning_rate,
        },
        "stopping_rule": {
            "criterion": criterion,
            "early_stopping_patience": recipe.early_stopping_patience,
            "early_stopping_min_delta": recipe.early_stopping_min_delta,
            "max_epochs": config.optimizer.max_epochs,
            "selectable_epochs": "every epoch after the first update",
        },
        "batching": {
            "batch_time_points": recipe.batch_time_points,
            "order": (
                "full_batch"
                if recipe.batch_time_points is None
                else "shuffled_time_points_from_data_order_seed"
            ),
        },
        "gradient_clip_norm": recipe.gradient_clip_norm,
    }


def validate_recipe_optimizer(config: ExperimentConfig, *, model_name: str) -> None:
    """The run recipe's optimizer settings, which every optimizer-trained model shares."""

    if config.optimizer.name != "adam":
        raise ConfigError(f"{config.training.path} uses optimizer.name=adam.")
    if config.optimizer.learning_rate <= 0.0 or config.optimizer.max_epochs < 1:
        raise ConfigError(
            f"Optimizer-trained {model_name} needs a positive learning rate and "
            "max_epochs of at least 1."
        )


def _evaluation_entry(
    model: OptimizerTrainedGraphNAMLSS,
    epoch: int,
    train_inputs: GraphNAMLSSInputs,
    validation_inputs: GraphNAMLSSInputs,
) -> dict[str, Any]:
    model.eval()
    model.fit_reference(train_inputs)
    with torch.no_grad():
        train_nll = _nll(model(train_inputs).eta, train_inputs)
        validation_nll = _nll(model(validation_inputs).eta, validation_inputs)
    entry: dict[str, Any] = {
        "epoch": epoch,
        "train_nll": float(train_nll),
        "validation_nll": float(validation_nll),
    }
    if model.has_graph_stream:
        entry["gates"] = {
            name: abs(value)
            for name, value in model.graph_contribution.gate_values().items()
        }
    return entry


def _nll(eta: Any, inputs: GraphNAMLSSInputs) -> Any:
    try:
        return gaussian_nll(
            mu=eta[..., 0],
            sigma=positive_scale(eta[..., 1]),
            target=inputs.target,
            mask=inputs.observed,
        )
    except ValueError as exc:
        raise ValueError(f"Optimizer-trained GraphNAMLSS diverged: {exc}") from exc


def _batch_schedule(
    time_point_count: int, batch_time_points: int | None, generator: Any
) -> list[list[int]]:
    if batch_time_points is None or batch_time_points >= time_point_count:
        return [list(range(time_point_count))]
    order = torch.randperm(time_point_count, generator=generator).tolist()
    return [
        order[start : start + batch_time_points]
        for start in range(0, time_point_count, batch_time_points)
    ]


def _schedule_digest(schedule: Sequence[Sequence[int]]) -> str:
    return hashlib.sha256(json.dumps(schedule).encode()).hexdigest()[:16]


def _missingness_report(
    fixture: Any, splits: Mapping[str, Any], read_split_names: Iterable[str]
) -> dict[str, Any]:
    """The fixture's missingness report over the partitions the run read."""

    read_partitions = dataclasses.replace(
        fixture,
        observations=tuple(
            observation
            for split_name in read_split_names
            for observation in splits[split_name].observations
        ),
    )
    return dict(read_partitions.missingness_report().__dict__)


def _write_run(
    config: ExperimentConfig,
    fixture: Any,
    *,
    missingness: Mapping[str, Any],
    model: OptimizerTrainedGraphNAMLSS,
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
    training = {
        "path": OPTIMIZER_TRAINED_GRAPH_NAMLSS_TRAINING,
        "objective": "gaussian_location_scale_nll",
        "objective_partition": "train",
        **recipe_record(config, criterion=SELECTION_CRITERION),
        "centering": "batch_while_training_training_reference_otherwise",
        "test_partition": (
            "read_after_selection" if "test" in split_inputs else "sealed"
        ),
        "evaluated_partitions": list(split_inputs),
        "seeds": dict(seeds),
        "parameter_count": _parameter_count(model),
    }
    checkpoint = _save_checkpoint(
        output_directory,
        model,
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
    decompositions = {
        split_name: _decomposition(model, inputs)
        for split_name, inputs in split_inputs.items()
    }
    positions = {
        split_name: _observation_positions(scaled_splits[split_name].observations, inputs)
        for split_name, inputs in split_inputs.items()
    }
    predictions = {
        split_name: _observation_predictions(decompositions[split_name], positions[split_name])
        for split_name in split_inputs
    }
    metrics = {
        split_name: _metrics_for_split(predictions[split_name], split.observations)
        for split_name, split in scaled_splits.items()
    }
    output: dict[str, Any] = {
        "run_name": config.output.run_name,
        "model": {
            "family": config.model.family,
            "variant": config.model.variant,
            "distribution": config.model.distribution,
            "graph_stream": "present" if model.has_graph_stream else "ablated",
        },
        "training": training,
        "selection": dict(selection["summary"]),
        "checkpoint": checkpoint,
        "loss": {split_name: report.nll for split_name, report in metrics.items()},
        "metrics": {
            split_name: _metric_report_dict(report)
            for split_name, report in metrics.items()
        },
        "resolved_config": resolved,
        "scaling": _scaling_summary(config, scaling_policy),
        "missingness": {
            "target_policy": config.missingness.target,
            "covariate_policy": config.missingness.covariates,
            "fixture": dict(missingness),
        },
        "features": {
            "local": list(config.features.local),
            "neighbor": list(config.features.neighbor) if model.has_graph_stream else [],
        },
        "splits": {
            split_name: _split_summary(split.observations)
            for split_name, split in scaled_splits.items()
        },
        "training_history": selection["history"],
        "prediction_artifact": "predictions.json",
        "interpretability": {
            "source": "restored_selected_checkpoint",
            "restore_summary": "checkpoint_restore.json",
        },
    }
    if model.has_graph_stream:
        output["graph"] = {
            "representation": config.model.graph_representation,
            "encoder": config.model.graph_encoder,
            "injection": config.model.graph_injection,
            "self_feature_access": config.model.graph_stream_self_feature_access,
            "node_count": len(fixture.sensors),
            "edge_count": len(fixture.adjacency),
            "feature_names": list(model.graph_feature_names),
            "embedding_dim": recipe.graph_embedding_dim,
            "encoder_layers": recipe.graph_encoder_layers,
            "gate_init": recipe.graph_gate_init,
            "gate_estimation": "optimizer_trained",
            "graph_head_normalization": GRAPH_HEAD_NORMALIZATION,
            "gate_sign_convention": "non_negative_sign_carried_by_contribution",
            "gate_artifact": "graph_gates.json",
            "contribution_artifact": "graph_contributions.json",
        }

    _write_training_artifacts(output_directory, resolved, output)
    _write_json(
        output_directory / "predictions.json",
        _prediction_artifact(predictions, scaled_splits, scaling_policy),
    )
    # Interpretability artifacts come from the checkpoint reloaded from disk,
    # never from the in-memory model, and the reload must reproduce the saved
    # predictions. Imported here: selected_checkpoint builds on this module.
    from graphnamlss.selected_checkpoint import restore_selected_checkpoint

    restore_selected_checkpoint(output_directory, fixture=fixture)
    return output


def _decomposition(
    model: OptimizerTrainedGraphNAMLSS, inputs: GraphNAMLSSInputs
) -> GraphNAMLSSDecomposition:
    with torch.no_grad():
        return model(inputs, centering="reference")


def _observation_positions(
    observations: Sequence[Any], inputs: GraphNAMLSSInputs
) -> list[tuple[Any, int, int]]:
    time_position = {time_index: index for index, time_index in enumerate(inputs.time_indices)}
    node_position = {node_id: index for index, node_id in enumerate(inputs.node_ids)}
    return [
        (observation, time_position[observation.time_index], node_position[observation.sensor_id])
        for observation in observations
    ]


def _observation_predictions(
    decomposition: GraphNAMLSSDecomposition, positions: Sequence[tuple[Any, int, int]]
) -> dict[str, tuple[float, ...]]:
    mu = decomposition.eta[..., 0]
    sigma = positive_scale(decomposition.eta[..., 1])
    return {
        "mu": tuple(float(mu[time, node]) for _observation, time, node in positions),
        "sigma": tuple(float(sigma[time, node]) for _observation, time, node in positions),
    }


def _graph_contribution_rows(
    split_name: str,
    decomposition: GraphNAMLSSDecomposition,
    positions: Sequence[tuple[Any, int, int]],
    gates: Mapping[str, float],
) -> list[dict[str, Any]]:
    """Rows in the Tracer-Bullet artifact format, gates reported non-negative.

    A gate and its head can flip sign together without changing the model, so a
    negative gate is reported by its magnitude and the standardized contribution
    carries the sign. Gated contributions are unchanged.
    """

    signs = [1.0 if gates[name] >= 0.0 else -1.0 for name in PARAMETER_NAMES]
    centered = decomposition.graph.centered_contributions
    gated = decomposition.graph.gated_contributions
    rows = []
    for observation, time, node in positions:
        row: dict[str, Any] = {
            "split": split_name,
            "sensor_id": observation.sensor_id,
            "time_index": observation.time_index,
        }
        for index, name in enumerate(PARAMETER_NAMES):
            row[name] = signs[index] * float(centered[time, node, index])
            row[f"gated_{name}"] = float(gated[time, node, index])
        rows.append(row)
    return rows


def _save_checkpoint(
    output_directory: Path,
    model: OptimizerTrainedGraphNAMLSS,
    *,
    provenance: Mapping[str, Any],
    fixture: Any,
    scaling_policy: Any,
) -> dict[str, Any]:
    """Save the selected state with its provenance and what rebuilding it needs.

    Loading the checkpoint therefore reads no data and no other run artifact.
    """

    path = output_directory / CHECKPOINT_FILENAME
    selection = provenance["selection"]
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "training_path": OPTIMIZER_TRAINED_GRAPH_NAMLSS_TRAINING,
            "graph_stream": "present" if model.has_graph_stream else "ablated",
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


def scaling_policy_payload(scaling_policy: Any) -> dict[str, Any]:
    """The training-partition scaling statistics a checkpoint carries."""

    return {
        "target": {
            "mean": scaling_policy.target.mean,
            "scale": scaling_policy.target.scale,
        },
        "features": {
            name: {"mean": statistic.mean, "scale": statistic.scale}
            for name, statistic in scaling_policy.features.items()
        },
    }


def graph_payload(fixture: Any) -> dict[str, Any]:
    """The sensor graph a checkpoint carries."""

    return {
        "node_ids": list(fixture.sensors),
        "edges": [
            {
                "source": edge.source,
                "target": edge.target,
                "weight": float(edge.weight),
            }
            for edge in fixture.adjacency
        ],
    }


def _environment_provenance() -> dict[str, Any]:
    """Interpreter, platform and library versions, plus the source commit if known."""

    import graphnamlss

    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "graphnamlss": graphnamlss.__version__,
        "git": _source_revision(),
    }


def _source_revision() -> dict[str, Any]:
    """The git commit of this package's source tree; null outside a checkout."""

    package_directory = Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(package_directory), *args],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout

    toplevel = git("rev-parse", "--show-toplevel")
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    if (
        toplevel is None
        or commit is None
        or status is None
        # An installed copy can sit inside an unrelated checkout, such as a venv.
        or Path(toplevel.strip()).resolve() / "src" / "graphnamlss" != package_directory
    ):
        return {"commit": None, "dirty": None}
    return {"commit": commit.strip(), "dirty": bool(status.strip())}


def _parameter_count(model: OptimizerTrainedGraphNAMLSS) -> dict[str, int]:
    local = sum(parameter.numel() for parameter in model.local_components.parameters())
    local += model.intercepts.numel()
    graph = 0
    if model.has_graph_stream:
        graph = sum(
            parameter.numel()
            for module in (model.graph_encoder, model.graph_contribution)
            for parameter in module.parameters()
        )
    return {"local_components": local, "graph_stream": graph, "total": local + graph}


def _has_graph_stream(config: ExperimentConfig) -> bool:
    return _is_tracer_bullet_graph_config(config)


def _is_graph_ablated_config(config: ExperimentConfig) -> bool:
    return (
        config.model.family == "GraphNAMLSS"
        and config.model.variant == "graph_ablated"
        and config.model.graph_representation == "none"
        and config.model.graph_injection == "none"
        and config.model.graph_stream_self_feature_access == "none"
        and config.model.graph_encoder == "none"
    )
