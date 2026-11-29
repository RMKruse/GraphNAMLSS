"""The selected optimizer-trained checkpoint as an inference boundary.

``load_selected_checkpoint`` rebuilds the selected arm of an
``optimizer_trained_graph_namlss_training`` run from its checkpoint alone and
never runs optimization. It loads only the bytes whose sha256 the run recorded,
in the current checkpoint format, with complete provenance.

``restore_selected_checkpoint`` predicts the run's saved splits from the
restored state and verifies them against the saved selected-candidate
predictions within ``RESTORE_TOLERANCE``.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from graphnamlss.config import ExperimentConfig, experiment_config_from_resolved
from graphnamlss.graph_encoder import GraphMetadata
from graphnamlss.optimizer_training import (
    CHECKPOINT_FORMAT,
    PARAMETER_NAMES,
    OptimizerTrainedGraphNAMLSS,
    _graph_contribution_rows,
    _observation_positions,
    _observation_predictions,
    build_optimizer_trained_graph_namlss,
    graph_namlss_inputs,
)
from graphnamlss.traffic_scaling import TrafficScalingPolicy, TrafficScalingStatistic
from graphnamlss.training import _load_traffic_fixture, _prediction_artifact, _write_json


__all__ = [
    "CheckpointError",
    "CheckpointVerificationError",
    "GRAPH_CONTRIBUTION_ARTIFACT",
    "GRAPH_GATE_ARTIFACT",
    "GRAPH_GATE_READING",
    "LOCAL_SHAPE_ARTIFACT",
    "REQUIRED_PROVENANCE",
    "RESTORE_SUMMARY_FILENAME",
    "RESTORE_TOLERANCE",
    "RestoredCheckpoint",
    "load_selected_checkpoint",
    "restore_selected_checkpoint",
]

RESTORE_TOLERANCE = 1e-5
"""Largest absolute difference allowed between restored and saved predictions.

It applies to standardized ``mu`` and ``sigma``, about 1e-4 mph in original
units. The same environment reproduces them bit for bit; the tolerance absorbs
float32 kernel differences across machines and torch builds.
"""

RESTORE_SUMMARY_FILENAME = "checkpoint_restore.json"
LOCAL_SHAPE_ARTIFACT = "local_shape_contributions.json"
GRAPH_CONTRIBUTION_ARTIFACT = "graph_contributions.json"
GRAPH_GATE_ARTIFACT = "graph_gates.json"
SHAPE_GRID_POINTS = 25
GRAPH_GATE_READING = (
    "Graph Gate Diagnostic: each gate is the training-split standard deviation "
    "of its gated graph contribution, a visible diagnostic of how strongly this "
    "fitted model relies on the graph for that distributional parameter. It is "
    "not a causal attribution and not standalone evidence that graph "
    "information improves a distributional parameter."
)
SAVED_PREDICTIONS_FILENAME = "predictions.json"
SPLIT_ORDER = ("train", "validation", "test")

REQUIRED_PROVENANCE = (
    "resolved_config",
    "seed",
    "training",
    "selection",
    "training_history",
    "environment",
)


class CheckpointError(ValueError):
    """Raised when a selected checkpoint cannot be restored as its run recorded it."""


class CheckpointVerificationError(CheckpointError):
    """Raised when restored predictions miss the saved ones beyond the tolerance."""


@dataclass(frozen=True)
class RestoredCheckpoint:
    """A selected checkpoint rebuilt for inference, in evaluation mode.

    ``scaling_policy`` maps raw observations onto the scale the model was trained
    on; ``node_ids`` fixes the node order of its inputs.
    """

    model: OptimizerTrainedGraphNAMLSS
    config: ExperimentConfig
    selected_epoch: int
    provenance: dict[str, Any]
    scaling_policy: TrafficScalingPolicy
    node_ids: tuple[str, ...]
    source: dict[str, Any]

    def split_inputs(self, split: Any) -> tuple[Any, Any]:
        """Scale one split of raw observations and arrange it as model inputs."""

        scaled = self.scaling_policy.transform_split(split)
        return scaled, graph_namlss_inputs(
            scaled.observations,
            node_ids=self.node_ids,
            local_feature_names=self.model.local_feature_names,
            graph_feature_names=self.model.graph_feature_names,
        )


def load_selected_checkpoint(run_directory: str | Path) -> RestoredCheckpoint:
    """Rebuild the selected candidate of a run without starting training."""

    checkpoint, source = _verified_checkpoint(Path(run_directory))
    provenance = checkpoint["provenance"]
    config = experiment_config_from_resolved(provenance["resolved_config"])
    graph = checkpoint["graph"]
    metadata = GraphMetadata.from_edges(
        node_ids=graph["node_ids"], edges=graph["edges"], use_edge_weights=True
    )
    model = build_optimizer_trained_graph_namlss(
        config, metadata, seed=checkpoint["seeds"]["seed"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    scaling = checkpoint["scaling_policy"]
    return RestoredCheckpoint(
        model=model,
        config=config,
        selected_epoch=checkpoint["selected_epoch"],
        provenance=provenance,
        scaling_policy=TrafficScalingPolicy(
            target=TrafficScalingStatistic(**scaling["target"]),
            features={
                name: TrafficScalingStatistic(**statistic)
                for name, statistic in scaling["features"].items()
            },
        ),
        node_ids=tuple(graph["node_ids"]),
        source={
            "checkpoint": source["path"],
            "format": checkpoint["format"],
            "sha256": source["sha256"],
            "training_path": checkpoint["training_path"],
            "graph_stream": checkpoint["graph_stream"],
            "selected_epoch": checkpoint["selected_epoch"],
            "selection_criterion": checkpoint["selection_criterion"],
        },
    )


def restore_selected_checkpoint(
    run_directory: str | Path,
    output_directory: str | Path | None = None,
    *,
    fixture: Any = None,
) -> dict[str, Any]:
    """Restore a run's selected checkpoint, verify it, and write its artifacts.

    The restored model predicts exactly the splits the run saved, so a run that
    never read its test partition is restored without reading it either.
    Restored predictions go to ``output_directory`` unless that is the run
    itself, whose saved predictions they are verified against. ``fixture``
    defaults to the one the run's config and seed load.
    """

    run_directory = Path(run_directory)
    output_directory = run_directory if output_directory is None else Path(output_directory)
    restored = load_selected_checkpoint(run_directory)
    saved = _read_saved_predictions(run_directory)
    split_names = [name for name in SPLIT_ORDER if name in saved["splits"]]

    config = restored.config
    if fixture is None:
        fixture = _load_traffic_fixture(config, seed=restored.provenance["seed"])
    splits = fixture.temporal_split_observations(
        train=config.split.train,
        validation=config.split.validation,
        test=config.split.test,
    )
    scaled_splits: dict[str, Any] = {}
    split_inputs: dict[str, Any] = {}
    decompositions: dict[str, Any] = {}
    positions: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    for split_name in split_names:
        scaled, inputs = restored.split_inputs(splits[split_name])
        with torch.no_grad():
            decompositions[split_name] = restored.model(inputs, centering="reference")
        scaled_splits[split_name] = scaled
        split_inputs[split_name] = inputs
        positions[split_name] = _observation_positions(scaled.observations, inputs)
        predictions[split_name] = _observation_predictions(
            decompositions[split_name], positions[split_name]
        )
    train_inputs = split_inputs.get("train")
    if train_inputs is None:
        train_inputs = restored.split_inputs(splits["train"])[1]
    restored_predictions = _prediction_artifact(
        predictions, scaled_splits, restored.scaling_policy
    )
    verification = _verify_predictions(saved, restored_predictions, split_names)

    has_graph = restored.model.has_graph_stream
    artifacts = {"local_shape_contributions": LOCAL_SHAPE_ARTIFACT}
    interpretability: dict[str, Any] = {
        "source": "restored_selected_checkpoint",
        "parameter_names": list(PARAMETER_NAMES),
        "graph_stream": "present" if has_graph else "ablated",
        "artifacts": artifacts,
    }
    if has_graph:
        artifacts["graph_contributions"] = GRAPH_CONTRIBUTION_ARTIFACT
        artifacts["graph_gates"] = GRAPH_GATE_ARTIFACT
        interpretability["graph_gate_reading"] = GRAPH_GATE_READING
    summary = {
        "source": restored.source,
        "inference": "restored_without_optimization",
        "verification": verification,
        "interpretability": interpretability,
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    if output_directory.resolve() != run_directory.resolve():
        _write_json(output_directory / SAVED_PREDICTIONS_FILENAME, restored_predictions)
    _write_json(
        output_directory / LOCAL_SHAPE_ARTIFACT,
        _local_shape_contributions(restored, train_inputs),
    )
    if has_graph:
        gates = restored.model.graph_contribution.gate_values()
        _write_json(
            output_directory / GRAPH_GATE_ARTIFACT,
            [{"parameter": name, "gate": abs(gates[name])} for name in PARAMETER_NAMES],
        )
        _write_json(
            output_directory / GRAPH_CONTRIBUTION_ARTIFACT,
            {
                "source": restored.source,
                "parameter_names": list(PARAMETER_NAMES),
                "splits": {
                    split_name: _graph_contribution_rows(
                        split_name,
                        decompositions[split_name],
                        positions[split_name],
                        gates,
                    )
                    for split_name in split_names
                },
            },
        )
    # Written even when verification fails, so a failed restore can be diagnosed.
    _write_json(output_directory / RESTORE_SUMMARY_FILENAME, summary)
    if verification["status"] != "passed":
        raise CheckpointVerificationError(
            f"Restored predictions of {run_directory} miss the saved ones: "
            f"{verification['rows_beyond_tolerance']} of "
            f"{verification['rows_compared']} rows differ by more than "
            f"{RESTORE_TOLERANCE} on the standardized scale."
        )
    return summary


def _local_shape_contributions(
    restored: RestoredCheckpoint, train_inputs: Any
) -> dict[str, Any]:
    """Each Centered Local Shape Function on a grid over its training inputs.

    A feature with at most ``SHAPE_GRID_POINTS`` distinct training inputs is
    evaluated at those values; any other feature at evenly spaced points over
    its training range. Contributions are on the predictor scale and centered
    on the training-split statistics stored in the checkpoint.
    """

    model = restored.model
    feature_count = len(model.local_feature_names)
    training_values = train_inputs.local_features.reshape(-1, feature_count)
    intercepts = model.intercepts.detach()
    features = []
    for index, name in enumerate(model.local_feature_names):
        column = training_values[:, index]
        distinct = torch.unique(column)
        if distinct.numel() <= SHAPE_GRID_POINTS:
            grid, rule = distinct, "training_values"
        else:
            grid = torch.linspace(
                float(column.min()), float(column.max()), SHAPE_GRID_POINTS
            )
            rule = "training_range"
        probe = torch.zeros(grid.numel(), feature_count)
        probe[:, index] = grid
        with torch.no_grad():
            contributions = model.local_components(probe, centering="reference")[
                :, index, :
            ]
        statistic = restored.scaling_policy.features.get(name)
        points = []
        for position, x_value in enumerate(grid.tolist()):
            point = {
                "x": x_value,
                "x_original": (
                    x_value
                    if statistic is None
                    else x_value * statistic.scale + statistic.mean
                ),
            }
            for parameter_index, parameter_name in enumerate(PARAMETER_NAMES):
                point[parameter_name] = float(contributions[position, parameter_index])
            points.append(point)
        features.append(
            {
                "feature": name,
                "grid": rule,
                "x_scale": "as_observed" if statistic is None else "standardized",
                "points": points,
            }
        )
    return {
        "source": restored.source,
        "parameter_names": list(PARAMETER_NAMES),
        "centering": "training_reference",
        "contribution_scale": {
            "mu": "location_predictor_standardized_target",
            "sigma": "scale_predictor_before_positive_scale_link",
        },
        "intercepts": {
            name: float(intercepts[index]) for index, name in enumerate(PARAMETER_NAMES)
        },
        "grid_points": SHAPE_GRID_POINTS,
        "features": features,
    }


def _read_saved_predictions(run_directory: Path) -> dict[str, Any]:
    try:
        return json.loads((run_directory / SAVED_PREDICTIONS_FILENAME).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(
            f"{run_directory} has no readable saved predictions: {exc}"
        ) from exc


def _verify_predictions(
    saved: dict[str, Any], restored: dict[str, Any], split_names: list[str]
) -> dict[str, Any]:
    """Compare standardized mu and sigma row by row, keyed by sensor and time."""

    def rows(artifact: dict[str, Any], split_name: str) -> dict[Any, Any]:
        return {
            (row["sensor_id"], row["time_index"]): row["standardized"]
            for row in artifact["splits"].get(split_name, [])
        }

    by_split: dict[str, Any] = {}
    for split_name in split_names:
        saved_rows = rows(saved, split_name)
        restored_rows = rows(restored, split_name)
        largest = {name: 0.0 for name in PARAMETER_NAMES}
        beyond = 0
        for key, saved_row in saved_rows.items():
            restored_row = restored_rows.get(key)
            if restored_row is None:
                beyond += 1
                continue
            row_beyond = False
            for name in PARAMETER_NAMES:
                difference = abs(restored_row[name] - saved_row[name])
                # A NaN difference is never within tolerance.
                if not difference <= RESTORE_TOLERANCE:
                    row_beyond = True
                largest[name] = max(largest[name], difference)
            beyond += row_beyond
        by_split[split_name] = {
            "rows": len(saved_rows),
            "restored_rows": len(restored_rows),
            "rows_beyond_tolerance": beyond,
            "max_abs_difference": largest,
        }

    rows_compared = sum(split["rows"] for split in by_split.values())
    rows_beyond = sum(split["rows_beyond_tolerance"] for split in by_split.values())
    rows_match = all(
        split["rows"] == split["restored_rows"] for split in by_split.values()
    )
    return {
        "reference": SAVED_PREDICTIONS_FILENAME,
        "status": "passed" if rows_beyond == 0 and rows_match else "failed",
        "tolerance": {
            "absolute": RESTORE_TOLERANCE,
            "scale": "standardized",
            "parameters": list(PARAMETER_NAMES),
        },
        "rows_compared": rows_compared,
        "rows_beyond_tolerance": rows_beyond,
        "max_abs_difference": {
            name: max(
                (split["max_abs_difference"][name] for split in by_split.values()),
                default=0.0,
            )
            for name in PARAMETER_NAMES
        },
        "splits": by_split,
    }


def _verified_checkpoint(run_directory: Path) -> tuple[dict[str, Any], dict[str, str]]:
    summary_path = run_directory / "train_summary.json"
    try:
        reference = json.loads(summary_path.read_text())["checkpoint"]
        payload = (run_directory / reference["path"]).read_bytes()
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise CheckpointError(
            f"{run_directory} has no readable selected-checkpoint reference: {exc}"
        ) from exc

    digest = hashlib.sha256(payload).hexdigest()
    if digest != reference.get("sha256"):
        raise CheckpointError(
            f"Checkpoint sha256 {digest} does not match the run's recorded "
            f"{reference.get('sha256')}."
        )
    # Load the verified bytes themselves, with torch's weights-only unpickler.
    checkpoint = torch.load(io.BytesIO(payload), weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(
            f"Unsupported checkpoint format {checkpoint.get('format')!r}; "
            f"expected {CHECKPOINT_FORMAT}. Retrain to restore it."
        )
    provenance = checkpoint.get("provenance") or {}
    missing = [name for name in REQUIRED_PROVENANCE if name not in provenance]
    if missing:
        raise CheckpointError(
            "Checkpoint provenance is incomplete; missing: " + ", ".join(missing) + "."
        )
    return checkpoint, {"path": reference["path"], "sha256": digest}
