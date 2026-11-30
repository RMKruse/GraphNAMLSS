from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import math
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when an experiment config cannot be used."""


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    task: str
    adjacency: str
    artifacts: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class SplitConfig:
    strategy: str
    train: float
    validation: float
    test: float

    def boundaries(self) -> dict[str, list[float]]:
        train_end = _stable_boundary(self.train)
        validation_end = _stable_boundary(self.train + self.validation)
        return {
            "train": [0.0, train_end],
            "validation": [train_end, validation_end],
            "test": [validation_end, 1.0],
        }


@dataclass(frozen=True)
class FeatureConfig:
    local: tuple[str, ...]
    neighbor: tuple[str, ...]


@dataclass(frozen=True)
class ModelConfig:
    family: str
    variant: str
    distribution: str
    graph_representation: str
    graph_injection: str
    graph_stream_self_feature_access: str
    graph_encoder: str


@dataclass(frozen=True)
class OptimizerConfig:
    name: str
    learning_rate: float
    max_epochs: int


@dataclass(frozen=True)
class OutputConfig:
    directory: Path
    run_name: str


@dataclass(frozen=True)
class TemporalConfig:
    frequency_minutes: int
    horizon_minutes: int
    horizon_steps: int
    lag_minutes: tuple[int, ...]


@dataclass(frozen=True)
class ScalingConfig:
    mode: str
    fit_on: str
    target: str
    features: str


@dataclass(frozen=True)
class MissingnessConfig:
    target: str
    covariates: str
    future_looking_imputation: bool


@dataclass(frozen=True)
class GraphConfig:
    source: str
    format: str
    edge_weight: str
    directed: bool


@dataclass(frozen=True)
class TrainingConfig:
    """Training path selection and run recipe beyond the optimizer section.

    Only the optimizer-trained path reads it; without a ``training`` section a
    config keeps its closed-form Tracer-Bullet Fit.
    """

    path: str
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 0.0
    batch_time_points: int | None = None
    gradient_clip_norm: float | None = 5.0
    local_hidden_dims: tuple[int, ...] = (32, 32)
    graph_embedding_dim: int = 16
    graph_encoder_layers: int = 1
    graph_gate_init: float = 0.0


@dataclass(frozen=True)
class MatrixRunDefinition:
    run_id: str
    graph_representation: str
    graph_injection: str
    graph_stream_self_feature_access: str
    status: str
    config_path: str | None = None
    issue: int | None = None


@dataclass(frozen=True)
class MatrixComparisonView:
    name: str
    capacity_policy: str
    run_ids: tuple[str, ...]


@dataclass(frozen=True)
class PrimaryExperimentMatrix:
    name: str
    canonical_base_config: str
    factor_levels: dict[str, tuple[str, ...]]
    runs: tuple[MatrixRunDefinition, ...]
    comparison_views: tuple[MatrixComparisonView, ...]

    @property
    def completed_runs(self) -> tuple[MatrixRunDefinition, ...]:
        return tuple(run for run in self.runs if run.status == "completed")


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: DatasetConfig
    split: SplitConfig
    features: FeatureConfig
    model: ModelConfig
    optimizer: OptimizerConfig
    output: OutputConfig
    temporal: TemporalConfig | None = None
    scaling: ScalingConfig | None = None
    missingness: MissingnessConfig | None = None
    graph: GraphConfig | None = None
    training: TrainingConfig | None = None

    def to_resolved_dict(self) -> dict[str, Any]:
        resolved = {
            "dataset": {
                "name": self.dataset.name,
                "task": self.dataset.task,
                "adjacency": self.dataset.adjacency,
                "artifacts": {
                    name: str(path) for name, path in self.dataset.artifacts.items()
                },
            },
            "split": {
                "strategy": self.split.strategy,
                "train": self.split.train,
                "validation": self.split.validation,
                "test": self.split.test,
                "boundaries": self.split.boundaries(),
            },
            "features": {
                "local": list(self.features.local),
                "neighbor": list(self.features.neighbor),
            },
            "model": {
                "family": self.model.family,
                "variant": self.model.variant,
                "distribution": self.model.distribution,
                "graph_representation": self.model.graph_representation,
                "graph_injection": self.model.graph_injection,
                "graph_stream_self_feature_access": self.model.graph_stream_self_feature_access,
                "graph_encoder": self.model.graph_encoder,
            },
            "optimizer": {
                "name": self.optimizer.name,
                "learning_rate": self.optimizer.learning_rate,
                "max_epochs": self.optimizer.max_epochs,
            },
            "output": {
                "directory": str(self.output.directory),
                "run_name": self.output.run_name,
            },
        }
        if self.temporal is not None:
            resolved["temporal"] = {
                "frequency_minutes": self.temporal.frequency_minutes,
                "horizon_minutes": self.temporal.horizon_minutes,
                "horizon_steps": self.temporal.horizon_steps,
                "lag_minutes": list(self.temporal.lag_minutes),
            }
        if self.scaling is not None:
            resolved["scaling"] = {
                "mode": self.scaling.mode,
                "fit_on": self.scaling.fit_on,
                "target": self.scaling.target,
                "features": self.scaling.features,
            }
        if self.missingness is not None:
            resolved["missingness"] = {
                "target": self.missingness.target,
                "covariates": self.missingness.covariates,
                "future_looking_imputation": (
                    self.missingness.future_looking_imputation
                ),
            }
        if self.graph is not None:
            resolved["graph"] = {
                "source": self.graph.source,
                "format": self.graph.format,
                "edge_weight": self.graph.edge_weight,
                "directed": self.graph.directed,
            }
        if self.training is not None:
            resolved["training"] = {
                "path": self.training.path,
                "early_stopping_patience": self.training.early_stopping_patience,
                "early_stopping_min_delta": self.training.early_stopping_min_delta,
                "batch_time_points": self.training.batch_time_points,
                "gradient_clip_norm": self.training.gradient_clip_norm,
                "local_hidden_dims": list(self.training.local_hidden_dims),
                "graph_embedding_dim": self.training.graph_embedding_dim,
                "graph_encoder_layers": self.training.graph_encoder_layers,
                "graph_gate_init": self.training.graph_gate_init,
            }
        return resolved


def validate_experiment_artifacts(config: ExperimentConfig) -> None:
    missing_artifacts = {
        name: path for name, path in config.dataset.artifacts.items() if not path.exists()
    }
    if not missing_artifacts:
        return

    details = "\n".join(
        f"{name}: {path}" for name, path in sorted(missing_artifacts.items())
    )
    raise ConfigError(
        f"Missing required dataset artifacts for {config.dataset.name}:\n{details}"
    )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text())
    except OSError as exc:
        raise ConfigError(f"Could not read config file {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML config {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Experiment config must be a YAML mapping at the top level.")

    return _experiment_config_from_mapping(raw, config_path)


def experiment_config_from_mapping(
    raw: dict[str, Any], *, config_path: str | Path
) -> ExperimentConfig:
    """Build a config from a parsed YAML mapping read from ``config_path``.

    Relative artifact and output paths resolve against ``config_path``'s
    directory, as they do for ``load_experiment_config``.
    """

    if not isinstance(raw, dict):
        raise ConfigError("Experiment config must be a YAML mapping at the top level.")
    return _experiment_config_from_mapping(raw, Path(config_path))


def experiment_config_from_resolved(resolved: dict[str, Any]) -> ExperimentConfig:
    """Rebuild a config from its ``to_resolved_dict()`` form.

    Resolved paths are absolute, so no config file location is needed.
    """

    if not isinstance(resolved, dict):
        raise ConfigError("A resolved experiment config must be a mapping.")
    raw = dict(resolved)
    dataset = raw.get("dataset")
    if isinstance(dataset, dict) and dataset.get("artifacts") == {}:
        # The resolved form writes an empty mapping where a config omits it.
        raw["dataset"] = {key: value for key, value in dataset.items() if key != "artifacts"}
    return _experiment_config_from_mapping(raw, Path("resolved_config.json"))


def _experiment_config_from_mapping(
    raw: dict[str, Any], config_path: Path
) -> ExperimentConfig:
    dataset = _required_mapping(raw, "dataset")
    split = _required_mapping(raw, "split")
    features = _required_mapping(raw, "features")
    model = _required_mapping(raw, "model")
    optimizer = _required_mapping(raw, "optimizer")
    output = _required_mapping(raw, "output")
    temporal = _optional_mapping(raw, "temporal")
    scaling = _optional_mapping(raw, "scaling")
    missingness = _optional_mapping(raw, "missingness")
    graph = _optional_mapping(raw, "graph")
    training = _optional_mapping(raw, "training")

    return ExperimentConfig(
        dataset=_load_dataset_config(config_path, dataset),
        split=_load_split_config(split),
        features=_load_feature_config(features),
        model=_load_model_config(model),
        optimizer=_load_optimizer_config(optimizer),
        output=_load_output_config(config_path, output),
        temporal=_load_temporal_config(temporal),
        scaling=_load_scaling_config(scaling),
        missingness=_load_missingness_config(missingness),
        graph=_load_graph_config(graph),
        training=_load_training_config(training),
    )


def load_primary_experiment_matrix(path: str | Path) -> PrimaryExperimentMatrix:
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text())
    except OSError as exc:
        raise ConfigError(f"Could not read matrix file {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML matrix {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Primary experiment matrix must be a YAML mapping.")

    return PrimaryExperimentMatrix(
        name=_required_str(raw, "name"),
        canonical_base_config=_required_str(raw, "canonical_base_config"),
        factor_levels=_load_factor_levels(_required_mapping(raw, "factor_levels")),
        runs=_load_matrix_runs(_required_sequence(raw, "runs")),
        comparison_views=_load_comparison_views(
            _required_sequence(raw, "comparison_views")
        ),
    )


def _load_factor_levels(raw: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    return {
        "graph_representation": _required_str_tuple(raw, "graph_representation"),
        "graph_injection": _required_str_tuple(raw, "graph_injection"),
        "graph_stream_self_feature_access": _required_str_tuple(
            raw, "graph_stream_self_feature_access"
        ),
    }


def _load_matrix_runs(raw: list[Any]) -> tuple[MatrixRunDefinition, ...]:
    runs = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ConfigError(f"Expected mapping: runs[{index}].")
        factors = _required_mapping(item, "factors")
        issue = item.get("issue")
        if issue is not None and (not isinstance(issue, int) or isinstance(issue, bool)):
            raise ConfigError(f"Expected integer: runs[{index}].issue.")
        config_path = item.get("config_path")
        if config_path is not None and (
            not isinstance(config_path, str) or not config_path.strip()
        ):
            raise ConfigError(f"Expected string: runs[{index}].config_path.")
        runs.append(
            MatrixRunDefinition(
                run_id=_required_str(item, "run_id"),
                graph_representation=_required_str(
                    factors, "factors.graph_representation"
                ),
                graph_injection=_required_str(factors, "factors.graph_injection"),
                graph_stream_self_feature_access=_required_str(
                    factors, "factors.graph_stream_self_feature_access"
                ),
                status=_required_str(item, "status"),
                config_path=config_path,
                issue=issue,
            )
        )
    return tuple(runs)


def _load_comparison_views(raw: list[Any]) -> tuple[MatrixComparisonView, ...]:
    views = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ConfigError(f"Expected mapping: comparison_views[{index}].")
        views.append(
            MatrixComparisonView(
                name=_required_str(item, "name"),
                capacity_policy=_required_str(item, "capacity_policy"),
                run_ids=_required_str_tuple(item, "run_ids"),
            )
        )
    return tuple(views)


def _load_dataset_config(config_path: Path, raw: dict[str, Any]) -> DatasetConfig:
    return DatasetConfig(
        name=_required_str(raw, "dataset.name"),
        task=_required_str(raw, "dataset.task"),
        adjacency=_required_str(raw, "dataset.adjacency"),
        artifacts=_optional_path_mapping(config_path, raw, "dataset.artifacts"),
    )


def _load_split_config(raw: dict[str, Any]) -> SplitConfig:
    return SplitConfig(
        strategy=_required_str(raw, "split.strategy"),
        train=_required_float(raw, "split.train"),
        validation=_required_float(raw, "split.validation"),
        test=_required_float(raw, "split.test"),
    )


def _load_feature_config(raw: dict[str, Any]) -> FeatureConfig:
    return FeatureConfig(
        local=_required_str_tuple(raw, "features.local"),
        neighbor=_required_str_tuple(raw, "features.neighbor"),
    )


def _load_model_config(raw: dict[str, Any]) -> ModelConfig:
    return ModelConfig(
        family=_required_str(raw, "model.family"),
        variant=_required_str(raw, "model.variant"),
        distribution=_required_str(raw, "model.distribution"),
        graph_representation=_required_str(raw, "model.graph_representation"),
        graph_injection=_required_str(raw, "model.graph_injection"),
        graph_stream_self_feature_access=_required_str(
            raw, "model.graph_stream_self_feature_access"
        ),
        graph_encoder=_required_str(raw, "model.graph_encoder"),
    )


def _load_optimizer_config(raw: dict[str, Any]) -> OptimizerConfig:
    return OptimizerConfig(
        name=_required_str(raw, "optimizer.name"),
        learning_rate=_required_float(raw, "optimizer.learning_rate"),
        max_epochs=_required_int(raw, "optimizer.max_epochs"),
    )


def _load_output_config(config_path: Path, raw: dict[str, Any]) -> OutputConfig:
    return OutputConfig(
        directory=_resolve_output_directory(
            config_path, _required_str(raw, "output.directory")
        ),
        run_name=_required_str(raw, "output.run_name"),
    )


def _load_temporal_config(raw: dict[str, Any] | None) -> TemporalConfig | None:
    if raw is None:
        return None
    return TemporalConfig(
        frequency_minutes=_required_int(raw, "temporal.frequency_minutes"),
        horizon_minutes=_required_int(raw, "temporal.horizon_minutes"),
        horizon_steps=_required_int(raw, "temporal.horizon_steps"),
        lag_minutes=_required_int_tuple(raw, "temporal.lag_minutes"),
    )


def _load_scaling_config(raw: dict[str, Any] | None) -> ScalingConfig | None:
    if raw is None:
        return None
    return ScalingConfig(
        mode=_required_str(raw, "scaling.mode"),
        fit_on=_required_str(raw, "scaling.fit_on"),
        target=_required_str(raw, "scaling.target"),
        features=_required_str(raw, "scaling.features"),
    )


def _load_missingness_config(raw: dict[str, Any] | None) -> MissingnessConfig | None:
    if raw is None:
        return None
    return MissingnessConfig(
        target=_required_str(raw, "missingness.target"),
        covariates=_required_str(raw, "missingness.covariates"),
        future_looking_imputation=_required_bool(
            raw, "missingness.future_looking_imputation"
        ),
    )


def _load_graph_config(raw: dict[str, Any] | None) -> GraphConfig | None:
    if raw is None:
        return None
    return GraphConfig(
        source=_required_str(raw, "graph.source"),
        format=_required_str(raw, "graph.format"),
        edge_weight=_required_str(raw, "graph.edge_weight"),
        directed=_required_bool(raw, "graph.directed"),
    )


def _load_training_config(raw: dict[str, Any] | None) -> TrainingConfig | None:
    if raw is None:
        return None
    defaults = TrainingConfig(path="")
    patience = _optional_int(
        raw, "training.early_stopping_patience", defaults.early_stopping_patience
    )
    min_delta = _optional_float(
        raw, "training.early_stopping_min_delta", defaults.early_stopping_min_delta
    )
    batch_time_points = _optional_int(raw, "training.batch_time_points", None)
    clip = _optional_float(
        raw, "training.gradient_clip_norm", defaults.gradient_clip_norm
    )
    hidden_dims = (
        _required_int_tuple(raw, "training.local_hidden_dims")
        if "local_hidden_dims" in raw
        else defaults.local_hidden_dims
    )
    embedding_dim = _optional_int(
        raw, "training.graph_embedding_dim", defaults.graph_embedding_dim
    )
    encoder_layers = _optional_int(
        raw, "training.graph_encoder_layers", defaults.graph_encoder_layers
    )
    gate_init = _optional_float(
        raw, "training.graph_gate_init", defaults.graph_gate_init
    )
    if not all(
        value is None or math.isfinite(value) for value in (min_delta, clip, gate_init)
    ):
        raise ConfigError("training settings must be finite numbers.")
    if patience < 1:
        raise ConfigError("training.early_stopping_patience must be at least 1.")
    if min_delta < 0.0:
        raise ConfigError("training.early_stopping_min_delta must not be negative.")
    if batch_time_points is not None and batch_time_points < 1:
        raise ConfigError("training.batch_time_points must be at least 1.")
    if clip is not None and clip <= 0.0:
        raise ConfigError("training.gradient_clip_norm must be positive.")
    if any(dim < 1 for dim in hidden_dims):
        raise ConfigError("training.local_hidden_dims must be positive.")
    if embedding_dim < 1 or encoder_layers < 1:
        raise ConfigError(
            "training.graph_embedding_dim and training.graph_encoder_layers "
            "must be positive."
        )
    return TrainingConfig(
        path=_required_str(raw, "training.path"),
        early_stopping_patience=patience,
        early_stopping_min_delta=min_delta,
        batch_time_points=batch_time_points,
        gradient_clip_norm=clip,
        local_hidden_dims=hidden_dims,
        graph_embedding_dim=embedding_dim,
        graph_encoder_layers=encoder_layers,
        graph_gate_init=gate_init,
    )


def validate_experiment_config(config: ExperimentConfig) -> None:
    split_total = config.split.train + config.split.validation + config.split.test
    if abs(split_total - 1.0) > 1e-6:
        raise ConfigError(
            "split.train, split.validation, and split.test must sum to 1.0 "
            f"(got {split_total:g})."
        )
    if config.temporal is not None:
        expected_horizon = (
            config.temporal.frequency_minutes * config.temporal.horizon_steps
        )
        if expected_horizon != config.temporal.horizon_minutes:
            raise ConfigError(
                "temporal.horizon_steps must match temporal.horizon_minutes "
                "at temporal.frequency_minutes resolution."
            )


def validate_primary_experiment_matrix(matrix: PrimaryExperimentMatrix) -> None:
    expected_keys = (
        "graph_representation",
        "graph_injection",
        "graph_stream_self_feature_access",
    )
    if set(matrix.factor_levels) != set(expected_keys):
        raise ConfigError("Primary experiment matrix must define all three factors.")

    expected_cells = set(product(*(matrix.factor_levels[key] for key in expected_keys)))
    observed_cells = {
        (
            run.graph_representation,
            run.graph_injection,
            run.graph_stream_self_feature_access,
        )
        for run in matrix.runs
    }
    if observed_cells != expected_cells:
        raise ConfigError("Primary experiment matrix must enumerate every factor cell.")

    run_ids = {run.run_id for run in matrix.runs}
    for view in matrix.comparison_views:
        unknown_run_ids = set(view.run_ids) - run_ids
        if unknown_run_ids:
            unknown = ", ".join(sorted(unknown_run_ids))
            raise ConfigError(
                f"Comparison view {view.name} references unknown runs: {unknown}."
            )


def _required_mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing required mapping: {key}.")
    return value


def _optional_mapping(raw: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ConfigError(f"Expected mapping: {key}.")
    return value


def _required_str(raw: dict[str, Any], dotted_key: str) -> str:
    value = _lookup(raw, dotted_key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Missing required string: {dotted_key}.")
    return value


def _required_float(raw: dict[str, Any], dotted_key: str) -> float:
    value = _lookup(raw, dotted_key)
    if not isinstance(value, int | float):
        raise ConfigError(f"Missing required number: {dotted_key}.")
    return float(value)


def _required_int(raw: dict[str, Any], dotted_key: str) -> int:
    value = _lookup(raw, dotted_key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"Missing required integer: {dotted_key}.")
    return value


def _required_bool(raw: dict[str, Any], dotted_key: str) -> bool:
    value = _lookup(raw, dotted_key)
    if not isinstance(value, bool):
        raise ConfigError(f"Missing required boolean: {dotted_key}.")
    return value


def _optional_int(raw: dict[str, Any], dotted_key: str, default: Any) -> Any:
    if _lookup(raw, dotted_key) is None:
        return default
    return _required_int(raw, dotted_key)


def _optional_float(raw: dict[str, Any], dotted_key: str, default: Any) -> Any:
    if _lookup(raw, dotted_key) is None:
        return default
    return _required_float(raw, dotted_key)


def _required_str_tuple(raw: dict[str, Any], dotted_key: str) -> tuple[str, ...]:
    value = _lookup(raw, dotted_key)
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ConfigError(f"Missing required non-empty string list: {dotted_key}.")
    return tuple(value)


def _required_sequence(raw: dict[str, Any], dotted_key: str) -> list[Any]:
    value = _lookup(raw, dotted_key)
    if not isinstance(value, list) or not value:
        raise ConfigError(f"Missing required non-empty list: {dotted_key}.")
    return value


def _required_int_tuple(raw: dict[str, Any], dotted_key: str) -> tuple[int, ...]:
    value = _lookup(raw, dotted_key)
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        raise ConfigError(f"Missing required non-empty integer list: {dotted_key}.")
    return tuple(value)


def _lookup(raw: dict[str, Any], dotted_key: str) -> Any:
    key = dotted_key.rsplit(".", maxsplit=1)[-1]
    return raw.get(key)


def _optional_path_mapping(
    config_path: Path, raw: dict[str, Any], dotted_key: str
) -> dict[str, Path]:
    value = _lookup(raw, dotted_key)
    if value is None:
        return {}
    if (
        not isinstance(value, dict)
        or not value
        or not all(
            isinstance(name, str)
            and name.strip()
            and isinstance(path, str)
            and path.strip()
            for name, path in value.items()
        )
    ):
        raise ConfigError(f"Expected non-empty path mapping: {dotted_key}.")
    return {
        name: _resolve_config_relative_path(config_path, path)
        for name, path in value.items()
    }


def _resolve_output_directory(config_path: Path, directory: str) -> Path:
    output_path = Path(directory).expanduser()
    if output_path.is_absolute():
        return output_path
    return (config_path.parent / output_path).resolve()


def _resolve_config_relative_path(config_path: Path, path: str) -> Path:
    resolved_path = Path(path).expanduser()
    if resolved_path.is_absolute():
        return resolved_path
    return (config_path.parent / resolved_path).resolve()


def _stable_boundary(value: float) -> float:
    return round(value, 10)
