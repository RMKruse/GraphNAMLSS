"""The single-seed METR-LA Merit Probe Primary Comparison.

``run_primary_comparison`` trains both arms of the primary comparison for one
seed, as a Seed-Paired Comparison under one protocol (ADR 0005): Graph-Ablated
GraphNAMLSS as the reference and Tracer-Bullet GraphNAMLSS as the candidate,
both through ``optimizer_trained_graph_namlss_training`` with the identical
recipe. The comparison config holds everything the arms share; the evidence
contract names the arms, and the workflow builds each arm's model from that
name. The METR-LA artifacts are loaded once and given to both arms.

Each arm writes a complete optimizer-trained run of its own, plus a record of
the comparison it belongs to. The comparison manifest ties both together with
the seed, the test-partition status, the SHA-256 of the evidence contract the
comparison ran under, and the protocol both arms were verified to share.

The evidence contract's seed rules (ADR 0006) decide which seeds may score
the test partition: a gate seed may, while the Qualification Seed and any
undeclared seed run only with the Sealed Test Partition. A comparison never
overwrites an earlier one.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from graphnamlss.config import (
    ConfigError,
    ExperimentConfig,
    OutputConfig,
    experiment_config_from_mapping,
    validate_experiment_artifacts,
    validate_experiment_config,
)
from graphnamlss.evidence import (
    MeritProbeEvidenceContract,
    load_merit_probe_evidence_contract,
)
from graphnamlss.optimizer_training import (
    train_optimizer_trained_graph_namlss,
    validate_optimizer_trained_graph_namlss_config,
)
from graphnamlss.selected_checkpoint import RESTORE_SUMMARY_FILENAME
from graphnamlss.traffic_data import load_metr_la_traffic_fixture_from_config
from graphnamlss.training import _write_json

__all__ = [
    "ARM_MODELS",
    "ARM_RECORD_FILENAME",
    "COMPARISON",
    "MANIFEST_FILENAME",
    "PrimaryComparisonArm",
    "PrimaryComparisonConfig",
    "PrimaryComparisonError",
    "load_primary_comparison_config",
    "run_primary_comparison",
]

COMPARISON = "metr_la_merit_probe_primary_comparison"
MANIFEST_FILENAME = "primary_comparison.json"
ARM_RECORD_FILENAME = "primary_comparison_arm.json"

ARM_MODELS: dict[str, dict[str, str]] = {
    "graph_ablated_graph_namlss": {
        "family": "GraphNAMLSS",
        "variant": "graph_ablated",
        "distribution": "gaussian_location_scale",
        "graph_representation": "none",
        "graph_injection": "none",
        "graph_stream_self_feature_access": "none",
        "graph_encoder": "none",
    },
    "tracer_bullet_graph_namlss": {
        "family": "GraphNAMLSS",
        "variant": "tracer_bullet",
        "distribution": "gaussian_location_scale",
        "graph_representation": "shared",
        "graph_injection": "additive_graph_contribution",
        "graph_stream_self_feature_access": "neighbor_focused",
        "graph_encoder": "graphsage",
    },
}
"""The model section of each primary-comparison arm, by evidence-contract name."""


class PrimaryComparisonError(ValueError):
    """Raised when the two arms did not run under one protocol."""


@dataclass(frozen=True)
class PrimaryComparisonArm:
    role: str
    model: str
    config: ExperimentConfig


@dataclass(frozen=True)
class PrimaryComparisonConfig:
    """A comparison config resolved into its evidence contract and two arms.

    ``provenance`` holds the absolute path and SHA-256 of the comparison
    config and of the evidence contract, each hashed as read while loading.
    """

    evidence_contract: MeritProbeEvidenceContract
    arms: dict[str, PrimaryComparisonArm]
    output: OutputConfig
    provenance: dict[str, dict[str, str]]


def load_primary_comparison_config(path: str | Path) -> PrimaryComparisonConfig:
    """Read a comparison config and build both arms' experiment configs.

    The config holds what both arms share and names its evidence contract. It
    has no model section: the contract's primary comparison names each arm,
    and ``ARM_MODELS`` gives that arm's model.
    """

    config_path = Path(path).resolve()
    config_bytes = _read_bytes(config_path, "config file")
    try:
        raw = yaml.safe_load(config_bytes)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML config {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Primary comparison config must be a YAML mapping.")
    section = raw.get("primary_comparison")
    if not isinstance(section, dict) or not isinstance(
        section.get("evidence_contract"), str
    ):
        raise ConfigError(
            "A primary comparison config needs primary_comparison.evidence_contract."
        )
    if "model" in raw:
        raise ConfigError(
            "A primary comparison config has no model section: the evidence "
            "contract names both arms, and the workflow builds each arm's model."
        )
    dataset = raw.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("name") != "METR-LA":
        raise ConfigError(
            "The METR-LA Merit Probe Primary Comparison runs on dataset.name: METR-LA."
        )
    contract_path = (
        config_path.parent / Path(section["evidence_contract"]).expanduser()
    ).resolve()
    contract_bytes = _read_bytes(contract_path, "evidence contract")
    contract = load_merit_probe_evidence_contract(contract_path)

    shared_sections = {
        key: value for key, value in raw.items() if key != "primary_comparison"
    }
    comparison = contract.primary_comparison
    arms = {}
    for role, model in (
        ("reference", comparison.reference_model),
        ("candidate", comparison.candidate_model),
    ):
        config = experiment_config_from_mapping(
            dict(shared_sections, model=ARM_MODELS[model]), config_path=config_path
        )
        validate_experiment_config(config)
        validate_optimizer_trained_graph_namlss_config(config)
        arms[role] = PrimaryComparisonArm(role=role, model=model, config=config)

    return PrimaryComparisonConfig(
        evidence_contract=contract,
        arms=arms,
        output=arms["candidate"].config.output,
        provenance={
            "evidence_contract": _file_reference(contract_path, contract_bytes),
            "config": _file_reference(config_path, config_bytes),
        },
    )


def run_primary_comparison(
    config_path: str | Path, *, seed: int, seal_test_partition: bool
) -> dict[str, Any]:
    """Train both primary arms for one seed and write the comparison manifest.

    Artifacts go to ``<output.directory>/seed-<seed>/``, which must not exist
    yet: one run directory per arm, named by its evidence-contract model name,
    and the manifest. Everything that can be refused is refused before the
    METR-LA artifacts are read.
    """

    comparison = load_primary_comparison_config(config_path)
    seed_role = _seed_role(comparison.evidence_contract, seed, seal_test_partition)
    test_partition = "sealed" if seal_test_partition else "evaluated"
    directory = comparison.output.directory / f"seed-{seed}"
    if directory.exists():
        raise ConfigError(
            f"{directory} already exists: a primary comparison never overwrites an "
            "earlier one. Move it aside or choose another output.directory."
        )
    # The arms differ only in their model section, so either one's dataset
    # section names the shared METR-LA artifacts.
    data_config = comparison.arms["candidate"].config
    validate_experiment_artifacts(data_config)
    fixture = load_metr_la_traffic_fixture_from_config(data_config)

    summaries: dict[str, dict[str, Any]] = {}
    arms: dict[str, Any] = {}
    for role, arm in comparison.arms.items():
        config = dataclasses.replace(
            arm.config,
            output=OutputConfig(
                directory=directory / arm.model,
                run_name=f"{comparison.output.run_name}-seed-{seed}-{arm.model}",
            ),
        )
        summary = train_optimizer_trained_graph_namlss(
            config, fixture, seed=seed, seal_test_partition=seal_test_partition
        )
        _write_json(
            config.output.directory / ARM_RECORD_FILENAME,
            {
                "comparison": COMPARISON,
                "comparison_manifest": f"../{MANIFEST_FILENAME}",
                "role": role,
                "model": arm.model,
                "seed": seed,
                "seed_role": seed_role,
                "test_partition": test_partition,
                **comparison.provenance,
            },
        )
        restore = json.loads(
            (config.output.directory / RESTORE_SUMMARY_FILENAME).read_text()
        )
        summaries[role] = summary
        arms[role] = {
            "model": arm.model,
            "run_directory": arm.model,
            "graph_stream": summary["model"]["graph_stream"],
            "selection": summary["selection"],
            "checkpoint": summary["checkpoint"],
            "checkpoint_restore": restore["verification"]["status"],
            "interpretability_artifacts": restore["interpretability"]["artifacts"],
        }

    protocol = _shared_protocol(summaries)
    manifest = {
        "comparison": COMPARISON,
        "seed": seed,
        "seed_role": seed_role,
        "test_partition": test_partition,
        "evaluated_partitions": protocol["training"]["evaluated_partitions"],
        **comparison.provenance,
        "protocol": protocol,
        "arms": arms,
    }
    _write_json(directory / MANIFEST_FILENAME, manifest)
    return manifest


def _seed_role(
    contract: MeritProbeEvidenceContract, seed: int, seal_test_partition: bool
) -> str:
    """The seed's role under the declared rules, refusing a forbidden test read."""

    rules = contract.further_investment_gate.rules
    if seed in rules.gate_seeds:
        return "gate_seed"
    if seed == rules.qualification_run.seed:
        if not seal_test_partition and (
            "test" not in rules.qualification_run.evaluated_partitions
        ):
            raise ConfigError(
                f"Seed {seed} is the Qualification Seed: its run evaluates only "
                f"{', '.join(rules.qualification_run.evaluated_partitions)} "
                "(Sealed Test Partition, ADR 0006). Run it with the test "
                "partition sealed."
            )
        return "qualification_seed"
    if not seal_test_partition:
        raise ConfigError(
            f"Seed {seed} is not in the Gate Seed Set "
            f"{list(rules.gate_seeds)}: only a gate seed may score the test "
            "partition (ADR 0006). Run it with the test partition sealed."
        )
    return "undeclared_seed"


def _shared_protocol(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The protocol both arms ran under, read from their own run summaries.

    Every aspect must be identical across the arms: the configuration apart
    from the model, the training recipe apart from the parameter count, the
    split sizes, the training-partition scaling statistics, the missingness
    report and the metric definitions.
    """

    aspects = {
        "configuration": lambda summary: _without(
            summary["resolved_config"], "model", "output"
        ),
        "training": lambda summary: _without(summary["training"], "parameter_count"),
        "splits": lambda summary: summary["splits"],
        "scaling": lambda summary: summary["scaling"],
        "missingness": lambda summary: summary["missingness"],
        "metric_definitions": _metric_definitions,
    }
    protocol = {}
    for aspect, view in aspects.items():
        values = [view(summary) for summary in summaries.values()]
        if any(value != values[0] for value in values[1:]):
            raise PrimaryComparisonError(
                f"The primary comparison arms did not share one {aspect} protocol."
            )
        protocol[aspect] = values[0]
    return protocol


def _metric_definitions(summary: Mapping[str, Any]) -> dict[str, Any]:
    definitions = {
        (metrics["unit"], metrics["interval_level"])
        for metrics in summary["metrics"].values()
    }
    if len(definitions) != 1:
        raise PrimaryComparisonError(
            "An arm scored its partitions under different metric definitions."
        )
    ((unit, interval_level),) = definitions
    return {"unit": unit, "interval_level": interval_level}


def _without(mapping: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    return {key: value for key, value in mapping.items() if key not in keys}


def _read_bytes(path: Path, label: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Could not read {label} {path}: {exc}") from exc


def _file_reference(path: Path, content: bytes) -> dict[str, str]:
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}
