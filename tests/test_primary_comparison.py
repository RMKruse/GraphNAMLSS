"""The single-seed METR-LA Merit Probe Primary Comparison workflow.

A Seed-Paired Comparison of Graph-Ablated GraphNAMLSS (reference) against
optimizer-trained Tracer-Bullet GraphNAMLSS (candidate) under one protocol
(ADR 0005). A small local fixture in the METR-LA artifact format stands in for
the real dataset; CI never downloads METR-LA.
"""

import json
import pickle
import random
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from test_optimizer_trained_graph_namlss import selected_by_validation_nll

REPOSITORY = Path(__file__).resolve().parents[1]
COMPARISON_CONFIG = REPOSITORY / "configs" / "metr_la_primary_comparison.yaml"
EVIDENCE_CONTRACT = REPOSITORY / "configs" / "metr_la_merit_probe.yaml"

REFERENCE = "graph_ablated_graph_namlss"
CANDIDATE = "tracer_bullet_graph_namlss"
GATE_SEED = 1
QUALIFICATION_SEED = 0

SENSORS = ("sensor_a", "sensor_b", "sensor_c", "sensor_d")
TIME_POINTS = 96
START = datetime(2012, 3, 5, 6, 0)
SPLIT_FRACTIONS = {"train": 0.7, "validation": 0.1, "test": 0.2}
HORIZON_STEPS = 3


def fixture_readings():
    """Speeds that drift down over the day, with a few missing readings."""

    rng = random.Random(40)
    readings = {}
    for time_index in range(TIME_POINTS):
        for offset, sensor in enumerate(SENSORS):
            if (time_index + 7 * offset) % 23 == 0:
                readings[(sensor, time_index)] = None
            else:
                readings[(sensor, time_index)] = round(
                    64.0 - 3.0 * offset - 0.2 * time_index + rng.gauss(0.0, 1.5), 2
                )
    return readings


def write_metr_la_artifacts(directory):
    """Wide readings CSV and a DCRNN adjacency pickle, as METR-LA ships them."""

    directory.mkdir(parents=True, exist_ok=True)
    readings = fixture_readings()
    lines = ["timestamp," + ",".join(SENSORS)]
    for time_index in range(TIME_POINTS):
        timestamp = START + timedelta(minutes=5 * time_index)
        values = [readings[(sensor, time_index)] for sensor in SENSORS]
        lines.append(
            timestamp.isoformat()
            + ","
            + ",".join("" if value is None else f"{value:.2f}" for value in values)
        )
    readings_path = directory / "metr-la.csv"
    readings_path.write_text("\n".join(lines) + "\n")

    weights = {(0, 1): 0.9, (1, 2): 0.8, (2, 3): 0.7, (1, 0): 0.4, (3, 2): 0.5}
    matrix = [
        [1.0 if row == column else weights.get((row, column), 0.0) for column in range(4)]
        for row in range(4)
    ]
    adjacency_path = directory / "adj_mx.pkl"
    with adjacency_path.open("wb") as adjacency_file:
        pickle.dump(
            (list(SENSORS), {sensor: i for i, sensor in enumerate(SENSORS)}, matrix),
            adjacency_file,
        )
    return readings_path, adjacency_path


def write_fixture_config(tmp_path, *, name="comparison", artifacts=None):
    """The committed comparison config on the local fixture, with a tiny recipe."""

    if artifacts is None:
        artifacts = write_metr_la_artifacts(tmp_path / "metr-la")
    readings_path, adjacency_path = artifacts
    raw = yaml.safe_load(COMPARISON_CONFIG.read_text())
    raw["primary_comparison"]["evidence_contract"] = str(EVIDENCE_CONTRACT)
    raw["dataset"]["artifacts"] = {
        "readings": str(readings_path),
        "adjacency": str(adjacency_path),
    }
    raw["optimizer"].update(learning_rate=0.01, max_epochs=10)
    raw["training"].update(
        early_stopping_patience=4,
        batch_time_points=16,
        local_hidden_dims=[8],
        graph_embedding_dim=4,
    )
    raw["output"]["directory"] = str(tmp_path / name)
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return config_path


def run_cli(config_path, *, seed, test_partition):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "graphnamlss",
            "primary-comparison",
            "--config",
            str(config_path),
            "--seed",
            str(seed),
            "--test-partition",
            test_partition,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def read_json(path):
    return json.loads(path.read_text())


def comparison_directory(config_path, seed):
    return Path(yaml.safe_load(config_path.read_text())["output"]["directory"]) / (
        f"seed-{seed}"
    )


@pytest.fixture(scope="module")
def evaluated_comparison(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("evaluated")
    config_path = write_fixture_config(tmp_path)
    result = run_cli(config_path, seed=GATE_SEED, test_partition="evaluated")
    assert result.returncode == 0, result.stderr
    return config_path, comparison_directory(config_path, GATE_SEED), result


@pytest.fixture(scope="module")
def sealed_comparison(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("sealed")
    config_path = write_fixture_config(tmp_path)
    result = run_cli(config_path, seed=GATE_SEED, test_partition="sealed")
    assert result.returncode == 0, result.stderr
    return config_path, comparison_directory(config_path, GATE_SEED), result


RUN_ARTIFACTS = (
    "resolved_config.json",
    "train_summary.json",
    "training_history.json",
    "metrics.json",
    "predictions.json",
    "selected_checkpoint.pt",
    "checkpoint_restore.json",
    "local_shape_contributions.json",
)
GRAPH_ARTIFACTS = ("graph_contributions.json", "graph_gates.json")


def test_one_seed_trains_both_primary_arms_with_reviewable_artifacts(
    evaluated_comparison,
):
    _config_path, directory, result = evaluated_comparison
    manifest = read_json(directory / "primary_comparison.json")

    assert json.loads(result.stdout)["seed"] == GATE_SEED
    assert manifest["seed"] == GATE_SEED
    assert {role: arm["model"] for role, arm in manifest["arms"].items()} == {
        "reference": REFERENCE,
        "candidate": CANDIDATE,
    }
    for model, graph_stream in ((REFERENCE, "ablated"), (CANDIDATE, "present")):
        run_directory = directory / model
        for artifact in RUN_ARTIFACTS:
            assert (run_directory / artifact).is_file(), (model, artifact)
        summary = read_json(run_directory / "train_summary.json")
        assert summary["model"]["graph_stream"] == graph_stream
        assert summary["training"]["path"] == "optimizer_trained_graph_namlss_training"
        # Every scored partition, test included, is predicted by the reloaded
        # Selected Checkpoint.
        verification = read_json(run_directory / "checkpoint_restore.json")[
            "verification"
        ]
        assert verification["status"] == "passed"
        assert sorted(verification["splits"]) == ["test", "train", "validation"]
        for artifact in GRAPH_ARTIFACTS:
            assert (run_directory / artifact).is_file() == (model == CANDIDATE)

    # The manifest indexes each arm's verified, reviewable artifacts.
    reference, candidate = manifest["arms"]["reference"], manifest["arms"]["candidate"]
    for arm in (reference, candidate):
        assert arm["checkpoint_restore"] == "passed"
        for artifact in arm["interpretability_artifacts"].values():
            assert (directory / arm["run_directory"] / artifact).is_file()
    assert set(reference["interpretability_artifacts"]) == {"local_shape_contributions"}
    assert set(candidate["interpretability_artifacts"]) == {
        "local_shape_contributions",
        "graph_contributions",
        "graph_gates",
    }


def arm_summaries(directory):
    return {
        model: read_json(directory / model / "train_summary.json")
        for model in (REFERENCE, CANDIDATE)
    }


def without(mapping, *keys):
    return {key: value for key, value in mapping.items() if key not in keys}


def test_both_arms_share_one_split_feature_scaling_missingness_horizon_and_metric_protocol(
    evaluated_comparison,
):
    _config_path, directory, _result = evaluated_comparison
    reference, candidate = arm_summaries(directory).values()
    protocol = read_json(directory / "primary_comparison.json")["protocol"]

    # Only the model differs between the arms' resolved configurations.
    assert reference["resolved_config"]["model"] != candidate["resolved_config"]["model"]
    shared_config = without(reference["resolved_config"], "model", "output")
    assert shared_config == without(candidate["resolved_config"], "model", "output")
    assert shared_config["temporal"]["horizon_minutes"] == 15
    for aspect in ("split", "temporal", "features", "missingness", "scaling"):
        assert protocol["configuration"][aspect] == shared_config[aspect], aspect

    # The data each arm was fit and scored on is the same, too.
    for aspect in ("splits", "scaling", "missingness"):
        assert reference[aspect] == candidate[aspect], aspect
        assert protocol[aspect] == reference[aspect], aspect
    assert reference["features"]["local"] == candidate["features"]["local"]

    for summary in (reference, candidate):
        assert sorted(summary["metrics"]) == ["test", "train", "validation"]
        for split_name, metrics in summary["metrics"].items():
            assert metrics["unit"] == "standardized_traffic"
            assert metrics["interval_level"] == 0.9
            assert metrics["observed_count"] == (
                summary["splits"][split_name]["observed_target_count"]
            )
    assert protocol["metric_definitions"] == {
        "unit": "standardized_traffic",
        "interval_level": 0.9,
    }


def mean_and_std(values):
    mean = sum(values) / len(values)
    return mean, (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5


def test_scaling_statistics_come_from_the_training_partition_only(
    evaluated_comparison,
):
    _config_path, directory, _result = evaluated_comparison
    readings = fixture_readings()
    train_end = round(TIME_POINTS * SPLIT_FRACTIONS["train"])

    def statistics(time_indices, offset):
        return mean_and_std(
            [
                readings[(sensor, time_index + offset)]
                for sensor in SENSORS
                for time_index in time_indices
                if time_index + offset < TIME_POINTS
                and readings[(sensor, time_index + offset)] is not None
            ]
        )

    train_target = statistics(range(train_end), HORIZON_STEPS)
    all_targets = statistics(range(TIME_POINTS), HORIZON_STEPS)
    train_speed = statistics(range(train_end), 0)
    assert abs(train_target[0] - all_targets[0]) > 1.0, "the fixture drifts"

    for summary in arm_summaries(directory).values():
        scaling = summary["scaling"]
        assert scaling["target"]["fit_on"] == "train"
        assert (scaling["target"]["mean"], scaling["target"]["scale"]) == (
            pytest.approx(train_target)
        )
        current_speed = scaling["features"]["current_speed"]
        assert (current_speed["mean"], current_speed["scale"]) == (
            pytest.approx(train_speed)
        )


def test_both_arms_train_through_one_recipe_paired_by_seed_and_select_their_own_checkpoint(
    evaluated_comparison,
):
    _config_path, directory, _result = evaluated_comparison
    summaries = arm_summaries(directory)
    manifest = read_json(directory / "primary_comparison.json")

    recipes = {
        model: without(summary["training"], "parameter_count")
        for model, summary in summaries.items()
    }
    assert recipes[REFERENCE] == recipes[CANDIDATE]
    assert recipes[REFERENCE]["path"] == "optimizer_trained_graph_namlss_training"
    assert recipes[REFERENCE]["seeds"]["seed"] == GATE_SEED
    assert manifest["protocol"]["training"] == recipes[REFERENCE]
    assert summaries[REFERENCE]["training"]["parameter_count"]["graph_stream"] == 0
    assert summaries[CANDIDATE]["training"]["parameter_count"]["graph_stream"] > 0

    for role, model in (("reference", REFERENCE), ("candidate", CANDIDATE)):
        assert summaries[model]["selection"]["selected_epoch"] == (
            selected_by_validation_nll(summaries[model]["training_history"])
        )
        assert manifest["arms"][role]["selection"] == summaries[model]["selection"]


def test_a_sealed_comparison_scores_neither_arm_on_the_test_partition(
    sealed_comparison, evaluated_comparison
):
    _config_path, sealed_directory, _result = sealed_comparison
    _config_path, evaluated_directory, _result = evaluated_comparison
    sealed_manifest = read_json(sealed_directory / "primary_comparison.json")
    evaluated_manifest = read_json(evaluated_directory / "primary_comparison.json")

    assert sealed_manifest["test_partition"] == "sealed"
    assert sealed_manifest["evaluated_partitions"] == ["train", "validation"]
    assert evaluated_manifest["test_partition"] == "evaluated"
    assert evaluated_manifest["evaluated_partitions"] == ["train", "validation", "test"]

    sealed, evaluated = arm_summaries(sealed_directory), arm_summaries(evaluated_directory)
    for model in (REFERENCE, CANDIDATE):
        run_directory = sealed_directory / model
        assert sorted(read_json(run_directory / "metrics.json")) == ["train", "validation"]
        predictions = read_json(run_directory / "predictions.json")
        assert sorted(predictions["splits"]) == ["train", "validation"]
        assert sealed[model]["training"]["test_partition"] == "sealed"
        # The same seed trains and selects identically with the test partition sealed.
        assert sealed[model]["training_history"] == evaluated[model]["training_history"]
        assert sealed[model]["selection"] == evaluated[model]["selection"]
        # The checkpoint is fixed before any test metric: scoring the test
        # partition leaves the selected state bit for bit unchanged.
        sealed_state = torch.load(run_directory / "selected_checkpoint.pt")["state_dict"]
        evaluated_state = torch.load(
            evaluated_directory / model / "selected_checkpoint.pt"
        )["state_dict"]
        assert sealed_state.keys() == evaluated_state.keys()
        for key in sealed_state:
            assert torch.equal(sealed_state[key], evaluated_state[key]), (model, key)
    contributions = read_json(sealed_directory / CANDIDATE / "graph_contributions.json")
    assert sorted(contributions["splits"]) == ["train", "validation"]


def test_the_qualification_seed_runs_only_with_a_sealed_test_partition(tmp_path):
    config_path = write_fixture_config(tmp_path)

    refused = run_cli(config_path, seed=QUALIFICATION_SEED, test_partition="evaluated")

    assert refused.returncode == 2
    assert "Qualification Seed" in refused.stderr
    assert not comparison_directory(config_path, QUALIFICATION_SEED).exists()

    qualified = run_cli(config_path, seed=QUALIFICATION_SEED, test_partition="sealed")

    assert qualified.returncode == 0, qualified.stderr
    manifest = read_json(
        comparison_directory(config_path, QUALIFICATION_SEED) / "primary_comparison.json"
    )
    assert manifest["seed_role"] == "qualification_seed"
    assert manifest["test_partition"] == "sealed"


def test_a_gate_seed_is_labelled_as_one(evaluated_comparison):
    _config_path, directory, _result = evaluated_comparison

    assert read_json(directory / "primary_comparison.json")["seed_role"] == "gate_seed"


def test_the_manifest_binds_the_comparison_to_its_evidence_contract_and_config(
    evaluated_comparison,
):
    import hashlib

    config_path, directory, _result = evaluated_comparison
    manifest = read_json(directory / "primary_comparison.json")

    assert manifest["evidence_contract"] == {
        "path": str(EVIDENCE_CONTRACT),
        "sha256": hashlib.sha256(EVIDENCE_CONTRACT.read_bytes()).hexdigest(),
    }
    assert manifest["config"] == {
        "path": str(config_path.resolve()),
        "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }


def test_missing_metr_la_artifacts_fail_before_any_arm_trains(tmp_path):
    absent = tmp_path / "absent"
    config_path = write_fixture_config(
        tmp_path, artifacts=(absent / "metr-la.csv", absent / "adj_mx.pkl")
    )

    result = run_cli(config_path, seed=GATE_SEED, test_partition="sealed")

    assert result.returncode == 2
    assert "Missing required dataset artifacts for METR-LA" in result.stderr
    assert f"readings: {absent / 'metr-la.csv'}" in result.stderr
    assert f"adjacency: {absent / 'adj_mx.pkl'}" in result.stderr
    assert not (tmp_path / "comparison").exists()


def test_the_committed_comparison_config_names_the_metr_la_artifacts_it_needs():
    configured = yaml.safe_load(COMPARISON_CONFIG.read_text())["dataset"]["artifacts"]
    paths = [(COMPARISON_CONFIG.parent / path).resolve() for path in configured.values()]
    if any(path.exists() for path in paths):
        pytest.skip("METR-LA artifacts are present; CI never runs the real comparison.")

    result = run_cli(COMPARISON_CONFIG, seed=QUALIFICATION_SEED, test_partition="sealed")

    assert result.returncode == 2
    assert "Missing required dataset artifacts for METR-LA" in result.stderr
    assert "metr-la.h5" in result.stderr
    assert "adj_mx.pkl" in result.stderr


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda raw: raw.update(model={"family": "NAMLSS"}), "model"),
        (lambda raw: raw["dataset"].update(name="PEMS-BAY"), "METR-LA"),
    ],
    ids=["own-model-section", "other-dataset"],
)
def test_a_comparison_config_cannot_override_what_the_evidence_contract_fixes(
    tmp_path, edit, message
):
    config_path = write_fixture_config(tmp_path)
    raw = yaml.safe_load(config_path.read_text())
    edit(raw)
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))

    result = run_cli(config_path, seed=GATE_SEED, test_partition="sealed")

    assert result.returncode == 2
    assert message in result.stderr
    assert not (tmp_path / "comparison").exists()


def test_only_gate_seeds_may_score_the_test_partition(tmp_path):
    config_path = write_fixture_config(tmp_path)
    undeclared_seed = 7

    result = run_cli(config_path, seed=undeclared_seed, test_partition="evaluated")

    assert result.returncode == 2
    assert "Gate Seed Set" in result.stderr
    assert not comparison_directory(config_path, undeclared_seed).exists()


def test_a_comparison_never_overwrites_an_earlier_one(evaluated_comparison):
    config_path, directory, _result = evaluated_comparison
    manifest_before = (directory / "primary_comparison.json").read_bytes()

    result = run_cli(config_path, seed=GATE_SEED, test_partition="sealed")

    assert result.returncode == 2
    assert "already exists" in result.stderr
    assert (directory / "primary_comparison.json").read_bytes() == manifest_before
    assert sorted(read_json(directory / CANDIDATE / "metrics.json")) == [
        "test",
        "train",
        "validation",
    ]


def test_each_arm_run_names_its_comparison_and_evidence_contract(evaluated_comparison):
    _config_path, directory, _result = evaluated_comparison
    manifest = read_json(directory / "primary_comparison.json")

    for role, model in (("reference", REFERENCE), ("candidate", CANDIDATE)):
        arm = read_json(directory / model / "primary_comparison_arm.json")
        assert arm == {
            "comparison": "metr_la_merit_probe_primary_comparison",
            "comparison_manifest": "../primary_comparison.json",
            "role": role,
            "model": model,
            "seed": GATE_SEED,
            "seed_role": "gate_seed",
            "test_partition": "evaluated",
            "evidence_contract": manifest["evidence_contract"],
            "config": manifest["config"],
        }
