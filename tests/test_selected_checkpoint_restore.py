"""The selected optimizer-trained checkpoint as an inference boundary.

Reloading it never runs optimization. It must carry complete provenance,
reproduce the saved predictions within a declared tolerance, and regenerate the
interpretability artifacts (Local Shape Contributions, Graph Contributions and
Graph Gate Diagnostics) from restored state.
"""

import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import graphnamlss  # noqa: E402
from graphnamlss.config import load_experiment_config  # noqa: E402
from graphnamlss.training import train_namlss_on_traffic  # noqa: E402
from test_optimizer_trained_graph_namlss import (  # noqa: E402
    ARMS,
    DEMO_SEED,
    read_json,
    write_config,
)


@pytest.fixture(scope="module", params=sorted(ARMS))
def trained_run(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp(f"restore-{request.param}")
    config = load_experiment_config(
        write_config(tmp_path, name=request.param, arm=request.param)
    )
    summary = train_namlss_on_traffic(config, seed=DEMO_SEED)
    return request.param, summary, config.output.directory


def copy_run(run_dir, tmp_path):
    copied = tmp_path / "copied-run"
    shutil.copytree(run_dir, copied)
    return copied


def rewrite_checkpoint(run_dir, edit, *, record_sha256=True):
    """Edit the saved checkpoint; optionally record its new sha256 as the run's."""

    path = run_dir / "selected_checkpoint.pt"
    checkpoint = torch.load(path)
    edit(checkpoint)
    torch.save(checkpoint, path)
    if record_sha256:
        summary_path = run_dir / "train_summary.json"
        summary = read_json(summary_path)
        summary["checkpoint"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        summary_path.write_text(json.dumps(summary))


RESTORE_TOLERANCE = 1e-5


def restore_cli(run_dir, output):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "graphnamlss",
            "restore-checkpoint",
            "--run",
            str(run_dir),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def standardized_predictions(path):
    return {
        (split_name, row["sensor_id"], row["time_index"]): row["standardized"]
        for split_name, rows in read_json(path)["splits"].items()
        for row in rows
    }


def forbid_optimization(monkeypatch):
    def no_optimizer(*_args, **_kwargs):
        raise AssertionError("Restoring a checkpoint must not build an optimizer.")

    monkeypatch.setattr(torch.optim, "Adam", no_optimizer)


def test_selected_checkpoint_loads_without_training(trained_run, monkeypatch):
    from graphnamlss.selected_checkpoint import load_selected_checkpoint

    _arm, summary, run_dir = trained_run
    forbid_optimization(monkeypatch)

    restored = load_selected_checkpoint(run_dir)

    saved_state = torch.load(run_dir / summary["checkpoint"]["path"])["state_dict"]
    restored_state = restored.model.state_dict()
    assert restored_state.keys() == saved_state.keys()
    for key, tensor in saved_state.items():
        assert torch.equal(restored_state[key], tensor), key
    assert restored.model.training is False
    assert restored.selected_epoch == summary["selection"]["selected_epoch"]


def test_checkpoint_provenance_is_complete(trained_run):
    from graphnamlss.selected_checkpoint import load_selected_checkpoint

    _arm, summary, run_dir = trained_run

    provenance = load_selected_checkpoint(run_dir).provenance

    assert provenance["resolved_config"] == read_json(run_dir / "resolved_config.json")
    assert provenance["seed"] == DEMO_SEED
    assert provenance["training"]["optimizer"] == {"name": "adam", "learning_rate": 0.01}
    stopping_rule = provenance["training"]["stopping_rule"]
    assert stopping_rule["max_epochs"] == 40
    assert stopping_rule["early_stopping_patience"] == 10
    assert provenance["selection"]["criterion"] == "validation_nll"
    assert provenance["selection"]["selected_epoch"] == (
        summary["selection"]["selected_epoch"]
    )
    assert provenance["training_history"] == read_json(
        run_dir / "training_history.json"
    )
    environment = provenance["environment"]
    assert environment["python"] == platform.python_version()
    assert environment["platform"] == platform.platform()
    assert environment["torch"] == torch.__version__
    assert environment["graphnamlss"] == graphnamlss.__version__
    repository = Path(graphnamlss.__file__).resolve().parents[2]
    head = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert environment["git"]["commit"] == head
    assert isinstance(environment["git"]["dirty"], bool)


def shift_intercepts(checkpoint):
    checkpoint["state_dict"]["intercepts"] = checkpoint["state_dict"]["intercepts"] + 1.0


def set_format_v1(checkpoint):
    checkpoint["format"] = "graphnamlss.optimizer_trained_graph_namlss.v1"


def drop_environment(checkpoint):
    del checkpoint["provenance"]["environment"]


@pytest.mark.parametrize(
    ("edit", "record_sha256", "reason"),
    [
        (shift_intercepts, False, "sha256"),
        (set_format_v1, True, "format"),
        (drop_environment, True, "environment"),
    ],
    ids=["unrecorded-bytes", "unknown-format", "incomplete-provenance"],
)
def test_loader_refuses_checkpoints_it_cannot_vouch_for(
    trained_run, tmp_path, edit, record_sha256, reason
):
    from graphnamlss.selected_checkpoint import CheckpointError, load_selected_checkpoint

    _arm, _summary, run_dir = trained_run
    run = copy_run(run_dir, tmp_path)
    rewrite_checkpoint(run, edit, record_sha256=record_sha256)

    with pytest.raises(CheckpointError, match=reason):
        load_selected_checkpoint(run)


def test_restored_checkpoint_reproduces_the_saved_predictions(trained_run, tmp_path):
    _arm, _summary, run_dir = trained_run
    output = tmp_path / "restored"

    result = restore_cli(run_dir, output)

    assert result.returncode == 0, result.stderr
    saved = standardized_predictions(run_dir / "predictions.json")
    restored = standardized_predictions(output / "predictions.json")
    assert restored.keys() == saved.keys()
    assert {split_name for split_name, *_ in saved} == {"train", "validation", "test"}
    for key, saved_row in saved.items():
        for name in ("mu", "sigma"):
            assert abs(restored[key][name] - saved_row[name]) <= RESTORE_TOLERANCE, (
                key,
                name,
            )

    verification = read_json(output / "checkpoint_restore.json")["verification"]
    assert verification["status"] == "passed"
    assert verification["reference"] == "predictions.json"
    assert verification["tolerance"] == {
        "absolute": RESTORE_TOLERANCE,
        "scale": "standardized",
        "parameters": ["mu", "sigma"],
    }
    assert verification["rows_compared"] == len(saved)
    assert verification["rows_beyond_tolerance"] == 0
    assert set(verification["splits"]) == {"train", "validation", "test"}


def test_restore_fails_when_saved_predictions_differ_beyond_tolerance(
    trained_run, tmp_path
):
    _arm, _summary, run_dir = trained_run
    run = copy_run(run_dir, tmp_path)
    predictions_path = run / "predictions.json"
    predictions = read_json(predictions_path)
    validation_rows = predictions["splits"]["validation"]
    validation_rows[0]["standardized"]["mu"] += 0.5 * RESTORE_TOLERANCE
    validation_rows[1]["standardized"]["sigma"] += 2.0 * RESTORE_TOLERANCE
    predictions_path.write_text(json.dumps(predictions))
    output = tmp_path / "restored"

    result = restore_cli(run, output)

    assert result.returncode == 1, result.stderr
    verification = read_json(output / "checkpoint_restore.json")["verification"]
    assert verification["status"] == "failed"
    assert verification["rows_beyond_tolerance"] == 1
    assert verification["splits"]["validation"]["rows_beyond_tolerance"] == 1
    assert verification["splits"]["train"]["rows_beyond_tolerance"] == 0


SHAPE_GRID_POINTS = 25


def training_input_range(feature_name):
    """Min and max of a local feature as the model sees it on the training split."""

    from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture
    from graphnamlss.traffic_scaling import fit_traffic_scaling_policy

    splits = load_localized_congestion_spillover_demo_fixture(
        seed=DEMO_SEED
    ).temporal_split_observations(train=0.5, validation=0.25, test=0.25)
    scaled = fit_traffic_scaling_policy(splits["train"]).transform_split(splits["train"])
    values = [
        0.0 if value is None else float(value)
        for value in (
            observation.local_covariates.get(feature_name)
            for observation in scaled.observations
        )
    ]
    return min(values), max(values)


def restore_in_process(run_dir, output):
    from graphnamlss.selected_checkpoint import restore_selected_checkpoint

    restore_selected_checkpoint(run_dir, output)
    return read_json(output / "local_shape_contributions.json")


def shapes_by_feature(shapes):
    return {feature["feature"]: feature for feature in shapes["features"]}


def test_restore_writes_local_shape_contributions_per_parameter(trained_run, tmp_path):
    _arm, summary, run_dir = trained_run

    shapes = restore_in_process(run_dir, tmp_path / "restored")

    assert shapes["parameter_names"] == ["mu", "sigma"]
    assert shapes["centering"] == "training_reference"
    assert shapes["source"]["sha256"] == summary["checkpoint"]["sha256"]
    assert [feature["feature"] for feature in shapes["features"]] == (
        summary["features"]["local"]
    )
    by_feature = shapes_by_feature(shapes)

    # Constant in this fixture's training split: one point, nothing to centre away.
    weekend = by_feature["weekend"]
    assert weekend["grid"] == "training_values"
    assert [point["x"] for point in weekend["points"]] == [0.0]
    for name in ("mu", "sigma"):
        assert weekend["points"][0][name] == pytest.approx(0.0, abs=1e-6)

    lag = by_feature["lag_5m"]
    assert lag["grid"] == "training_range"
    x_values = [point["x"] for point in lag["points"]]
    assert len(x_values) == SHAPE_GRID_POINTS
    low, high = training_input_range("lag_5m")
    assert x_values[0] == pytest.approx(low)
    assert x_values[-1] == pytest.approx(high)
    assert x_values == sorted(x_values)
    statistic = summary["scaling"]["features"]["lag_5m"]
    for point in lag["points"]:
        assert point["x_original"] == pytest.approx(
            point["x"] * statistic["scale"] + statistic["mean"]
        )
        assert math.isfinite(point["mu"]) and math.isfinite(point["sigma"])
    assert len({point["mu"] for point in lag["points"]}) > 1
    assert len({point["sigma"] for point in lag["points"]}) > 1


def silence_local_feature(feature_index):
    """Make one local feature network output exactly zero for every parameter."""

    def edit(checkpoint):
        state = checkpoint["state_dict"]
        last = max(
            int(key.rsplit(".", 1)[1])
            for key in state
            if key.startswith("local_components.weights.")
        )
        for key in (
            f"local_components.weights.{last}",
            f"local_components.biases.{last}",
            "local_components.reference_center",
        ):
            state[key] = state[key].clone()
            state[key][feature_index] = 0.0

    return edit


def test_local_shape_contributions_come_from_the_restored_checkpoint(
    trained_run, tmp_path
):
    from graphnamlss.selected_checkpoint import CheckpointVerificationError

    _arm, summary, run_dir = trained_run
    untouched = shapes_by_feature(restore_in_process(run_dir, tmp_path / "untouched"))
    run = copy_run(run_dir, tmp_path)
    lag_index = summary["features"]["local"].index("lag_5m")
    rewrite_checkpoint(run, silence_local_feature(lag_index))

    with pytest.raises(CheckpointVerificationError):
        restore_in_process(run, tmp_path / "silenced")

    silenced = shapes_by_feature(
        read_json(tmp_path / "silenced" / "local_shape_contributions.json")
    )
    for point in silenced["lag_5m"]["points"]:
        assert (point["mu"], point["sigma"]) == (0.0, 0.0)
    assert silenced["time_of_day"] == untouched["time_of_day"]
    status = read_json(tmp_path / "silenced" / "checkpoint_restore.json")
    assert status["verification"]["status"] == "failed"


def zero_mu_gate(checkpoint):
    checkpoint["state_dict"]["graph_contribution.gates.mu"] = torch.tensor(0.0)


def gated_by_row(contributions, name):
    return {
        (row["split"], row["sensor_id"], row["time_index"]): row[f"gated_{name}"]
        for rows in contributions["splits"].values()
        for row in rows
    }


def test_graph_artifacts_come_from_the_restored_checkpoint(trained_run, tmp_path):
    from graphnamlss.selected_checkpoint import CheckpointVerificationError

    arm, summary, run_dir = trained_run
    untouched = tmp_path / "untouched"
    restore_in_process(run_dir, untouched)
    interpretability = read_json(untouched / "checkpoint_restore.json")[
        "interpretability"
    ]
    assert interpretability["source"] == "restored_selected_checkpoint"
    assert interpretability["parameter_names"] == ["mu", "sigma"]
    if arm == "graph_ablated":
        assert interpretability["graph_stream"] == "ablated"
        assert set(interpretability["artifacts"]) == {"local_shape_contributions"}
        assert not (untouched / "graph_gates.json").exists()
        assert not (untouched / "graph_contributions.json").exists()
        return

    assert interpretability["graph_stream"] == "present"
    assert interpretability["artifacts"] == {
        "local_shape_contributions": "local_shape_contributions.json",
        "graph_contributions": "graph_contributions.json",
        "graph_gates": "graph_gates.json",
    }
    reading = interpretability["graph_gate_reading"]
    assert "Graph Gate Diagnostic" in reading
    assert "not a causal attribution" in reading

    selected = summary["training_history"][summary["selection"]["selected_epoch"]]
    gates = read_json(untouched / "graph_gates.json")
    assert [row["parameter"] for row in gates] == ["mu", "sigma"]
    for row in gates:
        assert row["gate"] == pytest.approx(selected["gates"][row["parameter"]])
    contributions = read_json(untouched / "graph_contributions.json")
    assert contributions["parameter_names"] == ["mu", "sigma"]
    assert set(gated_by_row(contributions, "mu")) == set(
        standardized_predictions(run_dir / "predictions.json")
    )

    run = copy_run(run_dir, tmp_path)
    rewrite_checkpoint(run, zero_mu_gate)
    with pytest.raises(CheckpointVerificationError):
        restore_in_process(run, tmp_path / "mu-gate-off")

    silenced = tmp_path / "mu-gate-off"
    assert read_json(silenced / "graph_gates.json")[0] == {"parameter": "mu", "gate": 0.0}
    silenced_contributions = read_json(silenced / "graph_contributions.json")
    assert set(gated_by_row(silenced_contributions, "mu").values()) == {0.0}
    assert gated_by_row(silenced_contributions, "sigma") == gated_by_row(
        contributions, "sigma"
    )


def test_every_training_run_certifies_its_checkpoint_and_artifacts(
    trained_run, tmp_path
):
    arm, summary, run_dir = trained_run

    status = read_json(run_dir / "checkpoint_restore.json")

    assert summary["interpretability"] == {
        "source": "restored_selected_checkpoint",
        "restore_summary": "checkpoint_restore.json",
    }
    assert read_json(run_dir / "train_summary.json")["interpretability"] == (
        summary["interpretability"]
    )
    assert status["verification"]["status"] == "passed"
    assert status["source"]["sha256"] == summary["checkpoint"]["sha256"]
    expected = {"local_shape_contributions"}
    if arm == "graph":
        expected |= {"graph_contributions", "graph_gates"}
    assert set(status["interpretability"]["artifacts"]) == expected

    later = tmp_path / "restored-later"
    result = restore_cli(run_dir, later)
    assert result.returncode == 0, result.stderr
    for artifact in status["interpretability"]["artifacts"].values():
        assert read_json(run_dir / artifact) == read_json(later / artifact), artifact
