"""Spillover diagnostic of optimizer-trained GraphNAMLSS on the frozen Demo Fixture.

Reported, not enforced: it stays inside the Concept Demo Evidence Boundary.
"""

import json
import subprocess
import sys

import pytest

pytest.importorskip("torch")

from graphnamlss.demo_robustness import CONCEPT_DEMO_ROBUSTNESS_SEEDS  # noqa: E402
from graphnamlss.optimizer_spillover_diagnostic import (  # noqa: E402
    SUMMARY_FILENAME,
    run_optimizer_trained_spillover_diagnostic,
)


SEEDS = CONCEPT_DEMO_ROBUSTNESS_SEEDS[:2]


@pytest.fixture(scope="module")
def diagnostic(tmp_path_factory):
    output = tmp_path_factory.mktemp("optimizer-spillover")
    return output, run_optimizer_trained_spillover_diagnostic(output, seeds=SEEDS)


def test_diagnostic_records_spillover_contrasts_per_seed(diagnostic):
    output, summary = diagnostic

    assert json.loads((output / SUMMARY_FILENAME).read_text()) == summary
    assert summary["seeds"] == list(SEEDS)
    assert summary["seed_set"] == "custom"
    assert [record["seed"] for record in summary["per_seed"]] == list(SEEDS)
    for record in summary["per_seed"]:
        assert record["status"] == "completed", record
        assert record["training_path"] == "optimizer_trained_graph_namlss_training"
        assert record["selected_epoch"] >= 1
        assert set(record["gates"]) == {"mu", "sigma"}
        for check in ("gated_mu_contribution", "gated_sigma_contribution"):
            assert set(record["checks"][check]) >= {"difference", "held"}
        assert isinstance(record["gated_mu_share_of_slowdown"], float)
        run_dir = output / record["run_directory"]
        assert (run_dir / "graph_contributions.json").is_file()
    shares = [record["gated_mu_share_of_slowdown"] for record in summary["per_seed"]]
    assert summary["aggregate"]["gated_mu_share_of_slowdown"] == {
        "min": min(shares),
        "max": max(shares),
    }


def test_diagnostic_states_its_evidence_boundary_and_frozen_inputs(diagnostic):
    _output, summary = diagnostic

    assert "Concept Demo Evidence Boundary" in summary["evidence_boundary"]
    assert "not METR-LA Merit Probe evidence" in summary["evidence_boundary"]
    assert "7a0e66a" in summary["demo_fixture_freeze"]
    assert summary["recipe"]["training"]["path"] == (
        "optimizer_trained_graph_namlss_training"
    )


def test_diagnostic_command_runs_the_requested_seeds(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "graphnamlss",
            "optimizer-spillover-diagnostic",
            "--output",
            str(tmp_path),
            "--seeds",
            str(SEEDS[0]),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / SUMMARY_FILENAME).read_text())
    assert summary["seeds"] == [SEEDS[0]]
