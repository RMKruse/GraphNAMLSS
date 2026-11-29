"""Spillover diagnostic of optimizer-trained GraphNAMLSS on the Demo Fixture.

Trains the full Tracer-Bullet GraphNAMLSS arm through
``optimizer_trained_graph_namlss_training`` on each declared Concept Demo
Robustness Probe seed and measures the same spillover contrasts. It asks whether
the optimizer-trained path also shows Scale Absorption: whether it explains the
downstream slowdown through its ``sigma`` graph path rather than ``mu``. The
diagnostic is reported, not enforced.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from graphnamlss.config import OptimizerConfig, OutputConfig, TrainingConfig
from graphnamlss.demo import MODEL_ORDER, _concept_demo_configs
from graphnamlss.demo_robustness import CONCEPT_DEMO_ROBUSTNESS_SEEDS
from graphnamlss.optimizer_training import OPTIMIZER_TRAINED_GRAPH_NAMLSS_TRAINING
from graphnamlss.spillover_contrasts import (
    aggregate_spillover_contrasts,
    measure_spillover_contrasts,
)
from graphnamlss.testing import load_localized_congestion_spillover_demo_fixture
from graphnamlss.training import train_namlss_on_traffic


SUMMARY_FILENAME = "optimizer_spillover_diagnostic_summary.json"

DIAGNOSTIC_OPTIMIZER = OptimizerConfig(name="adam", learning_rate=0.01, max_epochs=500)
DIAGNOSTIC_TRAINING = TrainingConfig(
    path=OPTIMIZER_TRAINED_GRAPH_NAMLSS_TRAINING, early_stopping_patience=50
)
"""Declared before any contrast was measured; every other setting is the default."""

EVIDENCE_BOUNDARY = (
    "This synthetic spillover diagnostic of optimizer-trained GraphNAMLSS stays "
    "inside the Concept Demo Evidence Boundary: it is not METR-LA Merit Probe "
    "evidence and cannot support the Further-Investment Gate. Its contrasts are "
    "Graph Gate Diagnostics, not causal attributions."
)

DEMO_FIXTURE_FREEZE = (
    "Reads the Demo Fixture and its declared seeds as frozen at 7a0e66a "
    "(Concept Demonstrator Freeze); the Demo Fixture, the Tracer-Bullet Fit and "
    "the Concept Demo Bundle report are unchanged."
)

COMPARISON = (
    "Per seed, the full optimizer-trained Tracer-Bullet GraphNAMLSS arm is "
    "trained on the Demo Fixture with the Concept Demo Bundle's split, features "
    "and policies, and the checkpoint selected by validation NLL is measured as "
    "the Concept Demo Robustness Probe measures the Tracer-Bullet Fit: "
    "downstream-sensor spillover minus routine prediction times, pooled over the "
    "train, validation and test splits. gated_mu_share_of_slowdown is the share "
    "of the standardized slowdown carried by the gated mu graph path. A small "
    "mu share alongside a positive gated sigma contrast is Scale Absorption."
)

_RUN = Path("runs") / "optimizer-trained-graph-namlss"


def run_optimizer_trained_spillover_diagnostic(
    output_directory: Path,
    *,
    seeds: Sequence[int] = CONCEPT_DEMO_ROBUSTNESS_SEEDS,
) -> dict[str, Any]:
    """Train and measure the full arm per seed, writing one diagnostic summary."""

    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("The spillover diagnostic needs at least one seed.")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"The spillover diagnostic seed set repeats a seed: {seeds}.")
    per_seed = [_run_seed(output_directory, seed) for seed in seeds]
    summary = {
        "diagnostic": "optimizer_trained_spillover",
        "evidence_boundary": EVIDENCE_BOUNDARY,
        "demo_fixture_freeze": DEMO_FIXTURE_FREEZE,
        "comparison": COMPARISON,
        "recipe": {
            "optimizer": {
                "name": DIAGNOSTIC_OPTIMIZER.name,
                "learning_rate": DIAGNOSTIC_OPTIMIZER.learning_rate,
                "max_epochs": DIAGNOSTIC_OPTIMIZER.max_epochs,
            },
            "training": _config(Path(".")).to_resolved_dict()["training"],
        },
        "seed_set": (
            "declared" if seeds == CONCEPT_DEMO_ROBUSTNESS_SEEDS else "custom"
        ),
        "seeds": list(seeds),
        "per_seed": per_seed,
        "aggregate": aggregate_spillover_contrasts(per_seed),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def _config(run_directory: Path) -> Any:
    demo_graph_config = _concept_demo_configs(
        {model_key: run_directory for model_key in MODEL_ORDER}
    )["tracer_bullet_graph_namlss"]
    return replace(
        demo_graph_config,
        optimizer=DIAGNOSTIC_OPTIMIZER,
        training=DIAGNOSTIC_TRAINING,
        output=OutputConfig(
            directory=run_directory, run_name="optimizer-trained-graph-namlss"
        ),
    )


def _run_seed(output_directory: Path, seed: int) -> dict[str, Any]:
    run_directory = Path("seeds") / f"seed-{seed}" / _RUN
    record: dict[str, Any] = {"seed": seed, "run_directory": run_directory.as_posix()}
    # Any failure is recorded against its seed so the summary never drops a seed.
    try:
        summary = train_namlss_on_traffic(
            _config(output_directory / run_directory), seed=seed
        )
        scenario = load_localized_congestion_spillover_demo_fixture(
            seed=seed
        ).scenario
        contrasts = measure_spillover_contrasts(
            output_directory / run_directory, scenario
        )
        gates = json.loads(
            (output_directory / run_directory / "graph_gates.json").read_text()
        )
    except Exception as exc:  # noqa: BLE001
        return {**record, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    return {
        **record,
        "status": "completed",
        "training_path": summary["training"]["path"],
        "selected_epoch": summary["selection"]["selected_epoch"],
        "stop_reason": summary["selection"]["stop_reason"],
        "validation_nll": summary["selection"]["selected_validation_nll"],
        "gates": {row["parameter"]: row["gate"] for row in gates},
        **contrasts,
    }
