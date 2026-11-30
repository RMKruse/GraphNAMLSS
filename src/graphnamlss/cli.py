from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from graphnamlss.config import (
    ConfigError,
    load_experiment_config,
    validate_experiment_artifacts,
    validate_experiment_config,
)
from graphnamlss.demo import run_concept_demo_bundle
from graphnamlss.demo_robustness import run_concept_demo_robustness_probe
from graphnamlss.report import generate_tracer_bullet_evaluation_report
from graphnamlss.training import train_namlss_on_traffic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphnamlss")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dry_run_parser = subparsers.add_parser(
        "dry-run", help="Validate an experiment config and record resolved settings."
    )
    dry_run_parser.add_argument("--config", required=True, help="Path to a YAML config.")

    train_parser = subparsers.add_parser(
        "train", help="Train a configured experiment and record run artifacts."
    )
    train_parser.add_argument("--config", required=True, help="Path to a YAML config.")
    train_parser.add_argument(
        "--seed",
        type=int,
        default=20250214,
        help="Synthetic traffic fixture seed.",
    )

    report_parser = subparsers.add_parser(
        "report",
        help="Generate the Tracer-Bullet Evaluation Report from saved run artifacts.",
    )
    report_parser.add_argument("--deterministic-run", required=True)
    report_parser.add_argument("--graph-run", required=True)
    report_parser.add_argument("--distributional-gnn-run", required=True)
    report_parser.add_argument("--point-gnn-run", required=True)
    report_parser.add_argument("--output", required=True)

    demo_parser = subparsers.add_parser(
        "demo", help="Run the complete synthetic Concept Demo Bundle."
    )
    demo_parser.add_argument("--output", required=True)
    demo_parser.add_argument(
        "--seed",
        type=int,
        default=20250214,
        help="Concept Demo Fixture seed.",
    )

    demo_robustness_parser = subparsers.add_parser(
        "demo-robustness",
        help=(
            "Run the Concept Demo Bundle over the declared seed set and summarize "
            "the spillover teaching signal (a teaching sanity check only)."
        ),
    )
    demo_robustness_parser.add_argument("--output", required=True)

    spillover_parser = subparsers.add_parser(
        "optimizer-spillover-diagnostic",
        help=(
            "Train optimizer-trained GraphNAMLSS on the Demo Fixture seeds and "
            "summarize its spillover contrasts (synthetic, reported not enforced)."
        ),
    )
    spillover_parser.add_argument("--output", required=True)
    spillover_parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Demo Fixture seeds (default: the declared robustness seeds).",
    )

    restore_parser = subparsers.add_parser(
        "restore-checkpoint",
        help=(
            "Reload an optimizer-trained run's selected checkpoint without "
            "training, verify it reproduces the saved predictions, and write its "
            "predictions and interpretability artifacts."
        ),
    )
    restore_parser.add_argument(
        "--run", required=True, help="Run directory holding the selected checkpoint."
    )
    restore_parser.add_argument(
        "--output", required=True, help="Directory for the restored artifacts."
    )

    comparison_parser = subparsers.add_parser(
        "primary-comparison",
        help=(
            "Run the METR-LA Merit Probe Primary Comparison for one seed: "
            "Graph-Ablated GraphNAMLSS versus Tracer-Bullet GraphNAMLSS under "
            "one protocol."
        ),
    )
    comparison_parser.add_argument(
        "--config", required=True, help="Path to a primary comparison config."
    )
    comparison_parser.add_argument(
        "--seed", type=int, required=True, help="Seed that pairs both arms."
    )
    comparison_parser.add_argument(
        "--test-partition",
        required=True,
        choices=("sealed", "evaluated"),
        help=(
            "sealed: prepare, score and write only the train and validation "
            "partitions (Sealed Test Partition). evaluated: also score the test "
            "partition after each arm's checkpoint is selected."
        ),
    )

    args = parser.parse_args(argv)

    if args.command == "dry-run":
        return _dry_run(Path(args.config))
    if args.command == "train":
        return _train(Path(args.config), seed=args.seed)
    if args.command == "report":
        return _report(
            deterministic_run=Path(args.deterministic_run),
            graph_run=Path(args.graph_run),
            distributional_gnn_run=Path(args.distributional_gnn_run),
            point_gnn_run=Path(args.point_gnn_run),
            output_directory=Path(args.output),
        )
    if args.command == "demo":
        return _demo(Path(args.output), seed=args.seed)
    if args.command == "demo-robustness":
        return _demo_robustness(Path(args.output))
    if args.command == "optimizer-spillover-diagnostic":
        return _optimizer_spillover_diagnostic(Path(args.output), seeds=args.seeds)
    if args.command == "restore-checkpoint":
        return _restore_checkpoint(Path(args.run), Path(args.output))
    if args.command == "primary-comparison":
        return _primary_comparison(
            Path(args.config),
            seed=args.seed,
            seal_test_partition=args.test_partition == "sealed",
        )

    parser.error(f"Unknown command: {args.command}")
    return 2


def _dry_run(config_path: Path) -> int:
    try:
        config = load_experiment_config(config_path)
        validate_experiment_config(config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    resolved = config.to_resolved_dict()
    resolved["dry_run"] = True
    resolved["config_path"] = str(config_path)

    config.output.directory.mkdir(parents=True, exist_ok=True)
    resolved_path = config.output.directory / "resolved_config.json"
    resolved_path.write_text(json.dumps(resolved, indent=2, sort_keys=True) + "\n")

    print(json.dumps(resolved, indent=2, sort_keys=True))
    return 0


def _train(config_path: Path, *, seed: int) -> int:
    try:
        config = load_experiment_config(config_path)
        validate_experiment_config(config)
        validate_experiment_artifacts(config)
        summary = train_namlss_on_traffic(config, seed=seed)
    except (ConfigError, ValueError) as exc:
        print(f"Training error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(_emitted_training_summary(summary), indent=2, sort_keys=True))
    return 0


def _report(
    *,
    deterministic_run: Path,
    graph_run: Path,
    distributional_gnn_run: Path,
    point_gnn_run: Path,
    output_directory: Path,
) -> int:
    try:
        summary = generate_tracer_bullet_evaluation_report(
            deterministic_run=deterministic_run,
            graph_run=graph_run,
            distributional_gnn_run=distributional_gnn_run,
            point_gnn_run=point_gnn_run,
            output_directory=output_directory,
        )
    except (OSError, ValueError) as exc:
        print(f"Report error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _demo(output_directory: Path, *, seed: int) -> int:
    try:
        summary = run_concept_demo_bundle(output_directory, seed=seed)
    except (ConfigError, OSError, ValueError) as exc:
        print(f"Demo error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _demo_robustness(output_directory: Path) -> int:
    try:
        summary = run_concept_demo_robustness_probe(output_directory)
    except (OSError, ValueError) as exc:
        print(f"Demo robustness error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _optimizer_spillover_diagnostic(
    output_directory: Path, *, seeds: list[int] | None
) -> int:
    # Imported here so the other commands keep working without torch.
    from graphnamlss.optimizer_spillover_diagnostic import (
        run_optimizer_trained_spillover_diagnostic,
    )

    try:
        if seeds is None:
            summary = run_optimizer_trained_spillover_diagnostic(output_directory)
        else:
            summary = run_optimizer_trained_spillover_diagnostic(
                output_directory, seeds=seeds
            )
    except (OSError, ValueError) as exc:
        print(f"Spillover diagnostic error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary["aggregate"], indent=2, sort_keys=True))
    return 0


def _restore_checkpoint(run_directory: Path, output_directory: Path) -> int:
    # Imported here so the other commands keep working without torch.
    from graphnamlss.selected_checkpoint import (
        CheckpointVerificationError,
        restore_selected_checkpoint,
    )

    try:
        summary = restore_selected_checkpoint(run_directory, output_directory)
    except CheckpointVerificationError as exc:
        print(f"Checkpoint verification failed: {exc}", file=sys.stderr)
        return 1
    except (ConfigError, OSError, ValueError) as exc:
        print(f"Checkpoint restore error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _primary_comparison(
    config_path: Path, *, seed: int, seal_test_partition: bool
) -> int:
    # Imported here so the other commands keep working without torch.
    from graphnamlss.primary_comparison import run_primary_comparison

    try:
        manifest = run_primary_comparison(
            config_path, seed=seed, seal_test_partition=seal_test_partition
        )
    except (ConfigError, OSError, ValueError) as exc:
        print(f"Primary comparison error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _emitted_training_summary(summary: dict[str, object]) -> dict[str, object]:
    return {
        "run_name": summary["run_name"],
        "model": summary["model"],
        "loss": summary["loss"],
        "metrics": summary["metrics"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
