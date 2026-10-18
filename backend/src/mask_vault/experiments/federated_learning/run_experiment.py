"""CLI for the contained Mask-Vault federated-learning evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from mask_vault.experiments.federated_learning.runner import (
    FederatedExperimentConfig,
    run_federated_experiment,
    write_experiment_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Mask-Vault contained federated "
            "contextual-PII evaluation."
        )
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--local-epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261018,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/federated_learning/"
            "federated_pii_simulation.json"
        ),
    )

    args = parser.parse_args()

    report = run_federated_experiment(
        config=FederatedExperimentConfig(
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            seed=args.seed,
        )
    )

    write_experiment_report(
        path=args.output,
        report=report,
    )

    print(
        "local_only_mean_macro_f1="
        f"{report.local_only.mean_client_macro_f1:.4f}"
    )

    print(
        "local_only_worst_macro_f1="
        f"{report.local_only.worst_client_macro_f1:.4f}"
    )

    print(
        "centralized_global_macro_f1="
        f"{report.centralized.evaluation.global_macro_f1:.4f}"
    )

    for strategy in report.federated:
        print(
            f"{strategy.strategy}_global_macro_f1="
            f"{strategy.final_evaluation.global_macro_f1:.4f}"
        )

        print(
            f"{strategy.strategy}_worst_client_macro_f1="
            f"{strategy.final_evaluation.worst_client_macro_f1:.4f}"
        )

        print(
            f"{strategy.strategy}_communication_bytes="
            f"{strategy.total_communication_bytes}"
        )

    print(
        f"report={args.output}"
    )


if __name__ == "__main__":
    main()
