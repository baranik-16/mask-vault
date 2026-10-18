"""Integration tests for the contained FL experiment runner."""

from __future__ import annotations

import json

import pytest

from mask_vault.experiments.federated_learning.runner import (
    FederatedExperimentConfig,
    run_federated_experiment,
    write_experiment_report,
)


def test_federated_experiment_runs_all_comparisons(
    tmp_path,
) -> None:
    report = run_federated_experiment(
        config=FederatedExperimentConfig(
            rounds=1,
            local_epochs=1,
            batch_size=24,
            learning_rate=5e-3,
            fedprox_mu=0.05,
            seed=12345,
        )
    )

    assert (
        report.raw_records_shared_during_federated_training
        is False
    )

    assert (
        report.total_training_records
        == 108
    )

    assert report.total_test_records == 36

    assert set(
        report.client_training_records
    ) == {
        "client-bank",
        "client-payroll",
        "client-academic",
    }

    assert {
        result.strategy
        for result in report.federated
    } == {
        "fedavg",
        "fedprox",
        "fedavg_pairwise_mask_simulation",
    }

    for result in report.federated:
        assert len(
            result.rounds
        ) == 1

        assert (
            result.total_communication_bytes
            > 0
        )

        assert (
            0.0
            <= result.final_evaluation.global_macro_f1
            <= 1.0
        )

        assert (
            0.0
            <= result.final_evaluation.global_micro_f1
            <= 1.0
        )

        assert (
            0.0
            <= result.final_evaluation.worst_client_macro_f1
            <= 1.0
        )

    output = (
        tmp_path
        / "federated-report.json"
    )

    write_experiment_report(
        path=output,
        report=report,
    )

    payload = json.loads(
        output.read_text(
            encoding="utf-8"
        )
    )

    serialized = output.read_text(
        encoding="utf-8"
    )

    assert (
        payload[
            "raw_records_shared_during_federated_training"
        ]
        is False
    )

    assert "Person" not in serialized
    assert "Family" not in serialized
    assert "tokens" not in serialized


def test_experiment_config_rejects_zero_rounds() -> None:
    with pytest.raises(
        ValueError,
        match="rounds",
    ):
        FederatedExperimentConfig(
            rounds=0
        )
