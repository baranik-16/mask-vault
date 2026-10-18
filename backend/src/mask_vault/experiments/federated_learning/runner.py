"""Multi-round federated evaluation for the contextual PII model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from mask_vault.experiments.federated_learning.aggregation import (
    clone_model_state,
    fedavg,
    masked_fedavg,
    model_state_bytes,
    round_communication_bytes,
)
from mask_vault.experiments.federated_learning.local_training import (
    LocalTrainingConfig,
    LocalTrainingStrategy,
    train_local_client,
)
from mask_vault.experiments.federated_learning.synthetic_corpus import (
    FederatedSyntheticCorpus,
    build_federated_synthetic_corpus,
)
from mask_vault.experiments.federated_learning.types import (
    ModelState,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoderConfig,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.tensor_data import (
    ContextualPiiTensorDataset,
    make_collate_fn,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.training import (
    evaluate_model,
    set_training_seed,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    PAD_CHARACTER,
    PAD_TOKEN,
    UNK_TOKEN,
    VocabularyArtifact,
    build_vocabulary,
)


@dataclass(frozen=True, slots=True)
class FederatedExperimentConfig:
    """Configuration for the contained FL comparison."""

    rounds: int = 5
    local_epochs: int = 1
    batch_size: int = 12
    learning_rate: float = 5e-3
    weight_decay: float = 0.0
    maximum_gradient_norm: float = 5.0
    fedprox_mu: float = 0.05
    seed: int = 20261018

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError(
                "rounds must be at least 1."
            )

        if self.local_epochs < 1:
            raise ValueError(
                "local_epochs must be at least 1."
            )

        if self.batch_size < 1:
            raise ValueError(
                "batch_size must be at least 1."
            )

        if self.learning_rate <= 0.0:
            raise ValueError(
                "learning_rate must be greater than zero."
            )

        if self.fedprox_mu <= 0.0:
            raise ValueError(
                "fedprox_mu must be greater than zero."
            )


@dataclass(frozen=True, slots=True)
class EvaluationSnapshot:
    """Global and per-client exact entity-level performance."""

    global_macro_f1: float
    global_micro_f1: float
    per_client_macro_f1: dict[str, float]
    worst_client_macro_f1: float


@dataclass(frozen=True, slots=True)
class FederatedRoundResult:
    """One completed federated communication round."""

    round_number: int
    training_loss_by_client: dict[str, float]
    evaluation: EvaluationSnapshot
    cumulative_communication_bytes: int


@dataclass(frozen=True, slots=True)
class FederatedStrategyResult:
    """Complete result for one federated strategy."""

    strategy: str
    rounds: tuple[
        FederatedRoundResult,
        ...,
    ]
    final_evaluation: EvaluationSnapshot
    total_communication_bytes: int


@dataclass(frozen=True, slots=True)
class LocalOnlyResult:
    """Independent client training with no aggregation."""

    per_client_macro_f1: dict[str, float]
    mean_client_macro_f1: float
    worst_client_macro_f1: float


@dataclass(frozen=True, slots=True)
class CentralizedResult:
    """Centralized pooled-data comparison baseline."""

    evaluation: EvaluationSnapshot


@dataclass(frozen=True, slots=True)
class FederatedExperimentReport:
    """Safe aggregate output of the contained FL experiment."""

    schema_version: str
    seed: int
    client_training_records: dict[str, int]
    total_training_records: int
    total_test_records: int
    model_state_bytes: int
    raw_records_shared_during_federated_training: bool
    secure_aggregation_mode: str
    communication_estimate_excludes_mask_key_exchange: bool
    local_only: LocalOnlyResult
    centralized: CentralizedResult
    federated: tuple[
        FederatedStrategyResult,
        ...,
    ]


def run_federated_experiment(
    *,
    config: FederatedExperimentConfig | None = None,
) -> FederatedExperimentReport:
    """Run local, centralized, FedAvg, FedProx and masked-FedAvg."""

    experiment_config = (
        config
        if config is not None
        else FederatedExperimentConfig()
    )

    corpus = (
        build_federated_synthetic_corpus(
            seed=experiment_config.seed
        )
    )

    vocabulary = build_vocabulary(
        corpus.training_records(),
        minimum_token_frequency=1,
    )

    initial_model = _build_model(
        vocabulary=vocabulary,
        seed=experiment_config.seed,
    )

    initial_state = clone_model_state(
        initial_model.state_dict()
    )

    local_only = _run_local_only(
        corpus=corpus,
        vocabulary=vocabulary,
        initial_state=initial_state,
        config=experiment_config,
    )

    centralized = _run_centralized(
        corpus=corpus,
        vocabulary=vocabulary,
        initial_state=initial_state,
        config=experiment_config,
    )

    fedavg_result = _run_federated_strategy(
        strategy_name="fedavg",
        training_strategy=(
            LocalTrainingStrategy.FEDAVG
        ),
        masked=False,
        corpus=corpus,
        vocabulary=vocabulary,
        initial_state=initial_state,
        config=experiment_config,
    )

    fedprox_result = _run_federated_strategy(
        strategy_name="fedprox",
        training_strategy=(
            LocalTrainingStrategy.FEDPROX
        ),
        masked=False,
        corpus=corpus,
        vocabulary=vocabulary,
        initial_state=initial_state,
        config=experiment_config,
    )

    masked_result = _run_federated_strategy(
        strategy_name=(
            "fedavg_pairwise_mask_simulation"
        ),
        training_strategy=(
            LocalTrainingStrategy.FEDAVG
        ),
        masked=True,
        corpus=corpus,
        vocabulary=vocabulary,
        initial_state=initial_state,
        config=experiment_config,
    )

    return FederatedExperimentReport(
        schema_version="1.0",
        seed=experiment_config.seed,
        client_training_records={
            client.client_id: len(
                client.train
            )
            for client in corpus.clients
        },
        total_training_records=len(
            corpus.training_records()
        ),
        total_test_records=len(
            corpus.test_records()
        ),
        model_state_bytes=(
            model_state_bytes(
                initial_state
            )
        ),
        raw_records_shared_during_federated_training=False,
        secure_aggregation_mode=(
            "pairwise_additive_mask_cancellation_simulation;"
            " not production SecAgg/SecAgg+"
        ),
        communication_estimate_excludes_mask_key_exchange=True,
        local_only=local_only,
        centralized=centralized,
        federated=(
            fedavg_result,
            fedprox_result,
            masked_result,
        ),
    )


def write_experiment_report(
    *,
    path: Path,
    report: FederatedExperimentReport,
) -> None:
    """Write aggregate experiment results without source records."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            asdict(
                report
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _run_local_only(
    *,
    corpus: FederatedSyntheticCorpus,
    vocabulary: VocabularyArtifact,
    initial_state: ModelState,
    config: FederatedExperimentConfig,
) -> LocalOnlyResult:
    per_client: dict[
        str,
        float,
    ] = {}

    total_local_epochs = (
        config.rounds
        * config.local_epochs
    )

    for index, client in enumerate(
        corpus.clients
    ):
        model = _build_model(
            vocabulary=vocabulary,
            seed=config.seed,
        )

        model.load_state_dict(
            initial_state
        )

        training_loader = _make_loader(
            records=list(
                client.train
            ),
            vocabulary=vocabulary,
            batch_size=config.batch_size,
            shuffle=True,
            seed=(
                config.seed
                + 1_000
                + index
            ),
        )

        result = train_local_client(
            client_id=client.client_id,
            sample_count=len(
                client.train
            ),
            global_model=model,
            batches=training_loader,
            device=torch.device(
                "cpu"
            ),
            config=LocalTrainingConfig(
                strategy=(
                    LocalTrainingStrategy.FEDAVG
                ),
                local_epochs=(
                    total_local_epochs
                ),
                learning_rate=(
                    config.learning_rate
                ),
                weight_decay=(
                    config.weight_decay
                ),
                maximum_gradient_norm=(
                    config.maximum_gradient_norm
                ),
                proximal_mu=0.0,
                seed=(
                    config.seed
                    + 2_000
                    + index
                ),
            ),
        )

        model.load_state_dict(
            result.update.state
        )

        metrics = evaluate_model(
            model=model,
            batches=_make_loader(
                records=list(
                    client.test
                ),
                vocabulary=vocabulary,
                batch_size=(
                    config.batch_size
                ),
                shuffle=False,
                seed=config.seed,
            ),
            device=torch.device(
                "cpu"
            ),
        )

        per_client[
            client.client_id
        ] = metrics.macro_f1

    values = list(
        per_client.values()
    )

    return LocalOnlyResult(
        per_client_macro_f1=per_client,
        mean_client_macro_f1=(
            sum(
                values
            )
            / len(
                values
            )
        ),
        worst_client_macro_f1=min(
            values
        ),
    )


def _run_centralized(
    *,
    corpus: FederatedSyntheticCorpus,
    vocabulary: VocabularyArtifact,
    initial_state: ModelState,
    config: FederatedExperimentConfig,
) -> CentralizedResult:
    model = _build_model(
        vocabulary=vocabulary,
        seed=config.seed,
    )

    model.load_state_dict(
        initial_state
    )

    loader = _make_loader(
        records=corpus.training_records(),
        vocabulary=vocabulary,
        batch_size=config.batch_size,
        shuffle=True,
        seed=(
            config.seed
            + 3_000
        ),
    )

    result = train_local_client(
        client_id="centralized",
        sample_count=len(
            corpus.training_records()
        ),
        global_model=model,
        batches=loader,
        device=torch.device(
            "cpu"
        ),
        config=LocalTrainingConfig(
            strategy=(
                LocalTrainingStrategy.FEDAVG
            ),
            local_epochs=(
                config.rounds
                * config.local_epochs
            ),
            learning_rate=(
                config.learning_rate
            ),
            weight_decay=(
                config.weight_decay
            ),
            maximum_gradient_norm=(
                config.maximum_gradient_norm
            ),
            proximal_mu=0.0,
            seed=(
                config.seed
                + 4_000
            ),
        ),
    )

    model.load_state_dict(
        result.update.state
    )

    return CentralizedResult(
        evaluation=_evaluate_across_clients(
            model=model,
            corpus=corpus,
            vocabulary=vocabulary,
            batch_size=config.batch_size,
        )
    )


def _run_federated_strategy(
    *,
    strategy_name: str,
    training_strategy: LocalTrainingStrategy,
    masked: bool,
    corpus: FederatedSyntheticCorpus,
    vocabulary: VocabularyArtifact,
    initial_state: ModelState,
    config: FederatedExperimentConfig,
) -> FederatedStrategyResult:
    model = _build_model(
        vocabulary=vocabulary,
        seed=config.seed,
    )

    model.load_state_dict(
        initial_state
    )

    round_results: list[
        FederatedRoundResult
    ] = []

    cumulative_communication = 0

    for round_number in range(
        1,
        config.rounds + 1,
    ):
        updates = []
        losses: dict[
            str,
            float,
        ] = {}

        for client_index, client in enumerate(
            corpus.clients
        ):
            loader = _make_loader(
                records=list(
                    client.train
                ),
                vocabulary=vocabulary,
                batch_size=(
                    config.batch_size
                ),
                shuffle=True,
                seed=(
                    config.seed
                    + round_number * 100
                    + client_index
                ),
            )

            proximal_mu = (
                config.fedprox_mu
                if (
                    training_strategy
                    is LocalTrainingStrategy.FEDPROX
                )
                else 0.0
            )

            local_result = train_local_client(
                client_id=client.client_id,
                sample_count=len(
                    client.train
                ),
                global_model=model,
                batches=loader,
                device=torch.device(
                    "cpu"
                ),
                config=LocalTrainingConfig(
                    strategy=(
                        training_strategy
                    ),
                    local_epochs=(
                        config.local_epochs
                    ),
                    learning_rate=(
                        config.learning_rate
                    ),
                    weight_decay=(
                        config.weight_decay
                    ),
                    maximum_gradient_norm=(
                        config.maximum_gradient_norm
                    ),
                    proximal_mu=(
                        proximal_mu
                    ),
                    seed=(
                        config.seed
                        + round_number * 1_000
                        + client_index
                    ),
                ),
            )

            updates.append(
                local_result.update
            )

            losses[
                client.client_id
            ] = (
                local_result.mean_training_loss
            )

        aggregated = (
            masked_fedavg(
                updates,
                seed=(
                    config.seed
                    + round_number
                ),
            )
            if masked
            else fedavg(
                updates
            )
        )

        model.load_state_dict(
            aggregated
        )

        cumulative_communication += (
            round_communication_bytes(
                global_state=(
                    model.state_dict()
                ),
                client_count=len(
                    corpus.clients
                ),
            )
        )

        evaluation = (
            _evaluate_across_clients(
                model=model,
                corpus=corpus,
                vocabulary=vocabulary,
                batch_size=(
                    config.batch_size
                ),
            )
        )

        round_results.append(
            FederatedRoundResult(
                round_number=round_number,
                training_loss_by_client=losses,
                evaluation=evaluation,
                cumulative_communication_bytes=(
                    cumulative_communication
                ),
            )
        )

    final_evaluation = (
        round_results[
            -1
        ].evaluation
    )

    return FederatedStrategyResult(
        strategy=strategy_name,
        rounds=tuple(
            round_results
        ),
        final_evaluation=(
            final_evaluation
        ),
        total_communication_bytes=(
            cumulative_communication
        ),
    )


def _evaluate_across_clients(
    *,
    model: ContextualPiiModel,
    corpus: FederatedSyntheticCorpus,
    vocabulary: VocabularyArtifact,
    batch_size: int,
) -> EvaluationSnapshot:
    device = torch.device(
        "cpu"
    )

    global_metrics = evaluate_model(
        model=model,
        batches=_make_loader(
            records=(
                corpus.test_records()
            ),
            vocabulary=vocabulary,
            batch_size=batch_size,
            shuffle=False,
            seed=0,
        ),
        device=device,
    )

    per_client: dict[
        str,
        float,
    ] = {}

    for client in corpus.clients:
        metrics = evaluate_model(
            model=model,
            batches=_make_loader(
                records=list(
                    client.test
                ),
                vocabulary=vocabulary,
                batch_size=batch_size,
                shuffle=False,
                seed=0,
            ),
            device=device,
        )

        per_client[
            client.client_id
        ] = metrics.macro_f1

    return EvaluationSnapshot(
        global_macro_f1=(
            global_metrics.macro_f1
        ),
        global_micro_f1=(
            global_metrics.micro.f1
        ),
        per_client_macro_f1=(
            per_client
        ),
        worst_client_macro_f1=min(
            per_client.values()
        ),
    )


def _build_model(
    *,
    vocabulary: VocabularyArtifact,
    seed: int,
) -> ContextualPiiModel:
    set_training_seed(
        seed
    )

    return ContextualPiiModel(
        ContextualPiiEncoderConfig(
            token_vocabulary_size=len(
                vocabulary.token_to_id
            ),
            character_vocabulary_size=len(
                vocabulary.character_to_id
            ),
            token_padding_id=(
                vocabulary.token_to_id[
                    PAD_TOKEN
                ]
            ),
            token_unknown_id=(
                vocabulary.token_to_id[
                    UNK_TOKEN
                ]
            ),
            character_padding_id=(
                vocabulary.character_to_id[
                    PAD_CHARACTER
                ]
            ),
            word_embedding_dim=32,
            character_embedding_dim=8,
            character_channels=16,
            character_kernel_size=3,
            lstm_hidden_size=32,
            dropout=0.10,
            word_dropout=0.05,
        )
    )


def _make_loader(
    *,
    records: list[
        ContextualPiiSequence
    ],
    vocabulary: VocabularyArtifact,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> Any:
    dataset = (
        ContextualPiiTensorDataset(
            records,
            vocabulary,
            max_characters_per_token=32,
        )
    )

    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=(
            make_collate_fn(
                vocabulary
            )
        ),
        num_workers=0,
        generator=(
            generator
            if shuffle
            else None
        ),
    )
