"""Linear-chain CRF decoder for contextual PII BIO tagging."""

from __future__ import annotations

import torch
from torch import nn

from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    MODEL_LABELS,
)

_CONSTRAINT_PENALTY = -10000.0


def _entity_suffix(
    label: str,
) -> str | None:
    if label.startswith(("B-", "I-")):
        return label[2:]

    return None


def _build_start_constraint() -> torch.Tensor:
    """Return which labels may legally begin a BIO sequence."""

    return torch.tensor(
        [
            not label.value.startswith("I-")
            for label in MODEL_LABELS
        ],
        dtype=torch.bool,
    )


def _build_transition_constraint() -> torch.Tensor:
    """Return legal previous-label to next-label BIO transitions."""

    label_count = len(
        MODEL_LABELS,
    )

    allowed = torch.zeros(
        (
            label_count,
            label_count,
        ),
        dtype=torch.bool,
    )

    for previous_id, previous in enumerate(
        MODEL_LABELS,
    ):
        for next_id, next_label in enumerate(
            MODEL_LABELS,
        ):
            next_value = next_label.value

            if next_value == "O" or next_value.startswith("B-"):
                allowed[
                    previous_id,
                    next_id,
                ] = True
                continue

            if not next_value.startswith("I-"):
                continue

            previous_suffix = _entity_suffix(
                previous.value,
            )

            next_suffix = _entity_suffix(
                next_value,
            )

            allowed[
                previous_id,
                next_id,
            ] = (
                previous_suffix is not None
                and previous_suffix == next_suffix
                and previous.value.startswith(
                    ("B-", "I-")
                )
            )

    return allowed


class LinearChainCrf(nn.Module):
    """Trainable BIO-constrained linear-chain CRF."""

    start_constraint: torch.Tensor
    transition_constraint: torch.Tensor

    def __init__(
        self,
        *,
        label_count: int = len(
            MODEL_LABELS,
        ),
    ) -> None:
        super().__init__()

        if label_count != len(
            MODEL_LABELS,
        ):
            raise ValueError(
                "CRF label count must match the frozen "
                "V1 contextual PII label space.",
            )

        self.label_count = label_count

        self.start_transitions = nn.Parameter(
            torch.empty(
                label_count,
            )
        )

        self.transitions = nn.Parameter(
            torch.empty(
                (
                    label_count,
                    label_count,
                )
            )
        )

        self.end_transitions = nn.Parameter(
            torch.empty(
                label_count,
            )
        )

        self.register_buffer(
            "start_constraint",
            _build_start_constraint(),
        )

        self.register_buffer(
            "transition_constraint",
            _build_transition_constraint(),
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize trainable transition scores."""

        nn.init.uniform_(
            self.start_transitions,
            -0.1,
            0.1,
        )

        nn.init.uniform_(
            self.transitions,
            -0.1,
            0.1,
        )

        nn.init.uniform_(
            self.end_transitions,
            -0.1,
            0.1,
        )

    def negative_log_likelihood(
        self,
        *,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return mean negative conditional log-likelihood."""

        self._validate_inputs(
            emissions=emissions,
            tags=tags,
            mask=mask,
        )

        self._validate_gold_bio(
            tags=tags,
            mask=mask,
        )

        numerator = self._gold_score(
            emissions=emissions,
            tags=tags,
            mask=mask,
        )

        denominator = self._log_partition(
            emissions=emissions,
            mask=mask,
        )

        loss: torch.Tensor = (
            denominator - numerator
        ).mean()

        return loss

    def decode(
        self,
        *,
        emissions: torch.Tensor,
        mask: torch.Tensor,
    ) -> list[list[int]]:
        """Decode highest-scoring valid BIO paths with Viterbi."""

        self._validate_inputs(
            emissions=emissions,
            tags=None,
            mask=mask,
        )

        constrained_start: torch.Tensor = (
            self.start_transitions.masked_fill(
                ~self.start_constraint,
                _CONSTRAINT_PENALTY,
            )
        )

        constrained_transitions: torch.Tensor = (
            self.transitions.masked_fill(
                ~self.transition_constraint,
                _CONSTRAINT_PENALTY,
            )
        )

        score: torch.Tensor = (
            constrained_start.unsqueeze(
                0,
            )
            + emissions[
                :,
                0,
            ]
        )

        history: list[
            torch.Tensor
        ] = []

        for position in range(
            1,
            emissions.shape[1],
        ):
            candidate_score: torch.Tensor = (
                score.unsqueeze(
                    2,
                )
                + constrained_transitions.unsqueeze(
                    0,
                )
            )

            best_score, best_previous = (
                candidate_score.max(
                    dim=1,
                )
            )

            best_score = (
                best_score
                + emissions[
                    :,
                    position,
                ]
            )

            active = mask[
                :,
                position,
            ].unsqueeze(
                1,
            )

            updated_score: torch.Tensor = torch.where(
                active,
                best_score,
                score,
            )

            score = updated_score

            history.append(
                best_previous,
            )

        score = (
            score
            + self.end_transitions.unsqueeze(
                0,
            )
        )

        best_final = score.argmax(
            dim=1,
        )

        lengths = mask.sum(
            dim=1,
        ).to(
            dtype=torch.long,
        )

        output: list[
            list[int]
        ] = []

        for batch_index in range(
            emissions.shape[0],
        ):
            sequence_length = int(
                lengths[
                    batch_index
                ].item()
            )

            current = int(
                best_final[
                    batch_index
                ].item()
            )

            path = [
                current,
            ]

            for position in range(
                sequence_length - 1,
                0,
                -1,
            ):
                previous = history[
                    position - 1
                ][
                    batch_index,
                    current,
                ]

                current = int(
                    previous.item()
                )

                path.append(
                    current,
                )

            path.reverse()

            output.append(
                path,
            )

        return output

    def _gold_score(
        self,
        *,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = emissions.shape[
            0
        ]

        batch_indices = torch.arange(
            batch_size,
            device=emissions.device,
        )

        first_tags = tags[
            :,
            0,
        ]

        score: torch.Tensor = (
            self.start_transitions[
                first_tags
            ]
            + emissions[
                batch_indices,
                0,
                first_tags,
            ]
        )

        for position in range(
            1,
            emissions.shape[1],
        ):
            active = mask[
                :,
                position,
            ]

            previous_tags = tags[
                :,
                position - 1,
            ]

            current_tags = tags[
                :,
                position,
            ]

            transition_score = self.transitions[
                previous_tags,
                current_tags,
            ]

            emission_score = emissions[
                batch_indices,
                position,
                current_tags,
            ]

            score = score + (
                transition_score
                + emission_score
            ) * active

        lengths = mask.sum(
            dim=1,
        ).to(
            dtype=torch.long,
        )

        last_positions = (
            lengths - 1
        ).unsqueeze(
            1,
        )

        last_tags = tags.gather(
            1,
            last_positions,
        ).squeeze(
            1,
        )

        result: torch.Tensor = (
            score
            + self.end_transitions[
                last_tags
            ]
        )

        return result

    def _log_partition(
        self,
        *,
        emissions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        constrained_start: torch.Tensor = (
            self.start_transitions.masked_fill(
                ~self.start_constraint,
                _CONSTRAINT_PENALTY,
            )
        )

        constrained_transitions: torch.Tensor = (
            self.transitions.masked_fill(
                ~self.transition_constraint,
                _CONSTRAINT_PENALTY,
            )
        )

        alpha: torch.Tensor = (
            constrained_start.unsqueeze(
                0,
            )
            + emissions[
                :,
                0,
            ]
        )

        for position in range(
            1,
            emissions.shape[1],
        ):
            scores: torch.Tensor = (
                alpha.unsqueeze(
                    2,
                )
                + constrained_transitions.unsqueeze(
                    0,
                )
                + emissions[
                    :,
                    position,
                ].unsqueeze(
                    1,
                )
            )

            next_alpha: torch.Tensor = torch.logsumexp(
                scores,
                dim=1,
            )

            active = mask[
                :,
                position,
            ].unsqueeze(
                1,
            )

            updated_alpha: torch.Tensor = torch.where(
                active,
                next_alpha,
                alpha,
            )

            alpha = updated_alpha

        partition: torch.Tensor = torch.logsumexp(
            alpha
            + self.end_transitions.unsqueeze(
                0,
            ),
            dim=1,
        )

        return partition

    def _validate_gold_bio(
        self,
        *,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        first_tags = tags[
            :,
            0,
        ]

        valid_starts = self.start_constraint[
            first_tags
        ]

        if not bool(
            torch.all(
                valid_starts,
            ).item()
        ):
            raise ValueError(
                "Gold BIO sequence contains an "
                "invalid starting label.",
            )

        for position in range(
            1,
            tags.shape[1],
        ):
            active = mask[
                :,
                position,
            ]

            if not bool(
                torch.any(
                    active,
                ).item()
            ):
                continue

            previous_tags = tags[
                :,
                position - 1,
            ]

            current_tags = tags[
                :,
                position,
            ]

            allowed = self.transition_constraint[
                previous_tags,
                current_tags,
            ]

            invalid = (
                active
                & ~allowed
            )

            if bool(
                torch.any(
                    invalid,
                ).item()
            ):
                raise ValueError(
                    "Gold BIO sequence contains an "
                    "invalid label transition.",
                )

    def _validate_inputs(
        self,
        *,
        emissions: torch.Tensor,
        tags: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> None:
        if emissions.ndim != 3:
            raise ValueError(
                "emissions must have shape "
                "[batch, sequence, labels].",
            )

        if emissions.shape[
            2
        ] != self.label_count:
            raise ValueError(
                "Emission label dimension does not "
                "match the CRF label space.",
            )

        if mask.shape != emissions.shape[
            :2
        ]:
            raise ValueError(
                "Mask shape must match emission "
                "batch and sequence dimensions.",
            )

        if mask.dtype != torch.bool:
            raise ValueError(
                "CRF mask must use boolean dtype.",
            )

        if emissions.shape[
            1
        ] < 1:
            raise ValueError(
                "CRF sequences must contain "
                "at least one position.",
            )

        if not bool(
            torch.all(
                mask[
                    :,
                    0,
                ],
            ).item()
        ):
            raise ValueError(
                "Every CRF sequence must contain "
                "at least one real token.",
            )

        if mask.shape[
            1
        ] > 1:
            invalid_mask = (
                mask[
                    :,
                    1:,
                ]
                & ~mask[
                    :,
                    :-1,
                ]
            )

            if bool(
                torch.any(
                    invalid_mask,
                ).item()
            ):
                raise ValueError(
                    "CRF mask must be contiguous "
                    "from the first token.",
                )

        if tags is None:
            return

        if tags.shape != mask.shape:
            raise ValueError(
                "Gold tag shape must match mask shape.",
            )

        invalid_low = torch.any(
            tags < 0,
        )

        invalid_high = torch.any(
            tags >= self.label_count,
        )

        if bool(
            invalid_low.item()
        ) or bool(
            invalid_high.item()
        ):
            raise ValueError(
                "Gold tag identifier is outside "
                "the CRF label space.",
            )