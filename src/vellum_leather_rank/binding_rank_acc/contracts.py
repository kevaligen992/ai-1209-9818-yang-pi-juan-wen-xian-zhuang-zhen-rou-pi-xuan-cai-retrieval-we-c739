"""Contracts for learning-to-rank micro-batch weight accumulation and fencing."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


class BindingRankAccError(ValueError):
    """Raised when ranker hyperparameters or gradient packets are invalid."""


class StaleRankerVersionError(RuntimeError):
    """Raised when a micro-batch gradient targets an outdated ranker version or generation."""


@dataclass(frozen=True)
class RankerConfig:
    """Hyperparameters governing learning rate decay, L2 norm cap, and regularization."""

    base_lr: float = 0.08
    epoch_decay: float = 0.92
    max_l2_norm: float = 1.5
    l2_weight_decay: float = 0.001
    grad_quant_scale: int = 1_000_000_000


@dataclass(frozen=True)
class RankerState:
    """Immutable snapshot of the active tannage ranking model parameters."""

    ranker_version: int
    generation: int
    epoch: int
    weights: tuple[float, float, float, float]
    bias: float

    def to_dict(self) -> dict[str, object]:
        return {
            "ranker_version": self.ranker_version,
            "generation": self.generation,
            "epoch": self.epoch,
            "weights": list(self.weights),
            "bias": self.bias,
        }


@dataclass(frozen=True)
class MicroGradPacket:
    """Exact quantized gradient contribution from one micro-batch or depot shard."""

    packet_id: str
    ranker_version: int
    generation: int
    active_count: int
    grad_sums: tuple[Fraction, Fraction, Fraction, Fraction]
    bias_grad_sum: Fraction
    loss_sum: Fraction

    def to_dict(self) -> dict[str, object]:
        return {
            "packet_id": self.packet_id,
            "ranker_version": self.ranker_version,
            "generation": self.generation,
            "active_count": self.active_count,
            "grad_sums": [float(v) for v in self.grad_sums],
            "bias_grad_sum": float(self.bias_grad_sum),
            "loss_sum": float(self.loss_sum),
        }


@dataclass(frozen=True)
class RankerUpdateReceipt:
    """Audit receipt returned after applying accumulated micro-batch gradients."""

    previous_version: int
    new_version: int
    generation: int
    epoch: int
    effective_lr: float
    active_samples: int
    raw_l2_norm: float
    clipped_l2_norm: float
    was_clipped: bool
    mean_loss: float
    updated_state: RankerState

    def to_dict(self) -> dict[str, object]:
        return {
            "previous_version": self.previous_version,
            "new_version": self.new_version,
            "generation": self.generation,
            "epoch": self.epoch,
            "effective_lr": self.effective_lr,
            "active_samples": self.active_samples,
            "raw_l2_norm": self.raw_l2_norm,
            "clipped_l2_norm": self.clipped_l2_norm,
            "was_clipped": self.was_clipped,
            "mean_loss": self.mean_loss,
            "state": self.updated_state.to_dict(),
        }
