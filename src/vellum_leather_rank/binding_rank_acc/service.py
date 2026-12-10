"""Learning-to-rank micro-batch weight accumulator with norm cap and version fencing."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from ..tannage_feat_norm.contracts import NormalizedHideFeature
from .contracts import (
    BindingRankAccError,
    MicroGradPacket,
    RankerConfig,
    RankerState,
    RankerUpdateReceipt,
    StaleRankerVersionError,
)

DEFAULT_INIT_WEIGHTS = (0.35, 0.25, 0.20, 0.20)
AFFINITY_BIAS_COEFF = 0.6


def _q(val: float, scale: int) -> Fraction:
    if not math.isfinite(val):
        raise BindingRankAccError(f"Non-finite gradient quantity: {val}")
    return Fraction(round(val * scale), scale)


class BindingRankAccService:
    """Accumulates micro-batch ranking gradients with exact invariance and fencing."""

    def __init__(
        self, config: RankerConfig | None = None, initial_state: RankerState | None = None
    ) -> None:
        self._config = config or RankerConfig()
        if self._config.base_lr <= 0.0 or not math.isfinite(self._config.base_lr):
            raise BindingRankAccError("base_lr must be finite and positive")
        if not (0.0 < self._config.epoch_decay <= 1.0):
            raise BindingRankAccError("epoch_decay must be in (0, 1]")
        if self._config.max_l2_norm <= 0.0 or not math.isfinite(self._config.max_l2_norm):
            raise BindingRankAccError("max_l2_norm must be finite and positive")
        if self._config.l2_weight_decay < 0.0 or self._config.grad_quant_scale <= 0:
            raise BindingRankAccError("Invalid regularization or quantization scale")
        self._state = initial_state or RankerState(1, 1, 0, DEFAULT_INIT_WEIGHTS, 0.0)
        self._pending: list[MicroGradPacket] = []

    @property
    def state(self) -> RankerState:
        return self._state

    @property
    def config(self) -> RankerConfig:
        return self._config

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def effective_learning_rate(self, epoch: int | None = None) -> float:
        """Compute exponential epoch-decayed learning rate."""
        ep = self._state.epoch if epoch is None else epoch
        if ep < 0:
            raise BindingRankAccError("epoch cannot be negative")
        return self._config.base_lr * (self._config.epoch_decay ** ep)

    def sync_from_checkpoint(
        self, ranker_version: int, generation: int, epoch: int,
        weights: Sequence[float], bias: float,
    ) -> RankerState:
        """Reset live state from a restored checkpoint and drop stale pending buffers."""
        if len(weights) != 4 or ranker_version <= 0 or generation <= 0 or epoch < 0:
            raise BindingRankAccError("Invalid checkpoint state arguments")
        self._state = RankerState(
            ranker_version, generation, epoch,
            (float(weights[0]), float(weights[1]), float(weights[2]), float(weights[3])),
            float(bias),
        )
        self._pending.clear()
        return self._state

    def _assert_fresh_packet(self, pkt: MicroGradPacket) -> None:
        if pkt.ranker_version != self._state.ranker_version or pkt.generation != self._state.generation:
            raise StaleRankerVersionError(
                f"Rejected stale packet {pkt.packet_id}: "
                f"packet=(v{pkt.ranker_version}/g{pkt.generation}) != "
                f"active=(v{self._state.ranker_version}/g{self._state.generation})"
            )

    def compute_micro_grad(
        self, packet_id: str, features: Iterable[NormalizedHideFeature],
        state_override: RankerState | None = None,
    ) -> MicroGradPacket:
        """Compute exact quantized squared-error ranking gradients for one micro-slice."""
        if not packet_id.strip():
            raise BindingRankAccError("packet_id must be non-empty")
        ref = state_override or self._state
        scale = self._config.grad_quant_scale
        grad_acc = [Fraction(0, 1)] * 4
        bias_acc = loss_acc = Fraction(0, 1)
        active_count = 0
        w = ref.weights

        for feat in features:
            if not feat.active:
                continue
            z = feat.z_vector()
            pred = (
                w[0] * z[0] + w[1] * z[1] + w[2] * z[2] + w[3] * z[3]
                + ref.bias + AFFINITY_BIAS_COEFF * feat.target_affinity
            )
            err_q = _q(pred - feat.relevance_label, scale)
            loss_acc += err_q * err_q
            bias_acc += err_q
            for idx in range(4):
                grad_acc[idx] += err_q * _q(z[idx], scale)
            active_count += 1

        return MicroGradPacket(
            packet_id, ref.ranker_version, ref.generation, active_count,
            (grad_acc[0], grad_acc[1], grad_acc[2], grad_acc[3]), bias_acc, loss_acc,
        )

    def stage_packet(self, packet: MicroGradPacket) -> None:
        """Validate version & generation fencing before staging a micro-grad packet."""
        self._assert_fresh_packet(packet)
        self._pending.append(packet)

    def apply_staged(self, advance_epoch: bool = True) -> RankerUpdateReceipt:
        """Apply all staged micro-batch packets with L2 norm clipping and decay."""
        if not self._pending:
            raise BindingRankAccError("No staged gradient packets to apply")
        packets = tuple(self._pending)
        self._pending.clear()
        return self.apply_packets(packets, advance_epoch=advance_epoch)

    def apply_packets(
        self, packets: Iterable[MicroGradPacket], advance_epoch: bool = True,
    ) -> RankerUpdateReceipt:
        """Fence, merge, normalize, L2-clip, and commit micro-batch gradients."""
        packet_list = list(packets)
        if not packet_list:
            raise BindingRankAccError("At least one gradient packet is required")
        total_samples = 0
        g_sum = [Fraction(0, 1)] * 4
        b_sum = loss_sum = Fraction(0, 1)
        for pkt in packet_list:
            self._assert_fresh_packet(pkt)
            total_samples += pkt.active_count
            for idx in range(4):
                g_sum[idx] += pkt.grad_sums[idx]
            b_sum += pkt.bias_grad_sum
            loss_sum += pkt.loss_sum

        prev_ver = self._state.ranker_version
        eff_lr = self.effective_learning_rate(self._state.epoch)
        next_epoch = self._state.epoch + (1 if advance_epoch else 0)
        if total_samples == 0:
            next_state = RankerState(
                prev_ver + 1, self._state.generation, next_epoch,
                self._state.weights, self._state.bias,
            )
            self._state = next_state
            return RankerUpdateReceipt(
                prev_ver, next_state.ranker_version, next_state.generation, next_epoch,
                eff_lr, 0, 0.0, 0.0, False, 0.0, next_state,
            )

        denom = Fraction(total_samples, 1)
        scale = self._config.grad_quant_scale
        wd_q = _q(self._config.l2_weight_decay, scale)
        mean_g = [float((g_sum[i] / denom) + wd_q * _q(self._state.weights[i], scale)) for i in range(4)]
        mean_b = float(b_sum / denom)
        raw_l2 = math.sqrt(sum(g * g for g in mean_g) + mean_b * mean_b)
        max_norm = self._config.max_l2_norm
        was_clipped = raw_l2 > max_norm and raw_l2 > 0.0
        clip = (max_norm / raw_l2) if was_clipped else 1.0
        clipped_l2 = max_norm if was_clipped else raw_l2

        new_w = tuple(self._state.weights[i] - eff_lr * mean_g[i] * clip for i in range(4))
        next_state = RankerState(
            prev_ver + 1, self._state.generation, next_epoch,
            (new_w[0], new_w[1], new_w[2], new_w[3]),
            self._state.bias - eff_lr * mean_b * clip,
        )
        self._state = next_state
        return RankerUpdateReceipt(
            prev_ver, next_state.ranker_version, next_state.generation, next_epoch, eff_lr,
            total_samples, raw_l2, clipped_l2, was_clipped, float(loss_sum / denom), next_state,
        )
