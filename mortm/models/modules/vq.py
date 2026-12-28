from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from vector_quantize_pytorch import GroupedResidualVQ

if TYPE_CHECKING:
    from .config import MidiVisionVQSpec

__all__ = [
    "OnsetVelocityQuantizer",
    "ResidualQuantizerModule",
    "GroupedResidualQuantizer",
    "FactorizedVQStage",
    "FactorizedResidualVQ",
    "EuclideanVQStage",
    "EuclideanResidualVQ",
    "build_midivision_quantizer",
]


@dataclass(frozen=True)
class OnsetVelocityQuantizer:
    """Immutable value object discretizing onset velocities into `num_bins` levels.

    Piano-roll onset channels (`0::2` along `dim=-3`) store `0.0` for silence and
    `0.5 + 0.5 * (vel / 127.0)` in `(0.5, 1.0]` for active onsets. Discretizing active
    onsets before encoding eliminates imperceptible sub-step velocity jitter that
    otherwise turns deep RVQ residuals into unlearnable noise.
    """

    num_bins: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.num_bins, bool) or not isinstance(self.num_bins, int):
            raise ValueError(f"num_bins must be an int (0 or >= 2), got {self.num_bins!r}.")
        if self.num_bins != 0 and self.num_bins < 2:
            raise ValueError(f"num_bins must be 0 or >= 2, got {self.num_bins}.")

    def apply(self, x: Tensor) -> Tensor:
        if self.num_bins == 0:
            return x
        if x.dim() < 3 or x.size(-3) < 2 or x.size(-3) % 2 != 0:
            raise ValueError(
                f"OnsetVelocityQuantizer expects tensor with even channel count at dim=-3, got shape {tuple(x.shape)}."
            )
        onset = x[..., 0::2, :, :]
        is_onset = onset >= 0.5
        v_norm = ((onset - 0.5) * 2.0).clamp(0.0, 1.0)
        bins_f = float(self.num_bins)
        bin_idx = torch.clamp((v_norm * bins_f).floor(), 0.0, float(self.num_bins - 1))
        # Use bin centers so quantization is unbiased and strictly idempotent (q(q(x)) == q(x)).
        v_q = (bin_idx + 0.5) / bins_f
        onset_q = torch.where(is_onset, 0.5 + 0.5 * v_q, torch.zeros_like(onset)).to(dtype=x.dtype)
        out = x.clone()
        out[..., 0::2, :, :] = onset_q
        return out


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}.")
    return value


def _is_distributed_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _resolve_active_layers(
    num_active_layers: Optional[int],
    *,
    max_layers: int,
    available_layers: Optional[int] = None,
) -> int:
    """Validate and resolve the number of active RVQ layers to decode or quantize."""
    upper = max_layers if available_layers is None else min(max_layers, available_layers)
    if num_active_layers is None:
        if available_layers is not None and not (1 <= available_layers <= max_layers):
            raise ValueError(
                f"Expected index layer count in [1, {max_layers}], got {available_layers}."
            )
        return upper
    if isinstance(num_active_layers, bool) or not isinstance(num_active_layers, int):
        raise ValueError(
            f"num_active_layers must be an int or None, got {num_active_layers!r}."
        )
    if not (1 <= num_active_layers <= upper):
        raise ValueError(
            f"num_active_layers must be in [1, {upper}], got {num_active_layers}."
        )
    return num_active_layers


class ResidualQuantizerModule(nn.Module, ABC):
    """Abstract contract shared by MidiVision residual vector quantizers."""

    @property
    @abstractmethod
    def num_quantizers(self) -> int:
        """Total number of residual quantization layers."""

    @abstractmethod
    def forward(
        self,
        z: Tensor,
        num_active_layers: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Quantize ``z`` ([B, D] or [B, S, D]) -> ``(x_q, indices, commit_loss)``."""

    @abstractmethod
    def decode_from_indices(
        self,
        indices: Tensor,
        num_active_layers: Optional[int] = None,
    ) -> Tensor:
        """Reconstruct ``[N, D]`` latents from ``[G, N, L_in]`` codebook indices."""

    def get_output_from_indices(self, indices: Tensor) -> Tensor:
        return self.decode_from_indices(indices, num_active_layers=None)


class GroupedResidualQuantizer(GroupedResidualVQ, ResidualQuantizerModule):
    """
    GroupedResidualVQ adapter implementing ``ResidualQuantizerModule``.

    Inherits ``GroupedResidualVQ`` directly (without a wrapper submodule) so
    ``state_dict()`` keys (``rvqs.*``) stay bit-for-bit identical to legacy
    M1..M4 checkpoints.
    """

    @property
    def num_quantizers(self) -> int:
        return int(self.rvqs[0].num_quantizers)

    def decode_from_indices(
        self,
        indices: Tensor,
        num_active_layers: Optional[int] = None,
    ) -> Tensor:
        if num_active_layers is None and indices.size(-1) == len(self.rvqs[0].layers):
            return GroupedResidualVQ.get_output_from_indices(self, indices)

        if indices.dim() != 3:
            raise ValueError(
                f"decode_from_indices expects 3D indices [G, N, L_in], got {tuple(indices.shape)}."
            )
        if indices.size(0) != len(self.rvqs):
            raise ValueError(
                f"Expected group dimension {len(self.rvqs)}, got {indices.size(0)}."
            )

        n_use = _resolve_active_layers(
            num_active_layers,
            max_layers=self.num_quantizers,
            available_layers=int(indices.size(-1)),
        )

        group_outputs = []
        for rvq_g, idx_g in zip(self.rvqs, indices.unbind(dim=0)):
            summed = rvq_g.layers[0].get_output_from_indices(idx_g[..., 0])
            for layer_idx in range(1, n_use):
                summed = summed + rvq_g.layers[layer_idx].get_output_from_indices(
                    idx_g[..., layer_idx]
                )
            group_outputs.append(rvq_g.project_out(summed))

        return torch.cat(group_outputs, dim=-1)

    def get_output_from_indices(self, indices: Tensor) -> Tensor:
        return self.decode_from_indices(indices, num_active_layers=None)

    def forward(
        self,
        z: Tensor,
        num_active_layers: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if num_active_layers is None:
            return GroupedResidualVQ.forward(self, z)

        n_use = _resolve_active_layers(
            num_active_layers,
            max_layers=self.num_quantizers,
        )
        _, indices, commit_loss = GroupedResidualVQ.forward(self, z)
        flat_idx = indices.reshape(indices.size(0), -1, indices.size(-1))
        x_q = self.decode_from_indices(flat_idx, num_active_layers=n_use).reshape_as(z)
        return x_q, indices, commit_loss


class FactorizedVQStage(nn.Module):
    """
    Single DAC-style factorized VQ stage with per-stage weight-normalized
    in/out projections, L2-normalized cosine lookup, fp32 EMA updates,
    first-batch k-means init, and dead-code revival.
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        codebook_dim: int,
        decay: float = 0.999,
        eps: float = 1e-5,
        threshold_ema_dead_code: float = 0.05,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        sync_codebook: bool = False,
    ) -> None:
        super().__init__()
        self.dim = _validate_positive_int(dim, "dim")
        self.codebook_size = _validate_positive_int(codebook_size, "codebook_size")
        self.codebook_dim = _validate_positive_int(codebook_dim, "codebook_dim")
        if not (0.0 <= decay <= 1.0):
            raise ValueError(f"decay must be in [0, 1], got {decay!r}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}.")
        if threshold_ema_dead_code < 0.0:
            raise ValueError(
                f"threshold_ema_dead_code must be >= 0, got {threshold_ema_dead_code!r}."
            )
        if isinstance(kmeans_iters, bool) or not isinstance(kmeans_iters, int) or kmeans_iters < 0:
            raise ValueError(f"kmeans_iters must be a non-negative int, got {kmeans_iters!r}.")

        self.decay = float(decay)
        self.eps = float(eps)
        self.threshold_ema_dead_code = float(threshold_ema_dead_code)
        self.kmeans_init = bool(kmeans_init)
        self.kmeans_iters = int(kmeans_iters)
        self.sync_codebook = bool(sync_codebook)

        self.in_proj = nn.utils.parametrizations.weight_norm(
            nn.Linear(self.dim, self.codebook_dim, bias=True)
        )
        self.out_proj = nn.utils.parametrizations.weight_norm(
            nn.Linear(self.codebook_dim, self.dim, bias=True)
        )

        init_embed = (
            torch.zeros(self.codebook_size, self.codebook_dim, dtype=torch.float32)
            if self.kmeans_init
            else torch.randn(self.codebook_size, self.codebook_dim, dtype=torch.float32)
            * (self.codebook_dim ** -0.5)
        )
        self.register_buffer("initted", torch.tensor(not self.kmeans_init, dtype=torch.bool))
        self.register_buffer("cluster_size", torch.ones(self.codebook_size, dtype=torch.float32))
        self.register_buffer("embed_avg", init_embed.clone())
        self.register_buffer("embed", init_embed.clone())

    def _should_sync(self) -> bool:
        return self.sync_codebook and _is_distributed_ready()

    @torch.no_grad()
    def _sample_rows(self, samples: Tensor, count: int) -> Tensor:
        num_samples = int(samples.size(0))
        if num_samples == 0:
            return torch.zeros(count, self.codebook_dim, device=samples.device, dtype=samples.dtype)
        if num_samples >= count:
            idx = torch.randperm(num_samples, device=samples.device)[:count]
        else:
            idx = torch.randint(0, num_samples, (count,), device=samples.device)
        return samples[idx].clone()

    @torch.no_grad()
    def _init_kmeans_(self, flat_ze: Tensor) -> None:
        num_samples = int(flat_ze.size(0))
        if num_samples == 0:
            return

        sync = self._should_sync()
        centroids = self._sample_rows(flat_ze, self.codebook_size)
        if sync:
            dist.broadcast(centroids, src=0)

        samples_norm = F.normalize(flat_ze, dim=-1, eps=self.eps)
        cluster_counts = torch.ones(
            self.codebook_size, device=flat_ze.device, dtype=flat_ze.dtype
        )

        for _ in range(self.kmeans_iters):
            centroids_norm = F.normalize(centroids, dim=-1, eps=self.eps)
            assign = torch.argmax(samples_norm @ centroids_norm.t(), dim=-1)

            counts = torch.bincount(assign, minlength=self.codebook_size).to(dtype=flat_ze.dtype)
            sums = torch.zeros_like(centroids)
            sums.index_add_(0, assign, flat_ze)

            if sync:
                dist.all_reduce(counts)
                dist.all_reduce(sums)

            non_empty = counts > 0
            centroids = torch.where(
                non_empty.unsqueeze(-1),
                sums / counts.clamp_min(1.0).unsqueeze(-1),
                centroids,
            )

            empty = ~non_empty
            if empty.any():
                repl = self._sample_rows(flat_ze, int(empty.sum().item()))
                if sync:
                    dist.broadcast(repl, src=0)
                centroids[empty] = repl

            cluster_counts = counts

        safe_counts = cluster_counts.clamp_min(max(self.threshold_ema_dead_code, 1e-3))
        self.embed.copy_(centroids)
        self.embed_avg.copy_(centroids * safe_counts.unsqueeze(-1))
        self.cluster_size.copy_(safe_counts)
        self.initted.fill_(True)
        self._init_reservoir.clear()
        self._init_reservoir_count = 0

    @torch.no_grad()
    def _try_reservoir_init_(self, active_ze: Tensor, allow_init: bool) -> bool:
        if bool(self.initted.item()):
            return True
        if not allow_init or active_ze.size(0) == 0:
            return False
        self._init_reservoir.append(active_ze.detach().float())
        self._init_reservoir_count += int(active_ze.size(0))
        if self._init_reservoir_count < self.kmeans_init_min_samples:
            return False
        pooled = torch.cat(self._init_reservoir, dim=0)[: self.kmeans_init_min_samples]
        self._init_reservoir.clear()
        self._init_reservoir_count = 0
        self._init_kmeans_(pooled)
        return True

    @torch.no_grad()
    def _update_ema_(
        self,
        z_e_f: Tensor,
        indices: Tensor,
        active_ze: Tensor,
        active_mask: Optional[Tensor],
    ) -> None:
        sync = self._should_sync()
        if active_mask is not None:
            weights = active_mask.to(dtype=z_e_f.dtype)
        else:
            weights = torch.ones(z_e_f.size(0), device=z_e_f.device, dtype=z_e_f.dtype)

        # Accumulate per-code stats in O(N * d + K * d) memory via scatter/index_add
        # instead of materializing an [N, K] one-hot matrix.
        cnt = torch.zeros(self.codebook_size, device=z_e_f.device, dtype=z_e_f.dtype)
        cnt.scatter_add_(0, indices, weights)

        esum = torch.zeros(
            self.codebook_size, self.codebook_dim, device=z_e_f.device, dtype=z_e_f.dtype
        )
        esum.index_add_(0, indices, z_e_f.detach() * weights.unsqueeze(-1))

        if sync:
            dist.all_reduce(cnt)
            dist.all_reduce(esum)

        if cnt.sum() <= 0:
            return

        self.cluster_size.mul_(self.decay).add_(cnt, alpha=1.0 - self.decay)
        self.embed_avg.mul_(self.decay).add_(esum, alpha=1.0 - self.decay)

        total_n = self.cluster_size.sum()
        smoothed = (
            (self.cluster_size + self.eps)
            / (total_n + self.codebook_size * self.eps)
            * total_n
        )
        self.embed.copy_(self.embed_avg / smoothed.unsqueeze(-1))

        if self.threshold_ema_dead_code > 0.0:
            dead = self.cluster_size < self.threshold_ema_dead_code
            if dead.any():
                num_dead = int(dead.sum().item())
                repl = self._sample_rows(active_ze.detach(), num_dead)
                if sync:
                    dist.broadcast(repl, src=0)
                self.embed[dead] = repl
                self.embed_avg[dead] = repl * self.threshold_ema_dead_code
                self.cluster_size[dead] = self.threshold_ema_dead_code

    def forward(
        self,
        residual: Tensor,
        active_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if residual.dim() != 2 or residual.size(-1) != self.dim:
            raise ValueError(
                f"FactorizedVQStage.forward expects 2D [N, {self.dim}], got {tuple(residual.shape)}."
            )

        z_e = self.in_proj(residual)
        device_type = residual.device.type
        autocast_ctx = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in ("cuda", "cpu")
            else nullcontext()
        )

        with autocast_ctx:
            z_e_f = z_e.float()
            active_bool = (active_mask > 0.5) if active_mask is not None else None
            has_active = active_bool is not None and bool(active_bool.any().item())
            active_ze = z_e_f[active_bool] if has_active else z_e_f

            if self.training and not bool(self.initted.item()):
                self._init_kmeans_(active_ze.detach())

            z_e_norm = F.normalize(z_e_f, dim=-1, eps=self.eps)
            cb_norm = F.normalize(self.embed.float(), dim=-1, eps=self.eps)
            indices = torch.argmax(z_e_norm @ cb_norm.t(), dim=-1)

            if self.training:
                self._update_ema_(z_e_f, indices, active_ze, active_mask)

            z_q_low = F.embedding(indices, self.embed)
            commit_per_item = F.mse_loss(z_e_f, z_q_low.detach(), reduction="none").mean(dim=-1)

        z_q_st = z_e + (z_q_low.to(dtype=z_e.dtype) - z_e).detach()
        z_q_out = self.out_proj(z_q_st)
        return z_q_out, indices, commit_per_item

    def decode_indices(self, indices: Tensor) -> Tensor:
        z_q_low = F.embedding(indices, self.embed).to(dtype=self.out_proj.weight.dtype)
        return self.out_proj(z_q_low)


class FactorizedResidualVQ(ResidualQuantizerModule):
    """
    DAC-style factorized residual vector quantizer with independent per-layer
    projections, non-detached residual subtraction, and per-item quantizer dropout.
    """

    def __init__(
        self,
        *,
        dim: int,
        num_quantizers: int,
        codebook_size: int,
        codebook_dim: int,
        quantizer_dropout: float = 0.0,
        sync_codebook: bool = False,
        threshold_ema_dead_code: float = 0.05,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        decay: float = 0.999,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.dim = _validate_positive_int(dim, "dim")
        self._num_quantizers = _validate_positive_int(num_quantizers, "num_quantizers")
        self.codebook_size = _validate_positive_int(codebook_size, "codebook_size")
        self.codebook_dim = _validate_positive_int(codebook_dim, "codebook_dim")
        if isinstance(quantizer_dropout, bool) or not (0.0 <= float(quantizer_dropout) <= 1.0):
            raise ValueError(
                f"quantizer_dropout must be in [0, 1], got {quantizer_dropout!r}."
            )
        self.quantizer_dropout = float(quantizer_dropout)

        self.layers = nn.ModuleList(
            [
                FactorizedVQStage(
                    dim=self.dim,
                    codebook_size=self.codebook_size,
                    codebook_dim=self.codebook_dim,
                    decay=decay,
                    eps=eps,
                    threshold_ema_dead_code=threshold_ema_dead_code,
                    kmeans_init=kmeans_init,
                    kmeans_iters=kmeans_iters,
                    sync_codebook=sync_codebook,
                )
                for _ in range(self._num_quantizers)
            ]
        )

    @property
    def num_quantizers(self) -> int:
        return self._num_quantizers

    def _sample_active_counts(
        self,
        num_items: int,
        device: torch.device,
        num_active_layers: Optional[int],
    ) -> Tensor:
        if num_active_layers is not None:
            n_use = _resolve_active_layers(num_active_layers, max_layers=self._num_quantizers)
            return torch.full((num_items,), n_use, dtype=torch.long, device=device)

        full_counts = torch.full((num_items,), self._num_quantizers, dtype=torch.long, device=device)
        if self.training and self.quantizer_dropout > 0.0:
            drop_mask = torch.rand(num_items, device=device) < self.quantizer_dropout
            rand_cutoff = torch.randint(1, self._num_quantizers + 1, (num_items,), device=device)
            return torch.where(drop_mask, rand_cutoff, full_counts)
        return full_counts

    def forward(
        self,
        z: Tensor,
        num_active_layers: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if z.dim() not in (2, 3):
            raise ValueError(f"Expected 2D [B, D] or 3D [B, S, D] input, got {tuple(z.shape)}.")
        if z.size(-1) != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {z.size(-1)}.")

        flat_z = z.reshape(-1, self.dim)
        num_items = int(flat_z.size(0))
        if num_items == 0:
            raise ValueError(f"Cannot quantize empty tensor with shape {tuple(z.shape)}.")

        n_q = self._sample_active_counts(num_items, z.device, num_active_layers)
        residual = flat_z
        z_q_sum: Optional[Tensor] = None
        commit_sum = torch.zeros((), dtype=torch.float32, device=z.device)
        active_layer_count = 0
        all_indices = []

        for layer_idx, layer in enumerate(self.layers):
            active_l = layer_idx < n_q
            active_f = active_l.float()
            z_q_l, idx_l, commit_l = layer(residual, active_mask=active_f)

            masked_zq = z_q_l * active_l.to(dtype=z_q_l.dtype).unsqueeze(-1)
            z_q_sum = masked_zq if z_q_sum is None else z_q_sum + masked_zq
            # Non-detached residual cascade matches DAC training dynamics.
            residual = residual - z_q_l
            all_indices.append(idx_l)

            if bool(active_l.any().item()):
                commit_sum = commit_sum + (commit_l * active_f).sum() / active_f.sum()
                active_layer_count += 1

        commit_loss = commit_sum / max(1, active_layer_count)
        indices = torch.stack(all_indices, dim=-1).reshape(*z.shape[:-1], self._num_quantizers).unsqueeze(0)
        assert z_q_sum is not None
        return z_q_sum.reshape_as(z), indices, commit_loss

    def decode_from_indices(
        self,
        indices: Tensor,
        num_active_layers: Optional[int] = None,
    ) -> Tensor:
        if indices.dim() == 3:
            if indices.size(0) != 1:
                raise ValueError(
                    f"FactorizedResidualVQ expects group dim 1 for 3D indices, got {tuple(indices.shape)}."
                )
            idx_2d = indices.squeeze(0)
        elif indices.dim() == 2:
            idx_2d = indices
        else:
            raise ValueError(
                f"decode_from_indices expects [1, N, L_in] or [N, L_in], got {tuple(indices.shape)}."
            )

        n_use = _resolve_active_layers(
            num_active_layers,
            max_layers=self._num_quantizers,
            available_layers=int(idx_2d.size(-1)),
        )

        out = self.layers[0].decode_indices(idx_2d[:, 0])
        for layer_idx in range(1, n_use):
            out = out + self.layers[layer_idx].decode_indices(idx_2d[:, layer_idx])
        return out


class EuclideanVQStage(nn.Module):
    """Direct Euclidean (L2) VQ stage operating in full latent dimension without projections.

    Unlike cosine-similarity factorized stages, minimizing squared L2 distance guarantees
    orthogonal residual shrinkage in Euclidean space (`||r - q|| <= ||r||` at optimum).
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        decay: float = 0.999,
        eps: float = 1e-5,
        threshold_ema_dead_code: float = 0.05,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        kmeans_init_min_samples: Optional[int] = None,
        sync_codebook: bool = False,
    ) -> None:
        super().__init__()
        self.dim = _validate_positive_int(dim, "dim")
        self.codebook_size = _validate_positive_int(codebook_size, "codebook_size")
        if not (0.0 <= decay <= 1.0):
            raise ValueError(f"decay must be in [0, 1], got {decay!r}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}.")
        if threshold_ema_dead_code < 0.0:
            raise ValueError(
                f"threshold_ema_dead_code must be >= 0, got {threshold_ema_dead_code!r}."
            )
        if isinstance(kmeans_iters, bool) or not isinstance(kmeans_iters, int) or kmeans_iters < 0:
            raise ValueError(f"kmeans_iters must be a non-negative int, got {kmeans_iters!r}.")

        self.decay = float(decay)
        self.eps = float(eps)
        self.threshold_ema_dead_code = float(threshold_ema_dead_code)
        self.kmeans_init = bool(kmeans_init)
        self.kmeans_iters = int(kmeans_iters)
        if kmeans_init_min_samples is None:
            self.kmeans_init_min_samples = max(self.codebook_size * 2, self.codebook_size + 1)
        else:
            self.kmeans_init_min_samples = _validate_positive_int(
                kmeans_init_min_samples, "kmeans_init_min_samples"
            )
        self.sync_codebook = bool(sync_codebook)
        self._init_reservoir: list[Tensor] = []
        self._init_reservoir_count: int = 0

        init_embed = (
            torch.zeros(self.codebook_size, self.dim, dtype=torch.float32)
            if self.kmeans_init
            else torch.randn(self.codebook_size, self.dim, dtype=torch.float32)
            * (self.dim ** -0.5)
        )
        self.register_buffer("initted", torch.tensor(not self.kmeans_init, dtype=torch.bool))
        self.register_buffer("cluster_size", torch.ones(self.codebook_size, dtype=torch.float32))
        self.register_buffer("embed_avg", init_embed.clone())
        self.register_buffer("embed", init_embed.clone())

    def _should_sync(self) -> bool:
        return self.sync_codebook and _is_distributed_ready()

    @staticmethod
    def _pairwise_sq_dist(x: Tensor, cb: Tensor) -> Tensor:
        return torch.cdist(x, cb, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").pow(2)

    @torch.no_grad()
    def _sample_rows(self, samples: Tensor, count: int) -> Tensor:
        num_samples = int(samples.size(0))
        if num_samples == 0:
            return torch.zeros(count, self.dim, device=samples.device, dtype=samples.dtype)
        if num_samples >= count:
            idx = torch.randperm(num_samples, device=samples.device)[:count]
        else:
            idx = torch.randint(0, num_samples, (count,), device=samples.device)
        return samples[idx].clone()

    @torch.no_grad()
    def _init_kmeans_(self, flat_ze: Tensor) -> None:
        num_samples = int(flat_ze.size(0))
        if num_samples == 0:
            return

        sync = self._should_sync()
        centroids = self._sample_rows(flat_ze, self.codebook_size)
        if sync:
            dist.broadcast(centroids, src=0)

        cluster_counts = torch.ones(
            self.codebook_size, device=flat_ze.device, dtype=flat_ze.dtype
        )

        for _ in range(self.kmeans_iters):
            assign = torch.argmin(self._pairwise_sq_dist(flat_ze, centroids), dim=-1)

            counts = torch.bincount(assign, minlength=self.codebook_size).to(dtype=flat_ze.dtype)
            sums = torch.zeros_like(centroids)
            sums.index_add_(0, assign, flat_ze)

            if sync:
                dist.all_reduce(counts)
                dist.all_reduce(sums)

            non_empty = counts > 0
            centroids = torch.where(
                non_empty.unsqueeze(-1),
                sums / counts.clamp_min(1.0).unsqueeze(-1),
                centroids,
            )

            empty = ~non_empty
            if empty.any():
                repl = self._sample_rows(flat_ze, int(empty.sum().item()))
                if sync:
                    dist.broadcast(repl, src=0)
                centroids[empty] = repl

            cluster_counts = counts

        reset_cs = max(self.threshold_ema_dead_code * 2.0, 1e-3)
        safe_counts = cluster_counts.clamp_min(reset_cs)
        self.embed.copy_(centroids)
        self.embed_avg.copy_(centroids * safe_counts.unsqueeze(-1))
        self.cluster_size.copy_(safe_counts)
        self.initted.fill_(True)
        self._init_reservoir.clear()
        self._init_reservoir_count = 0

    @torch.no_grad()
    def _try_reservoir_init_(self, active_ze: Tensor, allow_init: bool) -> bool:
        if bool(self.initted.item()):
            return True
        if not allow_init:
            return False
        if active_ze.size(0) > 0:
            self._init_reservoir.append(active_ze.detach().float())
            self._init_reservoir_count += int(active_ze.size(0))
        if self._should_sync():
            min_count = torch.tensor(
                self._init_reservoir_count, device=active_ze.device, dtype=torch.long
            )
            dist.all_reduce(min_count, op=dist.ReduceOp.MIN)
            ready = int(min_count.item()) >= self.kmeans_init_min_samples
        else:
            ready = self._init_reservoir_count >= self.kmeans_init_min_samples
        if not ready:
            return False
        pooled = torch.cat(self._init_reservoir, dim=0)[: self.kmeans_init_min_samples]
        self._init_reservoir.clear()
        self._init_reservoir_count = 0
        self._init_kmeans_(pooled)
        return True

    @torch.no_grad()
    def _update_ema_(
        self,
        z_e_f: Tensor,
        indices: Tensor,
        active_ze: Tensor,
        active_mask: Optional[Tensor],
    ) -> None:
        sync = self._should_sync()
        if active_mask is not None:
            weights = active_mask.to(dtype=z_e_f.dtype)
        else:
            weights = torch.ones(z_e_f.size(0), device=z_e_f.device, dtype=z_e_f.dtype)

        cnt = torch.zeros(self.codebook_size, device=z_e_f.device, dtype=z_e_f.dtype)
        cnt.scatter_add_(0, indices, weights)

        esum = torch.zeros(
            self.codebook_size, self.dim, device=z_e_f.device, dtype=z_e_f.dtype
        )
        esum.index_add_(0, indices, z_e_f.detach() * weights.unsqueeze(-1))

        if sync:
            dist.all_reduce(cnt)
            dist.all_reduce(esum)

        if cnt.sum() <= 0:
            return

        self.cluster_size.mul_(self.decay).add_(cnt, alpha=1.0 - self.decay)
        self.embed_avg.mul_(self.decay).add_(esum, alpha=1.0 - self.decay)

        total_n = self.cluster_size.sum()
        smoothed = (
            (self.cluster_size + self.eps)
            / (total_n + self.codebook_size * self.eps)
            * total_n
        )
        self.embed.copy_(self.embed_avg / smoothed.unsqueeze(-1))

        if self.threshold_ema_dead_code > 0.0:
            dead = self.cluster_size < self.threshold_ema_dead_code
            if dead.any():
                dead_indices = dead.nonzero(as_tuple=False).squeeze(-1)
                n_avail = int(active_ze.size(0))
                if sync:
                    avail_t = torch.tensor(n_avail, device=z_e_f.device, dtype=torch.long)
                    dist.all_reduce(avail_t, op=dist.ReduceOp.MIN)
                    n_avail = int(avail_t.item())
                n_replace = min(int(dead_indices.numel()), n_avail)
                if n_replace > 0:
                    if int(dead_indices.numel()) > n_replace:
                        chosen_dead = dead_indices[
                            torch.randperm(dead_indices.numel(), device=dead_indices.device)[:n_replace]
                        ]
                    else:
                        chosen_dead = dead_indices
                    repl = self._sample_rows(active_ze.detach(), n_replace)
                    if sync:
                        dist.broadcast(chosen_dead, src=0)
                        dist.broadcast(repl, src=0)
                    reset_cs = max(self.threshold_ema_dead_code * 2.0, 1e-3)
                    self.embed[chosen_dead] = repl
                    self.embed_avg[chosen_dead] = repl * reset_cs
                    self.cluster_size[chosen_dead] = reset_cs

    def forward(
        self,
        residual: Tensor,
        active_mask: Optional[Tensor] = None,
        allow_init: bool = True,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if residual.dim() != 2 or residual.size(-1) != self.dim:
            raise ValueError(
                f"EuclideanVQStage.forward expects 2D [N, {self.dim}], got {tuple(residual.shape)}."
            )

        device_type = residual.device.type
        autocast_ctx = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in ("cuda", "cpu")
            else nullcontext()
        )

        with autocast_ctx:
            residual_f = residual.float()
            active_bool = (active_mask > 0.5) if active_mask is not None else None
            has_active = active_bool is not None and bool(active_bool.any().item())
            active_ze = residual_f[active_bool] if has_active else residual_f

            if self.training and not bool(self.initted.item()):
                if not self._try_reservoir_init_(active_ze, allow_init=allow_init):
                    return (
                        torch.zeros_like(residual),
                        torch.zeros(residual.size(0), dtype=torch.long, device=residual.device),
                        torch.zeros(residual.size(0), dtype=torch.float32, device=residual.device),
                    )

            embed_f = self.embed.float()
            indices = torch.argmin(self._pairwise_sq_dist(residual_f, embed_f), dim=-1)

            if self.training:
                self._update_ema_(residual_f, indices, active_ze, active_mask)

            z_q = F.embedding(indices, self.embed)
            commit_per_item = F.mse_loss(residual_f, z_q.detach(), reduction="none").mean(dim=-1)

        return z_q.to(dtype=residual.dtype), indices, commit_per_item

    def decode_indices(self, indices: Tensor) -> Tensor:
        return F.embedding(indices, self.embed)


class EuclideanResidualVQ(ResidualQuantizerModule):
    """RQ-VAE style Euclidean (L2) Residual Vector Quantizer in full latent space.

    Features:
      - Direct squared Euclidean distance lookup with zero bottleneck projection.
      - Detached residual subtraction (`residual = residual - z_q_l.detach()`).
      - Single end-of-cascade Straight-Through Estimator (`flat_z + (z_q_sum - flat_z).detach()`)
        preserving exact unit gradient magnitude independent of depth `L`.
    """

    def __init__(
        self,
        *,
        dim: int,
        num_quantizers: int,
        codebook_size: int,
        quantizer_dropout: float = 0.0,
        sync_codebook: bool = False,
        threshold_ema_dead_code: float = 0.05,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        kmeans_init_min_samples: Optional[int] = None,
        decay: float = 0.999,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.dim = _validate_positive_int(dim, "dim")
        self._num_quantizers = _validate_positive_int(num_quantizers, "num_quantizers")
        self.codebook_size = _validate_positive_int(codebook_size, "codebook_size")
        self.codebook_dim = self.dim
        if isinstance(quantizer_dropout, bool) or not (0.0 <= float(quantizer_dropout) <= 1.0):
            raise ValueError(
                f"quantizer_dropout must be in [0, 1], got {quantizer_dropout!r}."
            )
        self.quantizer_dropout = float(quantizer_dropout)

        self.layers = nn.ModuleList(
            [
                EuclideanVQStage(
                    dim=self.dim,
                    codebook_size=self.codebook_size,
                    decay=decay,
                    eps=eps,
                    threshold_ema_dead_code=threshold_ema_dead_code,
                    kmeans_init=kmeans_init,
                    kmeans_iters=kmeans_iters,
                    kmeans_init_min_samples=kmeans_init_min_samples,
                    sync_codebook=sync_codebook,
                )
                for _ in range(self._num_quantizers)
            ]
        )

    @property
    def num_quantizers(self) -> int:
        return self._num_quantizers

    def _sample_active_counts(
        self,
        num_items: int,
        device: torch.device,
        num_active_layers: Optional[int],
    ) -> Tensor:
        if num_active_layers is not None:
            n_use = _resolve_active_layers(num_active_layers, max_layers=self._num_quantizers)
            return torch.full((num_items,), n_use, dtype=torch.long, device=device)

        full_counts = torch.full((num_items,), self._num_quantizers, dtype=torch.long, device=device)
        if self.training and self.quantizer_dropout > 0.0:
            drop_mask = torch.rand(num_items, device=device) < self.quantizer_dropout
            rand_cutoff = torch.randint(1, self._num_quantizers + 1, (num_items,), device=device)
            return torch.where(drop_mask, rand_cutoff, full_counts)
        return full_counts

    def forward(
        self,
        z: Tensor,
        num_active_layers: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if z.dim() not in (2, 3):
            raise ValueError(f"Expected 2D [B, D] or 3D [B, S, D] input, got {tuple(z.shape)}.")
        if z.size(-1) != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {z.size(-1)}.")

        flat_z = z.reshape(-1, self.dim)
        num_items = int(flat_z.size(0))
        if num_items == 0:
            raise ValueError(f"Cannot quantize empty tensor with shape {tuple(z.shape)}.")

        n_q = self._sample_active_counts(num_items, z.device, num_active_layers)
        device_type = z.device.type
        autocast_ctx = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in ("cuda", "cpu")
            else nullcontext()
        )
        with autocast_ctx:
            flat_z_f = flat_z.float()
            residual = flat_z_f
            z_q_sum: Optional[Tensor] = None
            commit_sum = torch.zeros((), dtype=torch.float32, device=z.device)
            active_layer_count = 0
            all_indices = []
            prev_initted = True
            any_initted = False

            for layer_idx, layer in enumerate(self.layers):
                active_l = layer_idx < n_q
                active_f = active_l.float()
                z_q_l, idx_l, commit_l = layer(residual, active_mask=active_f, allow_init=prev_initted)
                is_initted_now = bool(layer.initted.item())
                all_indices.append(idx_l)

                if is_initted_now:
                    any_initted = True
                    z_q_l_f = z_q_l.float()
                    masked_zq = z_q_l_f * active_f.unsqueeze(-1)
                    z_q_sum = masked_zq if z_q_sum is None else z_q_sum + masked_zq
                    residual = residual - z_q_l_f.detach()
                    if bool(active_l.any().item()):
                        commit_sum = commit_sum + (commit_l * active_f).sum() / active_f.sum()
                        active_layer_count += 1

                prev_initted = is_initted_now

            commit_loss = commit_sum / max(1, active_layer_count)

        indices = torch.stack(all_indices, dim=-1).reshape(*z.shape[:-1], self._num_quantizers).unsqueeze(0)
        if not any_initted:
            return flat_z.reshape_as(z), indices, commit_loss
        assert z_q_sum is not None
        x_q = flat_z + (z_q_sum.to(dtype=flat_z.dtype) - flat_z).detach()
        return x_q.reshape_as(z), indices, commit_loss

    @torch.no_grad()
    def force_init_kmeans_from_latents(self, z: Tensor) -> None:
        """Sequentially initialize all Euclidean stages immediately (for smoke tests with N < 2*K)."""
        residual = z.reshape(-1, self.dim).detach().float()
        for layer in self.layers:
            layer._init_kmeans_(residual)
            assign = torch.argmin(layer._pairwise_sq_dist(residual, layer.embed.float()), dim=-1)
            residual = residual - F.embedding(assign, layer.embed.float())

    def decode_from_indices(
        self,
        indices: Tensor,
        num_active_layers: Optional[int] = None,
    ) -> Tensor:
        if indices.dim() == 3:
            if indices.size(0) != 1:
                raise ValueError(
                    f"EuclideanResidualVQ expects group dim 1 for 3D indices, got {tuple(indices.shape)}."
                )
            idx_2d = indices.squeeze(0)
        elif indices.dim() == 2:
            idx_2d = indices
        else:
            raise ValueError(
                f"decode_from_indices expects [1, N, L_in] or [N, L_in], got {tuple(indices.shape)}."
            )

        n_use = _resolve_active_layers(
            num_active_layers,
            max_layers=self._num_quantizers,
            available_layers=int(idx_2d.size(-1)),
        )

        out = self.layers[0].decode_indices(idx_2d[:, 0])
        for layer_idx in range(1, n_use):
            out = out + self.layers[layer_idx].decode_indices(idx_2d[:, layer_idx])
        return out

    @torch.no_grad()
    def compute_residual_norms(self, z: Tensor) -> list[float]:
        """Return mean L2 residual norms `[||r_0||, ||r_1||, ..., ||r_L||]` across stages."""
        residual = z.reshape(-1, self.dim).float()
        norms: list[float] = [float(residual.norm(dim=-1).mean().item())]
        for layer in self.layers:
            z_q_l, _, _ = layer(residual)
            residual = residual - z_q_l.float()
            norms.append(float(residual.norm(dim=-1).mean().item()))
        return norms


QuantizerBuilder = Callable[["MidiVisionVQSpec", bool], ResidualQuantizerModule]


def _build_grouped_quantizer(
    spec: MidiVisionVQSpec,
    sync_codebook: bool,
) -> ResidualQuantizerModule:
    return GroupedResidualQuantizer(
        dim=spec.encoder_wout,
        groups=spec.vq_groups,
        codebook_dim=spec.codebook_dim,
        num_quantizers=spec.num_quantizers,
        codebook_size=spec.codebook_size,
        sync_codebook=sync_codebook,
        threshold_ema_dead_code=0.05,
        rotation_trick=False,
        kmeans_init=True,
        kmeans_iters=10,
        decay=0.999,
    )


def _build_factorized_quantizer(
    spec: MidiVisionVQSpec,
    sync_codebook: bool,
) -> ResidualQuantizerModule:
    return FactorizedResidualVQ(
        dim=spec.encoder_wout,
        num_quantizers=spec.num_quantizers,
        codebook_size=spec.codebook_size,
        codebook_dim=spec.codebook_dim,
        quantizer_dropout=spec.quantizer_dropout,
        sync_codebook=sync_codebook,
        threshold_ema_dead_code=0.05,
        kmeans_init=True,
        kmeans_iters=10,
        decay=0.999,
    )


def _build_l2_rvq_quantizer(
    spec: MidiVisionVQSpec,
    sync_codebook: bool,
) -> ResidualQuantizerModule:
    return EuclideanResidualVQ(
        dim=spec.encoder_wout,
        num_quantizers=spec.num_quantizers,
        codebook_size=spec.codebook_size,
        quantizer_dropout=spec.quantizer_dropout,
        sync_codebook=sync_codebook,
        threshold_ema_dead_code=0.05,
        kmeans_init=True,
        kmeans_iters=10,
        decay=0.999,
    )


class _QuantizerRegistry:
    """Open/closed factory registry mapping ``vq_type`` keys to builder callables."""

    def __init__(self) -> None:
        self._builders: Dict[str, QuantizerBuilder] = {}

    def register(self, vq_type: str, builder: QuantizerBuilder) -> None:
        key = str(vq_type).strip().lower()
        if not key:
            raise ValueError("vq_type must be a non-empty string.")
        self._builders[key] = builder

    def build(self, spec: MidiVisionVQSpec, sync_codebook: bool) -> ResidualQuantizerModule:
        key = str(spec.vq_type).strip().lower()
        builder = self._builders.get(key)
        if builder is None:
            supported = ", ".join(sorted(self._builders))
            raise ValueError(
                f"Unsupported vq_type {spec.vq_type!r}. Supported types: {supported}."
            )
        return builder(spec, sync_codebook)


_QUANTIZER_REGISTRY = _QuantizerRegistry()
_QUANTIZER_REGISTRY.register("grouped", _build_grouped_quantizer)
_QUANTIZER_REGISTRY.register("factorized", _build_factorized_quantizer)
_QUANTIZER_REGISTRY.register("l2_rvq", _build_l2_rvq_quantizer)


def build_midivision_quantizer(
    spec: MidiVisionVQSpec,
    sync_codebook: bool,
) -> ResidualQuantizerModule:
    """Build a ``ResidualQuantizerModule`` from ``MidiVisionVQSpec`` via registry dispatch."""
    return _QUANTIZER_REGISTRY.build(spec, sync_codebook=sync_codebook)
