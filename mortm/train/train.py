import contextlib
import copy
import datetime
import json
import math
import os
import random
import threading
import time
from typing import Any, Optional, Sequence, Tuple

try:
    import torchaudio
except ImportError:
    torchaudio = None
try:
    import wandb
except ImportError:
    wandb = None
from einops import rearrange
import numpy as np
import gc
from concurrent.futures import ThreadPoolExecutor

import torch
torch.set_float32_matmul_precision('high')
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
import torch._dynamo
torch._dynamo.config.capture_scalar_outputs = True
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch import Tensor
from torch.utils.data import DataLoader, random_split, Subset
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.dataset import Dataset

from mortm.utils.messager import Messenger, _DefaultMessenger
from mortm.models.modules.progress import LearningProgress, _DefaultLearningProgress
from .datasets import (
    MORTM_SEQDataset,
    ClassDataSets,
    PreLoadingDatasets,
    TensorDataset,
    PianoRollDataset,
    MORTM5MemmapDataset,
    MORTM5OuterDataset,
    MORTM5WindowSubsetDataset,
    MORTM5Collate,
    DynamicStepBatchPacker,
    mortm5_outer_collate_fn,
)
from mortm.models.mortm import MORTM, MORTMArgs
from mortm.models.modules.config import MORTM5Args, PAD_TOKEN_ID
from mortm.models.mortm5 import build_mortm5_ablation_model
from mortm.models.modules.layers import MoE, Gate
from mortm.utils.pianoroll_convert import *
from .epoch import EpochObserver
from .config import AbstractTrainSet, TrainArgs
from .muon import _can_use_fused_adamw, build_muon_optimizer
from .tokenizer import Tokenizer
from .utils.loss import MusicEntropyLoss, MaskedCrossEntropyLoss

IS_DEBUG = False


def reduce_tensor(tensor: Tensor, op=dist.ReduceOp.SUM) -> Tensor:
    rt = tensor.clone().detach()
    dist.all_reduce(rt, op=op)
    return rt

def _is_dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _build_distributed_sampler(dataset: Dataset, shuffle: bool):
    if _is_dist_ready():
        return DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=shuffle,
            drop_last=False,
        )
    return None


def _sync_min_loader_length(local_len: int, device: torch.device) -> int:
    if not _is_dist_ready():
        return local_len

    len_tensor = torch.tensor([local_len], device=device, dtype=torch.long)
    dist.all_reduce(len_tensor, op=dist.ReduceOp.MIN)
    return int(len_tensor.item())


def _allocate_counts(total_size: int, weights: list[int]) -> list[int]:
    if total_size <= 0:
        raise ValueError("total_size must be positive.")

    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("weights must contain at least one positive value.")

    raw_counts = [(total_size * weight / total_weight) if weight > 0 else 0.0 for weight in weights]
    counts = [math.floor(value) for value in raw_counts]
    remain = total_size - sum(counts)

    if remain > 0:
        order = sorted(
            range(len(raw_counts)),
            key=lambda idx: (raw_counts[idx] - counts[idx], weights[idx]),
            reverse=True,
        )
        for idx in order[:remain]:
            counts[idx] += 1

    return counts


def _set_loader_epoch(loader: DataLoader, epoch: int):
    if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    elif hasattr(loader, "sampler") and getattr(loader.sampler, "generator", None) is not None:
        loader.sampler.generator.manual_seed(42 + int(epoch))

    if hasattr(loader, "batch_sampler") and hasattr(loader.batch_sampler, "set_epoch"):
        loader.batch_sampler.set_epoch(epoch)


def _extract_paths_and_dataset_ids_from_pack(pack) -> tuple[list[str], list[int]]:
    if (
        isinstance(pack, (list, tuple))
        and len(pack) == 2
        and isinstance(pack[0], (list, tuple))
    ):
        paths = [str(path) for path in pack[0]]
        dataset_ids_raw = pack[1]

        if isinstance(dataset_ids_raw, torch.Tensor):
            dataset_ids = [int(v) for v in dataset_ids_raw.tolist()]
        else:
            dataset_ids = [int(v) for v in dataset_ids_raw]

        return paths, dataset_ids

    if isinstance(pack, str):
        return [pack], [0]

    raise TypeError(f"Unsupported pack type: {type(pack)}")


def _extract_all_paths_from_dataset(dataset) -> list[str]:
    # PreLoadingDatasets
    if hasattr(dataset, "src_list"):
        return list(dataset.src_list)

    # random_split() が返す Subset
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base_paths = _extract_all_paths_from_dataset(dataset.dataset)
        return [base_paths[i] for i in dataset.indices]

    raise TypeError(f"Unsupported dataset type for path export: {type(dataset)}")


def _extract_all_dataset_ids_from_dataset(dataset) -> list[int]:
    if hasattr(dataset, "dataset_ids"):
        return list(dataset.dataset_ids)

    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base_ids = _extract_all_dataset_ids_from_dataset(dataset.dataset)
        return [base_ids[i] for i in dataset.indices]

    raise TypeError(f"Unsupported dataset type for dataset id export: {type(dataset)}")


def _extract_all_dataset_names_from_dataset(dataset) -> list[str]:
    if hasattr(dataset, "dataset_names"):
        return list(dataset.dataset_names)

    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base_names = _extract_all_dataset_names_from_dataset(dataset.dataset)
        return [base_names[i] for i in dataset.indices]

    raise TypeError(f"Unsupported dataset type for dataset name export: {type(dataset)}")


def _supports_dataset_ids(dataset) -> bool:
    try:
        _extract_all_dataset_ids_from_dataset(dataset)
        return True
    except TypeError:
        return False


def _group_local_indices_by_dataset_id(dataset) -> dict[int, list[int]]:
    grouped_indices: dict[int, list[int]] = {}
    for local_idx, dataset_id in enumerate(_extract_all_dataset_ids_from_dataset(dataset)):
        grouped_indices.setdefault(int(dataset_id), []).append(local_idx)
    return grouped_indices


def _compute_split_sizes(total_size: int, train_ratio: float) -> tuple[int, int]:
    train_size = int(train_ratio * total_size)

    if total_size > 0 and train_ratio > 0.0 and train_size == 0:
        train_size = 1
    if total_size > 1 and train_ratio < 1.0 and train_size >= total_size:
        train_size = total_size - 1

    val_size = total_size - train_size
    return train_size, val_size


def _split_dataset_by_dataset_id(dataset: Dataset, train_ratio: float) -> tuple[Subset, Subset]:
    grouped_indices = _group_local_indices_by_dataset_id(dataset)
    generator = torch.Generator().manual_seed(42)

    train_indices: list[int] = []
    val_indices: list[int] = []

    for dataset_id in sorted(grouped_indices):
        indices = grouped_indices[dataset_id]
        shuffled_positions = torch.randperm(len(indices), generator=generator).tolist()
        shuffled_indices = [indices[pos] for pos in shuffled_positions]
        train_size, _ = _compute_split_sizes(len(shuffled_indices), train_ratio)
        train_indices.extend(shuffled_indices[:train_size])
        val_indices.extend(shuffled_indices[train_size:])

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


class DatasetBatchAllocationDistributedBatchSampler:
    def __init__(self, dataset: Dataset, batch_size: int, dataset_batch_allocation: list[int], shuffle: bool):
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.dataset = dataset
        self.batch_size = batch_size
        self.dataset_batch_allocation = [int(v) for v in dataset_batch_allocation]
        self.shuffle = shuffle
        self.epoch = 0
        self.num_replicas = dist.get_world_size() if _is_dist_ready() else 1
        self.rank = dist.get_rank() if _is_dist_ready() else 0
        self.grouped_indices = _group_local_indices_by_dataset_id(dataset)
        self.per_rank_batch_counts = _allocate_counts(self.batch_size, self.dataset_batch_allocation)
        self.global_batch_counts = [count * self.num_replicas for count in self.per_rank_batch_counts]

        max_dataset_id = max(self.grouped_indices.keys(), default=-1)
        if len(self.dataset_batch_allocation) <= max_dataset_id:
            raise ValueError(
                f"dataset_batch_allocation length ({len(self.dataset_batch_allocation)}) "
                f"does not match available datasets ({max_dataset_id + 1})."
            )

        for dataset_id, batch_count in enumerate(self.dataset_batch_allocation):
            if batch_count > 0 and len(self.grouped_indices.get(dataset_id, [])) == 0:
                raise ValueError(
                    f"dataset_batch_allocation[{dataset_id}]={batch_count} was requested, "
                    f"but the corresponding train split is empty."
                )

        for dataset_id, weight in enumerate(self.dataset_batch_allocation):
            if weight > 0 and self.per_rank_batch_counts[dataset_id] == 0:
                raise ValueError(
                    f"dataset_batch_allocation[{dataset_id}]={weight} is too small for batch_size={self.batch_size}. "
                    f"Increase batch_size or reduce the number of active datasets."
                )

        self.required_batches_per_dataset = [
            math.ceil(len(self.grouped_indices.get(dataset_id, [])) / self.global_batch_counts[dataset_id])
            if self.global_batch_counts[dataset_id] > 0 else 0
            for dataset_id in range(len(self.dataset_batch_allocation))
        ]
        self.total_batches = max(self.required_batches_per_dataset, default=0)

    def __len__(self) -> int:
        return self.total_batches

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _shuffle_indices(self, indices: list[int], generator: torch.Generator) -> list[int]:
        if not self.shuffle or len(indices) <= 1:
            return list(indices)

        perm = torch.randperm(len(indices), generator=generator).tolist()
        return [indices[i] for i in perm]

    def _draw_indices(
        self,
        dataset_id: int,
        count: int,
        generator: torch.Generator,
        dataset_state: dict[int, dict[str, object]],
    ) -> list[int]:
        state = dataset_state[dataset_id]
        base_indices = state["base_indices"]
        order = state["order"]
        offset = state["offset"]
        drawn: list[int] = []

        while len(drawn) < count:
            if len(base_indices) == 0:
                raise ValueError(f"Dataset {dataset_id} has no samples to draw from.")

            remaining = len(order) - offset
            take = min(count - len(drawn), remaining)
            drawn.extend(order[offset:offset + take])
            offset += take

            if offset >= len(order):
                order = self._shuffle_indices(base_indices, generator)
                offset = 0

        state["order"] = order
        state["offset"] = offset
        return drawn

    def __iter__(self):
        generator = torch.Generator().manual_seed(42 + self.epoch)
        dataset_state: dict[int, dict[str, object]] = {}
        for dataset_id, indices in self.grouped_indices.items():
            dataset_state[dataset_id] = {
                "base_indices": list(indices),
                "order": self._shuffle_indices(indices, generator),
                "offset": 0,
            }

        for _ in range(self.total_batches):
            rank_batches = [[] for _ in range(self.num_replicas)]

            for dataset_id, per_rank_count in enumerate(self.per_rank_batch_counts):
                if per_rank_count <= 0:
                    continue

                global_indices = self._draw_indices(
                    dataset_id,
                    per_rank_count * self.num_replicas,
                    generator,
                    dataset_state,
                )

                for replica_rank in range(self.num_replicas):
                    begin = replica_rank * per_rank_count
                    end = begin + per_rank_count
                    rank_batches[replica_rank].extend(global_indices[begin:end])

            for replica_rank in range(self.num_replicas):
                if self.shuffle and len(rank_batches[replica_rank]) > 1:
                    perm = torch.randperm(len(rank_batches[replica_rank]), generator=generator).tolist()
                    rank_batches[replica_rank] = [rank_batches[replica_rank][idx] for idx in perm]

            yield rank_batches[self.rank]


class MixedSequenceBatchSampler:
    def __init__(self, dataset: Dataset, batch_size: int, dataset_batch_allocation: list[int], shuffle: bool):
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.dataset = dataset
        self.batch_size = batch_size
        self.dataset_batch_allocation = [int(v) for v in dataset_batch_allocation]
        self.shuffle = shuffle
        self.epoch = 0
        self.grouped_indices: dict[int, list[int]] = {}

        if not hasattr(dataset, "seq_dataset_ids"):
            raise TypeError(f"MixedSequenceBatchSampler requires seq_dataset_ids, got {type(dataset)}")

        for local_idx, dataset_id in enumerate(dataset.seq_dataset_ids):
            self.grouped_indices.setdefault(int(dataset_id), []).append(local_idx)

        max_dataset_id = max(self.grouped_indices.keys(), default=-1)
        if len(self.dataset_batch_allocation) <= max_dataset_id:
            raise ValueError(
                f"dataset_batch_allocation length ({len(self.dataset_batch_allocation)}) "
                f"does not match available sequence datasets ({max_dataset_id + 1})."
            )

        active_weights = [
            weight if len(self.grouped_indices.get(dataset_id, [])) > 0 else 0
            for dataset_id, weight in enumerate(self.dataset_batch_allocation)
        ]
        self.per_batch_counts = _allocate_counts(self.batch_size, active_weights)

        for dataset_id, weight in enumerate(active_weights):
            if weight > 0 and self.per_batch_counts[dataset_id] == 0:
                raise ValueError(
                    f"dataset_batch_allocation[{dataset_id}]={weight} is too small for inner batch_size={self.batch_size}."
                )

        self.required_batches_per_dataset = [
            math.ceil(len(self.grouped_indices.get(dataset_id, [])) / self.per_batch_counts[dataset_id])
            if self.per_batch_counts[dataset_id] > 0 else 0
            for dataset_id in range(len(self.dataset_batch_allocation))
        ]
        self.total_batches = max(self.required_batches_per_dataset, default=0)

    def __len__(self) -> int:
        return self.total_batches

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _shuffle_indices(self, indices: list[int], generator: torch.Generator) -> list[int]:
        if not self.shuffle or len(indices) <= 1:
            return list(indices)

        perm = torch.randperm(len(indices), generator=generator).tolist()
        return [indices[i] for i in perm]

    def _draw_indices(self, dataset_id: int, count: int, generator: torch.Generator, state: dict[int, dict[str, object]]) -> list[int]:
        dataset_state = state[dataset_id]
        base_indices = dataset_state["base_indices"]
        order = dataset_state["order"]
        offset = dataset_state["offset"]
        drawn: list[int] = []

        while len(drawn) < count:
            remaining = len(order) - offset
            take = min(count - len(drawn), remaining)
            drawn.extend(order[offset:offset + take])
            offset += take

            if offset >= len(order):
                order = self._shuffle_indices(base_indices, generator)
                offset = 0

        dataset_state["order"] = order
        dataset_state["offset"] = offset
        return drawn

    def __iter__(self):
        generator = torch.Generator().manual_seed(42 + self.epoch)
        state: dict[int, dict[str, object]] = {}
        for dataset_id, indices in self.grouped_indices.items():
            state[dataset_id] = {
                "base_indices": list(indices),
                "order": self._shuffle_indices(indices, generator),
                "offset": 0,
            }

        for _ in range(self.total_batches):
            batch_indices: list[int] = []
            for dataset_id, count in enumerate(self.per_batch_counts):
                if count <= 0:
                    continue
                batch_indices.extend(self._draw_indices(dataset_id, count, generator, state))

            if self.shuffle and len(batch_indices) > 1:
                perm = torch.randperm(len(batch_indices), generator=generator).tolist()
                batch_indices = [batch_indices[idx] for idx in perm]

            yield batch_indices

class LayerWeightedCrossEntropyLoss(nn.Module):
    """Per-layer weighted Cross-Entropy loss for Chunk-Depth RVQ models.

    Computes `sum(w_i * ce_i) / sum(w_i)` where valid RVQ tokens at intra-chunk position `p`
    receive weight `layer_weights[p // vq_groups]`, valid special/prefix tokens receive
    `special_token_weight`, and `ignore_index` tokens receive `0.0`.
    """

    def __init__(
        self,
        layer_weights: Sequence[float],
        vq_groups: int,
        token_offset: int,
        ignore_index: int = 0,
        special_token_weight: float = 1.0,
    ) -> None:
        super().__init__()
        weights_list = [float(w) for w in layer_weights]
        if not weights_list or any((not math.isfinite(w) or w <= 0.0) for w in weights_list):
            raise ValueError(f"layer_weights must be non-empty finite positive floats, got {weights_list}.")
        self.vq_layers = len(weights_list)
        self.vq_groups = max(1, int(vq_groups))
        self.tokens_per_chunk = self.vq_layers * self.vq_groups
        self.token_offset = int(token_offset)
        self.ignore_index = int(ignore_index)
        self.special_token_weight = float(special_token_weight)
        slot_w = torch.tensor(
            [w for w in weights_list for _ in range(self.vq_groups)],
            dtype=torch.float32,
        )
        self.register_buffer("slot_weights", slot_w, persistent=False)

    def compute_weighted_sum_and_denom(
        self, logits_flat: Tensor, target_flat: Tensor
    ) -> Tuple[Tensor, Tensor]:
        ce = F.cross_entropy(
            logits_flat.float(), target_flat, ignore_index=self.ignore_index, reduction="none"
        ).float()
        P = self.tokens_per_chunk
        if target_flat.numel() == 0:
            zero = ce.sum() * 0.0
            return zero, zero
        if target_flat.numel() % P != 0:
            raise ValueError(
                f"LayerWeightedCrossEntropyLoss expects target_flat length divisible by "
                f"tokens_per_chunk={P}, got {target_flat.numel()}."
            )
        ce_2d = ce.view(-1, P)
        tgt_2d = target_flat.view(-1, P)
        valid = tgt_2d != self.ignore_index
        is_rvq = valid & (tgt_2d >= self.token_offset)
        is_special = valid & ~is_rvq
        slot_w = self.slot_weights.to(device=logits_flat.device, dtype=torch.float32).view(1, P)
        w = torch.where(
            is_rvq,
            slot_w,
            torch.where(
                is_special,
                torch.full_like(ce_2d, self.special_token_weight),
                torch.zeros_like(ce_2d),
            ),
        )
        return (ce_2d * w).sum(), w.sum()

    def forward(self, logits_flat: Tensor, target_flat: Tensor) -> Tensor:
        w_sum, denom = self.compute_weighted_sum_and_denom(logits_flat, target_flat)
        return torch.where(denom > 0, w_sum / denom.clamp_min(1e-8), torch.zeros_like(w_sum))


class MORTMTrainSet(AbstractTrainSet):
    def __init__(self, args: MORTMArgs, t_args: TrainArgs, tokenizer: Tokenizer, calc_val_loss_tokens, progress: LearningProgress, log_scale=False, project_name="", config=None, load_directory=None, model_name=None, wandb_id=None):
        self.tokenizer = tokenizer
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))

        device = torch.device(f"cuda:{self.local_rank}")
        self.model = MORTM(progress=progress, args=args).to(device)

        if load_directory is not None:
            self.model.load_state_dict(torch.load(load_directory, map_location=device))

        # torch.compile は DDP でラップするより「前」に適用するのがベストプラクティスです。
        # これにより、通信部分を除いた純粋な計算グラフを最適化できます。
        #self.model = torch.compile(
        #     self.model,
        #     fullgraph=False,
        #     dynamic=True
        #)

        # MoEのようにバッチによって特定のExpert（パラメータ）が全く使われないことがある構造では、
        # find_unused_parameters=True が必須です。
        #
        # ただしエキスパート重みをスタック（w13 / w2 の1本のテンソル）で持つ場合は、
        # どのエキスパートが選ばれても同じテンソルに勾配が入るため「未使用パラメータ」は
        # 発生しません。find_unused_parameters=True は毎 iteration 自動微分グラフを
        # 走査するので、不要なら切った方が速くなります。
        moes = [mod for mod in self.model.modules() if isinstance(mod, MoE)]
        find_unused = (not moes) or any(not mod.stacked for mod in moes)

        self.model = DDP(self.model, device_ids=[self.local_rank],
                         find_unused_parameters=find_unused)
        if self.local_rank == 0:
            print(f"[DDP] find_unused_parameters={find_unused}")

        total_param, self.active_params = self.model.module.get_param()
        adam = torch.optim.AdamW(self.model.parameters(), lr=t_args.lr_param)

        if self.local_rank == 0 and project_name:
            wandb_kwargs = {
                "project": project_name,
                "name": model_name,
                "reinit": True,
            }
            if config is not None:
                with open(config, 'r') as f:
                    data: dict = json.load(f)
                    if log_scale:
                        data['model_params'] = self.active_params
                        data['total_params'] = total_param
                    wandb_kwargs["config"] = data

            if wandb_id is not None:
                wandb_kwargs["id"] = wandb_id
                wandb_kwargs["resume"] = "allow"

            wandb.init(**wandb_kwargs)

        super().__init__(criterion=nn.CrossEntropyLoss(ignore_index=0).to(device),
                         optimizer=adam,
                         t_args=t_args,
                         m_args=args,
                         calc_val_loss_tokens=calc_val_loss_tokens)

        self.all_tokens = torch.tensor(0, device=device, dtype=torch.long)
        self.optimizer_steps = 0

    def pre_processing(self, pack, progress):
        mini_dataset = MORTM_SEQDataset(
            progress,
            self.args.position_length,
            self.args.min_length,
            is_random_delete_key=False,
            mask_sample_task=[self.tokenizer.get("<MGEN>")],
            program_token_id=[self.tokenizer.get("<INST_PIANO>"), self.tokenizer.get("<INST_SAX>")],
            system_tag=(self.tokenizer.get("<SYSTEM>"), self.tokenizer.get("<TAG_END>")),
            sampling_inst_max=2,
        )

        paths, dataset_ids = _extract_paths_and_dataset_ids_from_pack(pack)
        for path, dataset_id in zip(paths, dataset_ids):
            with np.load(path, allow_pickle=True) as np_load_data:
                mini_dataset.add_data(np_load_data, dataset_id=dataset_id)

        return mini_dataset

    def epoch_fc(self, model, pack, progress):
        src = pack
        device = torch.device(f"cuda:{self.local_rank}")
        target: Tensor = src[:, 1:].to(device)
        target = target.reshape(-1).long()

        src = src[:, :-1].to(device)
        padding_mask_in: Tensor = _get_padding_mask(src, progress, device)

        if model.training:
            self.all_tokens += torch.sum(padding_mask_in == 1)

        input: Tensor = model(x=src, padding_mask=padding_mask_in, is_causal=True)
        input = input.view(-1, input.size(-1)).to(device)
        return input.to(device=device, dtype=torch.float32), target

    def view_logs(self, epoch, sum_epoch, seq_count, all_pac, mini_seq_count, mini_seq_pac, loss, lr, verif_loss, tokens):
        # 全プロセスで進捗を確認できるように、Rank 0 以外のログも抑制を外します (デバッグ用)
        progress_bar_with_minibatch(self.local_rank, epoch, sum_epoch, seq_count, all_pac, mini_seq_count, mini_seq_pac, loss, lr, verif_loss, tokens)

    def optional_logging(self, val_loss, step):
        global_tokens = self.get_synced_tokens()

        if self.local_rank == 0:
            log_data = {
                "axis/val_loss": val_loss,
                "axis/tokens": global_tokens,
                "axis/flops": 6 * self.active_params * global_tokens,
                "trainer/global_step": step,
            }
            raw_model = self.model.module if hasattr(self.model, "module") else self.model
            for m in raw_model.modules():
                if isinstance(m, Gate):
                    s = m.routing_stats()
                    lid = s["layer"]
                    log_data[f"moe/L{lid}_cv"] = s["cv"]
                    log_data[f"moe/L{lid}_temporal_cv"] = s["temporal_cv"]
                    if math.isfinite(s["bias_per_gap"]):
                        log_data[f"moe/L{lid}_bias_per_gap"] = s["bias_per_gap"]
                    if math.isfinite(s["distortion"]):
                        log_data[f"moe/L{lid}_distortion"] = s["distortion"]
                    if math.isfinite(s["affinity_loss"]):
                        log_data[f"moe/L{lid}_affinity_loss"] = s["affinity_loss"]
                    log_data[f"moe/L{lid}_dead_experts"] = s["dead_now"]

            if wandb.run is not None:
                wandb.log(log_data)

    def loss_mask(self, x: torch.Tensor) -> torch.Tensor:
        # 生成: <MGEN>/<CGEN>, メタ分析: <META>, 属性別分析: <KEY>/<DENCE>/<GENRE>/<LENGTH>
        # これら(トリガー)以降=予測対象(答え)のみ損失。入力(旋律/条件)は損失しない。
        start_ids = [self.tokenizer.get(t) for t in
                     ("<MGEN>", "<CGEN>", "<META>", "<KEY>", "<DENCE>", "<GENRE>", "<LENGTH>")]
        is_start_token = torch.zeros_like(x, dtype=torch.long)
        for sid in start_ids:
            is_start_token = is_start_token | (x == sid).long()

        cumulative_mask = torch.cumsum(is_start_token, dim=1)
        mask_x = (cumulative_mask > 0).long()
        # foundation事前学習: <MGEN>/<CGEN>/<META>マーカーを含まない系列は
        # 全トークンで損失を計算する(マスク全0→loss0→未学習 を回避)。
        has_marker = is_start_token.any(dim=1, keepdim=True)
        mask_x = torch.where(has_marker.bool(), mask_x, torch.ones_like(mask_x))
        return mask_x.to(x.device)


class MORTM5TrainSet(AbstractTrainSet):
    """
    MORTM5 8-Way Ablation 下流自己回帰モデル (AblationTransformer1 / AblationTransformer2) 専用 Trainer。
    AbstractTrainSet に準拠し、ハイブリッド Muon (MuonAdamW) オプティマイザと
    現代的 Cosine / WSD-Cosine スケジューラを標準搭載する。
    """

    def __init__(
        self,
        args: Optional[MORTM5Args] = None,
        t_args: Optional[TrainArgs] = None,
        calc_val_loss_tokens: Optional[int] = None,
        progress: Optional[LearningProgress] = None,
        train_memmap_dataset: Optional[MORTM5MemmapDataset] = None,
        val_memmap_dataset: Optional[MORTM5MemmapDataset] = None,
        log_scale: bool = True,
        project_name: Optional[str] = None,
        config: Optional[str] = None,
        load_directory: Optional[str] = None,
        model_name: Optional[str] = None,
        wandb_id: Optional[str] = None,
        m_args: Optional[MORTM5Args] = None,
        device: Optional[torch.device | str] = None,
    ):
        if args is None and m_args is not None:
            args = m_args
        if args is None:
            args = MORTM5Args("m4_grouped_shared")
        if t_args is None:
            t_args = TrainArgs("muon_cos")
        if calc_val_loss_tokens is None:
            calc_val_loss_tokens = int(t_args.val_total_tokens)
        if progress is None:
            progress = _DefaultLearningProgress()

        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = (
                torch.device(f"cuda:{self.local_rank}")
                if torch.cuda.is_available()
                else progress.get_device()
            )
        self.train_memmap_dataset = train_memmap_dataset
        self.val_memmap_dataset = val_memmap_dataset

        model = build_mortm5_ablation_model(args=args, progress=progress).to(self.device)

        if load_directory is not None and os.path.exists(load_directory):
            sd = torch.load(load_directory, map_location=self.device, weights_only=False)
            if isinstance(sd, dict) and "model_state_dict" in sd:
                sd = sd["model_state_dict"]
            model.load_state_dict(sd, strict=True)
            if self.local_rank == 0:
                print(f"[MORTM5TrainSet] Loaded pretrained weights from {load_directory}")

        if (
            bool(getattr(t_args, "freeze_backbone", False))
            or bool(getattr(args, "freeze_backbone", False))
        ) and hasattr(model, "freeze_backbone"):
            model.freeze_backbone()
            if self.local_rank == 0:
                trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
                total_p = sum(p.numel() for p in model.parameters())
                print(
                    f"[MORTM5TrainSet] Froze backbone (embedding + decoder): "
                    f"trainable_params={trainable_p:,} / total_params={total_p:,}"
                )

        moes = [mod for mod in model.modules() if isinstance(mod, MoE)]
        find_unused = bool(moes) and any(not mod.stacked for mod in moes)

        if _is_dist_ready():
            self.model = DDP(
                model,
                device_ids=[self.local_rank] if torch.cuda.is_available() else None,
                find_unused_parameters=find_unused,
            )
            if self.local_rank == 0:
                print(f"[DDP] MORTM5TrainSet initialized (find_unused_parameters={find_unused})")
        else:
            self.model = model

        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        total_param, self.active_params = raw_model.get_param()

        lr = float(t_args.lr_param) if t_args.lr_param is not None else 1e-3
        opt_type = getattr(t_args, "optimizer_type", "muon").lower()
        if opt_type == "adamw":
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=lr,
                betas=getattr(t_args, "adamw_betas", (0.9, 0.95)),
                weight_decay=getattr(t_args, "weight_decay", 0.1),
                fused=_can_use_fused_adamw([{"params": trainable_params}]),
            )
            if self.local_rank == 0:
                n_train = sum(p.numel() for p in trainable_params)
                print(f"[MORTM5TrainSet] Optimizer: AdamW (lr={lr:.2e}, trainable_params={n_train:,} / total={total_param:,})")
        else:
            optimizer = build_muon_optimizer(
                self.model,
                lr=lr,
                weight_decay=getattr(t_args, "weight_decay", 0.1),
                momentum=getattr(t_args, "momentum", 0.95),
                nesterov=True,
                ns_steps=getattr(t_args, "ns_steps", 5),
                adjust_lr_fn=getattr(t_args, "adjust_lr_fn", "match_rms_adamw"),
                adamw_betas=getattr(t_args, "adamw_betas", (0.9, 0.95)),
                verbose=(self.local_rank == 0),
            )

        if self.local_rank == 0 and project_name:
            try:
                wandb_kwargs = {
                    "project": project_name,
                    "name": model_name,
                    "reinit": True,
                }
                cfg_data = {}
                if config is not None and os.path.exists(config):
                    with open(config, "r") as f:
                        cfg_data = json.load(f)
                if log_scale:
                    cfg_data["model_params"] = self.active_params
                    cfg_data["total_params"] = total_param
                    cfg_data["optimizer"] = opt_type
                wandb_kwargs["config"] = cfg_data
                if wandb_id is not None:
                    wandb_kwargs["id"] = wandb_id
                    wandb_kwargs["resume"] = "allow"
                wandb.init(**wandb_kwargs)
            except Exception as e:
                print(f"[MORTM5TrainSet] W&B init skipped ({e}).")

        raw_layer_weights = getattr(t_args, "rvq_layer_loss_weights", None)
        if raw_layer_weights is not None:
            if getattr(raw_model, "is_symbolic", False) or getattr(args, "model_mode", "") != "chunk":
                raise ValueError(
                    "rvq_layer_loss_weights is currently supported only for non-symbolic 'chunk' models, "
                    f"got model_mode={getattr(args, 'model_mode', None)!r}."
                )
            expected_layers = int(getattr(raw_model, "vq_layers", 0))
            if len(raw_layer_weights) != expected_layers:
                raise ValueError(
                    f"rvq_layer_loss_weights length ({len(raw_layer_weights)}) must equal "
                    f"model.vq_layers ({expected_layers})."
                )
            criterion: nn.Module = LayerWeightedCrossEntropyLoss(
                layer_weights=raw_layer_weights,
                vq_groups=int(raw_model.vq_groups),
                token_offset=int(raw_model.token_offset),
                ignore_index=PAD_TOKEN_ID,
            ).to(self.device)
            if self.local_rank == 0:
                print(f"[MORTM5TrainSet] Using LayerWeightedCrossEntropyLoss weights={raw_layer_weights}")
        else:
            criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN_ID).to(self.device)

        super().__init__(
            criterion=criterion,
            optimizer=optimizer,
            t_args=t_args,
            m_args=args,
            calc_val_loss_tokens=calc_val_loss_tokens,
        )
        self.all_tokens = torch.tensor(0, device=self.device, dtype=torch.long)
        self.optimizer_steps = 0
        self.last_val_layer_losses: dict[str, float] = {}

    def attach_datasets(
        self,
        train_memmap_dataset: MORTM5MemmapDataset,
        val_memmap_dataset: MORTM5MemmapDataset,
    ) -> None:
        self.train_memmap_dataset = train_memmap_dataset
        self.val_memmap_dataset = val_memmap_dataset

    def pre_processing(self, pack, progress) -> Dataset:
        """
        _prefetched_outer_batches のバックグラウンドスレッド上で
        1 Outer Batch 分のウィンドウを MORTM5MemmapDataset から先読みスライスする。
        """
        windows: list[Tensor] = []
        for item in pack:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                split_name, win_idx = item[0], int(item[1])
                ds = self.val_memmap_dataset if split_name == "val" else self.train_memmap_dataset
            else:
                win_idx = int(item)
                ds = self.train_memmap_dataset
            if ds is None:
                raise RuntimeError("MORTM5TrainSet memmap dataset is not attached.")
            windows.append(ds[win_idx])
        return MORTM5WindowSubsetDataset(windows)

    def epoch_fc(self, model, pack, progress):
        """
        Inner Loader から渡されたミニバッチの順伝播を実行し (logits_2d, targets_1d) を返す。
        - model_mode == "flat" (AblationTransformer1):
            input_ids [B, S-1], targets [B, S-1] -> logits [B*(S-1), V], targets [B*(S-1)]
        - model_mode == "grouped" (AblationTransformer2):
            input_ids [B, S-G], targets [B, S-G] -> to_local_targets -> logits [B*T_soft*G, V_local], targets [B*T_soft*G]
        """
        if isinstance(pack, (tuple, list)) and len(pack) == 3:
            input_ids, targets, padding_mask = pack
            input_ids = input_ids.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            padding_mask = padding_mask.to(self.device, non_blocking=True)
        else:
            seq = pack.to(self.device, non_blocking=True)
            unit_w = max(1, int(getattr(self.args, "step_unit_width", 1)))
            if unit_w > 1:
                shift = unit_w if seq.dim() == 2 else 1
                input_ids = seq[:, :-shift].contiguous()
                targets = seq[:, shift:].contiguous()
                grouped_in = (
                    input_ids.reshape(input_ids.size(0), -1, unit_w)
                    if input_ids.dim() == 2
                    else input_ids
                )
                padding_mask = (grouped_in != PAD_TOKEN_ID).any(dim=-1)
            else:
                input_ids = seq[:, :-1].contiguous()
                targets = seq[:, 1:].contiguous()
                padding_mask = input_ids != PAD_TOKEN_ID

        if model.training:
            self.all_tokens += torch.sum(input_ids != PAD_TOKEN_ID)

        raw_model = model.module if hasattr(model, "module") else model
        raw_model = getattr(raw_model, "_orig_mod", raw_model)
        if hasattr(raw_model, "format_training_targets"):
            target_flat = raw_model.format_training_targets(targets, ignore_index=PAD_TOKEN_ID)
        elif self.args.model_mode == "grouped":
            target_flat = raw_model.to_local_targets(targets, ignore_index=PAD_TOKEN_ID).reshape(-1).long()
        else:
            target_flat = targets.reshape(-1).long()

        if getattr(raw_model, "accepts_training_targets", False) or self.args.model_mode in ("grouped", "chunk"):
            logits: Tensor = model(
                x=input_ids,
                padding_mask=padding_mask,
                is_causal=True,
                targets=targets,
            )
        else:
            logits = model(x=input_ids, padding_mask=padding_mask, is_causal=True)
        if logits.is_cuda and torch.is_autocast_enabled() and logits.dtype == torch.bfloat16:
            logits_flat = logits.reshape(-1, logits.size(-1))
        else:
            logits_flat = logits.reshape(-1, logits.size(-1)).to(device=self.device, dtype=torch.float32)
        return logits_flat, target_flat

    def view_logs(self, epoch, sum_epoch, seq_count, all_pac, mini_seq_count, mini_seq_pac, loss, lr, verif_loss, tokens):
        progress_bar_with_minibatch(
            self.local_rank,
            epoch,
            sum_epoch,
            seq_count,
            all_pac,
            mini_seq_count,
            mini_seq_pac,
            loss,
            lr,
            verif_loss,
            tokens,
        )

    def optional_logging(self, val_loss, step):
        global_tokens = self.get_synced_tokens()
        unit_w = max(1, int(getattr(self.args, "step_unit_width", 1)))
        seq_steps = global_tokens // unit_w

        if self.local_rank == 0:
            log_data = {
                "axis/val_loss": val_loss,
                "axis/tokens": global_tokens,
                "axis/seq_steps": seq_steps,
                "axis/flops": 6 * self.active_params * seq_steps,
                "trainer/global_step": step,
            }
            for l_key, l_val in getattr(self, "last_val_layer_losses", {}).items():
                log_data[f"val/loss_{l_key}"] = float(l_val)
            if "L0" in getattr(self, "last_val_layer_losses", {}):
                l0_v = float(self.last_val_layer_losses["L0"])
                if math.isfinite(l0_v) and 0.0 <= l0_v < 50.0:
                    log_data["val/ppl_L0"] = math.exp(l0_v)
            if wandb.run is not None:
                wandb.log(log_data)




def _send_prediction_end_time(message, loader_len, begin_time, end_time,
                              vocab_size: int, num_epochs: int, trans_layer, num_heads, d_model,
                              dim_feedforward, dropout, position_length):
    t = end_time - begin_time
    end_time_progress = (t * loader_len * num_epochs) / 3600
    message.send_message("終了見込みについて",
                         f"現在学習が進行しています。\n"
                         f"今回設定したパラメータに基づいて終了時刻を計算しました。\n"
                         f"ボキャブラリーサイズ:{vocab_size}\n"
                         f"エポック回数:{num_epochs}\n"
                         f"Transformerのレイヤー層:{trans_layer}\n"
                         f"Modelの次元数:{d_model}\n"
                         f"シーケンスの長さ:{dim_feedforward}\n"
                         f"ドロップアウト:{dropout}\n"
                         f"\n\n シーケンスの1回目の処理が終了しました。かかった時間は{t:.1f}秒でした。\n"
                         f"終了見込み時間は{end_time_progress:.2f}時間です"
                         )

def _get_padding_mask(input_ids, progress: LearningProgress, device: torch.device):
    pad_id = (input_ids != 0).to(torch.float)
    padding_mask = pad_id.to(device)
    return padding_mask

def find_files(root_folder, extension: str):
    direc = []
    midi_files = []
    for dirpath, _, filenames in os.walk(root_folder):
        for fname in filenames:
            if fname.lower().endswith(extension):
                direc.append(dirpath + os.sep)
                midi_files.append(fname)
    
    # DDP環境での同一順序を保証するためソートする
    combined = sorted(zip(direc, midi_files))
    if not combined:
        return [], []
    direc, midi_files = zip(*combined)
    return list(direc), list(midi_files)

def _set_train_data(directory, datasets, mortm_datasets, *args):
    loss_count = 0
    count = 0
    dataset_length = 0
    loss_data = 0
    for i in range(len(datasets)):
        count += 1
        np_load_data = np.load(f"{directory[i]}/{datasets[i]}", allow_pickle=True)

        if len(np_load_data) > loss_data:
            dataset_length += mortm_datasets.add_data(np_load_data, *args)
        else:
            loss_count += 1
    return mortm_datasets

def _set_train_data_preloading(directory, datasets, mortm_datasets, *args):
    mortm_datasets.add_data(directory, datasets)
    return mortm_datasets

def find_files_with_json(path: str, min_idx=0):
    with open(path, "r") as f:
        json_data = json.load(f)

    path_list = []
    selected_data = json_data[min_idx:]

    for item in selected_data:
        if isinstance(item, list):
            path_list.extend(item)
        else:
            path_list.append(item)

    directories = [os.path.dirname(p) for p in path_list]
    file_names = [os.path.basename(p) for p in path_list]

    # DDP環境での同一順序を保証するためソートする
    combined = sorted(zip(directories, file_names))
    if not combined:
        return [], []
    directories, file_names = zip(*combined)
    return list(directories), list(file_names)


def _paths_from_directory_and_filename(directory: list[str], filename: list[str]) -> list[str]:
    return [os.path.join(directory[i], filename[i]) for i in range(len(directory))]


def _collect_grouped_paths(root_directory) -> tuple[list[list[str]], list[str]]:
    if isinstance(root_directory, str):
        if root_directory.endswith(".json"):
            directory, filename = find_files_with_json(root_directory)
        else:
            directory, filename = find_files(root_directory, '.npz')
        return [_paths_from_directory_and_filename(directory, filename)], [root_directory]

    if isinstance(root_directory, (tuple, list)):
        grouped_paths: list[list[str]] = []
        dataset_names: list[str] = []
        for root in root_directory:
            if root.endswith(".json"):
                directory, filename = find_files_with_json(root)
            else:
                directory, filename = find_files(root, '.npz')
            grouped_paths.append(_paths_from_directory_and_filename(directory, filename))
            dataset_names.append(root)
        return grouped_paths, dataset_names

    directory, filename = root_directory
    return [_paths_from_directory_and_filename(directory, filename)], ["provided_paths"]


def _build_preloading_dataset(grouped_paths: list[list[str]], progress: LearningProgress, dataset_names: Optional[list[str]] = None):
    mortm_dataset = PreLoadingDatasets(progress)

    for dataset_id, paths in enumerate(grouped_paths):
        dataset_name = dataset_names[dataset_id] if dataset_names is not None and dataset_id < len(dataset_names) else None
        mortm_dataset.add_paths(paths, dataset_id=dataset_id, dataset_name=dataset_name)

    return mortm_dataset


def _validate_grouped_paths_exist(grouped_paths: list[list[str]], dataset_names: Optional[list[str]] = None, preview_limit: int = 3):
    missing_reports: list[str] = []

    for dataset_id, paths in enumerate(grouped_paths):
        dataset_name = dataset_names[dataset_id] if dataset_names is not None and dataset_id < len(dataset_names) else f"dataset_{dataset_id}"
        missing_paths = [path for path in paths if not os.path.exists(path)]

        if not missing_paths:
            continue

        preview = "\n".join(f"  - {path}" for path in missing_paths[:preview_limit])
        remain = len(missing_paths) - min(len(missing_paths), preview_limit)
        remain_text = f"\n  ... and {remain} more" if remain > 0 else ""
        missing_reports.append(
            f"[{dataset_name}] missing {len(missing_paths)} / {len(paths)} files:\n{preview}{remain_text}"
        )

    if missing_reports:
        raise FileNotFoundError(
            "Dataset JSON contains paths that do not exist on this machine.\n"
            + "\n".join(missing_reports)
        )

def collate_fn(batch):
    src = pad_sequence(batch, batch_first=True, padding_value=0)
    return src

def collate_fn_with_tgt(batch):
    tgt_list = [item[1] for item in batch]
    src = pad_sequence([item[0] for item in batch], batch_first=True, padding_value=0)
    tgt = torch.tensor(tgt_list, device=src.device)
    return src, tgt

def save_path_json(name, val_loader: DataLoader, save_directory, version):
    paths = _extract_all_paths_from_dataset(val_loader.dataset)
    with open(f"{save_directory}/{name}_paths_{version}.json", "w") as f:
        json.dump(paths, f, indent=4)


def _format_large_count(value: int) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.2f}K"
    return str(value)


def _dataset_label(name: str) -> str:
    return os.path.basename(name.rstrip("/")) or name


def _print_loader_summary(train_loader: DataLoader, val_loader: DataLoader, train_args: TrainArgs, world_size: int):
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset
    global_outer_batch = train_args.big_batch_size * world_size

    print(
        f"[Train Setup] world_size={world_size} outer_batch/rank={train_args.big_batch_size} "
        f"global_outer_batch={global_outer_batch} inner_batch={train_args.batch_size} "
        f"accumulation={train_args.accumulation_steps} epochs={train_args.num_epochs}"
    )
    print(
        f"[Train Setup] train_outer_batches={len(train_loader)} val_outer_batches={len(val_loader)} "
        f"train_samples={_format_large_count(len(train_dataset))} val_samples={_format_large_count(len(val_dataset))}"
    )

    batch_sampler = getattr(train_loader, "batch_sampler", None)
    if not isinstance(batch_sampler, DatasetBatchAllocationDistributedBatchSampler):
        return

    dataset_names = _extract_all_dataset_names_from_dataset(train_dataset)
    inner_counts = _allocate_counts(train_args.batch_size, train_args.dataset_batch_allocation)
    print(
        f"[Train Setup] inner_mix="
        + ", ".join(
            f"{dataset_id}:{count}" for dataset_id, count in enumerate(inner_counts) if count > 0
        )
    )
    for dataset_id, train_indices in sorted(batch_sampler.grouped_indices.items()):
        name = _dataset_label(dataset_names[train_indices[0]]) if train_indices else f"dataset_{dataset_id}"
        sample_count = len(train_indices)
        pack_count_per_rank = batch_sampler.per_rank_batch_counts[dataset_id]
        global_pack_count = batch_sampler.global_batch_counts[dataset_id]
        required = batch_sampler.required_batches_per_dataset[dataset_id]
        weight = batch_sampler.dataset_batch_allocation[dataset_id]
        seen_global_samples = batch_sampler.total_batches * global_pack_count
        repeat_factor = seen_global_samples / sample_count if sample_count > 0 else 0.0
        print(
            f"[Train Setup] dataset[{dataset_id}] {name}: weight={weight} "
            f"train_npz={_format_large_count(sample_count)} npz/rank/big_batch={pack_count_per_rank} "
            f"big_batches/epoch={batch_sampler.total_batches} min_big_batches_to_cover={required} "
            f"repeat_factor={repeat_factor:.2f}x"
        )


def _print_epoch_summary(epoch: int, train_args: TrainArgs, train_loader: DataLoader, optimizer_step: int):
    print(
        f"\n[Epoch {epoch + 1}/{train_args.num_epochs}] "
        f"outer_batches={len(train_loader)} optimizer_steps_so_far={optimizer_step}"
    )


def update_log(model, writer, global_step):
    for name, param in model.named_parameters():
        if param.grad is not None:
            writer.add_scalar(f"params_mean/{name}", param.grad.mean(), global_step)
            writer.add_scalar(f"params_std/{name}", param.grad.std(), global_step)
            writer.add_scalar(f"Parameter Norm/{name}", param.grad.norm(), global_step)

def _print_moe_stats(model: nn.Module, optimizer_step: int, local_rank: int = 0):
    if local_rank != 0:
        return
    raw_model = model.module if hasattr(model, "module") else model
    gates = [m for m in raw_model.modules() if isinstance(m, Gate)]
    if not gates:
        return

    print(f"\n\033[36m[MOE_STATS]\033[0m Routing Stats (Step {optimizer_step}):")
    for g in gates:
        s = g.routing_stats()
        b_gap = f"{s['bias_per_gap']:.2f}" if math.isfinite(s['bias_per_gap']) else "N/A"
        gap = f"{s['boundary_gap']:.4f}" if math.isfinite(s['boundary_gap']) else "N/A"
        distort = f"{s['distortion'] * 100:.1f}%" if math.isfinite(s['distortion']) else "N/A"
        aff = f"{s['affinity_loss']:.4f}" if math.isfinite(s['affinity_loss']) else "N/A"
        print(
            f"  [L{s['layer']:02d}] "
            f"CV={s['cv']:.3f} | "
            f"TempCV={s['temporal_cv']:.3f} | "
            f"Gap={gap} | "
            f"Bias/Gap={b_gap} | "
            f"Distort={distort} | "
            f"AffLoss={aff} | "
            f"Dead={s['dead_now']}/{g.n_exp}"
        )


def progress_bar(epoch, sum_epoch, sequence, batch_size, loss, lr, verif_loss):
    per = sequence / batch_size * 100
    block = int(per / 100 * 50)
    color_bar = "\033[32m"
    bar = f" {color_bar}{'#' * block}\033[31m{'-' * (50 - block)}\033[0m"
    print(f"\r learning Epoch {epoch + 1}/{sum_epoch} [{bar}] {per:.2f}%  loss:{loss:.4f} Lr:{lr}  verification loss:{verif_loss: .4f}", end="")

def progress_bar_with_minibatch(rank, epoch, sum_epoch, seq_count, all_pac, mini_seq_count, mini_seq_pac, loss, lr, verif_loss, tokens):
    big_per = seq_count / all_pac * 100
    block = int(big_per / 100 * 50)
    color_bar = "\033[32m"
    big_bar = f" {color_bar}{'#' * block}\033[31m{'-' * (50 - block)}\033[0m"

    mini_per = mini_seq_count / mini_seq_pac * 100
    mini_block = int(mini_per / 100 * 20)
    mini_bar = f"{color_bar}{'#' * mini_block}\033[31m{'-' * (20 - mini_block)} \033[0m"
    lr_text = f"{lr:.3e}" if isinstance(lr, (int, float)) else str(lr)

    print(
        f"\r [Rank{rank}] Epoch {epoch + 1}/{sum_epoch} "
        f"Outer {seq_count}/{all_pac} [{big_bar}] {big_per:.2f}%  "
        f"Inner {mini_seq_count}/{mini_seq_pac} [{mini_bar}] {mini_per:.2f}%  "
        f"loss:{loss:.4f} lr:{lr_text} val:{verif_loss:.4f} tokens:{_format_large_count(tokens)}",
        end=""
    )


def path_pack_collate_fn(batch):
    paths = [item[0] for item in batch]
    dataset_ids = [int(item[1]) for item in batch]
    return paths, dataset_ids


def _detach_state_to_cpu(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().to(device="cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _detach_state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_detach_state_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_detach_state_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def get_inner_loader(
    dataset: Dataset,
    batch_size: int,
    collate_fn=None,
    dataset_batch_allocation: Optional[list[int]] = None,
    drop_last: Optional[bool] = None,
    shuffle: bool = True,
    generator: Optional[torch.Generator] = None,
):
    if dataset_batch_allocation is not None:
        batch_sampler = MixedSequenceBatchSampler(
            dataset,
            batch_size=batch_size,
            dataset_batch_allocation=dataset_batch_allocation,
            shuffle=shuffle,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
        return loader, batch_sampler

    effective_drop_last = (len(dataset) >= batch_size) if drop_last is None else bool(drop_last)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, max(1, len(dataset))),
        shuffle=shuffle,
        collate_fn=collate_fn,
        drop_last=effective_drop_last,
        num_workers=0,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, None

def get_data_loader(t_args: TrainArgs, mortm_dataset: tuple | Dataset, shuffle=True, collate_fn=None):
    if isinstance(mortm_dataset, Dataset):
        if t_args.dataset_batch_allocation is not None:
            train_dataset, val_dataset = _split_dataset_by_dataset_id(mortm_dataset, t_args.train_dataset_split)
        else:
            train_size, val_size = _compute_split_sizes(len(mortm_dataset), t_args.train_dataset_split)

            # 全 rank で同じ split になるよう固定シード
            generator = torch.Generator().manual_seed(42)
            train_dataset, val_dataset = random_split(
                mortm_dataset,
                [train_size, val_size],
                generator=generator
            )
    else:
        train_dataset, val_dataset = mortm_dataset

    train_sampler = None
    train_batch_sampler = None
    if t_args.dataset_batch_allocation is not None:
        train_batch_sampler = DatasetBatchAllocationDistributedBatchSampler(
            train_dataset,
            batch_size=t_args.big_batch_size,
            dataset_batch_allocation=t_args.dataset_batch_allocation,
            shuffle=shuffle,
        )
    else:
        train_sampler = _build_distributed_sampler(train_dataset, shuffle=shuffle)

    val_sampler = _build_distributed_sampler(val_dataset, shuffle=False)

    outer_collate_fn = path_pack_collate_fn if _supports_dataset_ids(train_dataset) else collate_fn

    if train_batch_sampler is not None:
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=0,
            collate_fn=outer_collate_fn,
        )
    else:
        use_local_shuffle = (train_sampler is None and bool(shuffle))
        outer_gen = torch.Generator().manual_seed(42) if use_local_shuffle else None
        train_loader = DataLoader(
            train_dataset,
            batch_size=t_args.big_batch_size,
            sampler=train_sampler,
            shuffle=use_local_shuffle,
            num_workers=0,
            collate_fn=outer_collate_fn,
            generator=outer_gen,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=t_args.big_batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=0,
        collate_fn=outer_collate_fn,
    )

    return train_loader, val_loader

def get_verification_loss(model: nn.Module, val_loader: DataLoader, criterion: nn.Module, progress: LearningProgress,
                          trainer, train_args: TrainArgs, coll_fn=None):
    model.eval()

    device = torch.device(f"cuda:{trainer.local_rank}") if torch.cuda.is_available() else progress.get_device()

    if isinstance(trainer, MORTM5TrainSet):
        acc_dtype = torch.float64 if device.type in ("cuda", "cpu") else torch.float32
        val_loss_sum = torch.zeros((), device=device, dtype=acc_dtype)
        val_valid_tokens = torch.zeros((), device=device, dtype=torch.long)
        raw_val_model = model.module if hasattr(model, "module") else model
        raw_val_model = getattr(raw_val_model, "_orig_mod", raw_val_model)
        num_rvq_layers = (
            0
            if bool(getattr(raw_val_model, "is_symbolic", False))
            else max(0, int(getattr(raw_val_model, "vq_layers", 0)))
        )
        has_layer_stats = num_rvq_layers > 0 and hasattr(raw_val_model, "compute_rvq_layer_loss_stats")
        val_layer_loss_sums = (
            torch.zeros(num_rvq_layers, device=device, dtype=acc_dtype) if has_layer_stats else None
        )
        val_layer_tok_counts = (
            torch.zeros(num_rvq_layers, device=device, dtype=torch.long) if has_layer_stats else None
        )
        effective_coll_fn = coll_fn or MORTM5Collate(
            mode=trainer.args.model_mode,
            vq_groups=trainer.args.step_unit_width,
            pad_token_id=PAD_TOKEN_ID,
        )
        max_micro_steps = max(0, int(getattr(train_args, "max_micro_steps", 0) or 0))
        bs = max(1, int(train_args.batch_size))
        unit_width = max(1, int(getattr(trainer.args, "step_unit_width", 1)))
        packer = (
            DynamicStepBatchPacker(
                max_micro_steps=max_micro_steps,
                max_batch_size=bs,
                unit_width=unit_width,
                pad_token_id=PAD_TOKEN_ID,
            )
            if max_micro_steps > 0
            else None
        )
        chunk_segs = bs * max(1, int(train_args.accumulation_steps))

        with torch.no_grad():
            for pack in val_loader:
                pre_processing_dataset: Dataset = trainer.pre_processing(pack, progress)
                n_items = len(pre_processing_dataset)
                if n_items == 0:
                    del pre_processing_dataset, pack
                    gc.collect()
                    continue

                if packer is not None:
                    for pos in range(0, n_items, chunk_segs):
                        items = [pre_processing_dataset[i] for i in range(pos, min(n_items, pos + chunk_segs))]
                        step_pack = packer.pack_sequences(
                            items,
                            collate_fn=effective_coll_fn,
                            pin_memory=(device.type == "cuda"),
                        )
                        for sub_pack in step_pack.sub_batches:
                            cur_bs = int(sub_pack[0].size(0)) if isinstance(sub_pack, (tuple, list)) else int(sub_pack.size(0))
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                                logits_flat, target_flat = trainer.epoch_fc(model, sub_pack, progress)
                            valid_cnt = (target_flat != PAD_TOKEN_ID).sum()
                            with torch.autocast(device_type=device.type, enabled=False):
                                sum_loss = F.cross_entropy(
                                    logits_flat.float(),
                                    target_flat,
                                    ignore_index=PAD_TOKEN_ID,
                                    reduction="sum",
                                )
                                if val_layer_loss_sums is not None and val_layer_tok_counts is not None:
                                    l_stats = raw_val_model.compute_rvq_layer_loss_stats(
                                        logits_flat, target_flat, batch_size=cur_bs, ignore_index=PAD_TOKEN_ID
                                    )
                                    if l_stats is not None:
                                        val_layer_loss_sums += l_stats[0].to(dtype=acc_dtype)
                                        val_layer_tok_counts += l_stats[1].to(dtype=torch.long)
                            val_loss_sum += sum_loss.to(dtype=acc_dtype)
                            val_valid_tokens += valid_cnt
                            del sub_pack, logits_flat, target_flat, sum_loss
                else:
                    inner_loader, inner_sampler = get_inner_loader(
                        pre_processing_dataset,
                        bs,
                        effective_coll_fn,
                        dataset_batch_allocation=train_args.dataset_batch_allocation,
                        drop_last=False,
                        shuffle=False,
                    )
                    if inner_sampler is not None and hasattr(inner_sampler, "set_epoch"):
                        inner_sampler.set_epoch(0)

                    for pack2 in inner_loader:
                        cur_bs = int(pack2[0].size(0)) if isinstance(pack2, (tuple, list)) else int(pack2.size(0))
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                            logits_flat, target_flat = trainer.epoch_fc(model, pack2, progress)
                        valid_cnt = (target_flat != PAD_TOKEN_ID).sum()
                        with torch.autocast(device_type=device.type, enabled=False):
                            sum_loss = F.cross_entropy(
                                logits_flat.float(),
                                target_flat,
                                ignore_index=PAD_TOKEN_ID,
                                reduction="sum",
                            )
                            if val_layer_loss_sums is not None and val_layer_tok_counts is not None:
                                l_stats = raw_val_model.compute_rvq_layer_loss_stats(
                                    logits_flat, target_flat, batch_size=cur_bs, ignore_index=PAD_TOKEN_ID
                                )
                                if l_stats is not None:
                                    val_layer_loss_sums += l_stats[0].to(dtype=acc_dtype)
                                    val_layer_tok_counts += l_stats[1].to(dtype=torch.long)
                        val_loss_sum += sum_loss.to(dtype=acc_dtype)
                        val_valid_tokens += valid_cnt
                        del pack2, logits_flat, target_flat, sum_loss
                    del inner_loader, inner_sampler

                del pre_processing_dataset, pack
                gc.collect()

        if _is_dist_ready():
            dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_valid_tokens, op=dist.ReduceOp.SUM)
            if val_layer_loss_sums is not None and val_layer_tok_counts is not None:
                dist.all_reduce(val_layer_loss_sums, op=dist.ReduceOp.SUM)
                dist.all_reduce(val_layer_tok_counts, op=dist.ReduceOp.SUM)

        layer_dict: dict[str, float] = {}
        if val_layer_loss_sums is not None and val_layer_tok_counts is not None:
            sums_cpu = val_layer_loss_sums.detach().cpu().tolist()
            cnts_cpu = val_layer_tok_counts.detach().cpu().tolist()
            for l_i, (s_v, c_v) in enumerate(zip(sums_cpu, cnts_cpu)):
                if int(c_v) > 0:
                    layer_dict[f"L{l_i}"] = float(s_v) / float(c_v)
        trainer.last_val_layer_losses = layer_dict
        if trainer.local_rank == 0 and layer_dict:
            parts_str = ", ".join(f"{k}={v:.4f}" for k, v in layer_dict.items())
            l0_ppl_str = (
                f" (L0_ppl={math.exp(layer_dict['L0']):.3f})"
                if "L0" in layer_dict and math.isfinite(layer_dict["L0"]) and 0.0 <= layer_dict["L0"] < 50.0
                else ""
            )
            print(f"[MORTM5 Val RVQ Layer Loss] {parts_str}{l0_ppl_str}", flush=True)

        model.train()
        total_toks = int(val_valid_tokens.item())
        if total_toks <= 0:
            return 0.0
        return float(val_loss_sum.item()) / float(total_toks)

    val_loss = torch.tensor(0.0, device=device)
    all_count = torch.tensor(0.0, device=device)

    with torch.no_grad():
        for pack in val_loader:
            pre_processing_dataset: Dataset = trainer.pre_processing(pack, progress)

            if len(pre_processing_dataset) == 0:
                del pre_processing_dataset, pack
                gc.collect()
                continue

            inner_loader, inner_sampler = get_inner_loader(
                pre_processing_dataset,
                train_args.batch_size,
                coll_fn,
                dataset_batch_allocation=train_args.dataset_batch_allocation,
            )

            if inner_sampler is not None and hasattr(inner_sampler, "set_epoch"):
                inner_sampler.set_epoch(0)

            for pack2 in inner_loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    r_pack = trainer.epoch_fc(model, pack2, progress)
                    loss = trainer.get_eval_loss(*r_pack)

                val_loss += loss.detach()
                all_count += 1

                del pack2, r_pack, loss

            del inner_loader, inner_sampler, pre_processing_dataset, pack
            gc.collect()

    if _is_dist_ready():
        dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_count, op=dist.ReduceOp.SUM)

    model.train()

    if all_count.item() == 0:
        return 0.0

    return (val_loss / all_count).item()


def _save_checkpoint(
    checkpoint_path: str,
    trainer: AbstractTrainSet,
    epoch: int,
    outer_batch_idx: int,
    total_outer_batches: int,
    optimizer_step: int,
    verification_loss: float,
    model_name: str,
    version: str,
    wandb_run_id: Optional[str] = None,
    inner_step_idx: int = 0,
):
    """
    トレーニングの全状態（モデル重み、Optimizer、Scheduler、ウォームアップ・ステップ数、
    ビッグバッチ進捗、トークン数、RNG状態、W&B Run ID）をアトミックに上書き保存する。
    一時ファイル（.tmp）に書き出してから置換することで、書き込み中のクラッシュによる破損を防ぐ。
    """
    raw_model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model

    rng_states = {
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }

    all_tokens_val = trainer.all_tokens.item() if isinstance(trainer.all_tokens, Tensor) else int(trainer.all_tokens)

    w_id = wandb_run_id
    if w_id is None and wandb.run is not None:
        w_id = getattr(wandb.run, "id", None)

    checkpoint_data = {
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "scheduler_state_dict": trainer.scheduler.state_dict() if trainer.scheduler is not None else None,
        "epoch": int(epoch),
        "outer_batch_idx": int(outer_batch_idx),
        "inner_step_idx": int(inner_step_idx),
        "total_outer_batches": total_outer_batches,
        "optimizer_step": optimizer_step,
        "all_tokens": all_tokens_val,
        "last_val_calc_tokens": trainer.last_val_calc_tokens,
        "verification_loss": verification_loss,
        "rng_states": rng_states,
        "wandb_run_id": w_id,
        "model_name": model_name,
        "version": version,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    os.makedirs(checkpoint_dir, exist_ok=True)
    tmp_path = checkpoint_path + ".tmp"
    torch.save(checkpoint_data, tmp_path)
    os.replace(tmp_path, checkpoint_path)


def _upgrade_pth_to_checkpoint_path(path: str) -> str:
    if not path.endswith(".pth"):
        return path
    candidates = [path[:-4] + ".checkpoint.pt"]
    if path.endswith("_latest.pth"):
        candidates.append(path[: -len("_latest.pth")] + ".checkpoint.pt")
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return path


def _load_checkpoint(
    checkpoint_path: str,
    trainer: AbstractTrainSet,
    device: torch.device,
) -> dict:
    """
    チェックポイントファイルから全状態を復元する。
    モデル重み、Optimizer、Scheduler（ウォームアップ数含む）、トークン数、ステップ数、乱数状態を復元。
    """
    checkpoint_path = _upgrade_pth_to_checkpoint_path(checkpoint_path)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_path}' is weights-only (missing 'model_state_dict' / 'optimizer_state_dict'); "
            f"resume requires a full '.checkpoint.pt' file."
        )
    if ckpt.get("optimizer_state_dict") is None:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_path}' has optimizer_state_dict=None; cannot warm-restart without optimizer state."
        )

    # 1. モデル重みの復元
    raw_model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    raw_model.load_state_dict(ckpt["model_state_dict"])

    # MoE Gate 内部の _flush_count カウンタを optimizer_step に同期
    opt_step = int(ckpt.get("optimizer_step", 0))
    for m in raw_model.modules():
        if hasattr(m, "_flush_count"):
            m._flush_count = opt_step

    # 2. Optimizer の復元
    trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    # 3. Scheduler（ウォームアップ・ステップ進行 & Warm-Restart 時の新スケジュール再評価）の復元
    if trainer.scheduler is not None:
        sched = trainer.scheduler
        base_lr = float(getattr(trainer.t_args, "lr_param", 1e-3))
        if hasattr(sched, "lr_lambdas") and getattr(sched, "lr_lambdas", None):
            base_lrs = [base_lr for _ in trainer.optimizer.param_groups]
            sched.base_lrs = list(base_lrs)
            sched.last_epoch = opt_step
            new_lrs = [
                b_lr * float(lmbda(opt_step))
                for b_lr, lmbda in zip(base_lrs, sched.lr_lambdas)
            ]
            for pg, lr_val, b_lr in zip(trainer.optimizer.param_groups, new_lrs, base_lrs):
                pg["initial_lr"] = b_lr
                pg["lr"] = lr_val
            sched._last_lr = list(new_lrs)
        elif ckpt.get("scheduler_state_dict") is not None:
            sched.load_state_dict(ckpt["scheduler_state_dict"])

    # 4. カウンタ・トークン数の復元
    if isinstance(trainer.all_tokens, Tensor):
        trainer.all_tokens.fill_(ckpt.get("all_tokens", 0))
    else:
        trainer.all_tokens = ckpt.get("all_tokens", 0)

    trainer.last_val_calc_tokens = ckpt.get("last_val_calc_tokens", 0)
    trainer.optimizer_steps = ckpt.get("optimizer_step", 0)

    # 5. 乱数状態（RNG States）の復元
    # 5. 乱数状態（RNG States）の復元
    rng_states = ckpt.get("rng_states")
    if rng_states is not None:
        if "torch_rng" in rng_states and rng_states["torch_rng"] is not None:
            t_rng = rng_states["torch_rng"]
            if isinstance(t_rng, torch.Tensor):
                t_rng = t_rng.cpu().byte()
            torch.set_rng_state(t_rng)
        if "cuda_rng" in rng_states and rng_states["cuda_rng"] is not None and torch.cuda.is_available():
            try:
                c_rng = [s.cpu().byte() if isinstance(s, torch.Tensor) else s for s in rng_states["cuda_rng"]]
                torch.cuda.set_rng_state_all(c_rng)
            except Exception:
                pass
        if "numpy_rng" in rng_states and rng_states["numpy_rng"] is not None:
            np.random.set_state(rng_states["numpy_rng"])
        if "python_rng" in rng_states and rng_states["python_rng"] is not None:
            random.setstate(rng_states["python_rng"])

    return ckpt


def _prefetched_outer_batches(train_loader, trainer, progress, skip_until: int = 0):
    """Outer バッチの前処理を1つ先読みしながら (pack_idx, pack, dataset) を yield する。

    従来は「前処理(CPU) -> 学習(GPU) -> 前処理(CPU) -> ...」と直列だったため、
    前処理の間 GPU が完全に停止していた。実測では 183秒周期のうち 30秒(16.4%)が
    GPU アイドルで、同時に 12W <-> 236W の負荷ステップを 3分ごとに作り出していた。

    次の Outer バッチの前処理を裏で走らせることで、
      - GPU のアイドル区間が消える(スループット改善)
      - 電源から見た負荷ステップが平坦化する
    の両方が得られる。

    メモリは常に最大2バッチ分を保持する。pre_processing を uint8 化した後なら
    1バッチ約6.6GB なので 2つでも約13GB に収まる(float32 のままでは 54GB 必要で破綻する)。
    """
    it = enumerate(train_loader)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preproc")

    def _submit(idx, pk):
        return (idx, pk, pool.submit(trainer.pre_processing, pk, progress))

    try:
        pending = None
        # resume 時の読み飛ばし。ここでは前処理を走らせない。
        for pack_idx, pack in it:
            if pack_idx < skip_until:
                continue
            pending = _submit(pack_idx, pack)
            break

        while pending is not None:
            idx, pk, fut = pending

            # 「今のバッチを待つ」前に「次のバッチ」を投入しておく。
            # ワーカーは1本なので、次の前処理は今の前処理が終わってから走り、
            # 呼び出し側が学習している間に進行する。
            nxt = None
            for n_idx, n_pack in it:
                nxt = _submit(n_idx, n_pack)
                break

            yield idx, pk, fut.result()
            pending = nxt
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def self_turing(model_name, train_args: TrainArgs, save_directory, trainer: AbstractTrainSet,
                train_loader: DataLoader, val_loader: DataLoader,
                message: Messenger, progress: LearningProgress,
                writer, coll_fn=None, resume: bool = True,
                resume_checkpoint_path: Optional[str] = None, version: str = ""):

    model = trainer.model
    criterion = trainer.criterion
    optimizer = trainer.optimizer
    scheduler = trainer.scheduler

    local_rank = trainer.local_rank
    world_size = trainer.world_size

    mail_bool = True
    epoch1_end = False
    all_count = 1
    optimizer_step = 0
    verification_loss = 0.0
    start_epoch = 0
    resume_outer_batch_idx = 0
    resume_inner_step_idx = 0

    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else progress.get_device()
    checkpoint_path = f"{save_directory}/{model_name}.checkpoint.pt"
    explicit_external_ckpt = (
        resume_checkpoint_path is not None
        and os.path.abspath(resume_checkpoint_path) != os.path.abspath(checkpoint_path)
    )
    load_ckpt_path = checkpoint_path
    if explicit_external_ckpt and not os.path.exists(checkpoint_path):
        load_ckpt_path = _upgrade_pth_to_checkpoint_path(resume_checkpoint_path)

    # チェックポイント存在確認とDDPプロセス間共有
    has_checkpoint = False
    should_check_ckpt = bool(resume) or explicit_external_ckpt
    if should_check_ckpt:
        if local_rank == 0:
            has_checkpoint = os.path.isfile(load_ckpt_path)
        if _is_dist_ready():
            obj = [has_checkpoint]
            dist.broadcast_object_list(obj, src=0)
            has_checkpoint = obj[0]
        if explicit_external_ckpt and not os.path.exists(checkpoint_path) and not has_checkpoint:
            raise FileNotFoundError(
                f"Explicit resume_checkpoint_path not found: {resume_checkpoint_path} (resolved: {load_ckpt_path})"
            )

    if has_checkpoint:
        if local_rank == 0:
            print(f"\033[32m[Checkpoint]\033[0m チェックポイントを検出しました: {load_ckpt_path}")
        ckpt = _load_checkpoint(load_ckpt_path, trainer, device)
        start_epoch = int(ckpt.get("epoch", 0))
        resume_outer_batch_idx = int(ckpt.get("outer_batch_idx", 0))
        resume_inner_step_idx = int(ckpt.get("inner_step_idx", 0))
        optimizer_step = int(ckpt.get("optimizer_step", 0))
        trainer.optimizer_steps = optimizer_step
        verification_loss = float(ckpt.get("verification_loss", 0.0))

        # 前エポックの全Outer Batchが完了している場合は次エポックから開始
        if resume_outer_batch_idx >= len(train_loader):
            start_epoch += 1
            resume_outer_batch_idx = 0
            resume_inner_step_idx = 0

        if local_rank == 0:
            total_outer = ckpt.get("total_outer_batches", len(train_loader))
            tokens = ckpt.get("all_tokens", 0)
            print(
                f"\033[32m[Resume 完了]\033[0m Epoch: {start_epoch + 1}/{train_args.num_epochs}, "
                f"Outer Batch: {resume_outer_batch_idx}/{total_outer} (inner_step={resume_inner_step_idx}), "
                f"Optimizer Step: {optimizer_step}, "
                f"Tokens: {_format_large_count(tokens)}, "
                f"Val Loss: {verification_loss:.4f}"
            )

    if _is_dist_ready():
        dist.barrier()

    # 学習開始前（チェックポイント復元直後）に現在のMoEルーティング統計を表示
    _print_moe_stats(model, optimizer_step, local_rank=local_rank)

    is_mortm5_global = isinstance(trainer, MORTM5TrainSet)
    max_steps_global = max(0, int(getattr(train_args, "max_steps", 0) or 0)) if is_mortm5_global else 0

    for epoch in range(start_epoch, train_args.num_epochs):
        if 0 < max_steps_global <= optimizer_step:
            break
        _set_loader_epoch(train_loader, epoch)
        _set_loader_epoch(val_loader, epoch)

        try:
            count = 0
            epoch_loss = EpochObserver(1000)
            last_bg_ckpt_thread: Optional[threading.Thread] = None
            is_mortm5 = is_mortm5_global
            max_micro_steps = max(0, int(getattr(train_args, "max_micro_steps", 0) or 0)) if is_mortm5 else 0
            max_steps_limit = max_steps_global
            stopped_early_by_max_steps = False
            next_resume_outer_idx = resume_outer_batch_idx if epoch == start_epoch else 0
            next_resume_inner_idx = resume_inner_step_idx if epoch == start_epoch else 0
            validated_at_current_step = False
            effective_coll_fn = (
                coll_fn
                if coll_fn is not None
                else (
                    MORTM5Collate(
                        mode=trainer.args.model_mode,
                        vq_groups=trainer.args.step_unit_width,
                        pad_token_id=PAD_TOKEN_ID,
                    )
                    if is_mortm5
                    else None
                )
            )

            def _maybe_save_pct_checkpoint(
                opt_step: int,
                cur_ep: int,
                ms_outer_idx: int,
                ms_inner_idx: int,
            ) -> None:
                _pcts = getattr(train_args, "checkpoint_percents", None)
                _tot = train_args.scheduler.get("total_steps") if isinstance(train_args.scheduler, dict) else None
                if _pcts and _tot and (trainer.local_rank == 0):
                    for _p in _pcts:
                        if opt_step == max(1, int(round(_p / 100.0 * _tot))):
                            raw_m = model.module if hasattr(model, "module") else model
                            torch.save(
                                raw_m.state_dict(),
                                f"{save_directory}/{model_name}.ckpt_p{_p}.pth",
                            )
                            if int(_p) < 100:
                                _save_checkpoint(
                                    f"{save_directory}/{model_name}.ckpt_p{_p}.checkpoint.pt",
                                    trainer,
                                    epoch=cur_ep,
                                    outer_batch_idx=ms_outer_idx,
                                    total_outer_batches=len(train_loader),
                                    optimizer_step=opt_step,
                                    verification_loss=verification_loss,
                                    model_name=model_name,
                                    version=version,
                                    inner_step_idx=ms_inner_idx,
                                )
                            print(f"[fullFT] checkpoint saved at {_p}% (step {opt_step}/{_tot})", flush=True)

            model.train()
            optimizer.zero_grad(set_to_none=True)

            if local_rank == 0:
                _print_epoch_summary(epoch, train_args, train_loader, optimizer_step)

            # 次の Outer バッチの前処理を裏で先読みし、GPU のアイドル区間を埋める。
            _skip_until = resume_outer_batch_idx if epoch == start_epoch else 0
            for pack_idx, pack, pre_processing_dataset in _prefetched_outer_batches(
                train_loader, trainer, progress, skip_until=_skip_until
            ):
                if 0 < max_steps_limit <= optimizer_step:
                    stopped_early_by_max_steps = True
                    break
                count = pack_idx + 1
                validated_at_current_step = False
                next_resume_outer_idx = pack_idx + 1
                next_resume_inner_idx = 0

                begin_time = time.time()

                if is_mortm5 and max_micro_steps > 0:
                    bs = max(1, int(train_args.batch_size))
                    accum_steps = max(1, int(train_args.accumulation_steps))
                    step_segments = bs * accum_steps
                    unit_width = max(1, int(getattr(trainer.args, "step_unit_width", 1)))
                    packer = DynamicStepBatchPacker(
                        max_micro_steps=max_micro_steps,
                        max_batch_size=bs,
                        unit_width=unit_width,
                        pad_token_id=PAD_TOKEN_ID,
                    )
                    n_local_segs = len(pre_processing_dataset)
                    local_steps = math.ceil(n_local_segs / step_segments) if n_local_segs > 0 else 0
                    synced_steps = _sync_min_loader_length(local_steps, device)

                    if bool(train_args.shuffle) and n_local_segs > 1:
                        step_rng = np.random.RandomState(
                            (42 * 1000003 + epoch * 10007 + pack_idx * 97 + local_rank) & 0x7FFFFFFF
                        )
                        idx_arr = step_rng.permutation(n_local_segs)
                    else:
                        idx_arr = np.arange(n_local_segs, dtype=np.int64)

                    inner_skip = (
                        resume_inner_step_idx
                        if (epoch == start_epoch and pack_idx == resume_outer_batch_idx)
                        else 0
                    )

                    for s_idx in range(synced_steps):
                        if s_idx < inner_skip:
                            continue
                        if 0 < max_steps_limit <= optimizer_step:
                            next_resume_outer_idx = pack_idx
                            next_resume_inner_idx = s_idx
                            stopped_early_by_max_steps = True
                            break
                        slice_idx = idx_arr[s_idx * step_segments : (s_idx + 1) * step_segments]
                        items = [pre_processing_dataset[int(i)] for i in slice_idx]
                        step_pack = packer.pack_sequences(
                            items,
                            collate_fn=effective_coll_fn,
                            pin_memory=(device.type == "cuda"),
                        )
                        all_count += len(step_pack.sub_batches)

                        acc_dtype = torch.float64 if device.type in ("cuda", "cpu") else torch.float32
                        if _is_dist_ready():
                            vt_t = torch.tensor(
                                float(step_pack.total_valid_targets), device=device, dtype=acc_dtype
                            )
                            dist.all_reduce(vt_t, op=dist.ReduceOp.SUM)
                            global_valid_targets = max(1.0, float(vt_t.item()))
                            local_denom = max(1e-8, global_valid_targets / float(max(1, world_size)))
                        else:
                            global_valid_targets = max(1.0, float(step_pack.total_valid_targets))
                            local_denom = global_valid_targets

                        step_loss_sum = torch.zeros((), device=device, dtype=acc_dtype)
                        n_subs = len(step_pack.sub_batches)
                        for sub_i, sub_pack in enumerate(step_pack.sub_batches):
                            sync_ctx = (
                                model.no_sync()
                                if (_is_dist_ready() and hasattr(model, "no_sync") and sub_i + 1 < n_subs)
                                else contextlib.nullcontext()
                            )
                            with sync_ctx:
                                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                                    logits_flat, target_flat = trainer.epoch_fc(model, sub_pack, progress)
                                with torch.autocast(device_type=device.type, enabled=False):
                                    if hasattr(criterion, "compute_weighted_sum_and_denom"):
                                        valid_tgt = (target_flat != PAD_TOKEN_ID).sum().to(dtype=torch.float32)
                                        sub_mean = criterion(logits_flat.float(), target_flat)
                                        sum_loss = sub_mean * valid_tgt
                                    else:
                                        sum_loss = F.cross_entropy(
                                            logits_flat.float(),
                                            target_flat,
                                            ignore_index=PAD_TOKEN_ID,
                                            reduction="sum",
                                        )
                                    scaled_loss = sum_loss / local_denom
                                scaled_loss.backward()
                            step_loss_sum += sum_loss.detach().to(dtype=acc_dtype)
                            del sub_pack, logits_flat, target_flat, sum_loss, scaled_loss

                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                        optimizer_step += 1
                        trainer.optimizer_steps = optimizer_step
                        validated_at_current_step = False
                        if (s_idx + 1) >= synced_steps:
                            next_resume_outer_idx = pack_idx + 1
                            next_resume_inner_idx = 0
                        else:
                            next_resume_outer_idx = pack_idx
                            next_resume_inner_idx = s_idx + 1
                        _maybe_save_pct_checkpoint(
                            optimizer_step,
                            epoch,
                            next_resume_outer_idx,
                            next_resume_inner_idx,
                        )

                        if _is_dist_ready():
                            dist.all_reduce(step_loss_sum, op=dist.ReduceOp.SUM)
                        avg_loss = float(step_loss_sum.item()) / global_valid_targets
                        epoch_loss.add(avg_loss)

                        current_tokens = trainer.get_synced_tokens()
                        current_lr = scheduler.get_last_lr()[0] if scheduler is not None else train_args.lr_param
                        trainer.view_logs(
                            epoch,
                            train_args.num_epochs,
                            count,
                            len(train_loader),
                            s_idx + 1,
                            max(1, synced_steps),
                            epoch_loss.get(),
                            current_lr,
                            verification_loss,
                            current_tokens,
                        )
                        del step_pack, items
                        if 0 < max_steps_limit <= optimizer_step:
                            stopped_early_by_max_steps = (next_resume_outer_idx < len(train_loader))
                            break

                    del pre_processing_dataset, pack
                    gc.collect()
                else:
                    # 空でも continue せず _sync_min_loader_length に必ず参加する。
                    # 一方のランクだけが continue すると dist.all_reduce がズレて NCCL デッドロックになる。
                    if len(pre_processing_dataset) > 0:
                        inner_gen = torch.Generator()
                        inner_gen.manual_seed(
                            (42 * 1000003 + epoch * 10007 + pack_idx * 97 + local_rank) & 0x7FFFFFFF
                        )
                        inner_loader, inner_sampler = get_inner_loader(
                            pre_processing_dataset,
                            train_args.batch_size,
                            effective_coll_fn,
                            dataset_batch_allocation=train_args.dataset_batch_allocation,
                            drop_last=(False if is_mortm5 else None),
                            shuffle=(bool(train_args.shuffle) if is_mortm5 else True),
                            generator=(inner_gen if is_mortm5 else None),
                        )
                        local_len = len(inner_loader)
                    else:
                        inner_loader = iter([])
                        inner_sampler = None
                        local_len = 0

                    if inner_sampler is not None and hasattr(inner_sampler, "set_epoch"):
                        inner_sampler.set_epoch(epoch)

                    synced_len = _sync_min_loader_length(local_len, device)

                    mini_c = 0
                    opt_in_outer = 0
                    accum_steps = max(1, int(train_args.accumulation_steps))
                    total_opt_in_outer = math.ceil(synced_len / accum_steps) if synced_len > 0 else 0
                    accum_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
                    accum_loss_count = 0
                    inner_skip_opt = (
                        resume_inner_step_idx
                        if (epoch == start_epoch and pack_idx == resume_outer_batch_idx)
                        else 0
                    )

                    for pack2 in inner_loader:
                        if mini_c >= synced_len:
                            break
                        if 0 < max_steps_limit <= optimizer_step:
                            next_resume_outer_idx = pack_idx
                            next_resume_inner_idx = opt_in_outer
                            stopped_early_by_max_steps = True
                            break

                        mini_c += 1
                        is_last_micro = is_mortm5 and (mini_c == synced_len)
                        is_step_optimizer = (mini_c % accum_steps == 0) or is_last_micro
                        if opt_in_outer < inner_skip_opt:
                            if is_step_optimizer:
                                opt_in_outer += 1
                            continue

                        all_count += 1
                        rem_accum = mini_c % accum_steps

                        if is_mortm5 and is_last_micro and rem_accum != 0:
                            # Accumulate gradient first, rescale partial accumulation window cleanly, then step
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                                r_pack = trainer.epoch_fc(model, pack2, progress)
                                loss = trainer.backward(
                                    accum_steps,
                                    False,
                                    progress,
                                    train_args.lr_param,
                                    *r_pack,
                                )
                            if bool(torch.isfinite(loss).all().item()):
                                scale_fix = float(accum_steps) / float(rem_accum)
                                for p in model.parameters():
                                    if p.grad is not None:
                                        p.grad.mul_(scale_fix)
                                progress.step_optimizer(trainer.optimizer, trainer.model, rem_accum)
                                if trainer.scheduler is not None:
                                    trainer.scheduler.step()
                            else:
                                trainer.optimizer.zero_grad(set_to_none=True)
                        else:
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                                r_pack = trainer.epoch_fc(model, pack2, progress)
                                loss = trainer.backward(
                                    accum_steps,
                                    is_step_optimizer,
                                    progress,
                                    train_args.lr_param,
                                    *r_pack,
                                )

                        accum_loss_gpu.add_(loss.detach().float())
                        accum_loss_count += 1

                        if is_step_optimizer:
                            optimizer_step += 1
                            opt_in_outer += 1
                            trainer.optimizer_steps = optimizer_step
                            validated_at_current_step = False
                            if opt_in_outer >= total_opt_in_outer:
                                next_resume_outer_idx = pack_idx + 1
                                next_resume_inner_idx = 0
                            else:
                                next_resume_outer_idx = pack_idx
                                next_resume_inner_idx = opt_in_outer
                            _maybe_save_pct_checkpoint(
                                optimizer_step,
                                epoch,
                                next_resume_outer_idx,
                                next_resume_inner_idx,
                            )

                            if _is_dist_ready():
                                reduced_loss = reduce_tensor(accum_loss_gpu, op=dist.ReduceOp.SUM)
                                avg_loss = float(reduced_loss.item()) / max(1, accum_loss_count * world_size)
                            else:
                                avg_loss = float(accum_loss_gpu.item()) / max(1, accum_loss_count)
                            accum_loss_gpu.zero_()
                            accum_loss_count = 0

                            epoch_loss.add(avg_loss)

                            current_tokens = trainer.get_synced_tokens()
                            current_lr = scheduler.get_last_lr()[0] if scheduler is not None else train_args.lr_param

                            trainer.view_logs(
                                epoch,
                                train_args.num_epochs,
                                count,
                                len(train_loader),
                                mini_c,
                                len(inner_loader),
                                epoch_loss.get(),
                                current_lr,
                                verification_loss,
                                current_tokens,
                            )

                        del pack2, r_pack, loss
                        if 0 < max_steps_limit <= optimizer_step:
                            stopped_early_by_max_steps = (next_resume_outer_idx < len(train_loader))
                            break

                    del inner_loader, inner_sampler, pre_processing_dataset, pack
                    gc.collect()

                end_time = time.time()

                if local_rank == 0:
                    if mail_bool:
                        t = end_time - begin_time
                        remaining_outer = (len(train_loader) * train_args.num_epochs) - (epoch * len(train_loader) + count)
                        end_time_progress = (t * max(1, remaining_outer)) / 3600
                        message.send_message(
                            "学習状況のお知らせ",
                            f"{model_name}の学習が進行中です。"
                            f"\n\n 1ビッグバッチの処理時間: {t:.1f}秒でした。\n"
                            f"残り終了見込み時間は約{end_time_progress:.2f}時間です"
                        )
                        mail_bool = False

                    if writer is not None:
                        writer.flush()

                if trainer.is_need_calc_val():
                    if local_rank == 0 and writer is not None:
                        update_log(model, writer, optimizer_step)

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    verification_loss = get_verification_loss(
                        model, val_loader, criterion, progress, trainer, train_args, coll_fn=effective_coll_fn
                    )
                    validated_at_current_step = True

                    if local_rank == 0:
                        if last_bg_ckpt_thread is not None and last_bg_ckpt_thread.is_alive():
                            last_bg_ckpt_thread.join()

                        raw_m_snap = model.module if hasattr(model, "module") else model
                        cpu_sd_snap = {k: v.detach().cpu() for k, v in raw_m_snap.state_dict().items()}
                        opt_sd_snap = _detach_state_to_cpu(trainer.optimizer.state_dict())
                        sched_sd_snap = (
                            _detach_state_to_cpu(trainer.scheduler.state_dict())
                            if trainer.scheduler is not None
                            else None
                        )
                        all_tok_snap = (
                            trainer.all_tokens.item() if isinstance(trainer.all_tokens, Tensor) else int(trainer.all_tokens)
                        )
                        last_val_tok_snap = trainer.last_val_calc_tokens
                        val_loss_snap = float(verification_loss)
                        opt_step_snap = int(optimizer_step)
                        outer_snap = int(next_resume_outer_idx)
                        inner_snap = int(next_resume_inner_idx)
                        epoch_snap = int(epoch)
                        w_id_snap = getattr(wandb.run, "id", None) if (wandb is not None and wandb.run is not None) else None

                        def _bg_write_ckpt():
                            ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
                            os.makedirs(ckpt_dir, exist_ok=True)
                            tmp_p = f"{checkpoint_path}.{opt_step_snap}.tmp"
                            torch.save(
                                {
                                    "model_state_dict": cpu_sd_snap,
                                    "optimizer_state_dict": opt_sd_snap,
                                    "scheduler_state_dict": sched_sd_snap,
                                    "epoch": epoch_snap,
                                    "outer_batch_idx": outer_snap,
                                    "inner_step_idx": inner_snap,
                                    "total_outer_batches": len(train_loader),
                                    "optimizer_step": opt_step_snap,
                                    "all_tokens": all_tok_snap,
                                    "last_val_calc_tokens": last_val_tok_snap,
                                    "verification_loss": val_loss_snap,
                                    "rng_states": None,
                                    "wandb_run_id": w_id_snap,
                                    "model_name": model_name,
                                    "version": version,
                                    "timestamp": datetime.datetime.now().isoformat(),
                                },
                                tmp_p,
                            )
                            os.replace(tmp_p, checkpoint_path)

                        last_bg_ckpt_thread = threading.Thread(target=_bg_write_ckpt, daemon=True)
                        last_bg_ckpt_thread.start()

                    if local_rank == 0 and writer is not None:
                        writer.add_scalars(
                            "Train/Verification Loss",
                            {"Train": epoch_loss.get(), "Verification": verification_loss},
                            optimizer_step
                        )

                    # MoEログの表示 & wandb記録
                    _print_moe_stats(model, optimizer_step, local_rank=local_rank)
                    trainer.optional_logging(verification_loss, optimizer_step)

                if 0 < max_steps_limit <= optimizer_step:
                    stopped_early_by_max_steps = (next_resume_outer_idx < len(train_loader))
                    break

            # エポック内のOuter Batchループ完了、次エポック用にリセット
            resume_outer_batch_idx = 0
            resume_inner_step_idx = 0

            if stopped_early_by_max_steps:
                if not validated_at_current_step:
                    verification_loss = get_verification_loss(
                        model, val_loader, criterion, progress, trainer, train_args, coll_fn=effective_coll_fn
                    )
                if local_rank == 0:
                    if last_bg_ckpt_thread is not None and last_bg_ckpt_thread.is_alive():
                        last_bg_ckpt_thread.join()
                    if train_args.is_save_training_progress:
                        torch.save(
                            model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
                            f"{save_directory}/{model_name}.train.step{optimizer_step}.{verification_loss:.4f}.pth"
                        )
                    _save_checkpoint(
                        checkpoint_path,
                        trainer,
                        epoch=epoch,
                        outer_batch_idx=next_resume_outer_idx,
                        total_outer_batches=len(train_loader),
                        optimizer_step=optimizer_step,
                        verification_loss=verification_loss,
                        model_name=model_name,
                        version=version,
                        inner_step_idx=next_resume_inner_idx,
                    )
                _print_moe_stats(model, optimizer_step, local_rank=local_rank)
                trainer.optional_logging(verification_loss, optimizer_step)
                break

            if not epoch1_end and not validated_at_current_step:
                epoch1_end = True
                verification_loss = get_verification_loss(
                    model, val_loader, criterion, progress, trainer, train_args, coll_fn=effective_coll_fn
                )
            elif not epoch1_end:
                epoch1_end = True

            sync_tokens = reduce_tensor(trainer.all_tokens, op=dist.ReduceOp.SUM).item() if _is_dist_ready() else trainer.all_tokens.item()

            if local_rank == 0:
                if last_bg_ckpt_thread is not None and last_bg_ckpt_thread.is_alive():
                    last_bg_ckpt_thread.join()
                message.send_message(
                    f"{model_name}の途中経過について",
                    f"Epoch {epoch + 1}/{train_args.num_epochs}の結果は、{epoch_loss.get():.4f}でした。\n"
                    f"また、検証データの損失は{verification_loss:.4f}となっています。\n "
                    f"また現在学習中のトークン数は{sync_tokens}です。\n 以上です。"
                )

                if train_args.is_save_training_progress:
                    torch.save(
                        model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
                        f"{save_directory}/{model_name}.train.{epoch}.{verification_loss:.4f}.pth"
                    )

                # エポック完了時のチェックポイント更新
                _save_checkpoint(
                    checkpoint_path,
                    trainer,
                    epoch=epoch + 1,
                    outer_batch_idx=0,
                    total_outer_batches=len(train_loader),
                    optimizer_step=optimizer_step,
                    verification_loss=verification_loss,
                    model_name=model_name,
                    version=version,
                    inner_step_idx=0,
                )

            _print_moe_stats(model, optimizer_step, local_rank=local_rank)
            trainer.optional_logging(verification_loss, optimizer_step)

            if 0 < max_steps_limit <= optimizer_step:
                break

        except torch.cuda.OutOfMemoryError:
            if local_rank == 0:
                print(
                    "エラーが発生し、処理を中断しました",
                    "学習中にモデルがこのPCのメモリーの理論値を超えました。\nバッチサイズを調整してください"
                )

    return model, verification_loss


def _train(args, t_args, save_directory, trainer, version, today_date,
           message, train_loader, val_loader,
           progress, coll_fn=None, resume: bool = True,
           resume_checkpoint_path: Optional[str] = None):

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    writer = None

    if local_rank == 0:
        save_path_json("eval", val_loader, save_directory, version)
        save_path_json("train", train_loader, save_directory, version)
        writer = SummaryWriter(save_directory + f"/runs/{version}_{today_date}/")
        _print_loader_summary(train_loader, val_loader, t_args, trainer.world_size)

    try:
        model, loss = self_turing(
            f"{args.name}.{version}", t_args, save_directory, trainer,
            message=message,
            train_loader=train_loader, val_loader=val_loader,
            progress=progress,
            writer=writer,
            coll_fn=coll_fn,
            resume=resume,
            resume_checkpoint_path=resume_checkpoint_path,
            version=version,
        )

        if local_rank == 0:
            message.send_message("機械学習終了のお知らせ",
                                 f"{args.name}.{version}の機械学習が終了しました。 \n 結果の報告です。\n 損失関数: {loss}")
            raw_model = model.module if hasattr(model, "module") else model
            torch.save(raw_model.state_dict(), f"{save_directory}/{args.name}.{version}_{loss}.pth")

        return model

    except torch.cuda.OutOfMemoryError:
        if local_rank == 0:
            message.send_message("エラーが発生し、処理を中断しました",
                                 "学習中にモデルがこのPCのメモリーの理論値を超えました。\nバッチサイズを調整してください")

def train_mortm(tokenizer, model_config: str, train_config: str, root_directory, save_directory, version: str,
                message: Messenger = _DefaultMessenger(), load_model_directory: str=None, eval_list_json: str = None,
                progress: LearningProgress = _DefaultLearningProgress(), log_scale=False, project_name=None,
                seed: int = 42, resume: bool = True, resume_checkpoint_path: Optional[str] = None):

    if not dist.is_initialized() and "WORLD_SIZE" in os.environ:
        default_backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=os.environ.get("MORTM_DDP_BACKEND", default_backend))

    # DDP環境でのプロセス間の再現性と同期を確保するため、すべての乱数シードを固定。
    # seed は呼び出し側(run_e1のseed_tag)から受け取る。既定42で従来挙動を維持。
    # ★注意: 全rankで同一seedにすること(モデル初期化はDDPがrank0からbroadcastするため一致必須)。
    # マルチseedアブレーションではこの seed がモデル初期化のばらつき源になる。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    args = MORTMArgs(json_directory=model_config)
    t_args = TrainArgs(json_directory=train_config)

    # 既存のチェックポイントから W&B Run ID を検出して再接続
    model_name = f"{args.name}.{version}"
    effective_ckpt_path = resume_checkpoint_path if resume_checkpoint_path is not None else f"{save_directory}/{model_name}.checkpoint.pt"
    wandb_id = None
    if resume and os.path.exists(effective_ckpt_path):
        try:
            header = torch.load(effective_ckpt_path, map_location="cpu", weights_only=False)
            wandb_id = header.get("wandb_run_id")
        except Exception:
            pass

    trainer = MORTMTrainSet(
        args, t_args, tokenizer, t_args.val_total_tokens, progress,
        load_directory=load_model_directory, project_name=project_name,
        config=model_config, log_scale=log_scale, model_name=version,
        wandb_id=wandb_id
    )

    today_date = datetime.date.today().strftime('%Y%m%d')

    if local_rank == 0:
        grouped_paths, dataset_names = _collect_grouped_paths(root_directory)
    else:
        grouped_paths, dataset_names = None, None

    if dist.is_initialized():
        obj = [grouped_paths, dataset_names]
        dist.broadcast_object_list(obj, src=0)
        grouped_paths, dataset_names = obj[0], obj[1]

    mortm_dataset = _build_preloading_dataset(grouped_paths, progress, dataset_names)

    if eval_list_json is None:
        train_loader, val_loader = get_data_loader(t_args, mortm_dataset, shuffle=t_args.shuffle)
    else:
        if local_rank == 0:
            eval_grouped_paths, eval_dataset_names = _collect_grouped_paths(eval_list_json)
        else:
            eval_grouped_paths, eval_dataset_names = None, None

        if dist.is_initialized():
            obj = [eval_grouped_paths, eval_dataset_names]
            dist.broadcast_object_list(obj, src=0)
            eval_grouped_paths, eval_dataset_names = obj[0], obj[1]

        val_dataset = _build_preloading_dataset(eval_grouped_paths, progress, eval_dataset_names)
        train_loader, val_loader = get_data_loader(t_args, (mortm_dataset, val_dataset), shuffle=t_args.shuffle)

    _train(
        args, t_args, save_directory, trainer, message=message, version=version, today_date=today_date,
        train_loader=train_loader, val_loader=val_loader, coll_fn=collate_fn,
        progress=progress, resume=resume, resume_checkpoint_path=effective_ckpt_path
    )

    if dist.is_initialized():
        dist.destroy_process_group()

def train_custom(trainer: AbstractTrainSet, t_args, root_directory, save_directory, version: str,
                 message: Messenger = _DefaultMessenger(), eval_list_json: str = None,
                 progress: LearningProgress = _DefaultLearningProgress(), coll_fn=None,
                 resume: bool = True, resume_checkpoint_path: Optional[str] = None):

    if not dist.is_initialized() and "WORLD_SIZE" in os.environ:
        default_backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=os.environ.get("MORTM_DDP_BACKEND", default_backend))

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    today_date = datetime.date.today().strftime('%Y%m%d')

    grouped_paths, dataset_names = _collect_grouped_paths(root_directory)
    mortm_dataset = _build_preloading_dataset(grouped_paths, progress, dataset_names)
    if eval_list_json is None:
        train_loader, val_loader = get_data_loader(t_args, mortm_dataset, shuffle=True)
    else:
        eval_grouped_paths, eval_dataset_names = _collect_grouped_paths(eval_list_json)
        val_dataset = _build_preloading_dataset(eval_grouped_paths, progress, eval_dataset_names)
        train_loader, val_loader = get_data_loader(t_args, (mortm_dataset, val_dataset), shuffle=True)

    _train(
        trainer.args, t_args, save_directory, trainer, message=message, version=version, today_date=today_date,
        train_loader=train_loader, val_loader=val_loader, coll_fn=coll_fn,
        progress=progress, resume=resume, resume_checkpoint_path=resume_checkpoint_path
    )

    if dist.is_initialized():
        dist.destroy_process_group()


def _compute_exact_epoch_optimizer_steps(
    train_loader: Optional[DataLoader] = None,
    t_args: Optional[TrainArgs] = None,
    *,
    num_windows: Optional[int] = None,
    big_batch_size: Optional[int] = None,
    batch_size: Optional[int] = None,
    accumulation_steps: Optional[int] = None,
) -> int:
    if num_windows is not None:
        dataset_len = int(num_windows)
        big_bs = max(1, int(big_batch_size or 2048))
        inner_bs = max(1, int(batch_size or 32))
        accum = max(1, int(accumulation_steps or 1))
        num_outer = math.ceil(dataset_len / big_bs)
        steps = 0
        for o_idx in range(num_outer):
            w_cnt = min(big_bs, dataset_len - o_idx * big_bs)
            micro_cnt = math.ceil(w_cnt / inner_bs)
            steps += math.ceil(micro_cnt / accum)
        return max(1, steps)

    assert train_loader is not None and t_args is not None
    dataset_len = len(train_loader.dataset)
    world_size = dist.get_world_size() if _is_dist_ready() else 1
    samples_per_rank = math.ceil(dataset_len / max(1, world_size))
    epoch_steps = _compute_exact_epoch_optimizer_steps(
        num_windows=samples_per_rank,
        big_batch_size=int(t_args.big_batch_size),
        batch_size=int(t_args.batch_size),
        accumulation_steps=int(t_args.accumulation_steps),
    )
    return max(1, epoch_steps * max(1, int(t_args.num_epochs)))



def train_mortm5(
    model_config: str | dict | MORTM5Args,
    train_config: str | dict | TrainArgs,
    token_directory: str,
    save_directory: str,
    version: str,
    message: Messenger = _DefaultMessenger(),
    load_model_directory: Optional[str] = None,
    progress: LearningProgress = _DefaultLearningProgress(),
    log_scale: bool = True,
    project_name: Optional[str] = None,
    seed: int = 42,
    resume: bool = True,
    resume_checkpoint_path: Optional[str] = None,
    stride: Optional[int] = None,
    val_stride: Optional[int] = None,
):
    """
    MORTM5 8-Way Ablation 下流自己回帰モデル (AblationTransformer1 / AblationTransformer2) の
    分散学習エントリ関数 (`train_mortm` の MORTM5 版)。
    """
    if not dist.is_initialized() and "WORLD_SIZE" in os.environ:
        default_backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=os.environ.get("MORTM_DDP_BACKEND", default_backend))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    args = model_config if isinstance(model_config, MORTM5Args) else MORTM5Args(json_directory=model_config)
    t_args = train_config if isinstance(train_config, TrainArgs) else TrainArgs(json_directory=train_config)

    # アブレーション番号 (1-8) ごとのサブディレクトリに保存先を分離
    from mortm.models.modules.config import resolve_ablation_subdir
    ablation_subdir = resolve_ablation_subdir(
        model_name=args.name,
        ablation_id=str(model_config) if isinstance(model_config, str) else "",
    )
    norm_save = os.path.normpath(save_directory)
    if os.path.basename(norm_save) != ablation_subdir:
        save_directory = os.path.join(save_directory, ablation_subdir)
    os.makedirs(save_directory, exist_ok=True)

    # MORTM5 では特に指定がない限り Muon を標準オプティマイザとする
    raw_train_cfg = getattr(t_args, "_raw_config", {})
    if "optimizer" not in raw_train_cfg:
        t_args.optimizer_type = "muon"

    train_memmap_ds = MORTM5MemmapDataset.from_split_dir(
        token_dir=token_directory,
        split="train",
        args=args,
        stride_chunks=stride,
    )
    val_memmap_ds = MORTM5MemmapDataset.from_split_dir(
        token_dir=token_directory,
        split="val",
        args=args,
        stride_chunks=val_stride,
    )

    train_outer_ds = MORTM5OuterDataset(train_memmap_ds)
    val_outer_ds = MORTM5OuterDataset(val_memmap_ds)

    train_loader, val_loader = get_data_loader(
        t_args,
        (train_outer_ds, val_outer_ds),
        shuffle=t_args.shuffle,
        collate_fn=mortm5_outer_collate_fn,
    )

    # スケジューラの total_steps 自動校正 (auto_total_steps=True または total_steps<=0 の場合)
    sched_cfg = t_args.scheduler if isinstance(t_args.scheduler, dict) else {}
    auto_steps = bool(sched_cfg.get("auto_total_steps", False)) or int(sched_cfg.get("total_steps", 0)) <= 0
    if auto_steps:
        computed_total_steps = _compute_exact_epoch_optimizer_steps(train_loader, t_args)
        if getattr(t_args, "max_steps", 0) > 0:
            computed_total_steps = min(computed_total_steps, int(t_args.max_steps))
        sched_cfg["total_steps"] = computed_total_steps
        if local_rank == 0:
            print(
                f"[MORTM5 Schedule] Auto-computed total_steps={computed_total_steps} "
                f"(outer_batches={len(train_loader)}, epochs={t_args.num_epochs})"
            )

    model_name = f"{args.name}.{version}"
    default_ckpt_path = f"{save_directory}/{model_name}.checkpoint.pt"
    resolved_resume_ckpt: Optional[str] = None
    if resume_checkpoint_path is not None:
        resolved_resume_ckpt = _upgrade_pth_to_checkpoint_path(resume_checkpoint_path)
        if (
            os.path.abspath(resolved_resume_ckpt) != os.path.abspath(default_ckpt_path)
            and not os.path.exists(default_ckpt_path)
            and not os.path.isfile(resolved_resume_ckpt)
        ):
            raise FileNotFoundError(
                f"Explicit resume_checkpoint_path not found: {resume_checkpoint_path} (resolved: {resolved_resume_ckpt})"
            )
    effective_ckpt_path = (
        resolved_resume_ckpt
        if (resolved_resume_ckpt is not None and not os.path.exists(default_ckpt_path))
        else default_ckpt_path
    )
    wandb_id = None
    if resume and os.path.exists(effective_ckpt_path):
        try:
            header = torch.load(effective_ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(header, dict) and resolved_resume_ckpt is None:
                wandb_id = header.get("wandb_run_id")
        except Exception:
            pass

    trainer = MORTM5TrainSet(
        args=args,
        t_args=t_args,
        calc_val_loss_tokens=t_args.val_total_tokens,
        progress=progress,
        train_memmap_dataset=train_memmap_ds,
        val_memmap_dataset=val_memmap_ds,
        log_scale=log_scale,
        project_name=project_name,
        config=model_config,
        load_directory=load_model_directory,
        model_name=version,
        wandb_id=wandb_id,
    )

    today_date = datetime.date.today().strftime("%Y%m%d")
    coll_fn = MORTM5Collate(
        mode=args.model_mode,
        vq_groups=args.step_unit_width,
        pad_token_id=PAD_TOKEN_ID,
    )

    model = _train(
        args,
        t_args,
        save_directory,
        trainer,
        message=message,
        version=version,
        today_date=today_date,
        train_loader=train_loader,
        val_loader=val_loader,
        coll_fn=coll_fn,
        progress=progress,
        resume=resume,
        resume_checkpoint_path=resolved_resume_ckpt,
    )

    if dist.is_initialized():
        dist.destroy_process_group()

    return model

