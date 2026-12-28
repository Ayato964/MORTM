"""
ConvertMidiVisionTokens.py

GigaMIDI (GMD) 等の MIDI ファイル群を 1 度だけ CPU でピアノロールチャンクに変換し、
GPU (Colab リモート GPU またはローカル CUDA/MPS) 上で MidiVision (M3: FineGroup G8L2 / M4: DeepRVQ G4L4)
の両モデルで同時にトークン化して、高速・省メモリな単一フラットバイナリデータベース (np.memmap 対応) を構築するスクリプト。

Colab ハイブリッド実行 (--remote_url 指定時):
  - Mac 側のマルチプロセス CPU ワーカーが MIDI を直接 uint8 チャンク [N_chunks, 8, 128, 24] に変換し、
    ワーカー内で即座に zlib 圧縮 (約 1/160 サイズ, 1曲 ~85KB) して親プロセスへ返すため、メモリ爆発・Pipe 詰まりが発生しない。
  - 圧縮チャンクを複数曲まとめて Colab GPU Worker へ送信し、Colab GPU (bfloat16) で M3/M4 同時に高速トークン化する。
  - 出力データセット一式 ({split}_tokens.bin, {split}_offsets.npy, {split}_manifest.jsonl, {split}_state.json) は
    Colab 側の Google Drive (/content/drive/MyDrive/MORTM5_tokens 等) にステージングバッファ経由で直接保存される。

出力構造 (各モデルディレクトリ配下):
  - {split}_tokens.bin     : uint16 フラットバイナリ (RVQ_TOKEN_OFFSET = 3 適用済み)
  - {split}_offsets.npy    : int64 [N_songs, 2] (各曲の start_token_offset, num_tokens)
  - {split}_manifest.jsonl : 各曲のメタデータ (song_idx, midi_idx, midi_path, num_chunks, ...)
  - {split}_state.json     : レジューム用チェックポイント状態

特殊トークン仕様:
  - PAD_TOKEN_ID     = 0 (<PAD>)
  - BOS_TOKEN_ID     = 1 (<BOS>)
  - EOS_TOKEN_ID     = 2 (<EOS>)
  - RVQ_TOKEN_OFFSET = 3 (RVQ トークンは 3 .. 3 + G*K - 1)
"""

import argparse
import gc
import io
import json
import multiprocessing as mp
import os
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import warnings
warnings.filterwarnings("ignore", message=".*urllib3.*or chardet.*")

import mido
import numpy as np
import requests
from tqdm import tqdm

from mortm.models.modules.config import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    INST_RVQ_TOKEN_OFFSET,
    MORTM5Args,
    NUM_SLOT_TOKENS,
    PAD_TOKEN_ID,
    RVQ_TOKEN_OFFSET,
    SLOT_CODE_DRUMS,
    SLOT_CODE_EMPTY,
)
from mortm.utils.convert_pianoroll import (
    BEATS_PER_BAR,
    CHUNK_STEPS,
    MAX_TOTAL_STEPS,
    STEPS_PER_BAR,
    TOTAL_CHANNELS,
    MidiTooLongError,
    _choose_slots,
    _lane_key,
    _quantize_note,
    chunks_to_midi,
    extract_notes,
    extract_slot_codes_from_midi,
    slot_codes_to_roll_meta,
    slots_to_slot_codes,
)

if TYPE_CHECKING:
    import torch
    from mortm.models.mortm5 import MidiVision


def _resolve_existing_path(candidates: List[str]) -> str:
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


DEFAULT_MODELS = {
    "m3_g8l2": {
        "config": "configs/models/mortm5/m3_finegroup_g8l2_d256_k2048.json",
        "ckpt": _resolve_existing_path([
            "out/models/mortm5/m3_finegroup_g8l2_d256_k2048/MORTM5.M3_FineGroup_G8L2_D256_K2048_latest.pth",
            "out/models/mortm5/M3/MORTM5.M3_FineGroup_G8L2_D256_K2048_latest.pth",
        ]),
        "drive_ckpt_names": [
            "MORTM5.M3_FineGroup_G8L2_D256_K2048_latest.pth",
            "MORTM5.M3_FineGroup_G8L2_D256_K2048.checkpoint.pt",
            "MORTM5.m3_g8l2_tokenizer_cached.pth",
        ],
    },
    "m4_g4l4": {
        "config": "configs/models/mortm5/m4_deeprvq_g4l4_d128_k2048.json",
        "ckpt": _resolve_existing_path([
            "out/models/mortm5/m4_deeprvq_g4l4_d128_k2048/MORTM5.M4_DeepRVQ_G4L4_D128_K2048_latest.pth",
            "out/models/mortm5/M4/MORTM5.M4_DeepRVQ_G4L4_D128_K2048_latest.pth",
        ]),
        "drive_ckpt_names": [
            "MORTM5.M4_DeepRVQ_G4L4_D128_K2048_latest.pth",
            "MORTM5.M4_DeepRVQ_G4L4_D128_K2048.checkpoint.pt",
            "MORTM5.m4_g4l4_tokenizer_cached.pth",
        ],
    },
    "m5_g1l8": {
        "config": "configs/models/mortm5/m5_factorized_g1l8_d128_k2048.json",
        "ckpt": _resolve_existing_path([
            "out/models/mortm5/m5_factorized_g1l8_d128_k2048/MORTM5.M5_Factorized_G1L8_D128_K2048_latest.pth",
            "out/models/mortm5/M5/MORTM5.M5_Factorized_G1L8_D128_K2048_latest.pth",
        ]),
        "drive_ckpt_names": [
            "MORTM5.M5_Factorized_G1L8_D128_K2048_latest.pth",
            "MORTM5.M5_Factorized_G1L8_D128_K2048.checkpoint.pt",
            "MORTM5.m5_g1l8_tokenizer_cached.pth",
        ],
    },
    "m6_g1l8": {
        "config": "configs/models/mortm5/m6_l2rvq_g1l8_d32_k4096.json",
        "ckpt": _resolve_existing_path([
            "out/models/mortm5/m6_l2rvq_g1l8_d32_k4096/MORTM5.M6_L2RVQ_G1L8_D32_K4096_latest.pth",
            "out/models/mortm5/M6/MORTM5.M6_L2RVQ_G1L8_D32_K4096_latest.pth",
        ]),
        "drive_ckpt_names": [
            "MORTM5.M6_L2RVQ_G1L8_D32_K4096_latest.pth",
            "MORTM5.M6_L2RVQ_G1L8_D32_K4096.checkpoint.pt",
            "MORTM5.m6_g1l8_tokenizer_cached.pth",
        ],
    },
}

DEFAULT_SPLITS = {
    "val": _resolve_existing_path([
        "data/gmd/eval.json",
        "out/models/mortm5/eval_paths_MIDIVision.json",
        "out/models/mortm5/m2_compact_g4l2_d128_k2048/eval_paths_M2_Compact_G4L2_D128_K2048.json",
    ]),
    "train": _resolve_existing_path([
        "data/gmd/train.json",
        "out/models/mortm5/train_paths_MIDIVision.json",
        "out/models/mortm5/m2_compact_g4l2_d128_k2048/train_paths_M2_Compact_G4L2_D128_K2048.json",
    ]),
}


def extract_quantized_notes_and_slots(path: str) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    MIDI ファイルを読み込み、総チャンク数 num_chunks、量子化済みのノート配列 int32 [N_notes, 5]
    (slot, start, end, pitch, velocity)、および 4 スロット楽器コード int16 [4] を返す。
    """
    mid = mido.MidiFile(str(path))
    if mid.ticks_per_beat is None or mid.ticks_per_beat <= 0:
        raise ValueError(f"Invalid ticks_per_beat={mid.ticks_per_beat} in {path}")
    notes = extract_notes(mid)

    ticks_per_step = (mid.ticks_per_beat * BEATS_PER_BAR) / STEPS_PER_BAR
    selected_notes, slots, lane_to_slot = _choose_slots(notes)
    slot_codes = slots_to_slot_codes(slots)

    encoded: List[Tuple[int, int, int, int, int]] = []
    max_end = 0

    for note in selected_notes:
        if note.is_drum:
            slot = 0
        else:
            key = _lane_key(note)
            slot = lane_to_slot.get(key)
            if slot is None:
                continue

        start, end, pitch, velocity = _quantize_note(note, ticks_per_step)
        if end <= 0 or start < 0 or pitch < 0 or pitch >= 128:
            continue
        encoded.append((slot, start, end, pitch, velocity))
        if end > max_end:
            max_end = end

    num_chunks = max(1, (max_end + CHUNK_STEPS - 1) // CHUNK_STEPS)
    total_steps = num_chunks * CHUNK_STEPS
    if total_steps > MAX_TOTAL_STEPS:
        raise MidiTooLongError(
            f"total_steps={total_steps} exceeds MAX_TOTAL_STEPS={MAX_TOTAL_STEPS}; path={path}"
        )

    if len(encoded) == 0:
        notes_arr = np.zeros((0, 5), dtype=np.int32)
    else:
        notes_arr = np.asarray(encoded, dtype=np.int32)
    return num_chunks, notes_arr, slot_codes


def extract_quantized_notes_array(path: str) -> Tuple[int, np.ndarray]:
    """
    MIDI ファイルを読み込み、量子化済みのノート配列 int32 [N_notes, 5] (slot, start, end, pitch, velocity) と
    総チャンク数 num_chunks を返す。
    """
    num_chunks, notes_arr, _slot_codes = extract_quantized_notes_and_slots(path)
    return num_chunks, notes_arr


def rasterize_notes_to_chunks_u8(num_chunks: int, notes_arr: np.ndarray) -> np.ndarray:
    """
    量子化済みノート配列 int32 [N_notes, 5] から uint8 [num_chunks, 8, 128, 24] (値域 0..254) を構築する。
    """
    total_steps = num_chunks * CHUNK_STEPS
    flat_u8 = np.zeros((TOTAL_CHANNELS, total_steps, 128), dtype=np.uint8)
    for slot, start, end, pitch, velocity in notes_arr:
        onset_ch = int(slot) * 2
        sustain_ch = onset_ch + 1
        onset_val = np.float32(0.5 + 0.5 * (float(velocity) / 127.0))
        onset_u8 = np.uint8(np.rint(np.clip(onset_val, 0.0, 1.0) * np.float32(254.0)))
        if onset_u8 > flat_u8[onset_ch, start, pitch]:
            flat_u8[onset_ch, start, pitch] = onset_u8
        flat_u8[sustain_ch, start:end, pitch] = 254

    chunks_u8 = np.ascontiguousarray(
        flat_u8.reshape(TOTAL_CHANNELS, num_chunks, CHUNK_STEPS, 128).transpose(1, 0, 3, 2)
    )
    del flat_u8
    return chunks_u8


def midi_to_chunks_u8_direct(path: str) -> np.ndarray:
    num_chunks, notes_arr = extract_quantized_notes_array(path)
    return rasterize_notes_to_chunks_u8(num_chunks, notes_arr)


def _midi_worker(task: Tuple[int, str, int]) -> Tuple[int, str, int, Optional[bytes]]:
    """
    CPU ワーカー関数 (spawn プロセスで実行、PyTorch/CUDA 非ロード):
    MIDI ファイルを読み込み、量子化済みスパースノート配列 int32 [N_notes, 5] を zlib 圧縮して返す。
    1曲あたり平均 ~14 KB しか通信・メモリ消費しないため、Pipe 詰まり・OOM・トンネル帯域制限を完全に回避する。
    """
    midi_idx, midi_path, min_chunks = task
    try:
        n_chunks, notes_arr = extract_quantized_notes_array(midi_path)
        if n_chunks < min_chunks:
            return midi_idx, midi_path, 0, None
        comp_bytes = zlib.compress(notes_arr.tobytes(), level=1)
        return midi_idx, midi_path, int(n_chunks), comp_bytes
    except Exception:
        return midi_idx, midi_path, 0, None


class ModelWriterState:
    """
    各トークナイザーモデル (M3 / M4) の出力ファイルとオフセット状態・楽器スロット状態を管理するクラス。
    ステージングバッファにより、細かい write/fsync の連発を避け、チェックポイント単位で一括フラッシュする。
    """

    def __init__(
        self,
        model_key: str,
        model: Any,
        args: MORTM5Args,
        out_dir: str,
        split: str,
        resume: bool = True,
    ):
        self.model_key = model_key
        self.model = model
        self.args = args
        self.split = split
        self.out_dir = Path(out_dir) / model_key
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.tokens_bin_path = self.out_dir / f"{split}_tokens.bin"
        self.offsets_npy_path = self.out_dir / f"{split}_offsets.npy"
        self.slots_npy_path = self.out_dir / f"{split}_slots.npy"
        self.manifest_path = self.out_dir / f"{split}_manifest.jsonl"
        self.state_path = self.out_dir / f"{split}_state.json"

        self.next_midi_idx = 0
        self.valid_songs = 0
        self.skipped_songs = 0
        self.total_chunks = 0
        self.total_tokens = 0
        self.offsets_list: List[Tuple[int, int]] = []
        self.slots_list: List[Tuple[int, int, int, int]] = []
        self.pending_bin_buf = bytearray()
        self.pending_manifest_lines: List[str] = []

        if resume and self.state_path.exists() and self.tokens_bin_path.exists() and self.offsets_npy_path.exists():
            with open(self.state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            self.next_midi_idx = int(state["next_midi_idx"])
            self.valid_songs = int(state["valid_songs"])
            self.skipped_songs = int(state["skipped_songs"])
            self.total_chunks = int(state["total_chunks"])
            self.total_tokens = int(state["total_tokens"])

            loaded_offsets = np.load(self.offsets_npy_path)
            if loaded_offsets.ndim != 2 or loaded_offsets.shape[1] != 2 or len(loaded_offsets) < self.valid_songs:
                raise RuntimeError(
                    f"[{self.model_key}/{self.split}] Resume failed: offsets.npy has {len(loaded_offsets)} rows, "
                    f"but state.json requires at least {self.valid_songs} valid_songs. Run with --no_resume to rebuild."
                )
            loaded_offsets = loaded_offsets[: self.valid_songs]
            if self.valid_songs > 0:
                expected_end_tok = int(loaded_offsets[-1, 0] + loaded_offsets[-1, 1])
                if expected_end_tok != self.total_tokens:
                    raise RuntimeError(
                        f"[{self.model_key}/{self.split}] Resume failed: offsets end token ({expected_end_tok}) "
                        f"!= state total_tokens ({self.total_tokens}). Run with --no_resume to rebuild."
                    )
            elif self.total_tokens != 0:
                raise RuntimeError(
                    f"[{self.model_key}/{self.split}] Resume failed: valid_songs=0 but total_tokens={self.total_tokens}."
                )
            self.offsets_list = [(int(r[0]), int(r[1])) for r in loaded_offsets]

            expected_bytes = self.total_tokens * 2
            actual_bytes = os.path.getsize(self.tokens_bin_path)
            if actual_bytes < expected_bytes:
                raise RuntimeError(
                    f"[{self.model_key}/{self.split}] Resume failed: {self.tokens_bin_path} is truncated "
                    f"({actual_bytes} bytes < expected {expected_bytes} bytes). Run with --no_resume to rebuild."
                )
            if actual_bytes > expected_bytes:
                with open(self.tokens_bin_path, "r+b") as bf:
                    bf.truncate(expected_bytes)

            if self.manifest_path.exists():
                lines = []
                with open(self.manifest_path, "r", encoding="utf-8") as mf:
                    for _ in range(self.valid_songs):
                        line = mf.readline()
                        if not line:
                            raise RuntimeError(
                                f"[{self.model_key}/{self.split}] Resume failed: {self.manifest_path} has fewer than "
                                f"{self.valid_songs} lines. Run with --no_resume to rebuild."
                            )
                        lines.append(line)
                with open(self.manifest_path, "w", encoding="utf-8") as mf:
                    mf.writelines(lines)
            elif self.valid_songs > 0:
                raise RuntimeError(
                    f"[{self.model_key}/{self.split}] Resume failed: {self.manifest_path} missing while valid_songs={self.valid_songs}."
                )

            if self.slots_npy_path.exists():
                loaded_slots = np.load(self.slots_npy_path)
                if loaded_slots.ndim == 2 and loaded_slots.shape[1] == NUM_SLOT_TOKENS and len(loaded_slots) >= self.valid_songs:
                    loaded_slots = loaded_slots[: self.valid_songs]
                    self.slots_list = [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in loaded_slots]
            if len(self.slots_list) < self.valid_songs:
                self.slots_list = []
                with open(self.manifest_path, "r", encoding="utf-8") as mf:
                    for _ in range(self.valid_songs):
                        rec = json.loads(mf.readline())
                        if "slots" in rec and len(rec["slots"]) == NUM_SLOT_TOKENS:
                            s = rec["slots"]
                            self.slots_list.append((int(s[0]), int(s[1]), int(s[2]), int(s[3])))
                        else:
                            sc = self._safe_extract_slot_codes(rec.get("midi_path", ""))
                            self.slots_list.append((int(sc[0]), int(sc[1]), int(sc[2]), int(sc[3])))
        else:
            with open(self.tokens_bin_path, "wb"):
                pass
            with open(self.manifest_path, "w", encoding="utf-8"):
                pass

    @staticmethod
    def _safe_extract_slot_codes(midi_path: str) -> np.ndarray:
        if midi_path and os.path.exists(midi_path):
            try:
                return extract_slot_codes_from_midi(midi_path)
            except Exception:
                pass
        return np.asarray([SLOT_CODE_DRUMS, 0, SLOT_CODE_EMPTY, SLOT_CODE_EMPTY], dtype=np.int16)

    def append_song(
        self,
        midi_idx: int,
        midi_path: str,
        num_chunks: int,
        song_tokens_u16: np.ndarray,
        slot_codes: Optional[np.ndarray] = None,
    ):
        if midi_idx < self.next_midi_idx:
            return
        if midi_idx > self.next_midi_idx:
            raise RuntimeError(
                f"[{self.model_key}/{self.split}] Out-of-order midi_idx={midi_idx}, expected={self.next_midi_idx}"
            )

        if slot_codes is None:
            slot_codes = self._safe_extract_slot_codes(midi_path)
        slot_tuple = (int(slot_codes[0]), int(slot_codes[1]), int(slot_codes[2]), int(slot_codes[3]))

        num_tokens = int(song_tokens_u16.size)
        start_offset = self.total_tokens

        self.pending_bin_buf.extend(song_tokens_u16.tobytes())
        self.offsets_list.append((start_offset, num_tokens))
        self.slots_list.append(slot_tuple)

        record = {
            "song_idx": self.valid_songs,
            "midi_idx": midi_idx,
            "midi_path": midi_path,
            "num_chunks": num_chunks,
            "num_tokens": num_tokens,
            "start_offset": start_offset,
            "slots": list(slot_tuple),
        }
        self.pending_manifest_lines.append(json.dumps(record, ensure_ascii=False) + "\n")

        self.valid_songs += 1
        self.total_chunks += num_chunks
        self.total_tokens += num_tokens
        self.next_midi_idx = midi_idx + 1

    def record_skip(self, midi_idx: int):
        if midi_idx < self.next_midi_idx:
            return
        if midi_idx > self.next_midi_idx:
            raise RuntimeError(
                f"[{self.model_key}/{self.split}] Out-of-order skip midi_idx={midi_idx}, expected={self.next_midi_idx}"
            )
        self.skipped_songs += 1
        self.next_midi_idx = midi_idx + 1

    def flush_checkpoint(self, completed: bool = False):
        if self.pending_bin_buf:
            with open(self.tokens_bin_path, "ab") as bf:
                bf.write(self.pending_bin_buf)
                bf.flush()
                os.fsync(bf.fileno())
            self.pending_bin_buf.clear()

        if self.pending_manifest_lines:
            with open(self.manifest_path, "a", encoding="utf-8") as mf:
                mf.writelines(self.pending_manifest_lines)
                mf.flush()
                os.fsync(mf.fileno())
            self.pending_manifest_lines.clear()

        if len(self.offsets_list) > 0:
            offsets_arr = np.asarray(self.offsets_list, dtype=np.int64)
            slots_arr = np.asarray(self.slots_list, dtype=np.int16)
        else:
            offsets_arr = np.zeros((0, 2), dtype=np.int64)
            slots_arr = np.zeros((0, NUM_SLOT_TOKENS), dtype=np.int16)

        tmp_offsets = str(self.offsets_npy_path) + ".tmp.npy"
        np.save(tmp_offsets, offsets_arr)
        os.replace(tmp_offsets, self.offsets_npy_path)

        tmp_slots = str(self.slots_npy_path) + ".tmp.npy"
        np.save(tmp_slots, slots_arr)
        os.replace(tmp_slots, self.slots_npy_path)

        state = {
            "model_key": self.model_key,
            "split": self.split,
            "completed": completed,
            "next_midi_idx": self.next_midi_idx,
            "valid_songs": self.valid_songs,
            "skipped_songs": self.skipped_songs,
            "total_chunks": self.total_chunks,
            "total_tokens": self.total_tokens,
            "vq_groups": self.args.vq_groups,
            "vq_layers": self.args.vq_layers,
            "codebook_size": self.args.codebook_size,
            "tokens_per_chunk": self.args.vq_groups * self.args.vq_layers,
            "pad_token_id": self.args.pad_token_id,
            "bos_token_id": self.args.bos_token_id,
            "eos_token_id": self.args.eos_token_id,
            "token_offset": self.args.token_offset,
            "vocab_size": self.args.vocab_size,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        tmp_state = str(self.state_path) + ".tmp"
        with open(tmp_state, "w", encoding="utf-8") as sf:
            json.dump(state, sf, indent=2, ensure_ascii=False)
        os.replace(tmp_state, self.state_path)

    def close_files_only(self):
        pass

    def close(self, completed: bool = True):
        self.flush_checkpoint(completed=completed)



# ==============================================================================
# Colab Remote GPU Worker Hot-Patch & Client Logic (Google Drive Direct Save)
# ==============================================================================
TOKENIZER_HOT_PATCH = """
import contextlib, io, json, os, time, zlib, threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from starlette.responses import JSONResponse

if "ResNetEncoder" not in globals() or "ResNetDecoder" not in globals() or "ResNetBlock" not in globals():
    from mortm.models.modules.layers import ResNetBlock, ResNetEncoder, ResNetDecoder
if "GroupedResidualVQ" not in globals():
    from vector_quantize_pytorch import GroupedResidualVQ

RVQ_TOKEN_OFFSET = 3
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2

class _HotFactorizedVQStage(nn.Module):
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
    ):
        super().__init__()
        self.dim = int(dim)
        self.codebook_size = int(codebook_size)
        self.codebook_dim = int(codebook_dim)
        self.decay = float(decay)
        self.eps = float(eps)
        self.threshold_ema_dead_code = float(threshold_ema_dead_code)
        self.kmeans_init = bool(kmeans_init)
        self.kmeans_iters = int(kmeans_iters)
        self.in_proj = nn.utils.parametrizations.weight_norm(nn.Linear(self.dim, self.codebook_dim, bias=True))
        self.out_proj = nn.utils.parametrizations.weight_norm(nn.Linear(self.codebook_dim, self.dim, bias=True))
        init_embed = (
            torch.zeros(self.codebook_size, self.codebook_dim, dtype=torch.float32)
            if self.kmeans_init
            else torch.randn(self.codebook_size, self.codebook_dim, dtype=torch.float32) * (self.codebook_dim ** -0.5)
        )
        self.register_buffer("initted", torch.tensor(not self.kmeans_init, dtype=torch.bool))
        self.register_buffer("cluster_size", torch.ones(self.codebook_size, dtype=torch.float32))
        self.register_buffer("embed_avg", init_embed.clone())
        self.register_buffer("embed", init_embed.clone())

    @torch.no_grad()
    def _init_kmeans_(self, flat_ze: torch.Tensor) -> None:
        samples = flat_ze.float()
        num_samples = int(samples.size(0))
        if num_samples == 0:
            return
        if num_samples >= self.codebook_size:
            perm = torch.randperm(num_samples, device=samples.device)[: self.codebook_size]
            centroids = samples[perm].clone()
        else:
            idx = torch.randint(0, num_samples, (self.codebook_size,), device=samples.device)
            centroids = samples[idx].clone()
        s_norm = F.normalize(samples, dim=-1, eps=self.eps)
        counts = torch.ones(self.codebook_size, dtype=torch.float32, device=samples.device)
        for _ in range(self.kmeans_iters):
            c_norm = F.normalize(centroids, dim=-1, eps=self.eps)
            assign = torch.argmax(s_norm @ c_norm.t(), dim=-1)
            one_hot = F.one_hot(assign, self.codebook_size).float()
            counts = one_hot.sum(dim=0)
            sums = one_hot.t() @ samples
            non_empty = counts > 0
            if non_empty.any():
                centroids[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(-1)
            empty = ~non_empty
            if empty.any():
                ridx = torch.randint(0, num_samples, (int(empty.sum().item()),), device=samples.device)
                centroids[empty] = samples[ridx]
        self.embed.copy_(centroids)
        self.embed_avg.copy_(centroids * counts.unsqueeze(-1))
        self.cluster_size.copy_(counts.clamp_min(1.0))
        self.initted.fill_(True)

    def forward(self, residual: torch.Tensor, active_mask=None):
        z_e = self.in_proj(residual)
        ac_ctx = (
            torch.autocast(device_type=residual.device.type, enabled=False)
            if residual.device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with ac_ctx:
            z_e_f = z_e.float()
            has_active = active_mask is not None and bool((active_mask > 0.5).any())
            active_ze = z_e_f[active_mask > 0.5] if has_active else z_e_f
            if self.training and not bool(self.initted) and active_ze.size(0) > 0:
                self._init_kmeans_(active_ze.detach())
            z_e_norm = F.normalize(z_e_f, dim=-1, eps=self.eps)
            cb_norm = F.normalize(self.embed.float(), dim=-1, eps=self.eps)
            indices = torch.argmax(z_e_norm @ cb_norm.t(), dim=-1)
            if self.training:
                one_hot = F.one_hot(indices, self.codebook_size).float()
                if active_mask is not None:
                    one_hot = one_hot * active_mask.float().unsqueeze(-1)
                cnt = one_hot.sum(dim=0)
                esum = one_hot.t() @ z_e_f.detach()
                if float(cnt.sum().item()) > 0.0:
                    self.cluster_size.mul_(self.decay).add_(cnt, alpha=1.0 - self.decay)
                    self.embed_avg.mul_(self.decay).add_(esum, alpha=1.0 - self.decay)
                    total_n = self.cluster_size.sum()
                    smoothed = (self.cluster_size + self.eps) / (total_n + self.codebook_size * self.eps) * total_n
                    self.embed.copy_(self.embed_avg / smoothed.unsqueeze(-1))
                    if self.threshold_ema_dead_code > 0.0:
                        dead = self.cluster_size < self.threshold_ema_dead_code
                        if dead.any() and active_ze.size(0) > 0:
                            num_dead = int(dead.sum().item())
                            ridx = torch.randint(0, active_ze.size(0), (num_dead,), device=active_ze.device)
                            repl = active_ze.detach()[ridx]
                            self.embed[dead] = repl
                            self.embed_avg[dead] = repl * self.threshold_ema_dead_code
                            self.cluster_size[dead] = self.threshold_ema_dead_code
            z_q_low = F.embedding(indices, self.embed)
            commit_per_item = F.mse_loss(z_e_f, z_q_low.detach(), reduction="none").mean(dim=-1)
        z_q_st = z_e + (z_q_low.to(dtype=z_e.dtype) - z_e).detach()
        z_q_out = self.out_proj(z_q_st)
        return z_q_out, indices, commit_per_item

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        z_q_low = F.embedding(indices, self.embed).to(dtype=self.out_proj.weight.dtype)
        return self.out_proj(z_q_low)

class _HotFactorizedResidualVQ(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        num_quantizers: int,
        codebook_size: int,
        codebook_dim: int,
        quantizer_dropout: float = 0.0,
        threshold_ema_dead_code: float = 0.05,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        decay: float = 0.999,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_quantizers = int(num_quantizers)
        self.codebook_size = int(codebook_size)
        self.codebook_dim = int(codebook_dim)
        self.quantizer_dropout = float(quantizer_dropout)
        self.layers = nn.ModuleList([
            _HotFactorizedVQStage(
                dim=self.dim,
                codebook_size=self.codebook_size,
                codebook_dim=self.codebook_dim,
                decay=decay,
                eps=eps,
                threshold_ema_dead_code=threshold_ema_dead_code,
                kmeans_init=kmeans_init,
                kmeans_iters=kmeans_iters,
            )
            for _ in range(self.num_quantizers)
        ])

    def forward(self, z: torch.Tensor, num_active_layers=None):
        if z.dim() not in (2, 3):
            raise ValueError(f"FactorizedResidualVQ expects 2D or 3D tensor, got {tuple(z.shape)}")
        flat_z = z.reshape(-1, z.size(-1))
        n_items = flat_z.size(0)
        if num_active_layers is not None:
            n_val = int(num_active_layers)
            if not (1 <= n_val <= self.num_quantizers):
                raise ValueError(f"num_active_layers must be in [1, {self.num_quantizers}], got {n_val}")
            n_q = torch.full((n_items,), n_val, dtype=torch.long, device=z.device)
        elif self.training and self.quantizer_dropout > 0.0:
            drop_mask = torch.rand(n_items, device=z.device) < self.quantizer_dropout
            rand_cutoff = torch.randint(1, self.num_quantizers + 1, (n_items,), device=z.device)
            n_q = torch.where(drop_mask, rand_cutoff, torch.full((n_items,), self.num_quantizers, dtype=torch.long, device=z.device))
        else:
            n_q = torch.full((n_items,), self.num_quantizers, dtype=torch.long, device=z.device)
        residual = flat_z
        z_q_sum = torch.zeros_like(flat_z)
        commit_sum = torch.zeros((), dtype=torch.float32, device=z.device)
        active_layer_count = 0
        all_indices = []
        for l, layer in enumerate(self.layers):
            active_l = l < n_q
            active_f = active_l.float()
            z_q_l, idx_l, commit_l = layer(residual, active_mask=active_f)
            z_q_sum = z_q_sum + z_q_l * active_l.to(dtype=z_q_l.dtype).unsqueeze(-1)
            residual = residual - z_q_l
            if bool(active_l.any()):
                commit_sum = commit_sum + (commit_l * active_f).sum() / active_f.sum()
                active_layer_count += 1
            all_indices.append(idx_l)
        commit_loss = commit_sum / max(1, active_layer_count)
        indices = torch.stack(all_indices, dim=-1).reshape(*z.shape[:-1], self.num_quantizers).unsqueeze(0)
        return z_q_sum.reshape_as(z), indices, commit_loss

    def decode_from_indices(self, indices: torch.Tensor, num_active_layers=None) -> torch.Tensor:
        if indices.dim() == 3:
            if indices.size(0) != 1:
                raise ValueError(f"Expected group dim 1 for FactorizedResidualVQ, got {tuple(indices.shape)}")
            idx_2d = indices[0]
        elif indices.dim() == 2:
            idx_2d = indices
        else:
            raise ValueError(f"Expected 2D or 3D indices, got {tuple(indices.shape)}")
        l_in = int(idx_2d.size(-1))
        n_use = l_in if num_active_layers is None else int(num_active_layers)
        if not (1 <= n_use <= min(l_in, self.num_quantizers)):
            raise ValueError(f"num_active_layers ({n_use}) out of range [1, {min(l_in, self.num_quantizers)}]")
        out = self.layers[0].decode_indices(idx_2d[:, 0])
        for l in range(1, n_use):
            out = out + self.layers[l].decode_indices(idx_2d[:, l])
        return out

    def get_output_from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return self.decode_from_indices(indices, num_active_layers=None)

class _HotOnsetVelocityQuantizer:
    def __init__(self, num_bins: int = 0):
        self.num_bins = int(num_bins)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_bins == 0:
            return x
        onset = x[..., 0::2, :, :]
        is_onset = onset >= 0.5
        v_norm = ((onset - 0.5) * 2.0).clamp(0.0, 1.0)
        bins_f = float(self.num_bins)
        bin_idx = torch.clamp((v_norm * bins_f).floor(), 0.0, float(self.num_bins - 1))
        v_q = (bin_idx + 0.5) / bins_f
        onset_q = torch.where(is_onset, 0.5 + 0.5 * v_q, torch.zeros_like(onset)).to(dtype=x.dtype)
        out = x.clone()
        out[..., 0::2, :, :] = onset_q
        return out


class _HotEuclideanVQStage(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        decay: float = 0.999,
        eps: float = 1e-5,
        threshold_ema_dead_code: float = 0.05,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        kmeans_init_min_samples=None,
    ):
        super().__init__()
        self.dim = int(dim)
        self.codebook_size = int(codebook_size)
        self.decay = float(decay)
        self.eps = float(eps)
        self.threshold_ema_dead_code = float(threshold_ema_dead_code)
        self.kmeans_init = bool(kmeans_init)
        self.kmeans_iters = int(kmeans_iters)
        self.kmeans_init_min_samples = (
            max(self.codebook_size * 2, self.codebook_size + 1)
            if kmeans_init_min_samples is None
            else int(kmeans_init_min_samples)
        )
        self._init_reservoir = []
        self._init_reservoir_count = 0
        init_embed = (
            torch.zeros(self.codebook_size, self.dim, dtype=torch.float32)
            if self.kmeans_init
            else torch.randn(self.codebook_size, self.dim, dtype=torch.float32) * (self.dim ** -0.5)
        )
        self.register_buffer("initted", torch.tensor(not self.kmeans_init, dtype=torch.bool))
        self.register_buffer("cluster_size", torch.ones(self.codebook_size, dtype=torch.float32))
        self.register_buffer("embed_avg", init_embed.clone())
        self.register_buffer("embed", init_embed.clone())

    @staticmethod
    def _pairwise_sq_dist(x: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
        return torch.cdist(x, cb, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").pow(2)

    @torch.no_grad()
    def _sample_rows(self, samples: torch.Tensor, count: int) -> torch.Tensor:
        num_samples = int(samples.size(0))
        if num_samples == 0:
            return torch.zeros(count, self.dim, device=samples.device, dtype=samples.dtype)
        if num_samples >= count:
            idx = torch.randperm(num_samples, device=samples.device)[:count]
        else:
            idx = torch.randint(0, num_samples, (count,), device=samples.device)
        return samples[idx].clone()

    @torch.no_grad()
    def _init_kmeans_(self, flat_ze: torch.Tensor) -> None:
        num_samples = int(flat_ze.size(0))
        if num_samples == 0:
            return
        centroids = self._sample_rows(flat_ze, self.codebook_size)
        cluster_counts = torch.ones(self.codebook_size, device=flat_ze.device, dtype=flat_ze.dtype)
        for _ in range(self.kmeans_iters):
            assign = torch.argmin(self._pairwise_sq_dist(flat_ze, centroids), dim=-1)
            counts = torch.bincount(assign, minlength=self.codebook_size).to(dtype=flat_ze.dtype)
            sums = torch.zeros_like(centroids)
            sums.index_add_(0, assign, flat_ze)
            non_empty = counts > 0
            centroids = torch.where(non_empty.unsqueeze(-1), sums / counts.clamp_min(1.0).unsqueeze(-1), centroids)
            empty = ~non_empty
            if empty.any():
                centroids[empty] = self._sample_rows(flat_ze, int(empty.sum().item()))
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
    def _try_reservoir_init_(self, active_ze: torch.Tensor, allow_init: bool) -> bool:
        if bool(self.initted.item()):
            return True
        if not allow_init:
            return False
        if active_ze.size(0) > 0:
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
    def _update_ema_(self, z_e_f: torch.Tensor, indices: torch.Tensor, active_ze: torch.Tensor, active_mask=None) -> None:
        weights = active_mask.to(dtype=z_e_f.dtype) if active_mask is not None else torch.ones(z_e_f.size(0), device=z_e_f.device, dtype=z_e_f.dtype)
        cnt = torch.zeros(self.codebook_size, device=z_e_f.device, dtype=z_e_f.dtype)
        cnt.scatter_add_(0, indices, weights)
        esum = torch.zeros(self.codebook_size, self.dim, device=z_e_f.device, dtype=z_e_f.dtype)
        esum.index_add_(0, indices, z_e_f.detach() * weights.unsqueeze(-1))
        if cnt.sum() <= 0:
            return
        self.cluster_size.mul_(self.decay).add_(cnt, alpha=1.0 - self.decay)
        self.embed_avg.mul_(self.decay).add_(esum, alpha=1.0 - self.decay)
        total_n = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.eps) / (total_n + self.codebook_size * self.eps) * total_n
        self.embed.copy_(self.embed_avg / smoothed.unsqueeze(-1))
        if self.threshold_ema_dead_code > 0.0:
            dead = self.cluster_size < self.threshold_ema_dead_code
            if dead.any():
                dead_indices = dead.nonzero(as_tuple=False).squeeze(-1)
                n_replace = min(int(dead_indices.numel()), int(active_ze.size(0)))
                if n_replace > 0:
                    if int(dead_indices.numel()) > n_replace:
                        chosen_dead = dead_indices[torch.randperm(dead_indices.numel(), device=dead_indices.device)[:n_replace]]
                    else:
                        chosen_dead = dead_indices
                    repl = self._sample_rows(active_ze.detach(), n_replace)
                    reset_cs = max(self.threshold_ema_dead_code * 2.0, 1e-3)
                    self.embed[chosen_dead] = repl
                    self.embed_avg[chosen_dead] = repl * reset_cs
                    self.cluster_size[chosen_dead] = reset_cs

    def forward(self, residual: torch.Tensor, active_mask=None, allow_init: bool = True):
        device_type = residual.device.type
        ac_ctx = torch.autocast(device_type=device_type, enabled=False) if device_type in ("cuda", "cpu") else contextlib.nullcontext()
        with ac_ctx:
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
            indices = torch.argmin(self._pairwise_sq_dist(residual_f, self.embed.float()), dim=-1)
            if self.training:
                self._update_ema_(residual_f, indices, active_ze, active_mask)
            z_q = F.embedding(indices, self.embed)
            commit_per_item = F.mse_loss(residual_f, z_q.detach(), reduction="none").mean(dim=-1)
        return z_q.to(dtype=residual.dtype), indices, commit_per_item

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices, self.embed)


class _HotEuclideanResidualVQ(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        num_quantizers: int,
        codebook_size: int,
        quantizer_dropout: float = 0.0,
        threshold_ema_dead_code: float = 0.05,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        decay: float = 0.999,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_quantizers = int(num_quantizers)
        self.codebook_size = int(codebook_size)
        self.codebook_dim = self.dim
        self.quantizer_dropout = float(quantizer_dropout)
        self.layers = nn.ModuleList([
            _HotEuclideanVQStage(
                dim=self.dim,
                codebook_size=self.codebook_size,
                decay=decay,
                eps=eps,
                threshold_ema_dead_code=threshold_ema_dead_code,
                kmeans_init=kmeans_init,
                kmeans_iters=kmeans_iters,
            )
            for _ in range(self.num_quantizers)
        ])

    def forward(self, z: torch.Tensor, num_active_layers=None):
        flat_z = z.reshape(-1, self.dim)
        n_items = int(flat_z.size(0))
        if num_active_layers is not None:
            n_q = torch.full((n_items,), int(num_active_layers), dtype=torch.long, device=z.device)
        elif self.training and self.quantizer_dropout > 0.0:
            drop_mask = torch.rand(n_items, device=z.device) < self.quantizer_dropout
            rand_cutoff = torch.randint(1, self.num_quantizers + 1, (n_items,), device=z.device)
            n_q = torch.where(drop_mask, rand_cutoff, torch.full((n_items,), self.num_quantizers, dtype=torch.long, device=z.device))
        else:
            n_q = torch.full((n_items,), self.num_quantizers, dtype=torch.long, device=z.device)
        device_type = z.device.type
        ac_ctx = torch.autocast(device_type=device_type, enabled=False) if device_type in ("cuda", "cpu") else contextlib.nullcontext()
        with ac_ctx:
            residual = flat_z.float()
            z_q_sum = None
            commit_sum = torch.zeros((), dtype=torch.float32, device=z.device)
            active_layer_count = 0
            all_indices = []
            prev_initted = True
            any_initted = False
            for l_idx, layer in enumerate(self.layers):
                active_l = l_idx < n_q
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
        indices = torch.stack(all_indices, dim=-1).reshape(*z.shape[:-1], self.num_quantizers).unsqueeze(0)
        if not any_initted:
            return flat_z.reshape_as(z), indices, commit_loss
        x_q = flat_z + (z_q_sum.to(dtype=flat_z.dtype) - flat_z).detach()
        return x_q.reshape_as(z), indices, commit_loss

    def decode_from_indices(self, indices: torch.Tensor, num_active_layers=None) -> torch.Tensor:
        idx_2d = indices.squeeze(0) if indices.dim() == 3 else indices
        n_use = int(idx_2d.size(-1)) if num_active_layers is None else int(num_active_layers)
        out = self.layers[0].decode_indices(idx_2d[:, 0])
        for l_idx in range(1, n_use):
            out = out + self.layers[l_idx].decode_indices(idx_2d[:, l_idx])
        return out

    def get_output_from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return self.decode_from_indices(indices, num_active_layers=None)


def _build_hot_tok_l2_rvq(m, args):
    try:
        from mortm.models.modules.vq import EuclideanResidualVQ as _RepoEuclideanResidualVQ
        return _RepoEuclideanResidualVQ(
            dim=args.encoder_wout,
            num_quantizers=m.num_quantizers,
            codebook_size=m.codebook_size,
            quantizer_dropout=m.quantizer_dropout,
            sync_codebook=False,
            threshold_ema_dead_code=0.05,
            kmeans_init=True,
            kmeans_iters=10,
            decay=0.999,
        )
    except Exception:
        return _HotEuclideanResidualVQ(
            dim=args.encoder_wout,
            num_quantizers=m.num_quantizers,
            codebook_size=m.codebook_size,
            quantizer_dropout=m.quantizer_dropout,
            threshold_ema_dead_code=0.05,
            kmeans_init=True,
            kmeans_iters=10,
            decay=0.999,
        )


_HOT_TOK_RVQ_BUILDERS = {
    "grouped": lambda m, args: GroupedResidualVQ(
        dim=args.encoder_wout,
        groups=m.vq_groups,
        codebook_dim=m.codebook_dim,
        num_quantizers=m.num_quantizers,
        codebook_size=m.codebook_size,
        sync_codebook=False,
        threshold_ema_dead_code=0.05,
        rotation_trick=False,
        kmeans_init=True,
        kmeans_iters=10,
        decay=0.999,
    ),
    "factorized": lambda m, args: _HotFactorizedResidualVQ(
        dim=args.encoder_wout,
        num_quantizers=m.num_quantizers,
        codebook_size=m.codebook_size,
        codebook_dim=m.codebook_dim,
        quantizer_dropout=m.quantizer_dropout,
        threshold_ema_dead_code=0.05,
        kmeans_init=True,
        kmeans_iters=10,
        decay=0.999,
    ),
    "l2_rvq": _build_hot_tok_l2_rvq,
}

def _build_hot_encoder(args):
    enc = ResNetEncoder(args)
    extra = int(getattr(args, "extra_bottle_blocks", 0) or 0)
    if extra > 0 and len(enc.resnet) == 10:
        bottle_ch = int(getattr(args, "bottle_channel", 128))
        enc.resnet = nn.Sequential(
            *list(enc.resnet.children()),
            *(ResNetBlock(bottle_ch, bottle_ch, stride=1) for _ in range(extra)),
        )
        enc.extra_bottle_blocks = extra
    return enc


def _build_hot_decoder(args):
    dec = ResNetDecoder(args)
    extra = int(getattr(args, "extra_bottle_blocks", 0) or 0)
    if extra > 0 and len(dec.decoder) == 10:
        bottle_ch = int(getattr(args, "bottle_channel", 128))
        dec.decoder = nn.Sequential(
            *(ResNetBlock(bottle_ch, bottle_ch, stride=1) for _ in range(extra)),
            *list(dec.decoder.children()),
        )
        dec.extra_bottle_blocks = extra
    return dec


class _TokMidiVision(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.encoder = _build_hot_encoder(args)
        self.vq_type = str(getattr(args, "vq_type", "grouped") or "grouped").strip().lower()
        self.vq_groups = int(getattr(args, "vq_groups", 4))
        self.num_quantizers = int(getattr(args, "encoder_layer", getattr(args, "vq_layers", 2)))
        if args.encoder_wout % self.vq_groups != 0:
            raise ValueError(f"encoder_wout ({args.encoder_wout}) must be divisible by vq_groups ({self.vq_groups})")
        self.pre_vq_norm_dim = args.encoder_wout // self.vq_groups
        raw_cb_dim = getattr(args, "codebook_dim", None)
        self.codebook_dim = self.pre_vq_norm_dim if raw_cb_dim is None else int(raw_cb_dim)
        self.codebook_size = int(getattr(args, "codebook_size", 2048))
        self.quantizer_dropout = float(getattr(args, "quantizer_dropout", 0.0) or 0.0)
        self.token_offset = int(getattr(args, "token_offset", RVQ_TOKEN_OFFSET))
        self.onset_velocity_bins = int(getattr(args, "onset_velocity_bins", 0) or 0)
        if self.vq_type in ("factorized", "l2_rvq") and self.vq_groups != 1:
            raise ValueError(f"vq_type='{self.vq_type}' requires vq_groups == 1, got {self.vq_groups}")
        builder = _HOT_TOK_RVQ_BUILDERS.get(self.vq_type)
        if builder is None:
            raise ValueError(f"Unsupported vq_type: {self.vq_type!r}")
        self.pre_vq_norm = nn.LayerNorm(self.pre_vq_norm_dim, elementwise_affine=False)
        self.rvq = builder(self, args)
        self.use_pre_vq_norm = bool(getattr(args, "use_pre_vq_norm", True))
        self.decoder = _build_hot_decoder(args)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if any(k.startswith("vq.") for k in state_dict.keys()):
            self.use_pre_vq_norm = False
            state_dict = {(k.replace("vq.", "rvq.", 1) if k.startswith("vq.") else k): v for k, v in state_dict.items()}
        elif "use_pre_vq_norm" not in self.__dict__:
            self.use_pre_vq_norm = True
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def preprocess_input(self, x: torch.Tensor) -> torch.Tensor:
        bins = int(getattr(self, "onset_velocity_bins", 0) or 0)
        if bins <= 0:
            return x
        vq_obj = getattr(self, "velocity_quantizer", None)
        if vq_obj is None:
            try:
                from mortm.models.modules.vq import OnsetVelocityQuantizer as _RepoOnsetVelocityQuantizer
                vq_obj = _RepoOnsetVelocityQuantizer(bins)
            except Exception:
                vq_obj = _HotOnsetVelocityQuantizer(bins)
            self.velocity_quantizer = vq_obj
        return vq_obj.apply(x)

    @torch.inference_mode()
    def encode_tokens(self, x: torch.Tensor, include_offset: bool = True) -> torch.Tensor:
        x = self.preprocess_input(x)
        z = self.encoder(x)
        if getattr(self, "use_pre_vq_norm", True):
            orig_shape = z.shape
            z = self.pre_vq_norm(z.reshape(*orig_shape[:-1], self.vq_groups, self.pre_vq_norm_dim)).reshape(orig_shape)
        _, tokens, _ = self.rvq(z)
        offset_base = getattr(self, "token_offset", RVQ_TOKEN_OFFSET) if include_offset else 0
        group_offsets = (
            torch.arange(self.vq_groups, device=tokens.device, dtype=tokens.dtype) * self.codebook_size + offset_base
        )
        return (tokens.movedim(0, -1) + group_offsets).flatten(-2)

def _build_hot_tok_model(args):
    vq_type = str(getattr(args, "vq_type", "grouped") or "grouped").strip().lower()
    if vq_type in ("factorized", "l2_rvq") or int(getattr(args, "onset_velocity_bins", 0) or 0) > 0:
        try:
            import mortm.models.modules.vq  # noqa: F401
            from mortm.models.modules.config import MORTM5Args as _RepoMORTM5Args
            from mortm.models.mortm5 import MidiVision as _RepoMidiVision
            return _RepoMidiVision(_RepoMORTM5Args(vars(args)), sync_codebook=False)
        except Exception:
            pass
    return _TokMidiVision(args)


class _RemoteWriterState:
    def __init__(self, model_key: str, meta_cfg: dict, out_dir: str, split: str, resume: bool = True):
        self.model_key = model_key
        self.meta_cfg = meta_cfg
        self.split = split
        self.out_dir = Path(out_dir) / model_key
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.tokens_bin_path = self.out_dir / f"{split}_tokens.bin"
        self.offsets_npy_path = self.out_dir / f"{split}_offsets.npy"
        self.manifest_path = self.out_dir / f"{split}_manifest.jsonl"
        self.state_path = self.out_dir / f"{split}_state.json"

        self.next_midi_idx = 0
        self.valid_songs = 0
        self.skipped_songs = 0
        self.total_chunks = 0
        self.total_tokens = 0
        self.offsets_list = []
        self.pending_bin_buf = bytearray()
        self.pending_manifest_lines = []
        self._bin_fp = None
        self._bytes_since_sync = 0

        if resume and self.state_path.exists() and self.tokens_bin_path.exists() and self.offsets_npy_path.exists():
            with open(self.state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            self.next_midi_idx = int(state["next_midi_idx"])
            self.valid_songs = int(state["valid_songs"])
            self.skipped_songs = int(state["skipped_songs"])
            self.total_chunks = int(state["total_chunks"])
            self.total_tokens = int(state["total_tokens"])

            expected_bytes = self.total_tokens * 2
            actual_bytes = os.path.getsize(self.tokens_bin_path)

            if bool(state.get("completed", False)) and actual_bytes == expected_bytes:
                return

            loaded_offsets = np.load(self.offsets_npy_path)
            if loaded_offsets.ndim != 2 or loaded_offsets.shape[1] != 2 or len(loaded_offsets) < self.valid_songs:
                raise RuntimeError(f"[{self.model_key}/{self.split}] Resume offsets mismatch.")
            loaded_offsets = loaded_offsets[: self.valid_songs]

            need_rollback = actual_bytes < expected_bytes
            if need_rollback:
                actual_tokens = actual_bytes // 2
                ends = loaded_offsets[:, 0] + loaded_offsets[:, 1]
                valid_in_bin = int(np.searchsorted(ends, actual_tokens, side="right"))
                loaded_offsets = loaded_offsets[:valid_in_bin]
                self.valid_songs = valid_in_bin
                self.total_tokens = int(ends[valid_in_bin - 1]) if valid_in_bin > 0 else 0
                tokens_per_chunk = int(self.meta_cfg["vq_groups"]) * int(self.meta_cfg["vq_layers"])
                self.total_chunks = self.total_tokens // tokens_per_chunk
                expected_bytes = self.total_tokens * 2

            if self.valid_songs > 0:
                expected_end_tok = int(loaded_offsets[-1, 0] + loaded_offsets[-1, 1])
                if expected_end_tok != self.total_tokens:
                    raise RuntimeError(f"[{self.model_key}/{self.split}] Resume total_tokens mismatch.")
            self.offsets_list = [(int(r[0]), int(r[1])) for r in loaded_offsets]

            if actual_bytes > expected_bytes:
                with open(self.tokens_bin_path, "r+b") as bf:
                    bf.truncate(expected_bytes)

            if need_rollback and self.manifest_path.exists():
                lines = []
                with open(self.manifest_path, "r", encoding="utf-8") as mf:
                    for _ in range(self.valid_songs):
                        line = mf.readline()
                        if not line:
                            break
                        lines.append(line)
                if len(lines) < self.valid_songs:
                    self.valid_songs = len(lines)
                    loaded_offsets = loaded_offsets[: self.valid_songs]
                    self.offsets_list = self.offsets_list[: self.valid_songs]
                    self.total_tokens = int(loaded_offsets[-1, 0] + loaded_offsets[-1, 1]) if self.valid_songs > 0 else 0
                    tokens_per_chunk = int(self.meta_cfg["vq_groups"]) * int(self.meta_cfg["vq_layers"])
                    self.total_chunks = self.total_tokens // tokens_per_chunk
                    expected_bytes = self.total_tokens * 2
                    with open(self.tokens_bin_path, "r+b") as bf:
                        bf.truncate(expected_bytes)
                if self.valid_songs > 0:
                    last_rec = json.loads(lines[-1])
                    self.next_midi_idx = int(last_rec["midi_idx"]) + 1
                    self.skipped_songs = max(0, self.next_midi_idx - self.valid_songs)
                else:
                    self.next_midi_idx = 0
                    self.skipped_songs = 0
                with open(self.manifest_path, "w", encoding="utf-8") as mf:
                    mf.writelines(lines)
                tmp_offsets = str(self.offsets_npy_path) + ".tmp.npy"
                np.save(tmp_offsets, np.asarray(self.offsets_list, dtype=np.int64) if self.offsets_list else np.zeros((0, 2), dtype=np.int64))
                os.replace(tmp_offsets, self.offsets_npy_path)
                tmp_state = str(self.state_path) + ".tmp"
                with open(tmp_state, "w", encoding="utf-8") as sf:
                    json.dump(self.get_state_dict(completed=False), sf, indent=2, ensure_ascii=False)
                os.replace(tmp_state, self.state_path)
        else:
            with open(self.tokens_bin_path, "wb"):
                pass
            with open(self.manifest_path, "w", encoding="utf-8"):
                pass

    def append_song(self, midi_idx: int, midi_path: str, num_chunks: int, song_tokens_u16: np.ndarray):
        if midi_idx < self.next_midi_idx:
            return
        if midi_idx > self.next_midi_idx:
            raise RuntimeError(f"[{self.model_key}/{self.split}] Out-of-order midi_idx={midi_idx}, expected={self.next_midi_idx}")

        num_tokens = int(song_tokens_u16.size)
        start_offset = self.total_tokens
        self.pending_bin_buf.extend(song_tokens_u16.tobytes())
        self.offsets_list.append((start_offset, num_tokens))

        record = {
            "song_idx": self.valid_songs,
            "midi_idx": midi_idx,
            "midi_path": midi_path,
            "num_chunks": num_chunks,
            "num_tokens": num_tokens,
            "start_offset": start_offset,
        }
        self.pending_manifest_lines.append(json.dumps(record, ensure_ascii=False) + "\\n")

        self.valid_songs += 1
        self.total_chunks += num_chunks
        self.total_tokens += num_tokens
        self.next_midi_idx = midi_idx + 1

    def record_skip(self, midi_idx: int):
        if midi_idx < self.next_midi_idx:
            return
        if midi_idx > self.next_midi_idx:
            raise RuntimeError(f"[{self.model_key}/{self.split}] Out-of-order skip midi_idx={midi_idx}, expected={self.next_midi_idx}")
        self.skipped_songs += 1
        self.next_midi_idx = midi_idx + 1

    def get_state_dict(self, completed: bool = False) -> dict:
        return {
            "model_key": self.model_key,
            "split": self.split,
            "completed": completed,
            "next_midi_idx": self.next_midi_idx,
            "valid_songs": self.valid_songs,
            "skipped_songs": self.skipped_songs,
            "total_chunks": self.total_chunks,
            "total_tokens": self.total_tokens,
            "vq_groups": int(self.meta_cfg["vq_groups"]),
            "vq_layers": int(self.meta_cfg["vq_layers"]),
            "codebook_size": int(self.meta_cfg["codebook_size"]),
            "tokens_per_chunk": int(self.meta_cfg["vq_groups"]) * int(self.meta_cfg["vq_layers"]),
            "pad_token_id": PAD_TOKEN_ID,
            "bos_token_id": BOS_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "token_offset": RVQ_TOKEN_OFFSET,
            "vocab_size": int(self.meta_cfg["vocab_size"]),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def flush_checkpoint(self, completed: bool = False) -> dict:
        if self.pending_bin_buf:
            if self._bin_fp is None:
                self._bin_fp = open(self.tokens_bin_path, "ab")
            self._bin_fp.write(self.pending_bin_buf)
            self._bin_fp.flush()
            os.fsync(self._bin_fp.fileno())
            self._bytes_since_sync += len(self.pending_bin_buf)
            self.pending_bin_buf.clear()

        if completed or self._bytes_since_sync >= 512 * 1024 * 1024:
            if self._bin_fp is not None:
                self._bin_fp.close()
                self._bin_fp = None
                self._bytes_since_sync = 0

        if self.pending_manifest_lines:
            with open(self.manifest_path, "a", encoding="utf-8") as mf:
                mf.writelines(self.pending_manifest_lines)
                mf.flush()
                os.fsync(mf.fileno())
            self.pending_manifest_lines.clear()

        if len(self.offsets_list) > 0:
            offsets_arr = np.asarray(self.offsets_list, dtype=np.int64)
        else:
            offsets_arr = np.zeros((0, 2), dtype=np.int64)

        tmp_offsets = str(self.offsets_npy_path) + ".tmp.npy"
        np.save(tmp_offsets, offsets_arr)
        os.replace(tmp_offsets, self.offsets_npy_path)

        state = self.get_state_dict(completed=completed)
        tmp_state = str(self.state_path) + ".tmp"
        with open(tmp_state, "w", encoding="utf-8") as sf:
            json.dump(state, sf, indent=2, ensure_ascii=False)
        os.replace(tmp_state, self.state_path)
        return state



def _clean_sd(sd):
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    elif isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    cleaned = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("_orig_mod."):
            nk = nk[len("_orig_mod."):]
        cleaned[nk] = v
    return cleaned


async def _tok_probe_models(request):
    body = await request.json()
    models_spec = body.get("models", {})
    tok_models = STATE.setdefault("tok_models", {})
    tok_metas = STATE.setdefault("tok_metas", {})

    # Free training model VRAM if present
    if STATE.get("model") is not None:
        STATE["model"] = None
        STATE["optimizer"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    missing = []
    loaded_from = {}
    search_dirs = ["/content/drive/MyDrive/MORTM5_checkpoints", "/content"]

    for m_key, spec in models_spec.items():
        cfg_dict = spec["config_dict"]
        meta_cfg = spec["meta_cfg"]
        tok_metas[m_key] = meta_cfg
        if m_key in tok_models and tok_models[m_key] is not None:
            loaded_from[m_key] = "already_in_vram"
            continue

        found_path = None
        for d in search_dirs:
            for fname in spec.get("drive_ckpt_names", []):
                cand = os.path.join(d, fname)
                if os.path.exists(cand):
                    found_path = cand
                    break
            if found_path:
                break

        if found_path:
            args = SimpleNamespace(**cfg_dict)
            m = _build_hot_tok_model(args)
            raw_sd = torch.load(found_path, map_location="cpu", weights_only=False)
            m.load_state_dict(_clean_sd(raw_sd), strict=True)
            m.to(DEVICE).eval()
            tok_models[m_key] = m
            loaded_from[m_key] = found_path
        else:
            missing.append(m_key)

    return JSONResponse({
        "status": "ok",
        "loaded_from": loaded_from,
        "missing": missing,
        "drive_mounted": os.path.exists("/content/drive/MyDrive"),
        "device": str(DEVICE),
    })


torch.backends.cudnn.benchmark = True

_ONSET_LUT = np.rint(
    np.clip(
        np.float32(0.5) + np.float32(0.5) * (np.arange(128, dtype=np.float32) / np.float32(127.0)),
        0.0,
        1.0,
    )
    * np.float32(254.0)
).astype(np.uint8)

_ONSET_LUT_GPU = torch.tensor(_ONSET_LUT, device=DEVICE, dtype=torch.uint8)


def _rasterize_sparse_notes_u8(num_chunks: int, notes_arr: np.ndarray) -> np.ndarray:
    total_steps = num_chunks * 24
    flat_u8 = np.zeros((8, total_steps, 128), dtype=np.uint8)
    if len(notes_arr) > 0:
        slots = notes_arr[:, 0]
        starts = notes_arr[:, 1]
        ends = notes_arr[:, 2]
        pitches = notes_arr[:, 3]
        vels = notes_arr[:, 4]
        onset_chs = slots * 2
        np.maximum.at(flat_u8, (onset_chs, starts, pitches), _ONSET_LUT[vels])
        sustain_chs = onset_chs + 1
        for sch, s, e, p in zip(sustain_chs.tolist(), starts.tolist(), ends.tolist(), pitches.tolist()):
            flat_u8[sch, s:e, p] = 254
    chunks_u8 = np.ascontiguousarray(
        flat_u8.reshape(8, num_chunks, 24, 128).transpose(1, 0, 3, 2)
    )
    del flat_u8
    return chunks_u8


def _rasterize_batch_u8_gpu(total_chunks: int, all_notes_gpu: torch.Tensor) -> torch.Tensor:
    total_steps = total_chunks * 24
    flat_u8 = torch.zeros((8, total_steps, 128), device=DEVICE, dtype=torch.uint8)
    if len(all_notes_gpu) > 0:
        slots = all_notes_gpu[:, 0]
        starts = all_notes_gpu[:, 1]
        ends = all_notes_gpu[:, 2]
        pitches = all_notes_gpu[:, 3]
        vels = all_notes_gpu[:, 4]

        onset_chs = slots * 2
        flat_idx_onset = onset_chs * (total_steps * 128) + starts * 128 + pitches
        flat_u8.view(-1).scatter_reduce_(0, flat_idx_onset, _ONSET_LUT_GPU[vels], reduce="amax", include_self=True)

        diff = torch.zeros((4, total_steps + 1, 128), device=DEVICE, dtype=torch.int32)
        flat_idx_s = slots * ((total_steps + 1) * 128) + starts * 128 + pitches
        flat_idx_e = slots * ((total_steps + 1) * 128) + ends * 128 + pitches
        ones = torch.ones_like(flat_idx_s, dtype=torch.int32)
        diff.view(-1).index_add_(0, flat_idx_s, ones)
        diff.view(-1).index_add_(0, flat_idx_e, -ones)
        active = diff.cumsum(dim=1)[:, :-1, :] > 0
        flat_u8[1::2].masked_fill_(active, 254)
        del diff, active
    return flat_u8.reshape(8, total_chunks, 24, 128).permute(1, 0, 3, 2).contiguous()


def _get_compiled_encoder(m_key: str, model):
    comp_map = STATE.setdefault("tok_compiled_encoders", {})
    if m_key not in comp_map:
        comp_map[m_key] = torch.compile(model.encoder, mode="default")
    return comp_map[m_key]


@torch.inference_mode()
def _encode_tokens_fast(m_key: str, model, x: torch.Tensor, static_bs: int) -> torch.Tensor:
    if hasattr(model, "preprocess_input"):
        x = model.preprocess_input(x)
    elif int(getattr(model, "onset_velocity_bins", 0) or 0) > 0:
        x = _HotOnsetVelocityQuantizer(int(model.onset_velocity_bins)).apply(x)
    real_n = x.shape[0]
    if real_n < static_bs and DEVICE.type == "cuda":
        pad_x = torch.zeros((static_bs, 8, 128, 24), device=x.device, dtype=x.dtype)
        pad_x[:real_n].copy_(x)
        x_in = pad_x
    else:
        x_in = x

    if x_in.shape[0] == static_bs and DEVICE.type == "cuda":
        c_enc = _get_compiled_encoder(m_key, model)
        z = c_enc(x_in)
    else:
        z = model.encoder(x_in)

    if real_n < x_in.shape[0]:
        z = z[:real_n]

    if getattr(model, "use_pre_vq_norm", True):
        orig_shape = z.shape
        norm_dim = getattr(model, "pre_vq_norm_dim", orig_shape[-1] // model.vq_groups)
        z = model.pre_vq_norm(z.reshape(*orig_shape[:-1], model.vq_groups, norm_dim)).reshape(orig_shape)
    _, tokens, _ = model.rvq(z)
    offset_base = getattr(model, "token_offset", RVQ_TOKEN_OFFSET)
    group_offsets = (
        torch.arange(model.vq_groups, device=tokens.device, dtype=tokens.dtype) * model.codebook_size + offset_base
    )
    return (tokens.movedim(0, -1) + group_offsets).flatten(-2)


async def _tok_upload_model(request):
    m_key = request.query_params["model_key"]
    raw = await request.body()
    if len(raw) == 0 and STATE.get("tok_upload_parts"):
        raw = b"".join(STATE["tok_upload_parts"])
        STATE["tok_upload_parts"] = []
    payload = torch.load(io.BytesIO(zlib.decompress(raw)), map_location="cpu", weights_only=False)
    cfg_dict = payload["config_dict"]
    meta_cfg = payload["meta_cfg"]
    sd = _clean_sd(payload["state_dict"])

    args = SimpleNamespace(**cfg_dict)
    m = _build_hot_tok_model(args)
    m.load_state_dict(sd, strict=False)
    m.to(DEVICE).eval()

    if os.path.exists("/content"):
        cache_name = f"MORTM5.{m_key}_tokenizer_cached.pth"
        try:
            torch.save(m.state_dict(), os.path.join("/content", cache_name))
        except Exception:
            pass

    STATE.setdefault("tok_models", {})[m_key] = m
    STATE.setdefault("tok_metas", {})[m_key] = meta_cfg
    STATE.setdefault("tok_compiled_encoders", {}).pop(m_key, None)
    return JSONResponse({"status": "uploaded_and_loaded", "model_key": m_key, "device": str(DEVICE)})


async def _tok_init_split(request):
    body = await request.json()
    out_dir = body["out_dir"]
    split = body["split"]
    model_keys = body["models"]
    resume = bool(body.get("resume", True))
    require_drive = bool(body.get("require_drive", True))

    drive_mounted = os.path.exists("/content/drive/MyDrive")
    if require_drive and out_dir.startswith("/content/drive") and not drive_mounted:
        return JSONResponse(
            {"status": "error", "error": "Google Drive (/content/drive/MyDrive) is not mounted on Colab!"},
            status_code=400,
        )

    tok_metas = STATE["tok_metas"]
    writers = {}
    states_info = {}
    for m_key in model_keys:
        w = _RemoteWriterState(
            model_key=m_key,
            meta_cfg=tok_metas[m_key],
            out_dir=out_dir,
            split=split,
            resume=resume,
        )
        writers[m_key] = w
        states_info[m_key] = w.get_state_dict(completed=False)

    STATE["tok_writers"] = writers
    STATE["tok_upload_parts"] = []
    start_idx = min(w.next_midi_idx for w in writers.values())
    return JSONResponse({
        "status": "ok",
        "out_dir": out_dir,
        "split": split,
        "start_idx": start_idx,
        "states": states_info,
        "drive_mounted": drive_mounted,
    })


async def _tok_clear_upload(request):
    STATE["tok_upload_parts"] = []
    return JSONResponse({"status": "cleared"})


async def _tok_append_upload(request):
    chunk = await request.body()
    STATE.setdefault("tok_upload_parts", []).append(chunk)
    return JSONResponse({"parts": len(STATE["tok_upload_parts"]), "bytes": len(chunk)})


async def _tok_process_batch(request):
    raw = await request.body()
    if len(raw) == 0 and STATE.get("tok_upload_parts"):
        raw = b"".join(STATE["tok_upload_parts"])
        STATE["tok_upload_parts"] = []

    gpu_batch_chunks = int(request.query_params.get("gpu_batch_chunks", "4096"))
    flush_ckpt = request.query_params.get("flush", "0") == "1"

    header_len = int.from_bytes(raw[:4], byteorder="big")
    header = json.loads(raw[4 : 4 + header_len].decode("utf-8"))
    blob = raw[4 + header_len :]

    events = header["events"]  # list of ["skip", midi_idx] or ["song", midi_idx, midi_path, n_chunks, comp_len]
    tok_models = STATE["tok_models"]
    writers = STATE["tok_writers"]
    model_keys = list(writers.keys())

    model_token_buffers_gpu = {k: [] for k in model_keys}
    staged_notes = []
    staged_chunks = 0
    rast_window_chunks = gpu_batch_chunks * 8

    def _flush_staged_notes_to_gpu():
        nonlocal staged_chunks
        if staged_chunks == 0:
            return
        if staged_notes:
            all_notes_np = np.concatenate(staged_notes, axis=0)
            staged_notes.clear()
            all_notes_gpu = torch.from_numpy(all_notes_np).to(device=DEVICE, dtype=torch.long)
        else:
            all_notes_gpu = torch.empty((0, 5), device=DEVICE, dtype=torch.long)

        cat_u8_gpu = _rasterize_batch_u8_gpu(staged_chunks, all_notes_gpu)
        del all_notes_gpu
        n_c = staged_chunks
        staged_chunks = 0

        with torch.inference_mode():
            for st in range(0, n_c, gpu_batch_chunks):
                en = min(st + gpu_batch_chunks, n_c)
                x = cat_u8_gpu[st:en].to(dtype=torch.float32).div_(254.0)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
                    for m_key in model_keys:
                        toks = _encode_tokens_fast(m_key, tok_models[m_key], x, gpu_batch_chunks)
                        model_token_buffers_gpu[m_key].append(toks.to(dtype=torch.int32))
                del x
        del cat_u8_gpu

    cursor_b = 0
    for ev in events:
        if ev[0] == "song":
            _tag, _midx, _mpath, n_chunks, comp_len = ev
            n_chunks = int(n_chunks)
            comp_slice = blob[cursor_b : cursor_b + comp_len]
            cursor_b += comp_len
            decomp = zlib.decompress(comp_slice)
            notes_arr = np.frombuffer(decomp, dtype=np.int32).reshape(-1, 5)
            if len(notes_arr) > 0:
                shifted = notes_arr.copy()
                step_off = staged_chunks * 24
                shifted[:, 1] += step_off
                shifted[:, 2] += step_off
                staged_notes.append(shifted)
            staged_chunks += n_chunks
            if staged_chunks >= rast_window_chunks:
                _flush_staged_notes_to_gpu()

    _flush_staged_notes_to_gpu()

    full_tokens_map = {
        m_key: (
            torch.cat(model_token_buffers_gpu[m_key], dim=0).cpu().numpy().astype(np.uint16)
            if model_token_buffers_gpu[m_key]
            else None
        )
        for m_key in model_keys
    }
    del model_token_buffers_gpu

    chunk_cursor = 0
    for ev in events:
        if ev[0] == "skip":
            midx = int(ev[1])
            for w in writers.values():
                w.record_skip(midx)
        else:
            _tag, midx, mpath, n_chunks, _comp_len = ev
            midx = int(midx)
            n_chunks = int(n_chunks)
            for m_key, w in writers.items():
                song_toks = full_tokens_map[m_key][chunk_cursor : chunk_cursor + n_chunks].reshape(-1)
                w.append_song(midx, mpath, n_chunks, song_toks)
            chunk_cursor += n_chunks

    # Auto-flush if staging buffer exceeds 32 MB or explicit flush requested
    any_large_buf = any(len(w.pending_bin_buf) >= 32 * 1024 * 1024 for w in writers.values())
    flushed = False
    states_out = {}
    if flush_ckpt or any_large_buf:
        for m_key, w in writers.items():
            states_out[m_key] = w.flush_checkpoint(completed=False)
        flushed = True
    else:
        for m_key, w in writers.items():
            states_out[m_key] = w.get_state_dict(completed=False)

    return JSONResponse({"status": "ok", "flushed": flushed, "states": states_out})


async def _tok_finish_split(request):
    import shutil
    writers = STATE.get("tok_writers", {})
    states_out = {}
    sizes_mb = {}
    for m_key, w in writers.items():
        states_out[m_key] = w.flush_checkpoint(completed=True)
        sz_bytes = os.path.getsize(w.tokens_bin_path)
        sizes_mb[m_key] = round(sz_bytes / (1024 * 1024), 2)
        if str(w.tokens_bin_path).startswith("/content/drive") and sz_bytes > 500 * 1024 * 1024:
            local_bak = f"/content/{m_key}_{w.split}_tokens_complete.bin"
            shutil.copyfile(w.tokens_bin_path, local_bak)
            fresh_drv = w.out_dir / f"{w.split}_tokens_complete.bin"
            shutil.copyfile(local_bak, fresh_drv)
    return JSONResponse({"status": "completed", "states": states_out, "sizes_mb": sizes_mb})


app.router.routes = [r for r in app.router.routes if getattr(r, "path", "") not in {
    "/tok_probe_models", "/tok_upload_model", "/tok_init_split",
    "/tok_clear_upload", "/tok_append_upload", "/tok_process_batch", "/tok_finish_split"
}]
app.add_route("/tok_probe_models", _tok_probe_models, methods=["POST"])
app.add_route("/tok_upload_model", _tok_upload_model, methods=["POST"])
app.add_route("/tok_init_split", _tok_init_split, methods=["POST"])
app.add_route("/tok_clear_upload", _tok_clear_upload, methods=["POST"])
app.add_route("/tok_append_upload", _tok_append_upload, methods=["POST"])
app.add_route("/tok_process_batch", _tok_process_batch, methods=["POST"])
app.add_route("/tok_finish_split", _tok_finish_split, methods=["POST"])
"""


class _TokenizerHotPatch:
    def __reduce__(self):
        return (eval, (f"exec({TOKENIZER_HOT_PATCH!r}, __import__('colab_gpu_worker').__dict__)",))


class RemoteColabClient:
    """
    単一の Google Colab Remote GPU Worker エンドポイントとの通信・モデル管理・
    バッチ送信・チェックポイント同期を担当するオブジェクト指向クライアントクラス。
    """

    def __init__(
        self,
        remote_url: str,
        model_keys: List[str],
        remote_out_dir: str = "/content/drive/MyDrive/MORTM5_tokens",
        local_state_dir: Optional[str] = None,
        require_drive: bool = True,
    ):
        self.remote_url = remote_url.rstrip("/")
        self.model_keys = list(model_keys)
        self.remote_out_dir = remote_out_dir
        self.local_state_dir = local_state_dir
        self.require_drive = require_drive
        self.session = requests.Session()
        self.args_map: Dict[str, MORTM5Args] = {}

    def connect_and_setup(self) -> Dict[str, MORTM5Args]:
        print(f"[RemoteColabClient] Connecting to {self.remote_url} for models {self.model_keys} ...", flush=True)
        r = self.session.get(f"{self.remote_url}/health", timeout=30)
        r.raise_for_status()
        health = r.json()
        print(
            f"[RemoteColabClient] Connected! GPU: {health.get('gpu_name')} | "
            f"VRAM: {health.get('vram_gb')} GB | Device: {health.get('device')}",
            flush=True,
        )

        # 1. Inject Tokenizer Hot-Patch via /init (use a grouped-compatible carrier config
        #    so /init cannot fail on an older installed mortm package before probing real models)
        first_cfg_path = DEFAULT_MODELS[self.model_keys[0]]["config"]
        with open(first_cfg_path, "r", encoding="utf-8") as f:
            dummy_cfg = dict(json.load(f))
        dummy_cfg["vq_type"] = "grouped"
        dummy_cfg["vq_groups"] = 1
        dummy_cfg["codebook_dim"] = int(dummy_cfg.get("encoder_wout", 32))
        dummy_cfg["quantizer_dropout"] = 0.0
        dummy_cfg["onset_velocity_bins"] = 0

        init_buf = io.BytesIO()
        import torch

        torch.save(
            {
                "patch": _TokenizerHotPatch(),
                "model_config": dummy_cfg,
                "lr": 1e-4,
                "model_state_dict": None,
                "optimizer_state_dict": None,
                "optimizer_step": 0,
            },
            init_buf,
        )
        init_comp = zlib.compress(init_buf.getvalue(), level=1)
        r_patch = self.session.post(
            f"{self.remote_url}/init",
            data=init_comp,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60,
        )
        r_patch.raise_for_status()

        # 2. Probe which models are already on Colab Drive / SSD / VRAM
        models_spec = {}
        self.args_map = {}
        for m_key in self.model_keys:
            cfg_path = DEFAULT_MODELS[m_key]["config"]
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg_dict = json.load(f)
            m_args = MORTM5Args(cfg_path)
            self.args_map[m_key] = m_args
            models_spec[m_key] = {
                "config_dict": cfg_dict,
                "drive_ckpt_names": DEFAULT_MODELS[m_key].get("drive_ckpt_names", []),
                "meta_cfg": {
                    "vq_groups": m_args.vq_groups,
                    "vq_layers": m_args.vq_layers,
                    "codebook_size": m_args.codebook_size,
                    "vocab_size": m_args.vocab_size,
                },
            }

        r_probe = self.session.post(f"{self.remote_url}/tok_probe_models", json={"models": models_spec}, timeout=90)
        r_probe.raise_for_status()
        probe_info = r_probe.json()
        print(
            f"[RemoteColabClient] Probe result ({self.remote_url}): loaded={probe_info.get('loaded_from')}, "
            f"missing={probe_info.get('missing')}, drive_mounted={probe_info.get('drive_mounted')}",
            flush=True,
        )

        # 3. Upload any missing model weights from Mac (encoder+rvq only, 6MB chunked to bypass Cloudflare limits)
        for m_key in probe_info.get("missing", []):
            ckpt_path = DEFAULT_MODELS[m_key]["ckpt"]
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Model checkpoint for {m_key} not found on Mac: {ckpt_path}")
            raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(raw_sd, dict) and "model_state_dict" in raw_sd:
                raw_sd = raw_sd["model_state_dict"]
            elif isinstance(raw_sd, dict) and "model" in raw_sd:
                raw_sd = raw_sd["model"]

            enc_sd = {
                k: v
                for k, v in raw_sd.items()
                if not k.startswith("decoder.") and not k.startswith("module.decoder.")
            }

            up_buf = io.BytesIO()
            torch.save(
                {
                    "config_dict": models_spec[m_key]["config_dict"],
                    "meta_cfg": models_spec[m_key]["meta_cfg"],
                    "state_dict": enc_sd,
                },
                up_buf,
            )
            up_comp = zlib.compress(up_buf.getvalue(), level=1)
            print(
                f"[RemoteColabClient] Uploading {m_key} encoder+rvq weights ({len(up_comp) / 1e6:.2f} MB) -> {self.remote_url}...",
                flush=True,
            )
            self.session.post(f"{self.remote_url}/tok_clear_upload", timeout=30).raise_for_status()
            chunk_sz = 6 * 1024 * 1024
            for st in range(0, len(up_comp), chunk_sz):
                part = up_comp[st : st + chunk_sz]
                self.session.post(
                    f"{self.remote_url}/tok_append_upload",
                    data=part,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=60,
                ).raise_for_status()
            r_up = self.session.post(
                f"{self.remote_url}/tok_upload_model?model_key={m_key}",
                data=b"",
                headers={"Content-Type": "application/octet-stream"},
                timeout=120,
            )
            r_up.raise_for_status()
            print(f"[RemoteColabClient] {m_key} ready on {self.remote_url}!", flush=True)

        return self.args_map

    def init_split(self, split: str, resume: bool = True) -> int:
        r_init = self.session.post(
            f"{self.remote_url}/tok_init_split",
            json={
                "out_dir": self.remote_out_dir,
                "split": split,
                "models": self.model_keys,
                "resume": resume,
                "require_drive": self.require_drive,
            },
            timeout=300,
        )
        if r_init.status_code != 200:
            raise RuntimeError(f"Failed to initialize split '{split}' on Colab ({self.remote_url}): {r_init.text}")
        init_info = r_init.json()
        return int(init_info["start_idx"])

    @staticmethod
    def pack_batch(events_with_bytes: List[Tuple[str, int, str, int, Optional[bytes]]]) -> bytes:
        events_meta = []
        blobs = []
        for tag, midx, mpath, n_chunks, comp_b in events_with_bytes:
            if tag == "skip":
                events_meta.append(["skip", midx])
            else:
                assert comp_b is not None
                events_meta.append(["song", midx, mpath, n_chunks, len(comp_b)])
                blobs.append(comp_b)
        header_bytes = json.dumps({"events": events_meta}, ensure_ascii=False).encode("utf-8")
        header_len = len(header_bytes).to_bytes(4, byteorder="big")
        return header_len + header_bytes + b"".join(blobs)

    def send_batch(
        self,
        payload: bytes,
        gpu_batch_chunks: int,
        flush_ckpt: bool,
    ) -> Dict[str, Any]:
        flush_flag = "1" if flush_ckpt else "0"
        max_single_post = 7 * 1024 * 1024  # 7 MB safe single-POST threshold for Cloudflare Tunnel

        for attempt in range(6):
            try:
                if len(payload) <= max_single_post:
                    r = self.session.post(
                        f"{self.remote_url}/tok_process_batch?gpu_batch_chunks={gpu_batch_chunks}&flush={flush_flag}",
                        data=payload,
                        headers={"Content-Type": "application/octet-stream"},
                        timeout=240,
                    )
                    r.raise_for_status()
                    return r.json()
                else:
                    r_clr = self.session.post(f"{self.remote_url}/tok_clear_upload", timeout=30)
                    r_clr.raise_for_status()
                    chunk_sz = 6 * 1024 * 1024
                    for st in range(0, len(payload), chunk_sz):
                        part = payload[st : st + chunk_sz]
                        r_ap = self.session.post(
                            f"{self.remote_url}/tok_append_upload",
                            data=part,
                            headers={"Content-Type": "application/octet-stream"},
                            timeout=90,
                        )
                        r_ap.raise_for_status()
                    r = self.session.post(
                        f"{self.remote_url}/tok_process_batch?gpu_batch_chunks={gpu_batch_chunks}&flush={flush_flag}",
                        data=b"",
                        headers={"Content-Type": "application/octet-stream"},
                        timeout=300,
                    )
                    r.raise_for_status()
                    return r.json()
            except Exception as e:
                if attempt == 5:
                    raise
                print(f"\n  [RemoteColabClient Retry {attempt + 1}/5 on {self.remote_url}] {e}", flush=True)
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError("Unreachable")

    def finish_split(self, split: str) -> Tuple[Dict[str, Any], Dict[str, float]]:
        r_fin = self.session.post(f"{self.remote_url}/tok_finish_split", timeout=180)
        r_fin.raise_for_status()
        fin_info = r_fin.json()
        states = fin_info.get("states", {})
        sizes = fin_info.get("sizes_mb", {})
        self.mirror_local_states(split, states)
        return states, sizes

    def mirror_local_states(self, split: str, states_dict: Dict[str, Any]) -> None:
        if not self.local_state_dir:
            return
        for m_key, st in states_dict.items():
            mdir = Path(self.local_state_dir) / m_key
            mdir.mkdir(parents=True, exist_ok=True)
            spath = mdir / f"{split}_state.json"
            tmp_s = str(spath) + ".tmp"
            with open(tmp_s, "w", encoding="utf-8") as sf:
                json.dump(st, sf, indent=2, ensure_ascii=False)
            os.replace(tmp_s, spath)


def _bounded_midi_iter(tasks: List[Tuple[int, str, int]], num_workers: int, pool: Optional[Any]):
    """
    spawn ワーカープールから順序保証付きで (midi_idx, midi_path, n_chunks, comp_bytes) を取得するジェネレータ。
    万一ワーカーがタイムアウトまたはクラッシュしても永久ハングせず安全にスキップする。
    """
    from collections import deque

    if pool is None:
        for t in tasks:
            yield _midi_worker(t)
        return

    max_in_flight = max(64, num_workers * 16)
    in_flight = deque()
    next_pos = 0
    n_tasks = len(tasks)

    while next_pos < min(n_tasks, max_in_flight):
        in_flight.append((tasks[next_pos], pool.apply_async(_midi_worker, (tasks[next_pos],))))
        next_pos += 1

    while in_flight:
        task_info, res_future = in_flight.popleft()
        if next_pos < n_tasks:
            in_flight.append((tasks[next_pos], pool.apply_async(_midi_worker, (tasks[next_pos],))))
            next_pos += 1
        try:
            yield res_future.get(timeout=90)
        except Exception as e:
            midx, mpath, _ = task_info
            print(f"\n  [Worker Warning] Skipping midi_idx={midx} ({mpath}) due to worker error/timeout: {e}", flush=True)
            yield midx, mpath, 0, None


def load_midivision_model(config_path: str, ckpt_path: str, device: Any) -> Tuple[Any, MORTM5Args]:
    import torch
    from mortm.models.mortm5 import MidiVision

    args = MORTM5Args(config_path)
    model = MidiVision(args)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    elif isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        if nk.startswith("_orig_mod."):
            nk = nk[len("_orig_mod.") :]
        cleaned[nk] = v
    model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    return model, args


class MidiVisionTokenizer:
    """
    指定されたモデル (例: m3_g8l2 または m4_g4l4) のトークン化パイプラインを管理するクラス。
    リモート Colab GPU モード (RemoteColabClient) とローカル GPU/CPU モードの両方を統一的に扱う。
    2つの Colab セッションを使う場合は、本スクリプトを引数 (--models, --remote_url) ごとに分けた
    独立な 2 プロセスとして起動する設計。
    """

    def __init__(
        self,
        model_keys: List[str],
        out_dir: str = "out/mortm5_tokens",
        remote_url: Optional[str] = None,
        remote_out_dir: str = "/content/drive/MyDrive/MORTM5_tokens",
        require_drive: bool = True,
        device: Any = None,
        num_workers: int = 8,
        min_chunks: int = 8,
        gpu_batch_chunks: int = 4096,
        remote_batch_chunks: int = 180000,
        max_batch_mb: float = 6.2,
        checkpoint_every: int = 2000,
        resume: bool = True,
    ):
        self.model_keys = list(model_keys)
        self.out_dir = out_dir
        self.remote_url = remote_url.rstrip("/") if remote_url else None
        self.remote_out_dir = remote_out_dir
        self.require_drive = require_drive
        self.device = device
        self.num_workers = num_workers
        self.min_chunks = min_chunks
        self.gpu_batch_chunks = gpu_batch_chunks
        self.remote_batch_chunks = remote_batch_chunks
        self.max_batch_bytes = int(max_batch_mb * 1024 * 1024)
        self.checkpoint_every = checkpoint_every
        self.resume = resume

        self.remote_client: Optional[RemoteColabClient] = None
        self.loaded_models: Dict[str, Tuple[Any, MORTM5Args]] = {}

        if self.remote_url:
            self.remote_client = RemoteColabClient(
                remote_url=self.remote_url,
                model_keys=self.model_keys,
                remote_out_dir=self.remote_out_dir,
                local_state_dir=self.out_dir,
                require_drive=self.require_drive,
            )
            self.remote_client.connect_and_setup()
        else:
            if self.device is None:
                self.device = _resolve_device("auto")
            print(f"[MidiVisionTokenizer] Loading models {self.model_keys} on {self.device}...")
            for m_key in self.model_keys:
                cfg = DEFAULT_MODELS[m_key]
                self.loaded_models[m_key] = load_midivision_model(cfg["config"], cfg["ckpt"], self.device)
                m_args = self.loaded_models[m_key][1]
                print(
                    f"  Loaded {m_key}: G={m_args.vq_groups}, L={m_args.vq_layers}, "
                    f"K={m_args.codebook_size}, vocab_size={m_args.vocab_size} "
                    f"(<PAD>={m_args.pad_token_id}, <BOS>={m_args.bos_token_id}, "
                    f"<EOS>={m_args.eos_token_id}, offset={m_args.token_offset})"
                )

    def run(self, split_json_map: Dict[str, str], splits: List[str], limit: Optional[int] = None) -> None:
        for split in splits:
            self.tokenize_split(split=split, json_path=split_json_map[split], limit=limit)

    def tokenize_split(self, split: str, json_path: str, limit: Optional[int] = None) -> None:
        if self.remote_client is not None:
            self._tokenize_split_remote(split=split, json_path=json_path, limit=limit)
        else:
            writers = [
                ModelWriterState(
                    model_key=m_key,
                    model=self.loaded_models[m_key][0],
                    args=self.loaded_models[m_key][1],
                    out_dir=self.out_dir,
                    split=split,
                    resume=self.resume,
                )
                for m_key in self.model_keys
            ]
            self.tokenize_split_local_with_writers(
                split=split,
                json_path=json_path,
                writers=writers,
                limit=limit,
            )

    def _tokenize_split_remote(self, split: str, json_path: str, limit: Optional[int] = None) -> None:
        assert self.remote_client is not None
        with open(json_path, "r", encoding="utf-8") as f:
            midi_paths: List[str] = json.load(f)

        if limit is not None and limit > 0:
            midi_paths = midi_paths[:limit]

        start_idx = self.remote_client.init_split(split=split, resume=self.resume)
        total_files = len(midi_paths)
        models_label = ",".join(self.model_keys)

        if start_idx >= total_files:
            print(
                f"[{models_label} / {split}] Already completed on Google Drive ({start_idx}/{total_files} files). Skipping.",
                flush=True,
            )
            return

        print(
            f"[{models_label} / {split}] Processing {total_files - start_idx:,} / {total_files:,} MIDI files "
            f"(starting from index {start_idx}) -> {self.remote_client.remote_url} -> {self.remote_out_dir}",
            flush=True,
        )

        tasks = [(idx, midi_paths[idx], self.min_chunks) for idx in range(start_idx, total_files)]
        pending_events: List[Tuple[str, int, str, int, Optional[bytes]]] = []
        pending_chunks = 0
        pending_bytes = 0
        processed_since_ckpt = 0

        pbar = tqdm(
            total=total_files,
            initial=start_idx,
            desc=f"Colab [{models_label}:{split}]",
            unit="song",
            dynamic_ncols=True,
        )

        if self.num_workers > 0:
            mp_ctx = mp.get_context("spawn")
            pool = mp_ctx.Pool(processes=self.num_workers, maxtasksperchild=2000)
        else:
            pool = None

        sender_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="colab_sender")
        in_flight_future: Optional[Any] = None

        def _wait_in_flight():
            nonlocal in_flight_future
            if in_flight_future is None:
                return
            resp = in_flight_future.result()
            in_flight_future = None
            st_map = resp.get("states", {})
            if resp.get("flushed"):
                self.remote_client.mirror_local_states(split, st_map)
            if st_map:
                st0 = st_map[self.model_keys[0]]
                pbar.set_postfix(
                    valid=st0["valid_songs"],
                    skip=st0["skipped_songs"],
                    M_tok=f"{st0['total_tokens'] / 1e6:.2f}M",
                    drive="ok" if resp.get("flushed") else "buf",
                )

        def _submit_batch(payload: bytes, flush_now: bool):
            nonlocal in_flight_future
            in_flight_future = sender_exec.submit(
                self.remote_client.send_batch,
                payload,
                self.gpu_batch_chunks,
                flush_now,
            )

        try:
            for midi_idx, midi_path, n_chunks, comp_bytes in _bounded_midi_iter(tasks, self.num_workers, pool):
                if comp_bytes is None:
                    pending_events.append(("skip", midi_idx, midi_path, 0, None))
                    pending_bytes += 32
                else:
                    pending_events.append(("song", midi_idx, midi_path, n_chunks, comp_bytes))
                    pending_chunks += n_chunks
                    pending_bytes += len(comp_bytes) + 128

                processed_since_ckpt += 1
                pbar.update(1)

                need_ckpt = processed_since_ckpt >= self.checkpoint_every
                if (
                    pending_chunks >= self.remote_batch_chunks
                    or pending_bytes >= self.max_batch_bytes
                    or (need_ckpt and len(pending_events) >= 128)
                ):
                    _wait_in_flight()
                    payload = self.remote_client.pack_batch(pending_events)
                    flush_now = need_ckpt
                    if flush_now:
                        processed_since_ckpt = 0
                    _submit_batch(payload, flush_now)
                    pending_events.clear()
                    pending_chunks = 0
                    pending_bytes = 0

            if pending_events:
                _wait_in_flight()
                payload = self.remote_client.pack_batch(pending_events)
                _submit_batch(payload, True)
                pending_events.clear()
                pending_chunks = 0
                pending_bytes = 0

            _wait_in_flight()
            fin_states, fin_sizes = self.remote_client.finish_split(split)

        except BaseException:
            if pool is not None:
                pool.terminate()
                pool.join()
                pool = None
            raise

        finally:
            pbar.close()
            sender_exec.shutdown(wait=False, cancel_futures=True)
            if pool is not None:
                pool.close()
                pool.join()

        for m_key in self.model_keys:
            st = fin_states[m_key]
            sz_mb = fin_sizes[m_key]
            print(
                f"  -> [GoogleDrive: {self.remote_out_dir}/{m_key} / {split}] "
                f"valid_songs={st['valid_songs']:,}, skipped={st['skipped_songs']:,}, "
                f"total_chunks={st['total_chunks']:,}, total_tokens={st['total_tokens']:,} ({sz_mb:.2f} MB)",
                flush=True,
            )

    @staticmethod
    def flush_local_gpu_batch(
        pending_songs: List[Tuple[int, str, int, bytes]],
        writers: List[ModelWriterState],
        device: Any,
        gpu_batch_chunks: int,
        use_bf16: bool = True,
    ) -> None:
        if not pending_songs:
            return
        import torch

        song_arrays = [
            rasterize_notes_to_chunks_u8(
                item[2],
                np.frombuffer(zlib.decompress(item[3]), dtype=np.int32).reshape(-1, 5),
            )
            for item in pending_songs
        ]
        all_chunks_u8 = np.concatenate(song_arrays, axis=0)
        del song_arrays
        total_chunks = len(all_chunks_u8)
        song_lengths = [item[2] for item in pending_songs]

        model_token_buffers: Dict[str, List[np.ndarray]] = {w.model_key: [] for w in writers}

        with torch.inference_mode():
            for start in range(0, total_chunks, gpu_batch_chunks):
                end = min(start + gpu_batch_chunks, total_chunks)
                sub_u8 = torch.from_numpy(all_chunks_u8[start:end]).to(device=device, non_blocking=True)
                x = sub_u8.to(dtype=torch.float32) / 254.0

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(use_bf16 and device.type == "cuda"),
                ):
                    for w in writers:
                        tokens = w.model.encode_tokens(x, include_offset=True)
                        tokens_u16 = tokens.to(dtype=torch.int32).cpu().numpy().astype(np.uint16)
                        model_token_buffers[w.model_key].append(tokens_u16)

        for w in writers:
            full_tokens_u16 = np.concatenate(model_token_buffers[w.model_key], axis=0)
            cursor = 0
            for (midi_idx, midi_path, n_chunks, _comp_b), _ in zip(pending_songs, song_lengths):
                song_tokens = full_tokens_u16[cursor : cursor + n_chunks].reshape(-1)
                w.append_song(midi_idx, midi_path, n_chunks, song_tokens)
                cursor += n_chunks

    def tokenize_split_local_with_writers(
        self,
        split: str,
        json_path: str,
        writers: List[ModelWriterState],
        limit: Optional[int] = None,
    ) -> None:
        with open(json_path, "r", encoding="utf-8") as f:
            midi_paths: List[str] = json.load(f)

        if limit is not None and limit > 0:
            midi_paths = midi_paths[:limit]

        total_files = len(midi_paths)
        start_idx = min(w.next_midi_idx for w in writers)
        if start_idx >= total_files:
            for w in writers:
                w.close_files_only()
            print(f"[{split}] Already completed ({start_idx}/{total_files} files). Skipping.")
            return

        print(
            f"[{split}] Processing {total_files - start_idx:,} / {total_files:,} MIDI files "
            f"(starting from index {start_idx}) with {self.num_workers} CPU workers (spawn)..."
        )

        tasks = [(idx, midi_paths[idx], self.min_chunks) for idx in range(start_idx, total_files)]
        pending_songs: List[Tuple[int, str, int, bytes]] = []
        pending_chunks = 0
        processed_since_ckpt = 0

        pbar = tqdm(total=total_files, initial=start_idx, desc=f"Tokenizing [{split}]", unit="song", dynamic_ncols=True)

        if self.num_workers > 0:
            mp_ctx = mp.get_context("spawn")
            pool = mp_ctx.Pool(processes=self.num_workers, maxtasksperchild=2000)
        else:
            pool = None

        try:
            for midi_idx, midi_path, n_chunks, comp_bytes in _bounded_midi_iter(tasks, self.num_workers, pool):
                if comp_bytes is None:
                    if pending_songs:
                        self.flush_local_gpu_batch(pending_songs, writers, self.device, self.gpu_batch_chunks)
                        pending_songs.clear()
                        pending_chunks = 0
                    for w in writers:
                        w.record_skip(midi_idx)
                else:
                    pending_songs.append((midi_idx, midi_path, n_chunks, comp_bytes))
                    pending_chunks += n_chunks

                    if pending_chunks >= self.gpu_batch_chunks:
                        self.flush_local_gpu_batch(pending_songs, writers, self.device, self.gpu_batch_chunks)
                        pending_songs.clear()
                        pending_chunks = 0

                processed_since_ckpt += 1
                pbar.update(1)

                if processed_since_ckpt >= self.checkpoint_every and not pending_songs:
                    for w in writers:
                        w.flush_checkpoint(completed=False)
                    processed_since_ckpt = 0
                    w0 = writers[0]
                    pbar.set_postfix(
                        valid=w0.valid_songs,
                        skip=w0.skipped_songs,
                        M_tok=f"{w0.total_tokens / 1e6:.2f}M",
                    )

            if pending_songs:
                self.flush_local_gpu_batch(pending_songs, writers, self.device, self.gpu_batch_chunks)
                pending_songs.clear()
                pending_chunks = 0

            for w in writers:
                w.close(completed=True)

        except BaseException:
            if pool is not None:
                pool.terminate()
                pool.join()
                pool = None
            raise

        finally:
            pbar.close()
            if pool is not None:
                pool.close()
                pool.join()
            for w in writers:
                w.close_files_only()

        for w in writers:
            size_mb = os.path.getsize(w.tokens_bin_path) / (1024 * 1024)
            print(
                f"  -> [{w.model_key} / {split}] valid_songs={w.valid_songs:,}, "
                f"skipped={w.skipped_songs:,}, total_chunks={w.total_chunks:,}, "
                f"total_tokens={w.total_tokens:,} ({size_mb:.2f} MB)"
            )


def process_split(
    split: str,
    json_path: str,
    writers: List[ModelWriterState],
    device: Any,
    num_workers: int = 8,
    min_chunks: int = 1,
    gpu_batch_chunks: int = 512,
    checkpoint_every: int = 1000,
    limit: Optional[int] = None,
):
    tokenizer = MidiVisionTokenizer.__new__(MidiVisionTokenizer)
    tokenizer.device = device
    tokenizer.num_workers = num_workers
    tokenizer.min_chunks = min_chunks
    tokenizer.gpu_batch_chunks = gpu_batch_chunks
    tokenizer.checkpoint_every = checkpoint_every
    tokenizer.tokenize_split_local_with_writers(
        split=split,
        json_path=json_path,
        writers=writers,
        limit=limit,
    )


def _slot_worker(midi_path: str) -> Tuple[int, int, int, int]:
    sc = ModelWriterState._safe_extract_slot_codes(midi_path)
    return int(sc[0]), int(sc[1]), int(sc[2]), int(sc[3])


def build_slots_npy_from_manifest(
    manifest_path: str,
    slots_npy_path: Optional[str] = None,
    num_workers: int = 8,
) -> np.ndarray:
    """
    既存の {split}_manifest.jsonl から各曲の 4 スロット楽器コード int16 [N_songs, 4] を抽出し、
    {split}_slots.npy を高速生成する（.bin の再トークン化は不要）。
    """
    manifest_path = os.path.abspath(manifest_path)
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    if slots_npy_path is None:
        if manifest_path.endswith("_manifest.jsonl"):
            slots_npy_path = manifest_path[: -len("_manifest.jsonl")] + "_slots.npy"
        else:
            slots_npy_path = manifest_path + ".slots.npy"

    records = []
    with open(manifest_path, "r", encoding="utf-8") as mf:
        for line in mf:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        empty_arr = np.zeros((0, NUM_SLOT_TOKENS), dtype=np.int16)
        np.save(slots_npy_path, empty_arr)
        return empty_arr

    if all("slots" in r and len(r["slots"]) == NUM_SLOT_TOKENS for r in records):
        slots_arr = np.asarray([r["slots"] for r in records], dtype=np.int16)
    else:
        midi_paths = [r.get("midi_path", "") for r in records]
        if num_workers > 1 and len(midi_paths) >= 32:
            mp_ctx = mp.get_context("spawn")
            with mp_ctx.Pool(processes=num_workers) as pool:
                rows = list(
                    tqdm(
                        pool.imap(_slot_worker, midi_paths, chunksize=64),
                        total=len(midi_paths),
                        desc=f"Building {os.path.basename(slots_npy_path)}",
                        unit="song",
                    )
                )
        else:
            rows = [_slot_worker(p) for p in midi_paths]
        slots_arr = np.asarray(rows, dtype=np.int16)

    tmp_slots = str(slots_npy_path) + ".tmp.npy"
    np.save(tmp_slots, slots_arr)
    os.replace(tmp_slots, slots_npy_path)
    print(f"Saved {slots_npy_path} with shape={slots_arr.shape}, dtype={slots_arr.dtype}")
    return slots_arr


def run_selftest(device: Any):
    """
    M3 / M4 両モデルの encode_tokens / decode_tokens、
    {split}_slots.npy による 4 スロット楽器条件付け、および
    8 通りの全アブレーションモデル ({M3, M4} × {Flat, Grouped} × {Shared, Separated}) の
    学習フォワード・ロス計算・勾配伝播・KVキャッシュ付き文法制約生成 (generate)・MIDI復元を一気通貫で検証する。
    """
    import torch
    from mortm.models.mortm5 import (
        ABLATION_MODEL_CONFIGS,
        AblationTransformer1,
        AblationTransformer2,
        MidiVision,
        build_mortm5_ablation_model,
    )
    from mortm.train.datasets import MORTM5MemmapDataset, mortm5_collate_fn

    print(f"=== Running MORTM5 Tokenizer + 8-Way Ablation + Instrument Conditioning Self-Test on {device} ===")
    eval_json = DEFAULT_SPLITS["val"]
    with open(eval_json, "r", encoding="utf-8") as f:
        sample_paths = json.load(f)[:6]

    with tempfile.TemporaryDirectory(prefix="mortm5_selftest_") as tmpdir:
        sample_json = os.path.join(tmpdir, "sample_paths.json")
        with open(sample_json, "w", encoding="utf-8") as f:
            json.dump(sample_paths, f)

        models_loaded: Dict[str, Tuple[MidiVision, MORTM5Args]] = {}
        writers: List[ModelWriterState] = []
        for model_key, cfg in DEFAULT_MODELS.items():
            model, m_args = load_midivision_model(cfg["config"], cfg["ckpt"], device)
            models_loaded[model_key] = (model, m_args)
            writers.append(
                ModelWriterState(
                    model_key=model_key,
                    model=model,
                    args=m_args,
                    out_dir=tmpdir,
                    split="val",
                    resume=False,
                )
            )

        # 前半3曲で一度停止し、後半3曲をレジュームで処理してレジューム整合性も検証する
        process_split(
            split="val",
            json_path=sample_json,
            writers=writers,
            device=device,
            num_workers=0,
            min_chunks=4,
            gpu_batch_chunks=128,
            checkpoint_every=2,
            limit=3,
        )
        resumed_writers = [
            ModelWriterState(
                model_key=model_key,
                model=models_loaded[model_key][0],
                args=models_loaded[model_key][1],
                out_dir=tmpdir,
                split="val",
                resume=True,
            )
            for model_key in DEFAULT_MODELS.keys()
        ]
        process_split(
            split="val",
            json_path=sample_json,
            writers=resumed_writers,
            device=device,
            num_workers=0,
            min_chunks=4,
            gpu_batch_chunks=128,
            checkpoint_every=2,
            limit=6,
        )

        # まず M3 / M4 トークナイザーと slots.npy の整合性を検証
        for model_key, (mv_model, m_args) in models_loaded.items():
            print(f"\n--- Verifying Tokenizer & Slots for {model_key} (G={m_args.vq_groups}, L={m_args.vq_layers}) ---")
            bin_path = os.path.join(tmpdir, model_key, "val_tokens.bin")
            off_path = os.path.join(tmpdir, model_key, "val_offsets.npy")
            slots_path = os.path.join(tmpdir, model_key, "val_slots.npy")
            manifest_path = os.path.join(tmpdir, model_key, "val_manifest.jsonl")

            assert os.path.exists(slots_path), f"Expected {slots_path} to exist"
            slots_arr = np.load(slots_path)
            offsets_arr = np.load(off_path)
            assert slots_arr.shape == (len(offsets_arr), NUM_SLOT_TOKENS), (
                f"Slots shape {slots_arr.shape} != ({len(offsets_arr)}, {NUM_SLOT_TOKENS})"
            )
            rebuilt_slots = build_slots_npy_from_manifest(manifest_path, num_workers=1)
            assert np.array_equal(slots_arr, rebuilt_slots), "Rebuilt slots from manifest should match slots.npy"

            ds_legacy = MORTM5MemmapDataset(
                tokens_bin_path=bin_path,
                offsets_npy_path=off_path,
                vq_groups=m_args.vq_groups,
                vq_layers=m_args.vq_layers,
                codebook_size=m_args.codebook_size,
                max_chunks=16,
                min_chunks=4,
                mode="flat",
                separate_rvq_layers=False,
                use_instrument_tokens=False,
            )
            seq0 = ds_legacy[0]
            assert int(seq0[0]) == BOS_TOKEN_ID and int(seq0[-1]) == EOS_TOKEN_ID
            body = seq0[1:-1]
            tpc = m_args.vq_groups * m_args.vq_layers
            four_chunks_flat = body[: 4 * tpc].to(device)
            recon_1d = mv_model.decode_tokens(four_chunks_flat)
            recon_2d_flat = mv_model.decode_tokens(four_chunks_flat.reshape(4, tpc))
            recon_2d_grp = mv_model.decode_tokens(four_chunks_flat.reshape(4 * m_args.vq_layers, m_args.vq_groups))
            recon_3d_grp = mv_model.decode_tokens(four_chunks_flat.reshape(2, 2 * m_args.vq_layers, m_args.vq_groups))
            assert recon_1d.shape == (4, 8, 128, 24)
            assert (
                torch.allclose(recon_1d, recon_2d_flat, atol=1e-5)
                and torch.allclose(recon_1d, recon_2d_grp, atol=1e-5)
                and torch.allclose(recon_1d, recon_3d_grp, atol=1e-5)
            )

        # 次に 8 通りの全アブレーションモデルを一気通貫で検証
        print("\n--- Verifying All 8 Ablation Configurations (Forward, Backward, KV-Cache Generate, MIDI Decode) ---")
        for abl_name, cfg_path in ABLATION_MODEL_CONFIGS.items():
            abl_args = MORTM5Args(cfg_path)
            # 85M フル構成のパラメータ数を確認した上で、セルフテスト実行速度のためミニチュア次元に縮小して実機検証
            assert abl_args.normalize_type == "rmsnorm"
            assert abl_args.use_rope is True and abl_args.use_silu is True and abl_args.use_bias is False
            assert abl_args.use_moe_decoder is False
            assert abl_args.use_instrument_tokens is True
            assert abl_args.token_offset == INST_RVQ_TOKEN_OFFSET

            abl_args.d_model = 128
            abl_args.d_layer = 2
            abl_args.num_heads = 4
            abl_args.dim_feedforward = 256

            tok_key = getattr(abl_args, "tokenizer_key", "m3_g8l2")
            mv_model, _ = models_loaded[tok_key]
            bin_path = os.path.join(tmpdir, tok_key, "val_tokens.bin")
            off_path = os.path.join(tmpdir, tok_key, "val_offsets.npy")
            slots_path = os.path.join(tmpdir, tok_key, "val_slots.npy")

            ds = MORTM5MemmapDataset.from_args(
                args=abl_args,
                tokens_bin_path=bin_path,
                offsets_npy_path=off_path,
                slots_npy_path=slots_path,
                max_chunks=8,
                min_chunks=4,
            )
            assert len(ds) >= 2, f"Dataset for {abl_name} should have at least 2 windows"

            s0 = ds[0]
            s1 = ds[1][:-abl_args.vq_groups * abl_args.vq_layers]  # 異なる長さにしてパディングマスクもテスト
            in_ids, tgts, pad_mask = mortm5_collate_fn(
                [s0, s1], mode=abl_args.model_mode, vq_groups=abl_args.vq_groups
            )
            in_ids, tgts, pad_mask = in_ids.to(device), tgts.to(device), pad_mask.to(device)

            model = build_mortm5_ablation_model(abl_args).to(device)
            model.train()
            logits = model(in_ids, padding_mask=pad_mask, is_causal=True)

            if isinstance(model, AblationTransformer1):
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, abl_args.vocab_size),
                    tgts.reshape(-1),
                    ignore_index=PAD_TOKEN_ID,
                )
            else:
                assert isinstance(model, AblationTransformer2)
                local_tgts = model.to_local_targets(tgts, ignore_index=PAD_TOKEN_ID)
                # 全単射 (local_to_global_ids(to_local_targets(x)) == x) の検証
                s0_3d = s0.to(device).reshape(1, -1, abl_args.vq_groups)
                s0_local = model.to_local_targets(s0_3d)
                s0_roundtrip = model.local_to_global_ids(s0_local)
                assert torch.equal(s0_3d, s0_roundtrip), f"Bijection failed for {abl_name}!"
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, model.group_vocab_size),
                    local_tgts.reshape(-1),
                    ignore_index=PAD_TOKEN_ID,
                )

            assert torch.isfinite(loss), f"Non-finite loss for {abl_name}: {loss.item()}"
            loss.backward()
            assert model.embedding.weight.grad is not None and model.Wout.weight.grad is not None

            # KVキャッシュ自己回帰生成 (generate) と MidiVision デコード & MIDI 変換の検証
            custom_slots = [SLOT_CODE_DRUMS, 24, 40, SLOT_CODE_EMPTY]  # Drums, Acoustic Guitar, Violin, Empty
            gen_seq = model.generate(
                num_chunks=2,
                slot_codes=custom_slots,
                batch_size=1,
                temperature=0.0,  # deterministic greedy
                append_eos=True,
            )
            extracted_slots = model.extract_slot_codes(gen_seq[0])
            assert extracted_slots is not None and list(extracted_slots) == custom_slots, (
                f"Expected extracted slots {custom_slots}, got {extracted_slots}"
            )
            rvq_toks = model.extract_rvq_tokens(gen_seq[0])
            assert rvq_toks.numel() == 2 * abl_args.vq_layers * abl_args.vq_groups
            recon_logits = mv_model.decode_tokens(rvq_toks)
            assert recon_logits.shape == (2, 8, 128, 24)
            roll_prob = torch.sigmoid(recon_logits).cpu().numpy()
            out_mid_path = os.path.join(tmpdir, f"{abl_name}_gen.mid")
            chunks_to_midi(roll_prob, meta=slot_codes_to_roll_meta(extracted_slots), output_path=out_mid_path)
            midi_obj = mido.MidiFile(out_mid_path)
            programs_in_midi = [
                msg.program for tr in midi_obj.tracks for msg in tr if msg.type == "program_change"
            ]
            assert programs_in_midi == [24, 40], f"Expected programs [24, 40] in MIDI, got {programs_in_midi}"

            print(
                f"  [{abl_name:22s}] mode={abl_args.model_mode:7s} | sep_layers={str(abl_args.separate_rvq_layers):5s} | "
                f"vocab={abl_args.vocab_size:5d} | logits={str(tuple(logits.shape)):20s} | "
                f"loss={loss.item():.4f} | gen_decode=OK"
            )

    print("\n=== All 8 Ablation Models & Tokenizer Self-Tests PASSED Successfully! ===")


def _resolve_device(requested: str) -> Any:
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def main():
    parser = argparse.ArgumentParser(description="Convert MIDI files into MORTM5 MidiVision flat binary token datasets.")
    parser.add_argument(
        "--remote_url",
        type=str,
        default=None,
        help="Colab Remote GPU Worker tunnel URL for this tokenizer process.",
    )
    parser.add_argument(
        "--remote_out_dir",
        type=str,
        default="/content/drive/MyDrive/MORTM5_tokens",
        help="Output directory on Colab / Google Drive when --remote_url is used.",
    )
    parser.add_argument(
        "--allow_unmounted_drive",
        action="store_true",
        help="Allow saving to Colab local disk even if Google Drive is not mounted.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="out/mortm5_tokens",
        help="Local output directory (or local state mirror directory when --remote_url is used).",
    )
    parser.add_argument(
        "--models",
        "--model",
        dest="models",
        nargs="+",
        default=["m3_g8l2", "m4_g4l4"],
        choices=list(DEFAULT_MODELS.keys()),
        help="Tokenizer model(s) for this process (e.g. --model m3_g8l2 or --model m4_g4l4).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "train"],
        choices=list(DEFAULT_SPLITS.keys()),
        help="Dataset splits to process (default: val then train).",
    )
    parser.add_argument("--train_json", type=str, default=DEFAULT_SPLITS["train"])
    parser.add_argument("--val_json", type=str, default=DEFAULT_SPLITS["val"])
    parser.add_argument("--device", type=str, default="auto", help="Local device (auto, cuda:0, mps, cpu).")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of CPU worker processes for MIDI parsing.")
    parser.add_argument("--min_chunks", type=int, default=8, help="Minimum chunks (8 chunks = 1 bar) required to keep a song.")
    parser.add_argument("--gpu_batch_chunks", type=int, default=4096, help="Number of chunks per GPU forward batch.")
    parser.add_argument("--remote_batch_chunks", type=int, default=180000, help="Max chunks per HTTP batch sent to Colab.")
    parser.add_argument("--max_batch_mb", type=float, default=6.2, help="Max compressed payload MB per HTTP batch sent to Colab.")
    parser.add_argument("--checkpoint_every", type=int, default=2000, help="Flush state & offsets to disk/Drive every N songs.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of MIDI files per split.")
    parser.add_argument("--no_resume", action="store_true", help="Start from scratch instead of resuming.")
    parser.add_argument(
        "--build_slots_only",
        action="store_true",
        help="Build {split}_slots.npy from existing {split}_manifest.jsonl files in --out_dir without re-tokenizing.",
    )
    parser.add_argument("--selftest", action="store_true", help="Run end-to-end verification self-test and exit.")
    args = parser.parse_args()

    split_json_map = {
        "val": args.val_json,
        "train": args.train_json,
    }

    if args.selftest:
        device = _resolve_device(args.device)
        run_selftest(device)
        return

    if args.build_slots_only:
        for m_key in args.models:
            for sp in args.splits:
                manifest_p = os.path.join(args.out_dir, m_key, f"{sp}_manifest.jsonl")
                if os.path.exists(manifest_p):
                    build_slots_npy_from_manifest(manifest_p, num_workers=args.num_workers)
                else:
                    print(f"[Skip] Manifest not found: {manifest_p}")
        return

    tokenizer = MidiVisionTokenizer(
        model_keys=args.models,
        out_dir=args.out_dir,
        remote_url=args.remote_url,
        remote_out_dir=args.remote_out_dir,
        require_drive=(not args.allow_unmounted_drive),
        device=_resolve_device(args.device) if not args.remote_url else None,
        num_workers=args.num_workers,
        min_chunks=args.min_chunks,
        gpu_batch_chunks=args.gpu_batch_chunks,
        remote_batch_chunks=args.remote_batch_chunks,
        max_batch_mb=args.max_batch_mb,
        checkpoint_every=args.checkpoint_every,
        resume=(not args.no_resume),
    )
    tokenizer.run(split_json_map=split_json_map, splits=args.splits, limit=args.limit)


if __name__ == "__main__":
    main()


