#!/usr/bin/env python3
"""
4-Gate Pre-LM Tokenizer Quality Gatekeeper for MORTM5 / True M6.

Evaluates a trained MidiVision tokenizer BEFORE launching full-corpus tokenization
or large LM pretraining:
  1. ReconstructionGate: progressive Onset F1 & Sustain F1 at active layers 1..L
  2. ResidualContractionGate: verifies ||r_{l+1}|| < ||r_l|| across all stages
  3. JitterStabilityGate: +1/254 onset velocity jitter flip rate < threshold
  4. TinyLmProbeGate: trains a tiny RQ/Chunk-Depth probe LM and verifies tail layers
     do not spike above L0 in a U-shape
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mortm.models.modules.config import INST_RVQ_TOKEN_OFFSET, MORTM5Args
from mortm.models.mortm5 import ChunkDepthTransformer, MidiVision
from mortm.utils.convert_pianoroll import midi_to_chunks, slots_to_slot_codes


@dataclass(frozen=True)
class GateThresholds:
    min_onset_f1: float = 95.0
    min_sustain_f1: float = 93.0
    min_final_layer_gain: float = 0.05
    max_jitter_flip_pct: float = 10.0
    max_tail_to_l0_loss_ratio: float = 1.05


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    summary: str
    details: Dict[str, object]


@dataclass(frozen=True)
class GateProbeDataset:
    chunks_f32: np.ndarray  # [N, 8, 128, 24]
    songs_tokens: Tuple[Tuple[np.ndarray, torch.Tensor], ...]  # (slot_codes[4], tokens[S_i, L*G])


class TokenizerGate(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def evaluate(
        self,
        vq_model: MidiVision,
        dataset: GateProbeDataset,
        device: torch.device,
        thresholds: GateThresholds,
    ) -> GateResult:
        ...


class ReconstructionGate(TokenizerGate):
    @property
    def name(self) -> str:
        return "reconstruction"

    def evaluate(
        self,
        vq_model: MidiVision,
        dataset: GateProbeDataset,
        device: torch.device,
        thresholds: GateThresholds,
    ) -> GateResult:
        num_layers = int(vq_model.num_quantizers)
        onset_f1s: List[float] = []
        sustain_f1s: List[float] = []
        x_all = torch.from_numpy(dataset.chunks_f32).to(device=device, dtype=torch.float32)
        bs = 64
        with torch.inference_mode():
            x_eff_parts: List[torch.Tensor] = []
            tok_parts: List[torch.Tensor] = []
            for start in range(0, int(x_all.size(0)), bs):
                end = min(int(x_all.size(0)), start + bs)
                x_b = vq_model.preprocess_input(x_all[start:end])
                x_eff_parts.append(x_b)
                tok_parts.append(vq_model.encode_tokens(x_b, include_offset=True))
            x_eff = torch.cat(x_eff_parts, dim=0)
            toks = torch.cat(tok_parts, dim=0)
            gt_onset = x_eff[:, 0::2] >= 0.5
            gt_sust = x_eff[:, 1::2] >= 0.5

            for k in range(1, num_layers + 1):
                tp_o = fp_o = fn_o = 0
                tp_s = fp_s = fn_s = 0
                for start in range(0, int(x_eff.size(0)), bs):
                    end = min(int(x_eff.size(0)), start + bs)
                    dec = torch.sigmoid(vq_model.decode_tokens(toks[start:end], num_active_layers=k))
                    pr_o = dec[:, 0::2] >= 0.5
                    pr_s = dec[:, 1::2] >= 0.5
                    go = gt_onset[start:end]
                    gs = gt_sust[start:end]
                    tp_o += int((pr_o & go).sum().item())
                    fp_o += int((pr_o & ~go).sum().item())
                    fn_o += int((~pr_o & go).sum().item())
                    tp_s += int((pr_s & gs).sum().item())
                    fp_s += int((pr_s & ~gs).sum().item())
                    fn_s += int((~pr_s & gs).sum().item())
                f1_o = 100.0 * (2.0 * tp_o / max(1, 2 * tp_o + fp_o + fn_o))
                f1_s = 100.0 * (2.0 * tp_s / max(1, 2 * tp_s + fp_s + fn_s))
                onset_f1s.append(round(f1_o, 2))
                sustain_f1s.append(round(f1_s, 2))

        final_o = onset_f1s[-1]
        final_s = sustain_f1s[-1]
        if num_layers >= 2:
            final_gain = max(onset_f1s[-1] - onset_f1s[-2], sustain_f1s[-1] - sustain_f1s[-2])
        else:
            final_gain = max(final_o, final_s)

        passed = (
            final_o >= thresholds.min_onset_f1
            and final_s >= thresholds.min_sustain_f1
            and final_gain >= thresholds.min_final_layer_gain
        )
        summary = (
            f"OnsetF1={final_o:.2f}% (min {thresholds.min_onset_f1:.1f}%), "
            f"SustainF1={final_s:.2f}% (min {thresholds.min_sustain_f1:.1f}%), "
            f"FinalLayerGain={final_gain:+.2f}% (min {thresholds.min_final_layer_gain:.2f}%)"
        )
        return GateResult(
            name=self.name,
            passed=passed,
            summary=summary,
            details={
                "onset_f1_by_layer": onset_f1s,
                "sustain_f1_by_layer": sustain_f1s,
                "final_layer_gain": round(final_gain, 3),
            },
        )


class ResidualContractionGate(TokenizerGate):
    @property
    def name(self) -> str:
        return "residual_contraction"

    @torch.no_grad()
    def _compute_norms_fallback(self, vq_model: MidiVision, z: torch.Tensor) -> List[float]:
        rvq = vq_model.rvq
        if hasattr(rvq, "compute_residual_norms"):
            return list(rvq.compute_residual_norms(z))
        if hasattr(rvq, "layers"):
            residual = z.reshape(-1, z.size(-1)).float()
            norms = [float(residual.norm(dim=-1).mean().item())]
            for layer in rvq.layers:
                q_out, _, _ = layer(residual)
                residual = residual - q_out.float()
                norms.append(float(residual.norm(dim=-1).mean().item()))
            return norms
        # GroupedResidualVQ fallback: sum per-group residual norms
        flat_z = z.reshape(-1, z.size(-1)).float()
        g_dim = flat_z.size(-1) // len(rvq.rvqs)
        num_q = int(vq_model.num_quantizers)
        res_groups = [flat_z[:, g * g_dim : (g + 1) * g_dim] for g in range(len(rvq.rvqs))]
        norms = [float(torch.cat(res_groups, dim=-1).norm(dim=-1).mean().item())]
        for l_idx in range(num_q):
            next_groups = []
            for rvq_g, r_g in zip(rvq.rvqs, res_groups):
                q_in = rvq_g.project_in(r_g) if l_idx == 0 else r_g
                q_out, _, _ = rvq_g.layers[l_idx](q_in)
                next_groups.append(q_in - q_out.float())
            res_groups = next_groups
            norms.append(float(torch.cat(res_groups, dim=-1).norm(dim=-1).mean().item()))
        return norms

    def evaluate(
        self,
        vq_model: MidiVision,
        dataset: GateProbeDataset,
        device: torch.device,
        thresholds: GateThresholds,
    ) -> GateResult:
        x_all = torch.from_numpy(dataset.chunks_f32).to(device=device, dtype=torch.float32)
        bs = 64
        with torch.inference_mode():
            z_parts = [
                vq_model._encode_latent(x_all[start : min(int(x_all.size(0)), start + bs)])
                for start in range(0, int(x_all.size(0)), bs)
            ]
            z = torch.cat(z_parts, dim=0)
            norms = self._compute_norms_fallback(vq_model, z)
        deltas = [norms[i + 1] - norms[i] for i in range(len(norms) - 1)]
        monotonic = all(d < 0.0 for d in deltas)
        rounded = [round(v, 4) for v in norms]
        summary = f"monotonic={monotonic}, norms={rounded}"
        return GateResult(
            name=self.name,
            passed=monotonic,
            summary=summary,
            details={
                "residual_norms": rounded,
                "stage_deltas": [round(d, 4) for d in deltas],
            },
        )


class JitterStabilityGate(TokenizerGate):
    @property
    def name(self) -> str:
        return "jitter_stability"

    def evaluate(
        self,
        vq_model: MidiVision,
        dataset: GateProbeDataset,
        device: torch.device,
        thresholds: GateThresholds,
    ) -> GateResult:
        raw_non_empty = dataset.chunks_f32[dataset.chunks_f32.sum(axis=(1, 2, 3)) > 0]
        if len(raw_non_empty) == 0:
            raw_non_empty = dataset.chunks_f32
        x = torch.from_numpy(raw_non_empty).to(device=device, dtype=torch.float32)
        x_jit = x.clone()
        active_on = x_jit[:, 0::2] >= 0.5
        x_jit[:, 0::2] = torch.where(active_on, (x_jit[:, 0::2] + 1.0 / 254.0).clamp(max=1.0), x_jit[:, 0::2])

        num_layers = int(vq_model.num_quantizers)
        num_groups = int(vq_model.vq_groups)
        bs = 64
        with torch.inference_mode():
            t_base_parts = [
                vq_model.encode_tokens(x[start : min(int(x.size(0)), start + bs)], include_offset=False)
                for start in range(0, int(x.size(0)), bs)
            ]
            t_jit_parts = [
                vq_model.encode_tokens(x_jit[start : min(int(x_jit.size(0)), start + bs)], include_offset=False)
                for start in range(0, int(x_jit.size(0)), bs)
            ]
            t_base = torch.cat(t_base_parts, dim=0).reshape(-1, num_layers, num_groups)
            t_jit = torch.cat(t_jit_parts, dim=0).reshape(-1, num_layers, num_groups)
            flip_by_layer = [
                round(float((t_base[:, l_i] != t_jit[:, l_i]).float().mean().item() * 100.0), 2)
                for l_i in range(num_layers)
            ]
        max_flip = max(flip_by_layer) if flip_by_layer else 0.0
        passed = max_flip < thresholds.max_jitter_flip_pct
        summary = (
            f"max_flip={max_flip:.2f}% (limit < {thresholds.max_jitter_flip_pct:.1f}%), "
            f"per_layer={flip_by_layer}"
        )
        return GateResult(
            name=self.name,
            passed=passed,
            summary=summary,
            details={"flip_pct_by_layer": flip_by_layer, "max_flip_pct": max_flip},
        )


class TinyLmProbeGate(TokenizerGate):
    def __init__(self, lm_steps: int = 200, seq_chunks: int = 16, lr: float = 1e-3, seed: int = 42) -> None:
        self.lm_steps = max(1, int(lm_steps))
        self.seq_chunks = max(4, int(seq_chunks))
        self.lr = float(lr)
        self.seed = int(seed)

    @property
    def name(self) -> str:
        return "tiny_lm_probe"

    def _build_windows(self, vq_model: MidiVision, dataset: GateProbeDataset) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        num_layers = int(vq_model.num_quantizers)
        num_groups = int(vq_model.vq_groups)
        P = num_layers * num_groups
        windows: List[torch.Tensor] = []
        for slot_codes, song_toks in dataset.songs_tokens:
            # song_toks: [N_chunks, P] with offset=0
            n_ch = int(song_toks.size(0))
            if n_ch < 2:
                continue
            step_stride = max(1, self.seq_chunks // 2)
            for s0 in range(0, n_ch, step_stride):
                seg = song_toks[s0 : s0 + self.seq_chunks]
                if int(seg.size(0)) < 2:
                    break
                # Pad/shift RVQ tokens to INST_RVQ_TOKEN_OFFSET + separate_rvq_layers
                layer_offsets = (
                    torch.arange(num_layers, dtype=torch.long).repeat_interleave(num_groups)
                    * (num_groups * int(vq_model.codebook_size))
                )
                seg_shifted = seg.long() + INST_RVQ_TOKEN_OFFSET + layer_offsets.view(1, P)
                prefix_ids = [1]  # BOS
                for c in slot_codes:
                    ci = int(c)
                    if ci == 128:
                        prefix_ids.append(131)
                    elif 0 <= ci <= 127:
                        prefix_ids.append(3 + ci)
                    else:
                        prefix_ids.append(132)
                pref = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(-1).expand(-1, P)
                windows.append(torch.cat([pref, seg_shifted], dim=0))
        if not windows:
            raise ValueError("Not enough chunk sequences to run TinyLmProbeGate.")
        if len(windows) == 1:
            return windows, windows
        split_idx = max(1, int(len(windows) * 0.8))
        if split_idx >= len(windows):
            split_idx = len(windows) - 1
        return windows[:split_idx], windows[split_idx:]

    def _collate(self, batch: Sequence[torch.Tensor], P: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(int(w.size(0)) for w in batch)
        bsz = len(batch)
        padded = torch.zeros((bsz, max_len, P), dtype=torch.long)
        for i, w in enumerate(batch):
            padded[i, : w.size(0)] = w
        inp = padded[:, :-1, :].contiguous()
        tgt = padded[:, 1:, :].contiguous()
        pad_mask = (inp != 0).any(dim=-1)
        return inp, tgt, pad_mask

    def evaluate(
        self,
        vq_model: MidiVision,
        dataset: GateProbeDataset,
        device: torch.device,
        thresholds: GateThresholds,
    ) -> GateResult:
        torch.manual_seed(self.seed)
        num_layers = int(vq_model.num_quantizers)
        num_groups = int(vq_model.vq_groups)
        P = num_layers * num_groups
        train_wins, val_wins = self._build_windows(vq_model, dataset)

        probe_args = MORTM5Args(
            {
                "name": "M6_Gate_Probe_LM",
                "model_mode": "chunk",
                "separate_rvq_layers": True,
                "use_instrument_tokens": True,
                "token_offset": INST_RVQ_TOKEN_OFFSET,
                "vq_groups": num_groups,
                "vq_layers": num_layers,
                "encoder_layer": num_layers,
                "encoder_wout": int(vq_model.args.encoder_wout),
                "codebook_size": int(vq_model.codebook_size),
                "d_model": 256 if (256 % P == 0) else P * max(1, 256 // P),
                "d_layer": 4,
                "num_heads": 4,
                "dim_feedforward": 512,
                "dropout": 0.0,
                "position_length": max(32, self.seq_chunks + 8),
                "depth_layers": 2,
                "depth_dim_divisor": 1,
                "depth_ffn_divisor": 1,
                "depth_input_mode": "cumsum",
                "norm_type": "rmsnorm",
                "use_rope": True,
                "use_silu": True,
                "use_bias": False,
                "use_moe_decoder": False,
            }
        )
        lm = ChunkDepthTransformer(probe_args).to(device)
        optimizer = torch.optim.AdamW(lm.parameters(), lr=self.lr, weight_decay=0.05)

        lm.train()
        batch_size = min(8, len(train_wins))
        rng = np.random.RandomState(self.seed)
        for _ in range(self.lm_steps):
            idx = rng.choice(len(train_wins), size=batch_size, replace=len(train_wins) < batch_size)
            inp, tgt, pad_m = self._collate([train_wins[i] for i in idx], P)
            inp, tgt, pad_m = inp.to(device), tgt.to(device), pad_m.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = lm(inp, padding_mask=pad_m, targets=tgt, is_causal=True)
            local_tgt = lm.format_training_targets(tgt, ignore_index=0)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), local_tgt, ignore_index=0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
            optimizer.step()

        lm.eval()
        acc_sums = torch.zeros(num_layers, dtype=torch.float64)
        acc_cnts = torch.zeros(num_layers, dtype=torch.long)
        with torch.no_grad():
            val_bs = min(8, len(val_wins))
            for pos in range(0, len(val_wins), val_bs):
                sub = val_wins[pos : pos + val_bs]
                inp, tgt, pad_m = self._collate(sub, P)
                inp, tgt, pad_m = inp.to(device), tgt.to(device), pad_m.to(device)
                logits = lm(inp, padding_mask=pad_m, targets=tgt, is_causal=True)
                local_tgt = lm.format_training_targets(tgt, ignore_index=0)
                stats = lm.compute_rvq_layer_loss_stats(
                    logits.reshape(-1, logits.size(-1)).float(), local_tgt, batch_size=len(sub), ignore_index=0
                )
                if stats is not None:
                    acc_sums += stats[0].detach().cpu().double()
                    acc_cnts += stats[1].detach().cpu().long()

        per_layer_loss = [
            round(float(acc_sums[l_i].item() / max(1, int(acc_cnts[l_i].item()))), 3)
            for l_i in range(num_layers)
        ]
        l0_loss = per_layer_loss[0]
        tail_mean = float(np.mean(per_layer_loss[-min(2, num_layers) :]))
        ratio = tail_mean / max(1e-6, l0_loss)
        passed = ratio <= thresholds.max_tail_to_l0_loss_ratio
        summary = (
            f"L0={l0_loss:.3f}, tail_mean={tail_mean:.3f}, ratio={ratio:.3f} "
            f"(limit <= {thresholds.max_tail_to_l0_loss_ratio:.2f}), per_layer={per_layer_loss}"
        )
        return GateResult(
            name=self.name,
            passed=passed,
            summary=summary,
            details={
                "val_loss_by_layer": per_layer_loss,
                "l0_loss": l0_loss,
                "tail_mean_loss": round(tail_mean, 3),
                "tail_to_l0_ratio": round(ratio, 3),
                "lm_steps": self.lm_steps,
            },
        )


class TokenizerGateRunner:
    def __init__(self, gates: Sequence[TokenizerGate], thresholds: GateThresholds) -> None:
        self._gates = tuple(gates)
        self._thresholds = thresholds

    @staticmethod
    def load_dataset(
        vq_model: MidiVision,
        midi_paths: Sequence[Path],
        max_chunks: int,
        device: torch.device,
    ) -> GateProbeDataset:
        chunks_list: List[np.ndarray] = []
        songs_tokens: List[Tuple[np.ndarray, torch.Tensor]] = []
        total_chunks = 0
        for p in midi_paths:
            if total_chunks >= max_chunks:
                break
            ch, meta = midi_to_chunks(p)
            if ch.shape[0] == 0:
                continue
            remain = max_chunks - total_chunks
            ch = np.transpose(ch[:remain], (0, 1, 3, 2)).astype(np.float32, copy=False)
            chunks_list.append(ch)
            slot_codes = slots_to_slot_codes(meta.slots)
            x_t = torch.from_numpy(ch).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                toks = vq_model.encode_tokens(x_t, include_offset=False).detach().cpu()
            songs_tokens.append((slot_codes, toks))
            total_chunks += int(ch.shape[0])

        if not chunks_list:
            raise ValueError("No valid MIDI chunks loaded for gate verification.")
        return GateProbeDataset(
            chunks_f32=np.concatenate(chunks_list, axis=0),
            songs_tokens=tuple(songs_tokens),
        )

    def run(
        self,
        vq_model: MidiVision,
        dataset: GateProbeDataset,
        device: torch.device,
    ) -> Tuple[bool, List[GateResult]]:
        results: List[GateResult] = []
        for gate in self._gates:
            res = gate.evaluate(vq_model, dataset, device, self._thresholds)
            results.append(res)
        return all(r.passed for r in results), results


def _select_device(explicit: Optional[str]) -> torch.device:
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _collect_midi_paths(midi_dir: Optional[str], midi_paths: Optional[Sequence[str]]) -> List[Path]:
    paths: List[Path] = []
    if midi_paths:
        paths.extend(Path(p) for p in midi_paths if Path(p).is_file())
    if midi_dir:
        root = Path(midi_dir)
        paths.extend(sorted(p for p in root.rglob("*.mid") if p.is_file()))
        paths.extend(sorted(p for p in root.rglob("*.midi") if p.is_file()))
    if not paths:
        raise FileNotFoundError("No MIDI files found. Provide --midi_dir or --midi_paths.")
    return paths


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="4-Gate Pre-LM Tokenizer Quality Gatekeeper")
    parser.add_argument("--config", type=str, required=True, help="MidiVision model JSON config path")
    parser.add_argument("--ckpt", type=str, default=None, help="Trained MidiVision checkpoint (.pth/.pt)")
    parser.add_argument("--allow_untrained", action="store_true", help="Allow running without --ckpt (smoke test only)")
    parser.add_argument("--midi_dir", type=str, default=None, help="Directory of MIDI files")
    parser.add_argument("--midi_paths", nargs="+", default=None, help="Explicit MIDI file paths")
    parser.add_argument("--max_chunks", type=int, default=512, help="Max chunks to evaluate")
    parser.add_argument("--lm_steps", type=int, default=200, help="Training steps for TinyLmProbeGate")
    parser.add_argument("--device", type=str, default=None, help="Device override (cuda/mps/cpu)")
    parser.add_argument("--out_json", type=str, default=None, help="Optional JSON report path")
    parser.add_argument("--min_onset_f1", type=float, default=95.0)
    parser.add_argument("--min_sustain_f1", type=float, default=93.0)
    parser.add_argument("--min_final_layer_gain", type=float, default=0.05)
    parser.add_argument("--max_jitter_flip_pct", type=float, default=10.0)
    parser.add_argument("--max_tail_to_l0_loss_ratio", type=float, default=1.05)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = parse_args(argv)
    if cli.ckpt is None and not cli.allow_untrained:
        raise SystemExit("Error: --ckpt is required (or pass --allow_untrained for smoke testing).")

    device = _select_device(cli.device)
    args = MORTM5Args(cli.config)
    vq_model = MidiVision(args, sync_codebook=False).to(device).eval()
    if cli.ckpt is not None:
        sd = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
        vq_model.load_state_dict(sd, strict=True)
    elif cli.allow_untrained:
        # Run a quick k-means init pass on dummy data if uninitialized
        vq_model.train()
        sample_paths = _collect_midi_paths(cli.midi_dir, cli.midi_paths)
        ch0, _ = midi_to_chunks(sample_paths[0])
        ch0_t = torch.from_numpy(np.transpose(ch0[: min(64, len(ch0))], (0, 1, 3, 2))).to(device, dtype=torch.float32)
        with torch.no_grad():
            if hasattr(vq_model.rvq, "force_init_kmeans_from_latents"):
                vq_model.rvq.force_init_kmeans_from_latents(vq_model._encode_latent(ch0_t))
            else:
                _ = vq_model(ch0_t)
        vq_model.eval()

    midi_paths = _collect_midi_paths(cli.midi_dir, cli.midi_paths)
    dataset = TokenizerGateRunner.load_dataset(vq_model, midi_paths, max_chunks=cli.max_chunks, device=device)

    thresholds = GateThresholds(
        min_onset_f1=cli.min_onset_f1,
        min_sustain_f1=cli.min_sustain_f1,
        min_final_layer_gain=cli.min_final_layer_gain,
        max_jitter_flip_pct=cli.max_jitter_flip_pct,
        max_tail_to_l0_loss_ratio=cli.max_tail_to_l0_loss_ratio,
    )
    runner = TokenizerGateRunner(
        gates=(
            ReconstructionGate(),
            ResidualContractionGate(),
            JitterStabilityGate(),
            TinyLmProbeGate(lm_steps=cli.lm_steps),
        ),
        thresholds=thresholds,
    )
    all_passed, results = runner.run(vq_model, dataset, device)

    print(f"\n=== M6 Tokenizer Gate Report ({args.name}, device={device}, chunks={len(dataset.chunks_f32)}) ===")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"  [{status}] {r.name:22s} | {r.summary}")
    print(f"=== OVERALL: {'PASS' if all_passed else 'FAIL'} ===\n")

    if cli.out_json:
        out_path = Path(cli.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "model_name": args.name,
                    "config": cli.config,
                    "ckpt": cli.ckpt,
                    "chunks": int(len(dataset.chunks_f32)),
                    "thresholds": asdict(thresholds),
                    "overall_passed": bool(all_passed),
                    "gates": [asdict(r) for r in results],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
