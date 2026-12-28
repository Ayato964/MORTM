import json
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mortm.models.modules.config import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    INST_RVQ_TOKEN_OFFSET,
    MORTM5Args,
    PAD_TOKEN_ID,
    RVQ_TOKEN_OFFSET,
    SLOT_CODE_DRUMS,
    SLOT_CODE_EMPTY,
)
from mortm.models.mortm5 import (
    ChunkDepthTransformer,
    build_mortm5_ablation_model,
)
from mortm.train.datasets import MORTM5Collate, MORTM5MemmapDataset
from mortm.train.muon import build_muon_optimizer
from mortm.train.train import train_mortm5


class _CPUProgress:
    def get_device(self):
        return torch.device("cpu")

    def step_optimizer(self, optimizer, model, accum_steps=1):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def _make_tiny_chunk_args(**overrides) -> MORTM5Args:
    cfg = {
        "name": "MORTM5_Tiny_Chunk",
        "tokenizer_key": "m4_g4l4",
        "model_mode": "chunk",
        "separate_rvq_layers": True,
        "use_instrument_tokens": True,
        "token_offset": 133,
        "vocab_size": 32901,
        "vq_groups": 4,
        "vq_layers": 4,
        "encoder_layer": 4,
        "encoder_wout": 128,
        "codebook_size": 64,
        "d_model": 128,
        "d_layer": 2,
        "num_heads": 4,
        "dim_feedforward": 256,
        "depth_layers": 2,
        "dropout": 0.0,
        "position_length": 22,  # 5 prefix + 16 chunks + 1 EOS
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    }
    cfg.update(overrides)
    cfg["vocab_size"] = 133 + (
        (cfg["vq_layers"] if cfg["separate_rvq_layers"] else 1)
        * cfg["vq_groups"]
        * cfg["codebook_size"]
    )
    return MORTM5Args(cfg)


def _write_synthetic_m4_split(
    token_dir: str,
    split: str,
    num_songs: int = 4,
    chunks_per_song: int = 20,
    vq_groups: int = 4,
    vq_layers: int = 4,
    codebook_size: int = 64,
) -> None:
    rng = np.random.default_rng(123 if split == "train" else 456)
    tokens_per_chunk = vq_groups * vq_layers
    all_song_tokens = []
    offsets = []
    slots = []
    cur_off = 0
    for s_i in range(num_songs):
        n_ch = chunks_per_song + s_i * 4
        local_k = rng.integers(0, codebook_size, size=(n_ch, vq_layers, vq_groups), dtype=np.uint16)
        g_off = (np.arange(vq_groups, dtype=np.uint16) * codebook_size + RVQ_TOKEN_OFFSET)[None, None, :]
        song_toks = (local_k + g_off).reshape(-1)
        all_song_tokens.append(song_toks)
        offsets.append((cur_off, int(song_toks.size)))
        cur_off += int(song_toks.size)
        slots.append([SLOT_CODE_DRUMS, 0, 24, SLOT_CODE_EMPTY if s_i % 2 == 1 else 48])

    flat_bin = np.concatenate(all_song_tokens).astype(np.uint16)
    flat_bin.tofile(os.path.join(token_dir, f"{split}_tokens.bin"))
    np.save(os.path.join(token_dir, f"{split}_offsets.npy"), np.asarray(offsets, dtype=np.int64))
    np.save(os.path.join(token_dir, f"{split}_slots.npy"), np.asarray(slots, dtype=np.int16))
    with open(os.path.join(token_dir, f"{split}_state.json"), "w") as f:
        json.dump(
            {
                "vq_groups": vq_groups,
                "vq_layers": vq_layers,
                "codebook_size": codebook_size,
                "token_offset": RVQ_TOKEN_OFFSET,
            },
            f,
        )


def test_symic_chunk_600m_config_and_window_parity():
    cfg_path = "configs/models/mortm5/symic_main/symic_chunk_600m.json"
    args_chunk = MORTM5Args(cfg_path)
    assert args_chunk.model_mode == "chunk"
    assert args_chunk.step_unit_width == 16
    assert args_chunk.position_length == 134
    assert args_chunk.vocab_size == 32901

    args_preset = MORTM5Args("symic_chunk_600m")
    assert args_preset.to_dict()["position_length"] == 134
    assert args_preset.step_unit_width == 16

    # Verify 600M backbone parameter parity on meta device (zero RAM cost)
    class _MetaProgress:
        def get_device(self):
            return torch.device("meta")

    args_grouped = MORTM5Args("configs/models/mortm5/symic_main/symic_g4l4_600m.json")
    model_chunk = build_mortm5_ablation_model(args_chunk, progress=_MetaProgress())
    model_grouped = build_mortm5_ablation_model(args_grouped, progress=_MetaProgress())
    assert isinstance(model_chunk, ChunkDepthTransformer)
    assert model_chunk.sub_dim == 96  # 1536 // 16
    assert model_chunk.get_non_embedding_param_count() == model_grouped.get_non_embedding_param_count() == 622_923_264

    # Verify exact 16-bar window boundary parity against grouped (position_length=518)
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_synthetic_m4_split(tmpdir, "val", num_songs=3, chunks_per_song=140, codebook_size=2048)
        ds_chunk = MORTM5MemmapDataset.from_split_dir(tmpdir, "val", args_chunk)
        ds_grouped = MORTM5MemmapDataset.from_split_dir(tmpdir, "val", args_grouped)

        assert ds_chunk.max_chunks == 128
        assert ds_grouped.max_chunks == 128
        assert np.array_equal(ds_chunk.windows, ds_grouped.windows)

        seq_c = ds_chunk[0]
        # 5 prefix * 16 + 128 chunks * 16 + 1 EOS * 16 = 134 * 16 = 2144 flat tokens
        assert seq_c.numel() == 134 * 16


def test_chunk_depth_strict_causality_and_parallel_sequential_parity():
    torch.manual_seed(7)
    args = _make_tiny_chunk_args()
    model = build_mortm5_ablation_model(args, progress=_CPUProgress())
    assert isinstance(model, ChunkDepthTransformer)

    # Activate non-zero q_up weights so depth_decoder actively mixes positions 0..15
    for m in model.Wout.depth_decoder.layers:
        torch.nn.init.normal_(m.q_up.weight, std=0.05)

    model.eval()
    P = args.step_unit_width
    K = args.codebook_size
    prefix = model.build_prefix_tokens(slot_codes=[SLOT_CODE_DRUMS, 0, 24, 48], batch_size=2)  # [2, 5, 16]
    slot_offs = model.slot_offsets.view(1, 1, P)
    rand_k = torch.randint(0, K, (2, 4, P))
    rvq_chunks = INST_RVQ_TOKEN_OFFSET + slot_offs + rand_k
    eos = torch.full((2, 1, P), EOS_TOKEN_ID, dtype=torch.long)
    full_seq = torch.cat([prefix, rvq_chunks, eos], dim=1)  # [2, 10, 16]

    x_in = full_seq[:, :-1, :].clone()
    tgt = full_seq[:, 1:, :].clone()

    logits_base = model(x_in, targets=tgt, is_causal=True)
    assert logits_base.shape == (2, 9, 16, args.token_offset + K)

    # 1. Intra-chunk causality: mutating target position p_mut at chunk step s_mut
    #    must NEVER alter logits at any position q <= p_mut!
    s_mut = 6  # RVQ chunk step
    for p_mut in [0, 3, 4, 9, 15]:
        tgt_pert = tgt.clone()
        cur_id = tgt_pert[0, s_mut, p_mut]
        new_k = ((cur_id - INST_RVQ_TOKEN_OFFSET + 17) % K)
        tgt_pert[0, s_mut, p_mut] = INST_RVQ_TOKEN_OFFSET + model.slot_offsets[p_mut] + new_k
        logits_pert = model(x_in, targets=tgt_pert, is_causal=True)

        diff_before_or_at = (logits_pert[0, s_mut, : p_mut + 1] - logits_base[0, s_mut, : p_mut + 1]).abs().max().item()
        assert diff_before_or_at < 1e-5, f"Future leak detected at p_mut={p_mut}: diff={diff_before_or_at}"
        if p_mut < P - 1:
            diff_after = (logits_pert[0, s_mut, p_mut + 1 :] - logits_base[0, s_mut, p_mut + 1 :]).abs().max().item()
            assert diff_after > 1e-5, f"Depth decoder ignored conditioned token at p_mut={p_mut}"

    # 2. Inter-chunk causality: mutating input chunk s_mut must NEVER alter logits at s < s_mut
    x_pert = x_in.clone()
    x_pert[0, 6, :] = INST_RVQ_TOKEN_OFFSET + model.slot_offsets + ((rand_k[0, 1] + 9) % K)
    logits_x_pert = model(x_pert, targets=tgt, is_causal=True)
    inter_diff = (logits_x_pert[0, :6] - logits_base[0, :6]).abs().max().item()
    assert inter_diff < 1e-5

    # 3. Single-position target_pos=p_i fast path parity against parallel Wout forward
    h_dummy = torch.randn(2, args.d_model)
    step_embs = model._extract_shifted_chunk_embeddings(tgt[:, s_mut, :])  # [2, 15, sub_dim]
    par_logits = model.Wout(h_dummy, step_embs=step_embs.unsqueeze(1)).squeeze(1)  # [2, 16, V]
    for p_i in range(P):
        seq_logits_p = model.Wout(h_dummy, step_embs=step_embs, target_pos=p_i)
        assert torch.allclose(par_logits[:, p_i, :], seq_logits_p, atol=1e-4, rtol=1e-3)

    # 4. Greedy generate(temperature=0.0) & RVQ / slot extraction roundtrip
    gen_seq, gen_lp = model.generate(
        num_chunks=6,
        slot_codes=[SLOT_CODE_DRUMS, 0, 24, SLOT_CODE_EMPTY],
        batch_size=2,
        temperature=0.8,
        fine_temperature=0.5,
        repetition_penalty=1.1,
        return_logprobs=True,
    )
    assert gen_seq.shape == (2, 5 + 6 + 1, 16)
    assert gen_lp.shape == (2, 6, 16)
    extracted_slots = model.extract_slot_codes(gen_seq[0])
    assert extracted_slots is not None
    assert list(extracted_slots) == [SLOT_CODE_DRUMS, 0, 24, SLOT_CODE_EMPTY]
    rvq_flat = model.extract_rvq_tokens(gen_seq[0])
    assert rvq_flat.numel() == 6 * 16


def test_chunk_mode_training_muon_and_layer_loss_breakdown():
    torch.manual_seed(42)
    args = _make_tiny_chunk_args()
    with tempfile.TemporaryDirectory() as tmpdir:
        tok_dir = os.path.join(tmpdir, "tokens")
        save_dir = os.path.join(tmpdir, "save")
        os.makedirs(tok_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)

        _write_synthetic_m4_split(tok_dir, "train", num_songs=6, chunks_per_song=16, codebook_size=args.codebook_size)
        _write_synthetic_m4_split(tok_dir, "val", num_songs=2, chunks_per_song=16, codebook_size=args.codebook_size)

        # Verify Muon + AdamW parameter partitioning on ChunkDepthTransformer
        tmp_model = build_mortm5_ablation_model(args, progress=_CPUProgress())
        opt = build_muon_optimizer(tmp_model, lr=1e-3, verbose=False)
        assert opt.muon is not None and len(opt.muon.param_groups[0]["params"]) > 0

        # Verify exact layer-wise loss math against manual F.cross_entropy
        ds_val = MORTM5MemmapDataset.from_split_dir(tok_dir, "val", args)
        collate = MORTM5Collate(mode="chunk", vq_groups=args.step_unit_width)
        in_ids, tgts, pad_m = collate([ds_val[0], ds_val[1]])
        logits = tmp_model(in_ids, padding_mask=pad_m, targets=tgts, is_causal=True)
        logits_flat = logits.reshape(-1, logits.size(-1)).float()
        target_flat = tmp_model.format_training_targets(tgts)

        l_sums, l_cnts = tmp_model.compute_rvq_layer_loss_stats(logits_flat, target_flat, batch_size=2)
        ce_3d = F.cross_entropy(logits_flat, target_flat, ignore_index=PAD_TOKEN_ID, reduction="none").view(-1, 4, 4)
        tgt_3d = target_flat.view(-1, 4, 4)
        for l_i in range(4):
            mask_l = tgt_3d[:, l_i, :] >= args.token_offset
            expected_mean = ce_3d[:, l_i, :][mask_l].mean().item()
            actual_mean = (l_sums[l_i] / l_cnts[l_i]).item()
            assert abs(expected_mean - actual_mean) < 1e-5

        # End-to-end mini train_mortm5 run on CPU
        train_cfg = {
            "optimizer": "muon",
            "lr_param": 1e-3,
            "weight_decay": 0.1,
            "big_batch_size": 16,
            "batch_size": 2,
            "accumulation_steps": 1,
            "num_epochs": 1,
            "is_save_training_progress": False,
            "val_total_tokens": 100,
            "shuffle": True,
            "scheduler": {
                "type": "wsd",
                "warmup_ratio": 0.1,
                "stable_ratio": 0.8,
                "min_lr_ratio": 0.1,
                "auto_total_steps": True,
            },
        }
        trained_model = train_mortm5(
            model_config=args.to_dict(),
            train_config=train_cfg,
            token_directory=tok_dir,
            save_directory=save_dir,
            version="tiny_chunk_e2e",
            progress=_CPUProgress(),
            project_name=None,
            resume=False,
        )
        assert isinstance(trained_model, ChunkDepthTransformer)

        # Verify colab_gpu_worker /mortm5/init + /mortm5/validate layer-loss breakdown in chunk mode
        import asyncio
        import sys
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        import colab_gpu_worker as worker

        class _DummyReq:
            def __init__(self, json_data=None, query_params=None):
                self._json = json_data or {}
                self.query_params = query_params or {}
                self.headers = {"content-type": "application/json"}

            async def json(self):
                return self._json

        old_env = os.environ.get("MORTM5_WORKER_DIR")
        os.environ["MORTM5_WORKER_DIR"] = os.path.join(tmpdir, "worker")
        try:
            init_res = asyncio.run(
                worker.mortm5_init(
                    _DummyReq(
                        json_data={
                            "model_config": args.to_dict(),
                            "train_config": train_cfg,
                            "colab_split_dir": tok_dir,
                            "stage_to_local": False,
                            "use_torch_compile": False,
                        }
                    )
                )
            )
            assert init_res["model_mode"] == "chunk"
            assert init_res["model_class"] == "ChunkDepthTransformer"
            assert init_res["backbone_params"] == tmp_model.get_non_embedding_param_count()
            assert init_res["active_params"] == tmp_model.get_param()[1]

            val_res = asyncio.run(worker.mortm5_validate(_DummyReq(query_params={"max_batches": "2"})))
            assert set(val_res["val_layer_losses"].keys()) == {"L0", "L1", "L2", "L3"}
            for k in ("L0", "L1", "L2", "L3"):
                assert val_res["val_layer_losses"][k] > 0.0
        finally:
            if old_env is None:
                os.environ.pop("MORTM5_WORKER_DIR", None)
            else:
                os.environ["MORTM5_WORKER_DIR"] = old_env


def test_muon_nodecay_partitioning_for_2d_bias_and_step_emb():
    args = _make_tiny_chunk_args()
    model = build_mortm5_ablation_model(args, progress=_CPUProgress())
    opt = build_muon_optimizer(model, lr=1e-3, weight_decay=0.1, verbose=False)

    muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
    decay_ids = {
        id(p)
        for g in opt.adamw.param_groups
        if float(g.get("weight_decay", 0.0)) > 0.0
        for p in g["params"]
    }
    nodecay_ids = {
        id(p)
        for g in opt.adamw.param_groups
        if float(g.get("weight_decay", 0.0)) == 0.0
        for p in g["params"]
    }

    assert id(model.Wout.codebook_bias) in nodecay_ids
    assert id(model.Wout.codebook_bias) not in decay_ids
    assert id(model.Wout.codebook_bias) not in muon_ids

    assert id(model.Wout.depth_step_emb) in nodecay_ids
    assert id(model.Wout.depth_step_emb) not in decay_ids
    assert id(model.Wout.depth_step_emb) not in muon_ids


def test_layer_loss_stats_song_boundary_and_inf_eos_safety():
    for use_inst in (True, False):
        tok_off = INST_RVQ_TOKEN_OFFSET if use_inst else RVQ_TOKEN_OFFSET
        res_u = 6 if use_inst else 2
        mode_lens = (
            ("flat", res_u + 12 * 16),
            ("grouped", res_u + 12 * 4),
            ("chunk", res_u + 12),
        )
        for mode, pos_len in mode_lens:
            args = _make_tiny_chunk_args(
                model_mode=mode,
                use_instrument_tokens=use_inst,
                token_offset=tok_off,
                position_length=pos_len,
                separate_rvq_layers=True,
            )
            model = build_mortm5_ablation_model(args, progress=_CPUProgress())
            model.eval()

            with tempfile.TemporaryDirectory() as tmpdir:
                # 1 song of 24 chunks with max_chunks=12 -> window 0 has is_first=1, window 1 is mid-song (is_first=0)
                _write_synthetic_m4_split(
                    tmpdir, "val", num_songs=1, chunks_per_song=24, codebook_size=args.codebook_size
                )
                for bos_eos_mode in ("song_boundary", "none"):
                    ds = MORTM5MemmapDataset.from_split_dir(
                        tmpdir,
                        "val",
                        args,
                        max_chunks=12,
                        stride_chunks=12,
                        bos_eos_mode=bos_eos_mode,
                    )
                    assert ds.bos_eos_mode == bos_eos_mode
                    assert len(ds) >= 2
                    collate = MORTM5Collate(mode=mode, vq_groups=args.step_unit_width)
                    in_ids, tgts, pad_m = collate([ds[0], ds[1]])

                    with torch.no_grad():
                        if getattr(model, "accepts_training_targets", False):
                            logits = model(in_ids, padding_mask=pad_m, targets=tgts, is_causal=True)
                        else:
                            logits = model(in_ids, padding_mask=pad_m, is_causal=True)
                        logits_flat = logits.reshape(-1, logits.size(-1)).float().clone()
                        target_flat = model.format_training_targets(tgts)

                        l_sums, l_cnts = model.compute_rvq_layer_loss_stats(
                            logits_flat, target_flat, batch_size=2
                        )
                        # Ground-truth layer index from separate_rvq_layers global IDs in `tgts`
                        raw_tgts_flat = tgts.reshape(-1).long()
                        ce_all = F.cross_entropy(
                            logits_flat, target_flat, ignore_index=PAD_TOKEN_ID, reduction="none"
                        )
                        layer_stride = args.vq_groups * args.codebook_size
                        for l_i in range(args.vq_layers):
                            gt_mask = (raw_tgts_flat >= tok_off) & (
                                ((raw_tgts_flat - tok_off) // layer_stride) == l_i
                            )
                            assert l_cnts[l_i].item() == int(gt_mask.sum().item())
                            assert abs(l_sums[l_i].item() - ce_all[gt_mask].double().sum().item()) < 1e-4

                        if bos_eos_mode == "song_boundary":
                            # Poison <EOS> logit rows with -inf so non-RVQ cross-entropy becomes +inf in float32
                            eos_rows = target_flat == EOS_TOKEN_ID
                            assert bool(eos_rows.any())
                            logits_flat[eos_rows, :] = float("-inf")
                            logits_flat[eos_rows, args.token_offset] = 0.0
                            ce_probe = F.cross_entropy(
                                logits_flat[eos_rows], target_flat[eos_rows], reduction="none"
                            )
                            assert torch.isinf(ce_probe).all()

                            l_sums_inf, l_cnts_inf = model.compute_rvq_layer_loss_stats(
                                logits_flat, target_flat, batch_size=2
                            )
                            assert torch.isfinite(l_sums_inf).all()
                            assert torch.allclose(l_sums_inf, l_sums, atol=1e-5)
                            assert torch.equal(l_cnts_inf, l_cnts)


def test_shared_rvq_layers_and_input_validation_guards():
    # 1. separate_rvq_layers=False shared head buckets [G, K, D]
    args_shared = _make_tiny_chunk_args(separate_rvq_layers=False)
    model_shared = build_mortm5_ablation_model(args_shared, progress=_CPUProgress())
    model_shared.eval()
    assert model_shared.Wout.num_head_buckets == args_shared.vq_groups

    h = torch.randn(2, args_shared.d_model)
    step_embs = torch.randn(2, args_shared.step_unit_width - 1, model_shared.sub_dim)
    par_out = model_shared.Wout(h, step_embs=step_embs.unsqueeze(1)).squeeze(1)
    for p_i in (0, 5, 15):
        seq_out = model_shared.Wout(h, step_embs=step_embs, target_pos=p_i)
        assert torch.allclose(par_out[:, p_i, :], seq_out, atol=1e-4, rtol=1e-3)

    gen_shared = model_shared.generate(
        num_chunks=3,
        slot_codes=[SLOT_CODE_DRUMS, 0, 24, SLOT_CODE_EMPTY],
        batch_size=1,
        temperature=0.0,
    )
    assert gen_shared.shape == (1, 5 + 3 + 1, 16)

    # 2. Malformed step_embs must raise ValueError in both parallel and target_pos > 0 fast paths
    bad_step_embs = torch.randn(2, 3, model_shared.sub_dim)
    with pytest.raises(ValueError):
        model_shared.Wout(h, step_embs=bad_step_embs.unsqueeze(1))
    with pytest.raises(ValueError):
        model_shared.Wout(h, step_embs=bad_step_embs, target_pos=5)

    # 3. Right-padded prompt containing PAD_TOKEN_ID must raise ValueError
    prompt = model_shared.build_prefix_tokens(slot_codes=[SLOT_CODE_DRUMS, 0, 24, 48], batch_size=2)
    prompt[1, -1, :] = PAD_TOKEN_ID
    with pytest.raises(ValueError, match="PAD_TOKEN_ID"):
        model_shared.generate(num_chunks=2, prompt=prompt)

    # 4. token_offset <= PAD_TOKEN_ID must raise ValueError
    bad_cfg = args_shared.to_dict()
    bad_cfg["use_instrument_tokens"] = False
    bad_cfg["token_offset"] = 0
    with pytest.raises(ValueError, match="token_offset"):
        ChunkDepthTransformer(MORTM5Args(bad_cfg), progress=_CPUProgress())


def test_eval_rollout_strategies_and_checkpoint_upgrade():
    import sys
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import colab_gpu_worker as worker
    from mortm.eval.mortm5_pianoroll import ChunkRolloutStrategy, RolloutStrategyFactory
    from mortm.eval.symic_main.domain import ModelCandidateSpec, TestSegmentItem
    from mortm.eval.symic_main.strategies import SyMIcChunkStrategy, create_default_strategy_registry
    from mortm.train.train import _upgrade_pth_to_checkpoint_path

    args = _make_tiny_chunk_args()
    model = build_mortm5_ablation_model(args, progress=_CPUProgress())
    strat = RolloutStrategyFactory.create(model)
    assert isinstance(strat, ChunkRolloutStrategy)

    C = 4
    raw_rvq = torch.randint(0, args.codebook_size, (C, args.vq_layers, args.vq_groups)) + (
        torch.arange(args.vq_groups).view(1, 1, args.vq_groups) * args.codebook_size + RVQ_TOKEN_OFFSET
    )
    step_pred, chunk_pred = strat.predict_window(
        raw_rvq.view(C, -1),
        slot_codes=[SLOT_CODE_DRUMS, 0, 24, 48],
        vq_token_offset=RVQ_TOKEN_OFFSET,
        eval_rel_start=1,
    )
    assert step_pred.shape == (3, args.vq_layers, args.vq_groups)
    assert chunk_pred.shape == (3, args.vq_layers, args.vq_groups)

    # Verify U_tok == 1 (vq_layers=1, vq_groups=1) does not collapse dimension in ChunkRolloutStrategy
    args_u1 = _make_tiny_chunk_args(vq_layers=1, vq_groups=1, encoder_layer=1)
    model_u1 = build_mortm5_ablation_model(args_u1, progress=_CPUProgress())
    strat_u1 = RolloutStrategyFactory.create(model_u1)
    raw_u1 = torch.randint(0, args_u1.codebook_size, (3, 1)) + RVQ_TOKEN_OFFSET
    s_u1, c_u1 = strat_u1.predict_window(raw_u1, slot_codes=[SLOT_CODE_DRUMS, 0, 24, 48], eval_rel_start=2)
    assert s_u1.shape == (1, 1, 1) and c_u1.shape == (1, 1, 1)

    reg = create_default_strategy_registry()
    assert "chunk" in reg._builders

    from mortm.eval.symic_main.domain import SamplingSpec

    class _DummyVQ:
        token_offset = RVQ_TOKEN_OFFSET

        def __init__(self, fail_decode: bool = False):
            self.fail_decode = fail_decode

        def decode_tokens(self, tokens_3d):
            if self.fail_decode:
                raise RuntimeError("Simulated VQ decode failure")
            return torch.zeros((tokens_3d.size(0), 8, 128, 24), dtype=torch.float32)

    dummy_spec = ModelCandidateSpec(
        key="symic_chunk_600m",
        display_name="SyMIc-Chunk 600M",
        paradigm="chunk",
        config_path="configs/models/mortm5/symic_main/symic_chunk_600m.json",
        checkpoint_path="dummy.pth",
    )
    symic_strat = SyMIcChunkStrategy(
        spec=dummy_spec, model=model, vq_model=_DummyVQ(fail_decode=False), device=torch.device("cpu")
    )
    dummy_seg = TestSegmentItem(
        item_id="seg_0",
        song_index=0,
        midi_path="dummy.mid",
        chunk_start=0,
        chunk_end=128,
        slot_codes=(SLOT_CODE_DRUMS, 0, 24, 48),
        canonical_notes=np.zeros((0, 6), dtype=np.int32),
    )
    total_steps, traj = symic_strat.count_16bar_ar_steps_and_bar_checkpoints(dummy_seg)
    assert total_steps == 134
    assert [b for b, _ in traj] == [4, 8, 12, 16]

    # Verify prompt_chunks == 0, new_chunks <= 0 ValueError, and KV-cache reset on exception
    probs_0, telem_0 = symic_strat._run_rvq_rollout(
        prompt_notes_5col=np.zeros((0, 5), dtype=np.int32),
        slot_codes=(SLOT_CODE_DRUMS, 0, 24, 48),
        prompt_chunks=0,
        total_chunks=4,
        sampling=SamplingSpec(),
    )
    assert probs_0.shape == (4, 8, 128, 24)
    assert telem_0.generated_steps == 4
    assert not model._has_active_kv_cache()

    with pytest.raises(ValueError, match="must exceed prompt_chunks"):
        symic_strat._run_rvq_rollout(
            prompt_notes_5col=np.zeros((0, 5), dtype=np.int32),
            slot_codes=(SLOT_CODE_DRUMS, 0, 24, 48),
            prompt_chunks=4,
            total_chunks=4,
            sampling=SamplingSpec(),
        )

    symic_fail = SyMIcChunkStrategy(
        spec=dummy_spec, model=model, vq_model=_DummyVQ(fail_decode=True), device=torch.device("cpu")
    )
    with pytest.raises(RuntimeError, match="Simulated VQ decode failure"):
        symic_fail._run_rvq_rollout(
            prompt_notes_5col=np.zeros((0, 5), dtype=np.int32),
            slot_codes=(SLOT_CODE_DRUMS, 0, 24, 48),
            prompt_chunks=0,
            total_chunks=2,
            sampling=SamplingSpec(),
        )
    assert not model._has_active_kv_cache()

    # Verify _latest.pth -> .checkpoint.pt upgrade in both train.py and colab_gpu_worker.py
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_file = os.path.join(tmpdir, "MORTM5.symic_chunk_600m.checkpoint.pt")
        latest_pth = os.path.join(tmpdir, "MORTM5.symic_chunk_600m_latest.pth")
        with open(ckpt_file, "wb") as f:
            f.write(b"ckpt")
        with open(latest_pth, "wb") as f:
            f.write(b"pth")

        assert _upgrade_pth_to_checkpoint_path(latest_pth) == ckpt_file
        assert worker._resolve_resume_checkpoint_path(latest_pth, "symic_chunk_600m") == ckpt_file


def _ddp_worker_entry(rank: int, world_size: int, port: int, tok_dir: str, save_dir: str, max_steps: int) -> None:
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        args = _make_tiny_chunk_args()
        train_cfg = {
            "optimizer": "muon",
            "lr_param": 1e-3,
            "weight_decay": 0.1,
            "big_batch_size": 8,
            "batch_size": 2,
            "accumulation_steps": 1,
            "num_epochs": 1,
            "max_steps": max_steps,
            "is_save_training_progress": False,
            "val_total_tokens": 10_000_000,
            "shuffle": False,
            "scheduler": {
                "type": "wsd",
                "warmup_ratio": 0.1,
                "stable_ratio": 0.8,
                "min_lr_ratio": 0.1,
                "auto_total_steps": True,
            },
        }
        train_mortm5(
            model_config=args.to_dict(),
            train_config=train_cfg,
            token_directory=tok_dir,
            save_directory=save_dir,
            version=f"ddp_ms{max_steps}",
            progress=_CPUProgress(),
            project_name=None,
            resume=False,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_ddp_2rank_gloo_no_deadlock_on_max_steps_and_epoch_end():
    import socket
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmpdir:
        tok_dir = os.path.join(tmpdir, "tokens")
        save_dir = os.path.join(tmpdir, "save")
        os.makedirs(tok_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)
        _write_synthetic_m4_split(tok_dir, "train", num_songs=8, chunks_per_song=18, codebook_size=64)
        _write_synthetic_m4_split(tok_dir, "val", num_songs=2, chunks_per_song=18, codebook_size=64)

        for max_steps in (1, 0):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            ctx = mp.get_context("spawn")
            procs = [
                ctx.Process(target=_ddp_worker_entry, args=(r, 2, port, tok_dir, save_dir, max_steps))
                for r in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=45)
                if p.is_alive():
                    p.terminate()
                    pytest.fail(f"2-rank DDP deadlocked when max_steps={max_steps}")
                assert p.exitcode == 0, f"DDP worker exited with code {p.exitcode} (max_steps={max_steps})"


def test_chunk_depth_half_bottleneck_configs_and_exact_param_counts():
    from mortm import DepthBottleneckSpec, SYMIC_MAIN_MODEL_CONFIGS, resolve_ablation_subdir

    class _MetaProgress:
        def get_device(self):
            return torch.device("meta")

    # 1. Verify legacy Chunk 600M (1/4 bottleneck) exact backward compatibility
    args_legacy = MORTM5Args("configs/models/mortm5/symic_main/symic_chunk_600m.json")
    assert args_legacy.depth_dim_divisor == 4
    assert args_legacy.depth_ffn_divisor is None
    assert "depth_dim_divisor" not in args_legacy.to_dict()
    assert "depth_ffn_divisor" not in args_legacy.to_dict()
    m_legacy = build_mortm5_ablation_model(args_legacy, progress=_MetaProgress())
    assert sum(p.numel() for p in m_legacy.parameters()) == 690_104_421
    assert sum(p.numel() for p in m_legacy.Wout.depth_decoder.parameters()) == 8_858_112

    # 2. Verify Chunk 600M D2 (Depth 1/2, FFN ratio preserved) JSON == preset & exact params
    cfg_600m_d2 = SYMIC_MAIN_MODEL_CONFIGS["symic_chunk_600m_d2"]
    args_600m_d2_json = MORTM5Args(cfg_600m_d2)
    args_600m_d2_preset = MORTM5Args("symic_chunk_600m_d2")
    assert args_600m_d2_json.to_dict() == args_600m_d2_preset.to_dict()
    assert args_600m_d2_json.depth_bottleneck == DepthBottleneckSpec(dim_divisor=2, ffn_divisor=2)
    assert resolve_ablation_subdir(args_600m_d2_json.name, cfg_600m_d2) == "symic_chunk_600m_d2"

    m_600m_d2 = build_mortm5_ablation_model(args_600m_d2_json, progress=_MetaProgress())
    q0_600 = m_600m_d2.Wout.depth_decoder.layers[0]
    assert q0_600.d_model == 768
    assert q0_600.n_head == 12
    assert q0_600.ffn.w1.weight.shape == (2048, 768)
    assert sum(p.numel() for p in m_600m_d2.decoder.parameters()) == 622_923_264
    assert sum(p.numel() for p in m_600m_d2.Wout.depth_decoder.parameters()) == 37_764_096
    assert sum(p.numel() for p in m_600m_d2.parameters()) == 719_010_405

    # 3. Verify Chunk 1.4B (Depth 1/2, FFN ratio preserved) JSON == preset/aliases & exact params
    cfg_1_4b = SYMIC_MAIN_MODEL_CONFIGS["symic_chunk_1.4b"]
    args_1_4b_json = MORTM5Args(cfg_1_4b)
    args_1_4b_preset = MORTM5Args("symic_chunk_1.4b")
    args_1_4b_alias = MORTM5Args("symic_chunk_1_4b")
    assert args_1_4b_json.to_dict() == args_1_4b_preset.to_dict() == args_1_4b_alias.to_dict()
    assert resolve_ablation_subdir(args_1_4b_json.name, cfg_1_4b) == "symic_chunk_1_4b"
    assert resolve_ablation_subdir("", "symic_chunk_1.4b") == "symic_chunk_1_4b"

    m_1_4b = build_mortm5_ablation_model(args_1_4b_json, progress=_MetaProgress())
    assert m_1_4b.sub_dim == 128
    q0_1_4b = m_1_4b.Wout.depth_decoder.layers[0]
    assert q0_1_4b.d_model == 1024
    assert q0_1_4b.n_head == 16
    assert q0_1_4b.ffn.w1.weight.shape == (2816, 1024)
    assert sum(p.numel() for p in m_1_4b.embedding.parameters()) == 4_211_328
    assert sum(p.numel() for p in m_1_4b.chunk_proj.parameters()) == 4_194_304
    assert sum(p.numel() for p in m_1_4b.decoder.parameters()) == 1_438_763_008
    assert sum(p.numel() for p in m_1_4b.Wout.depth_decoder.parameters()) == 68_177_920
    assert sum(p.numel() for p in m_1_4b.Wout.parameters()) == 139_556_997
    assert sum(p.numel() for p in m_1_4b.parameters()) == 1_586_725_637


def test_depth_bottleneck_spec_validation_and_runtime_causality():
    from types import SimpleNamespace
    from mortm import DepthBottleneckSpec, QMORTMDecoderLayer, build_muon_optimizer

    # Invalid divisors must fail fast
    for bad in (0, -2, True, False, 1.5, "2"):
        with pytest.raises(ValueError):
            DepthBottleneckSpec(dim_divisor=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            DepthBottleneckSpec(dim_divisor=2, ffn_divisor=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            MORTM5Args({"d_model": 128, "num_heads": 4, "depth_dim_divisor": bad})

    # Non-divisible q_d_model % q_num_heads or odd RoPE head_dim must fail fast
    spec_half = DepthBottleneckSpec(dim_divisor=2, ffn_divisor=2)
    with pytest.raises(ValueError, match="divisible"):
        spec_half.resolve_dims(d_model=64, dim_feedforward=128, num_heads=12, use_rope=True)
    with pytest.raises(ValueError, match="even depth head_dim"):
        spec_half.resolve_dims(d_model=60, dim_feedforward=120, num_heads=4, use_rope=True)

    # Post-init mutation & to_dict round-trip
    args = _make_tiny_chunk_args(depth_dim_divisor=2, depth_ffn_divisor=2)
    assert args.to_dict()["depth_dim_divisor"] == 2
    assert args.to_dict()["depth_ffn_divisor"] == 2
    args.depth_ffn_divisor = None
    assert "depth_ffn_divisor" not in args.to_dict()
    args.depth_ffn_divisor = 2

    # CPU runtime forward + backward + Muon step + parallel/sequential rollout parity under 1/2 bottleneck
    torch.manual_seed(2026)
    model = build_mortm5_ablation_model(args, progress=_CPUProgress())
    for m in model.Wout.depth_decoder.layers:
        torch.nn.init.normal_(m.q_up.weight, std=0.05)

    opt = build_muon_optimizer(model, lr=1e-3, verbose=False)
    tokens = torch.randint(133, 133 + 64, (2, 4 * 16), dtype=torch.long)
    inp = tokens[:, :-16]
    tgt = tokens[:, 16:]
    logits = model(inp, targets=tgt)
    local_tgt = model.format_training_targets(tgt)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), local_tgt)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        h_dummy = torch.randn(2, args.d_model)
        tgt_3d = tgt.view(2, 3, 16)
        step_embs = model._extract_shifted_chunk_embeddings(tgt_3d[:, 1, :])
        par_logits = model.Wout(h_dummy, step_embs=step_embs.unsqueeze(1)).squeeze(1)
        for p_idx in range(16):
            seq_p = model.Wout(h_dummy, step_embs=step_embs, target_pos=p_idx)
            assert torch.allclose(par_logits[:, p_idx, :], seq_p, atol=1e-4, rtol=1e-3)

    # Duck-typed namespace fallback in QMORTMDecoderLayer
    ns = SimpleNamespace(
        d_model=64,
        dim_feedforward=192,
        num_heads=4,
        dropout=0.0,
        position_length=32,
        use_rope=True,
        use_silu=True,
        use_bias=False,
        use_moe_decoder=False,
        use_cross_attention=False,
        normalize_type="rmsnorm",
        use_attn_lora=False,
        use_ffn_lora=False,
        depth_dim_divisor=2,
        depth_ffn_divisor=2,
    )
    qlayer = QMORTMDecoderLayer(ns, layer_id=0, progress=_CPUProgress())
    assert qlayer.d_model == 32
    assert qlayer.ffn.w1.weight.shape == (96, 32)


def test_symic_chunk_m6_configs_and_e2e_training():
    from mortm.models.modules.config import resolve_ablation_subdir
    from mortm.train.config import TrainArgs
    from run_mortm5_train import resolve_token_dir

    cfg_320m = "configs/models/mortm5/symic_main/symic_chunk_m6_320m.json"
    cfg_600m = "configs/models/mortm5/symic_main/symic_chunk_m6_600m.json"
    train_cfg_320m = "configs/train/mortm5/symic_m6_320m_3ep.json"
    train_cfg_600m = "configs/train/mortm5/symic_m6_600m_1ep.json"

    for cfg_path, preset_key, expected_name in (
        (cfg_320m, "symic_chunk_m6_320m", "MORTM5_SyMIc_Chunk_M6_320M"),
        (cfg_600m, "symic_chunk_m6_600m", "MORTM5_SyMIc_Chunk_M6_600M"),
    ):
        args_json = MORTM5Args(cfg_path)
        args_preset = MORTM5Args(preset_key)
        assert args_json.to_dict() == args_preset.to_dict()
        assert args_json.name == expected_name
        assert args_json.tokenizer_key == "m6_g1l8"
        assert args_json.model_mode == "chunk"
        assert args_json.vq_groups == 1
        assert args_json.vq_layers == 8
        assert args_json.encoder_layer == 8
        assert args_json.codebook_size == 4096
        assert args_json.step_unit_width == 8
        assert args_json.depth_layers == 4
        assert args_json.depth_dim_divisor == 1
        assert args_json.depth_ffn_divisor == 1
        assert args_json.depth_input_mode == "cumsum"
        assert args_json.coarse_temp_layers == 2
        assert resolve_ablation_subdir(model_name=args_json.name, ablation_id=cfg_path) == preset_key
        assert resolve_ablation_subdir("", preset_key) == preset_key
        assert resolve_token_dir(cfg_path, None) == os.path.join("out/mortm5_tokens", "m6_g1l8")

    t_320 = TrainArgs(train_cfg_320m)
    assert t_320.num_epochs == 3
    assert t_320.batch_size == 64
    assert t_320.accumulation_steps == 4
    assert t_320.scheduler["type"] == "wsd"
    assert t_320.scheduler["warmup_steps"] == 730
    assert t_320.scheduler["total_steps"] == 43830
    assert len(t_320.rvq_layer_loss_weights) == 8

    t_600 = TrainArgs(train_cfg_600m)
    assert t_600.num_epochs == 1
    assert t_600.scheduler["total_steps"] == 14610
    assert len(t_600.rvq_layer_loss_weights) == 8

    with tempfile.TemporaryDirectory() as tmpdir:
        tok_dir = os.path.join(tmpdir, "m6_g1l8")
        save_dir = os.path.join(tmpdir, "ckpt")
        os.makedirs(tok_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)

        _write_synthetic_m4_split(tok_dir, "train", num_songs=4, chunks_per_song=12, vq_groups=1, vq_layers=8, codebook_size=64)
        _write_synthetic_m4_split(tok_dir, "val", num_songs=2, chunks_per_song=12, vq_groups=1, vq_layers=8, codebook_size=64)

        tiny_args = _make_tiny_chunk_args(
            name="MORTM5_Tiny_Chunk_M6_G1L8",
            tokenizer_key="m6_g1l8",
            vq_groups=1,
            vq_layers=8,
            encoder_layer=8,
            depth_dim_divisor=1,
            depth_ffn_divisor=1,
            depth_input_mode="cumsum",
            coarse_temp_layers=2,
            position_length=22,
        )
        tiny_model_cfg = os.path.join(tmpdir, "model.json")
        with open(tiny_model_cfg, "w") as f:
            json.dump(tiny_args.to_dict(), f)

        tiny_train_cfg = os.path.join(tmpdir, "train.json")
        with open(tiny_train_cfg, "w") as f:
            json.dump(
                {
                    "optimizer": "muon",
                    "lr_param": 1e-3,
                    "weight_decay": 0.1,
                    "big_batch_size": 4,
                    "batch_size": 2,
                    "accumulation_steps": 2,
                    "num_epochs": 2,
                    "is_save_training_progress": True,
                    "val_total_tokens": 10000,
                    "shuffle": False,
                    "checkpoint_percents": [50, 100],
                    "rvq_layer_loss_weights": [2.0, 1.6, 1.3, 1.1, 0.9, 0.75, 0.65, 0.55],
                    "scheduler": {
                        "type": "wsd",
                        "warmup_steps": 1,
                        "stable_ratio": 0.5,
                        "min_lr_ratio": 0.1,
                        "total_steps": 4,
                        "auto_total_steps": True,
                    },
                },
                f,
            )

        train_mortm5(
            model_config=tiny_model_cfg,
            train_config=tiny_train_cfg,
            token_directory=tok_dir,
            save_directory=save_dir,
            version="test_m6_g1l8_2ep",
            progress=_CPUProgress(),
            project_name="",
            resume=False,
        )

        # Verify checkpoint was saved
        sub_dir = os.path.join(save_dir, resolve_ablation_subdir(model_name=tiny_args.name, ablation_id=tiny_model_cfg))
        saved_pths = [fn for fn in os.listdir(sub_dir) if fn.endswith(".pth")]
        assert len(saved_pths) >= 1, f"Expected saved .pth in {sub_dir}, got {os.listdir(sub_dir)}"

        # Load checkpoint, verify 8-layer loss stats (L0..L7) and generate()
        model = build_mortm5_ablation_model(tiny_args, progress=_CPUProgress())
        sd = torch.load(os.path.join(sub_dir, sorted(saved_pths)[-1]), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        model.load_state_dict(sd, strict=True)
        model.eval()

        ds = MORTM5MemmapDataset.from_split_dir(tok_dir, "val", tiny_args)
        sample = ds[0].unsqueeze(0)
        inp = sample[:, :-8]
        tgt = sample[:, 8:]
        with torch.no_grad():
            logits = model(inp, targets=tgt)
            local_tgt = model.format_training_targets(tgt)
            l_stats = model.compute_rvq_layer_loss_stats(
                logits.reshape(-1, logits.size(-1)), local_tgt
            )
            assert l_stats is not None
            loss_sums, tok_counts = l_stats
            assert loss_sums.shape == (8,)
            assert tok_counts.shape == (8,)
            assert bool((tok_counts > 0).all().item())

            gen_out = model.generate(
                num_chunks=2,
                slot_codes=ds.get_window_slot_codes(0),
                batch_size=1,
                temperature=1.0,
                return_flat=False,
            )
            # 5 prefix + 2 chunks + 1 EOS = 8 steps, 8 tokens/step
            assert gen_out.shape == (1, 8, 8)


def test_depth_grad_checkpoint_tokens_resolution():
    from mortm.models.modules.layers import DecodeChunkDepthHead

    args_600m = MORTM5Args("configs/models/mortm5/symic_main/symic_chunk_m6_600m.json")
    # <= 24GB GPU keeps default 16384 checkpoint threshold
    assert (
        DecodeChunkDepthHead._resolve_depth_grad_checkpoint_tokens(
            args_600m, q_d_model=1536, depth_layers=4, total_vram_bytes=24 * (1024 ** 3)
        )
        == 16384
    )
    # >= 38GB GPU scales threshold by activation-memory parity factor ((1536*22)//(1536*4)=5 -> 81920)
    assert (
        DecodeChunkDepthHead._resolve_depth_grad_checkpoint_tokens(
            args_600m, q_d_model=1536, depth_layers=4, total_vram_bytes=40 * (1024 ** 3)
        )
        == 81920
    )
    # Explicit grad_checkpoint_tokens overrides auto-scaling
    args_custom = MORTM5Args("configs/models/mortm5/symic_main/symic_chunk_m6_600m.json")
    args_custom.grad_checkpoint_tokens = 8192
    assert (
        DecodeChunkDepthHead._resolve_depth_grad_checkpoint_tokens(
            args_custom, q_d_model=1536, depth_layers=4, total_vram_bytes=80 * (1024 ** 3)
        )
        == 8192
    )
    # Explicit depth_grad_checkpoint_tokens always wins
    args_explicit = MORTM5Args("configs/models/mortm5/symic_main/symic_chunk_m6_600m.json")
    args_explicit.depth_grad_checkpoint_tokens = 0
    assert (
        DecodeChunkDepthHead._resolve_depth_grad_checkpoint_tokens(
            args_explicit, q_d_model=1536, depth_layers=4, total_vram_bytes=16 * (1024 ** 3)
        )
        == 0
    )


def test_depth_forward_step_cached_parity_and_greedy_generate():
    torch.manual_seed(2027)
    args = _make_tiny_chunk_args(
        name="MORTM5_Tiny_Chunk_M6_KVCache",
        tokenizer_key="m6_g1l8",
        vq_groups=1,
        vq_layers=8,
        encoder_layer=8,
        depth_dim_divisor=1,
        depth_ffn_divisor=1,
        depth_input_mode="cumsum",
        coarse_temp_layers=2,
        position_length=22,
    )
    model = build_mortm5_ablation_model(args, progress=_CPUProgress()).eval()
    for layer in model.Wout.depth_decoder.layers:
        torch.nn.init.normal_(layer.q_up.weight, std=0.05)

    # Compact Depth KV-cache position_length check
    assert model.Wout.depth_decoder.layers[0].self_attention.args.position_length == 16

    with torch.no_grad():
        B = 2
        h = torch.randn(B, args.d_model)
        tgt_chunk = torch.randint(133, 133 + 64, (B, 8), dtype=torch.long)
        step_embs = model._extract_shifted_chunk_embeddings(tgt_chunk)  # [B, 7, sub_dim]

        # Full logits parity: forward_step_cached vs forward(target_pos=p_i)
        cached_logits = []
        for p_i in range(8):
            prev_e = None if p_i == 0 else step_embs[:, p_i - 1, :]
            out_full = model.Wout.forward_step_cached(h, p_idx=p_i, prev_sub_emb=prev_e, rvq_only=False)
            ref_full = model.Wout(h, step_embs=step_embs, target_pos=p_i)
            assert torch.allclose(out_full, ref_full, atol=1e-4, rtol=1e-3), f"Mismatch at p_i={p_i}"
            cached_logits.append(out_full)

        # Verify KV buffer reuse in-place when resetting at p_idx=0
        kv_ptr_before = model.Wout.depth_decoder.layers[0].self_attention.kv_cache[0].data_ptr()
        for p_i in range(8):
            prev_e = None if p_i == 0 else step_embs[:, p_i - 1, :]
            out_rvq = model.Wout.forward_step_cached(h, p_idx=p_i, prev_sub_emb=prev_e, rvq_only=True)
            assert out_rvq.shape == (B, args.codebook_size)
            assert torch.allclose(out_rvq, cached_logits[p_i][..., model.token_offset :], atol=1e-4, rtol=1e-3)
        kv_ptr_after = model.Wout.depth_decoder.layers[0].self_attention.kv_cache[0].data_ptr()
        assert kv_ptr_after == kv_ptr_before

        # Clear buffers
        model.Wout.reset_depth_kv_cache(clear_buffers=True)
        assert model.Wout.depth_decoder.layers[0].self_attention.kv_cache is None

        # Greedy generate() exact parity vs uncached Depth target_pos reference
        prompt = model.build_prefix_tokens(slot_codes=[SLOT_CODE_DRUMS, 0, 24, SLOT_CODE_EMPTY], batch_size=1)
        gen_fast = model.generate(num_chunks=2, prompt=prompt, temperature=0.0, append_eos=False)

        # Build uncached reference for those same 2 chunks
        model.reset_kv_cache()
        h_ref = model._forward_backbone_last_hidden(prompt, is_prefill=True)
        ref_seq = [prompt]
        for _ in range(2):
            cur_embs = torch.zeros((1, 7, model.sub_dim), dtype=model.embedding.weight.dtype)
            toks = []
            for p_i in range(8):
                logits_p = model.Wout(h_ref, step_embs=cur_embs, target_pos=p_i).float()
                rvq_p = logits_p[:, model.token_offset :]
                local_k = rvq_p.argmax(dim=-1)
                toks.append(local_k + model.token_offset)
                if p_i < 7:
                    cur_embs[:, p_i, :] = model.embedding(model.token_offset + model.slot_offsets[p_i] + local_k)
            next_g = model.local_to_global_ids(torch.stack(toks, dim=-1)).unsqueeze(1)
            ref_seq.append(next_g)
            h_ref = model._forward_backbone_last_hidden(next_g, is_prefill=False)
        gen_ref = torch.cat(ref_seq, dim=1)
        model.reset_kv_cache()
        assert torch.equal(gen_fast, gen_ref)






