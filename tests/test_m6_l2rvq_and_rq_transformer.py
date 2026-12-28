import json
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mortm.models.modules.config import (
    INST_RVQ_TOKEN_OFFSET,
    MORTM5Args,
    MidiVisionVQSpec,
    PAD_TOKEN_ID,
    SLOT_CODE_DRUMS,
    SLOT_CODE_EMPTY,
)
from mortm.models.modules.vq import (
    EuclideanResidualVQ,
    OnsetVelocityQuantizer,
)
from mortm.models.mortm5 import (
    ChunkDepthTransformer,
    MidiVision,
    build_mortm5_ablation_model,
)
from mortm.train.config import RvqLayerLossWeightPolicy, TrainArgs
from mortm.train.train import LayerWeightedCrossEntropyLoss


class _CPUProgress:
    def get_device(self) -> torch.device:
        return torch.device("cpu")

    def step_optimizer(self, optimizer, model, accumulation_steps):
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def test_onset_velocity_quantizer_invariants():
    # num_bins == 0 is strict no-op
    x = torch.zeros(2, 8, 128, 24)
    x[:, 0::2, 60, 0] = 0.731
    x[:, 1::2, 60, :4] = 1.0
    assert torch.equal(OnsetVelocityQuantizer(0).apply(x), x)

    with pytest.raises(ValueError):
        OnsetVelocityQuantizer(1)
    with pytest.raises(ValueError):
        OnsetVelocityQuantizer(-4)
    with pytest.raises(ValueError):
        OnsetVelocityQuantizer(True)

    q16 = OnsetVelocityQuantizer(16)
    vals = torch.linspace(0.501, 1.0, 200)
    roll = torch.zeros(200, 8, 4, 4)
    roll[:, 0, 0, 0] = vals
    roll[:, 1, 0, 0] = 1.0
    out = q16.apply(roll)
    # Sustain channels untouched
    assert torch.equal(out[:, 1::2], roll[:, 1::2])
    # Zero cells remain zero
    assert torch.count_nonzero(out[:, 2::2]) == 0
    # Active onsets fall into 16 unbiased bin-center levels in [0.5 + 0.25/16, 1.0 - 0.25/16]
    uniq = torch.unique(out[:, 0, 0, 0])
    assert uniq.numel() == 16
    assert torch.isclose(uniq.min(), torch.tensor(0.5 + 0.5 * (0.5 / 16.0)), atol=1e-6)
    assert torch.isclose(uniq.max(), torch.tensor(0.5 + 0.5 * (15.5 / 16.0)), atol=1e-6)
    # Idempotency
    assert torch.equal(q16.apply(out), out)
    # Tiny jitter (+1/254) inside same bin maps to identical quantized value
    roll_same = torch.zeros(1, 8, 4, 4)
    roll_same[0, 0, 0, 0] = 0.5 + 0.5 * (0.20)
    roll_jit = roll_same.clone()
    roll_jit[0, 0, 0, 0] += 1.0 / 254.0
    assert torch.equal(q16.apply(roll_same), q16.apply(roll_jit))


def test_m6_config_and_euclidean_rvq_monotonic_contraction_and_unit_ste():
    cfg_path = "configs/models/mortm5/m6_l2rvq_g1l8_d32_k4096.json"
    args = MORTM5Args(cfg_path)
    assert args.vq_type == "l2_rvq"
    assert args.vq_groups == 1
    assert args.encoder_layer == 8
    assert args.encoder_wout == 32
    assert args.codebook_dim == 32
    assert args.codebook_size == 4096
    assert args.onset_velocity_bins == 16
    assert args.quantizer_dropout == 0.5
    assert args.extra_bottle_blocks == 2
    assert isinstance(args.vq_spec, MidiVisionVQSpec)

    # Validation errors on bad l2_rvq specs
    with pytest.raises(ValueError):
        MidiVisionVQSpec(vq_type="l2_rvq", encoder_wout=32, vq_groups=4, num_quantizers=8, codebook_dim=32, codebook_size=4096)
    with pytest.raises(ValueError):
        MidiVisionVQSpec(vq_type="l2_rvq", encoder_wout=32, vq_groups=1, num_quantizers=8, codebook_dim=16, codebook_size=4096)

    torch.manual_seed(7)
    rvq = EuclideanResidualVQ(
        dim=32,
        num_quantizers=8,
        codebook_size=64,
        quantizer_dropout=0.0,
        kmeans_iters=10,
    ).train()
    z_init = torch.randn(256, 32)
    rvq.force_init_kmeans_from_latents(z_init)
    z = torch.randn(128, 32, requires_grad=True)
    x_q, idx, commit = rvq(z)
    assert x_q.shape == z.shape
    assert idx.shape == (1, 128, 8)
    assert torch.isfinite(commit)

    # Verify monotonic residual contraction across all 8 Euclidean stages
    norms = rvq.compute_residual_norms(z)
    assert len(norms) == 9
    for i in range(8):
        assert norms[i + 1] < norms[i], f"Non-contracting at stage {i}: {norms}"

    # Verify exact unit STE gradient (NOT scaled by L=8!)
    upstream = torch.randn_like(x_q)
    x_q.backward(upstream)
    assert torch.allclose(z.grad, upstream, atol=1e-6)

    # Progressive decode with num_active_layers
    rvq.eval()
    for k in (1, 4, 8):
        dec_k = rvq.decode_from_indices(idx, num_active_layers=k)
        assert dec_k.shape == (128, 32)
        assert torch.isfinite(dec_k).all()

    # Quantizer dropout smoke test
    rvq_drop = EuclideanResidualVQ(dim=16, num_quantizers=8, codebook_size=32, quantizer_dropout=0.5).train()
    zq_d, idx_d, c_d = rvq_drop(torch.randn(64, 16))
    assert zq_d.shape == (64, 16) and idx_d.shape == (1, 64, 8) and torch.isfinite(c_d)


def test_euclidean_rvq_reservoir_init_when_batch_smaller_than_codebook():
    torch.manual_seed(123)
    rvq = EuclideanResidualVQ(
        dim=32,
        num_quantizers=8,
        codebook_size=256,
        quantizer_dropout=0.0,
        kmeans_iters=10,
        decay=0.999,
        threshold_ema_dead_code=0.05,
    ).train()

    # batch_size=64 < codebook_size=256; 2*K=512 = 8 batches/stage -> all 8 initialized by step 64
    with torch.no_grad():
        for step in range(64):
            z = F.layer_norm(torch.randn(64, 32), (32,))
            _ = rvq(z)
            if step == 0:
                # Stage 0 must NOT initialize prematurely on a single undersized batch
                assert not bool(rvq.layers[0].initted.item())
                assert not bool(rvq.layers[1].initted.item())

        for l_idx, layer in enumerate(rvq.layers):
            assert bool(layer.initted.item()), f"Layer {l_idx} did not initialize by step 64"
            zero_cnt = int((layer.embed.norm(dim=-1) < 1e-6).sum().item())
            assert zero_cnt == 0, f"Layer {l_idx} has {zero_cnt} zero-norm codes"

        rvq.eval()
        z_val = F.layer_norm(torch.randn(256, 32), (32,))
        _, idx_val, _ = rvq(z_val)
        for l_idx in range(8):
            uniq = int(torch.unique(idx_val[0, :, l_idx]).numel())
            assert uniq > 40, f"Layer {l_idx} low unseen usage: {uniq}/256"
        norms = rvq.compute_residual_norms(z_val)
        for i in range(8):
            assert norms[i + 1] < norms[i], f"Val residual did not contract at stage {i}: {norms}"


def test_midivision_m6_encode_decode_roundtrip_and_velocity_preprocess():
    torch.manual_seed(11)
    tiny_vq_args = MORTM5Args(
        {
            "name": "Tiny_M6_VQ",
            "roll_w": 24,
            "roll_h": 128,
            "track_size": 4,
            "first_channel": 16,
            "max_channel": 32,
            "bottle_channel": 16,
            "extra_bottle_blocks": 1,
            "encoder_wout": 32,
            "vq_type": "l2_rvq",
            "vq_groups": 1,
            "encoder_layer": 8,
            "codebook_dim": 32,
            "codebook_size": 32,
            "quantizer_dropout": 0.5,
            "onset_velocity_bins": 16,
        }
    )
    vq = MidiVision(tiny_vq_args, sync_codebook=False)
    vq.train()
    x = torch.zeros(4, 8, 128, 24)
    x[:, 0, 36, 0] = 0.72
    x[:, 1, 36, :4] = 1.0
    with torch.no_grad():
        vq.rvq.force_init_kmeans_from_latents(torch.randn(64, 32))
    recon, toks, commit = vq(x)
    assert recon.shape == x.shape
    assert toks.shape == (4, 8)
    assert torch.isfinite(commit)

    vq.eval()
    enc = vq.encode_tokens(x, include_offset=True)
    assert enc.shape == (4, 8)
    # Check jitter invariance inside same 16-level bin
    x_jit = x.clone()
    x_jit[:, 0, 36, 0] += 1.0 / 254.0
    enc_jit = vq.encode_tokens(x_jit, include_offset=True)
    assert torch.equal(enc, enc_jit)
    dec = vq.decode_tokens(enc, num_active_layers=4)
    assert dec.shape == x.shape


def test_chunk_depth_cumsum_parity_and_coarse_temp_layers():
    torch.manual_seed(99)
    args = MORTM5Args(
        {
            "name": "Tiny_RQ_Cumsum",
            "tokenizer_key": "m6_g1l8",
            "model_mode": "chunk",
            "separate_rvq_layers": True,
            "use_instrument_tokens": True,
            "token_offset": INST_RVQ_TOKEN_OFFSET,
            "vq_groups": 1,
            "vq_layers": 8,
            "encoder_layer": 8,
            "encoder_wout": 32,
            "codebook_size": 64,
            "d_model": 64,
            "d_layer": 2,
            "num_heads": 4,
            "dim_feedforward": 128,
            "dropout": 0.0,
            "position_length": 24,
            "depth_layers": 2,
            "depth_dim_divisor": 1,
            "depth_ffn_divisor": 1,
            "depth_input_mode": "cumsum",
            "coarse_temp_layers": 2,
            "norm_type": "rmsnorm",
            "use_rope": True,
            "use_silu": True,
            "use_bias": False,
            "use_moe_decoder": False,
        }
    )
    model = build_mortm5_ablation_model(args, progress=_CPUProgress()).eval()
    assert isinstance(model, ChunkDepthTransformer)
    assert model.Wout.depth_input_mode == "cumsum"
    assert model.Wout.depth_decoder.layers[0].d_model == 64  # full width (divisor=1)
    assert model.coarse_temp_layers == 2

    for layer in model.Wout.depth_decoder.layers:
        torch.nn.init.normal_(layer.q_up.weight, std=0.05)

    with torch.no_grad():
        B, S = 2, 3
        h = torch.randn(B, S, 64)
        tgt = torch.randint(133, 133 + 64, (B, S, 8))
        step_embs = model._extract_shifted_chunk_embeddings(tgt)

        par_logits = model.Wout(h, step_embs=step_embs)
        for p_i in range(8):
            pos_logits = model.Wout(h, step_embs=step_embs, target_pos=p_i)
            assert torch.allclose(pos_logits, par_logits[:, :, p_i, :], atol=1e-4, rtol=1e-3)

        # Cached step-by-step cumsum parity against parallel path
        h0 = h[:, 0, :]
        e0 = step_embs[:, 0, :, :]
        for p_i in range(8):
            prev_e = None if p_i == 0 else e0[:, p_i - 1, :]
            cached_p = model.Wout.forward_step_cached(h0, p_idx=p_i, prev_sub_emb=prev_e, rvq_only=False)
            assert torch.allclose(cached_p, par_logits[:, 0, p_i, :], atol=1e-4, rtol=1e-3)

        # Confirm cumsum actually differs from prev mode with identical weights
        args_prev = MORTM5Args({**args.to_dict(), "depth_input_mode": "prev"})
        model_prev = build_mortm5_ablation_model(args_prev, progress=_CPUProgress()).eval()
        model_prev.load_state_dict(model.state_dict(), strict=True)
        prev_logits = model_prev.Wout(h, step_embs=step_embs)
        assert torch.allclose(par_logits[:, :, :2, :], prev_logits[:, :, :2, :], atol=1e-5)
        assert not torch.allclose(par_logits[:, :, 2:, :], prev_logits[:, :, 2:, :], atol=1e-4)

        # Confirm coarse_temp_layers=2 uses temperature on L0 & L1 and fine_temperature on L2..L7
        observed_temps = []
        orig_sample = model._sample_from_logits

        def spy_sample(logits, temperature=1.0, **kw):
            observed_temps.append(float(temperature))
            return orig_sample(logits, temperature=temperature, **kw)

        model._sample_from_logits = spy_sample
        try:
            _ = model.sample_chunk_from_hidden(h0, temperature=0.95, fine_temperature=0.35)
        finally:
            model._sample_from_logits = orig_sample
        assert observed_temps == [0.95, 0.95, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35]


def test_layer_weighted_cross_entropy_loss_and_policy():
    with pytest.raises(ValueError):
        RvqLayerLossWeightPolicy.from_sequence([])
    with pytest.raises(ValueError):
        RvqLayerLossWeightPolicy.from_sequence([1.0, 0.0])
    with pytest.raises(ValueError):
        RvqLayerLossWeightPolicy.from_sequence([1.0, -0.5])

    weights = [2.0, 1.5, 1.0, 0.5]
    crit = LayerWeightedCrossEntropyLoss(
        layer_weights=weights, vq_groups=1, token_offset=133, ignore_index=PAD_TOKEN_ID, special_token_weight=1.0
    )
    torch.manual_seed(0)
    V = 150
    logits = torch.randn(2 * 4, V)
    # Row 0: valid RVQ tokens (133..136); Row 1: 1 special token (2), 1 PAD (0), 2 RVQ tokens (140, 141)
    targets = torch.tensor([133, 134, 135, 136, 2, 0, 140, 141], dtype=torch.long)
    actual = crit(logits, targets)

    ce_each = F.cross_entropy(logits, targets, ignore_index=PAD_TOKEN_ID, reduction="none")
    expected_w = torch.tensor([2.0, 1.5, 1.0, 0.5, 1.0, 0.0, 1.0, 0.5])
    expected = (ce_each * expected_w).sum() / expected_w.sum()
    assert torch.allclose(actual, expected, atol=1e-6)

    # TrainArgs roundtrip
    t_args = TrainArgs("configs/train/mortm5/symic_m6_320m_3ep.json")
    assert t_args.rvq_layer_loss_weights == [2.0, 1.6, 1.3, 1.1, 0.9, 0.75, 0.65, 0.55]
    assert t_args.to_dict()["rvq_layer_loss_weights"] == t_args.rvq_layer_loss_weights


def test_verify_m6_tokenizer_gate_smoke():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "verify_m6_tokenizer_gate.py"
    spec = importlib.util.spec_from_file_location("verify_m6_tokenizer_gate", script_path)
    assert spec is not None and spec.loader is not None
    gate_mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = gate_mod
    spec.loader.exec_module(gate_mod)

    with tempfile.TemporaryDirectory() as tmpdir:
        tiny_vq_cfg = os.path.join(tmpdir, "tiny_m6.json")
        out_json = os.path.join(tmpdir, "report.json")
        with open(tiny_vq_cfg, "w") as f:
            json.dump(
                {
                    "name": "Tiny_M6_Gate_VQ",
                    "roll_w": 24,
                    "roll_h": 128,
                    "track_size": 4,
                    "first_channel": 16,
                    "max_channel": 32,
                    "bottle_channel": 16,
                    "extra_bottle_blocks": 0,
                    "encoder_wout": 32,
                    "vq_type": "l2_rvq",
                    "vq_groups": 1,
                    "encoder_layer": 8,
                    "codebook_dim": 32,
                    "codebook_size": 32,
                    "quantizer_dropout": 0.5,
                    "onset_velocity_bins": 16,
                },
                f,
            )
        rc = gate_mod.main(
            [
                "--config", tiny_vq_cfg,
                "--allow_untrained",
                "--midi_paths", "data/generate/Sample2.mid",
                "--max_chunks", "32",
                "--lm_steps", "4",
                "--device", "cpu",
                "--out_json", out_json,
            ]
        )
        assert rc in (0, 1)
        assert os.path.isfile(out_json)
        report = json.loads(open(out_json).read())
        gate_names = [g["name"] for g in report["gates"]]
        assert gate_names == ["reconstruction", "residual_contraction", "jitter_stability", "tiny_lm_probe"]


def test_euclidean_dead_code_revival_grace_period_and_cap():
    torch.manual_seed(0)
    thresh = 0.05
    stage = EuclideanResidualVQ(
        dim=16,
        num_quantizers=1,
        codebook_size=64,
        quantizer_dropout=0.0,
        threshold_ema_dead_code=thresh,
        kmeans_init=True,
        kmeans_iters=4,
        kmeans_init_min_samples=64,
        decay=0.999,
    ).train().layers[0]

    init_z = torch.randn(64, 16)
    stage._init_kmeans_(init_z)
    # Force every code below threshold, and pass fewer active samples (10) than dead codes (64)
    stage.cluster_size.fill_(0.01)
    stage.embed_avg.mul_(0.01)
    active = torch.randn(10, 16)
    # Use distinct norms so we can verify exactly 10 codes were replaced without duplication
    _, _, _ = stage(active)

    revived_mask = stage.cluster_size >= thresh
    assert int(revived_mask.sum().item()) == 10
    assert torch.allclose(stage.cluster_size[revived_mask], torch.full((10,), thresh * 2.0), atol=1e-6)
    # Revived rows must be 10 distinct rows copied from `active`
    assert torch.unique(stage.embed[revived_mask], dim=0).size(0) == 10

    # Next step: none of the revived codes immediately re-die on a single empty step (0.1 * 0.999 = 0.0999 >= 0.05)
    still_alive_before = revived_mask.clone()
    prev_embeds = stage.embed.clone()
    _, idx2, _ = stage(torch.randn(10, 16))
    unassigned_revived = still_alive_before & (torch.bincount(idx2, minlength=64) == 0)
    assert (stage.cluster_size[still_alive_before] >= thresh).all()
    assert bool(unassigned_revived.any().item())
    # Laplace smoothing shifts unassigned codes by ~eps/cs (< 1e-3), NOT a random dead-code overwrite
    assert torch.allclose(stage.embed[unassigned_revived], prev_embeds[unassigned_revived], atol=1e-2)


def test_euclidean_reservoir_warmup_passthrough_and_decoder_grad():
    torch.manual_seed(5)
    tiny_vq_args = MORTM5Args(
        {
            "name": "Tiny_M6_Warmup",
            "roll_w": 24,
            "roll_h": 128,
            "track_size": 4,
            "first_channel": 16,
            "max_channel": 32,
            "bottle_channel": 16,
            "extra_bottle_blocks": 0,
            "encoder_wout": 32,
            "vq_type": "l2_rvq",
            "vq_groups": 1,
            "encoder_layer": 4,
            "codebook_dim": 32,
            "codebook_size": 64,
            "quantizer_dropout": 0.5,
            "onset_velocity_bins": 16,
        }
    )
    vq = MidiVision(tiny_vq_args, sync_codebook=False).train()
    x = torch.zeros(4, 8, 128, 24)
    x[:, 0, 60, 0] = 0.8
    x[:, 1, 60, :4] = 1.0

    # While L0 reservoir is still filling (4 < 2*64), x_q must pass through continuously
    z = vq._encode_latent(x)
    x_q, _, commit = vq.rvq(z)
    assert not bool(vq.rvq.layers[0].initted.item())
    assert torch.equal(x_q, z)
    assert commit.item() == 0.0

    out = vq.decoder(x_q)
    loss = F.binary_cross_entropy_with_logits(out, x)
    loss.backward()
    assert vq.decoder.w_in.weight.grad is not None
    assert vq.decoder.w_in.weight.grad.norm().item() > 0.0


def test_euclidean_bf16_fp32_cascade_parity_and_cdist():
    torch.manual_seed(17)
    rvq = EuclideanResidualVQ(
        dim=32,
        num_quantizers=8,
        codebook_size=64,
        quantizer_dropout=0.0,
        kmeans_iters=5,
        kmeans_init_min_samples=64,
    ).eval()
    for l_idx, layer in enumerate(rvq.layers):
        layer.embed.copy_(torch.randn_like(layer.embed) * (2.0 / (1.3 ** l_idx)) / (32 ** 0.5))
        layer.initted.fill_(True)

    # Exact cdist check (no mm cancellation)
    r_big = F.normalize(torch.randn(32, 32), dim=-1) * 11.3137
    cb_big = r_big[torch.randint(0, 32, (64,))] + torch.randn(64, 32) * 0.02
    exact = torch.cdist(r_big, cb_big, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").pow(2)
    actual = rvq.layers[0]._pairwise_sq_dist(r_big, cb_big)
    assert torch.allclose(actual, exact, atol=0.0, rtol=0.0)

    # fp32 vs autocast(bf16) cascade parity
    z = F.layer_norm(torch.randn(64, 32), (32,))
    with torch.no_grad():
        x_q_fp32, idx_fp32, _ = rvq(z)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            x_q_bf16, idx_bf16, _ = rvq(z)
    assert torch.equal(idx_fp32, idx_bf16)
    assert torch.allclose(x_q_fp32, x_q_bf16, atol=1e-5)


def test_hot_patches_exec_and_encode_tokens_fast_velocity_quantization():
    import builtins
    import types
    import torch.nn as nn
    import ConvertMidiVisionTokens as conv_mod
    import run_remote_gpu as remote_mod

    # 1. TOKENIZER_HOT_PATCH exec in clean namespace and verify _encode_tokens_fast matches encode_tokens
    class _FakeRouter:
        routes = []

    class _FakeApp:
        router = _FakeRouter()

        def add_route(self, *args, **kwargs):
            pass

    tok_ns = {
        "__name__": "test_tok_ns",
        "__builtins__": builtins,
        "torch": torch,
        "nn": nn,
        "np": np,
        "STATE": {},
        "DEVICE": torch.device("cpu"),
        "app": _FakeApp(),
        "RVQ_TOKEN_OFFSET": 3,
    }
    exec(compile(conv_mod.TOKENIZER_HOT_PATCH, "<TOKENIZER_HOT_PATCH>", "exec"), tok_ns)

    cfg = MORTM5Args("configs/models/mortm5/m6_l2rvq_g1l8_d32_k4096.json")
    vq_repo = MidiVision(cfg, sync_codebook=False).eval()
    torch.manual_seed(21)
    x = torch.zeros(4, 8, 128, 24)
    x[:, 0, 60, 0] = 0.713
    x[:, 1, 60, :4] = 1.0
    with torch.no_grad():
        vq_repo.rvq.force_init_kmeans_from_latents(vq_repo._encode_latent(x))
        tok_canon = vq_repo.encode_tokens(x, include_offset=True)
        tok_fast = tok_ns["_encode_tokens_fast"]("m6_g1l8", vq_repo, x, static_bs=4)
    assert torch.equal(tok_canon, tok_fast)

    # 2. Verify TOKENIZER_HOT_PATCH fallback works when mortm.models.modules.vq cannot be imported
    orig_import = builtins.__import__

    def _block_vq_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "mortm.models.modules.vq":
            raise ImportError("blocked for fallback test")
        return orig_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _block_vq_import
    try:
        m_args_ns = types.SimpleNamespace(**cfg.to_dict())
        m_fb = tok_ns["_TokMidiVision"](m_args_ns).eval()
        m_fb.load_state_dict(vq_repo.state_dict(), strict=True)
        with torch.no_grad():
            tok_fb = tok_ns["_encode_tokens_fast"]("m6_g1l8", m_fb, x, static_bs=4)
        assert torch.equal(tok_canon, tok_fb)

        # 3. Verify WORKER_HOT_PATCH exec and fallback
        worker_ns = {
            "__name__": "test_worker_ns",
            "__builtins__": builtins,
            "torch": torch,
            "nn": nn,
            "np": np,
            "STATE": {},
            "DEVICE": torch.device("cpu"),
            "app": _FakeApp(),
        }
        exec(compile(remote_mod.WORKER_HOT_PATCH, "<WORKER_HOT_PATCH>", "exec"), worker_ns)
        wm_fb = worker_ns["MidiVision"](m_args_ns).eval()
        wm_fb.load_state_dict(vq_repo.state_dict(), strict=True)
        with torch.no_grad():
            out_fb, _, _ = wm_fb(x)
            out_repo, _, _ = vq_repo(x)
        assert torch.allclose(out_fb, out_repo, atol=1e-4)
    finally:
        builtins.__import__ = orig_import


def test_layer_weighted_loss_no_sync_and_worker_branch():
    import ast
    from pathlib import Path

    # Confirm LayerWeightedCrossEntropyLoss has compute_weighted_sum_and_denom and zero .item() calls
    crit = LayerWeightedCrossEntropyLoss(
        layer_weights=[4.0, 2.0, 1.0, 0.25], vq_groups=1, token_offset=133, ignore_index=PAD_TOKEN_ID
    )
    torch.manual_seed(0)
    logits = torch.randn(8, 150)
    targets = torch.tensor([133, 134, 135, 136, 137, 138, 139, 140], dtype=torch.long)
    w_loss = crit(logits, targets)
    uw_loss = F.cross_entropy(logits, targets, ignore_index=PAD_TOKEN_ID)
    assert not torch.allclose(w_loss, uw_loss, atol=1e-3)
    w_sum, denom = crit.compute_weighted_sum_and_denom(logits, targets)
    assert torch.allclose(w_loss, w_sum / denom, atol=1e-6)
    # All-PAD safe zero without .item()
    pad_only = torch.zeros(8, dtype=torch.long)
    assert crit(logits, pad_only).item() == 0.0

    # Confirm colab_gpu_worker.py and mortm/train/train.py both reference compute_weighted_sum_and_denom
    worker_src = (Path(__file__).resolve().parents[1] / "colab_gpu_worker.py").read_text(encoding="utf-8")
    train_src = (Path(__file__).resolve().parents[1] / "mortm" / "train" / "train.py").read_text(encoding="utf-8")
    assert "use_weighted_criterion = hasattr(criterion, \"compute_weighted_sum_and_denom\")" in worker_src
    assert worker_src.count("if use_weighted_criterion:") >= 2
    assert "if hasattr(criterion, \"compute_weighted_sum_and_denom\"):" in train_src
    ast.parse(worker_src)
    ast.parse(train_src)


def test_m6_config_name_matches_checkpoint_convention():
    args = MORTM5Args("configs/models/mortm5/m6_l2rvq_g1l8_d32_k4096.json")
    assert args.name == "MORTM5"


def test_gate_tiny_lm_probe_disjoint_layer_offsets_for_g4():
    import importlib.util
    import sys
    import types
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "verify_m6_tokenizer_gate.py"
    spec = importlib.util.spec_from_file_location("verify_m6_tokenizer_gate_g4", script_path)
    assert spec is not None and spec.loader is not None
    gate_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gate_mod
    spec.loader.exec_module(gate_mod)

    L, G, K = 4, 4, 2048
    dummy_vq = types.SimpleNamespace(num_quantizers=L, vq_groups=G, codebook_size=K)
    toks = torch.randint(0, K, (6, L * G), dtype=torch.long)
    ds = gate_mod.GateProbeDataset(
        chunks_f32=np.zeros((6, 8, 128, 24), dtype=np.float32),
        songs_tokens=((np.array([128, 0, -1, -1], dtype=np.int16), toks),),
    )
    gate = gate_mod.TinyLmProbeGate(lm_steps=1, seq_chunks=4)
    tr, _ = gate._build_windows(dummy_vq, ds)
    body = tr[0][5:]  # skip BOS + 4 slot tokens
    for l_idx in range(L):
        sl = body[:, l_idx * G : (l_idx + 1) * G]
        low = INST_RVQ_TOKEN_OFFSET + l_idx * G * K
        high = INST_RVQ_TOKEN_OFFSET + (l_idx + 1) * G * K
        assert int(sl.min().item()) >= low
        assert int(sl.max().item()) < high
