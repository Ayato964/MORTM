import copy
from dataclasses import dataclass
import json
import math
import numbers
import os
from typing import Any, Dict, List, Optional, Tuple, Union


SUPPORTED_VQ_TYPES = frozenset({"grouped", "factorized", "l2_rvq"})
SUPPORTED_DEPTH_INPUT_MODES = frozenset({"prev", "cumsum"})


def _parse_depth_input_mode_config(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"depth_input_mode must be a string in {sorted(SUPPORTED_DEPTH_INPUT_MODES)}, got {value!r}."
        )
    normalized = value.strip().lower()
    if normalized not in SUPPORTED_DEPTH_INPUT_MODES:
        raise ValueError(
            f"depth_input_mode must be one of {sorted(SUPPORTED_DEPTH_INPUT_MODES)}, got {value!r}."
        )
    return normalized


def _parse_onset_velocity_bins_config(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"onset_velocity_bins must be an int (0 or >= 2), got {value!r}.")
    int_val = int(value)
    if int_val != 0 and int_val < 2:
        raise ValueError(f"onset_velocity_bins must be 0 or >= 2, got {int_val}.")
    return int_val


def _parse_positive_int_config(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{field_name} must be a positive int, got {value!r}.")
    int_val = int(value)
    if int_val < 1:
        raise ValueError(f"{field_name} must be >= 1, got {int_val}.")
    return int_val


def _parse_non_negative_int_config(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{field_name} must be a non-negative int, got {value!r}.")
    int_val = int(value)
    if int_val < 0:
        raise ValueError(f"{field_name} must be >= 0, got {int_val}.")
    return int_val


def _parse_unit_float_config(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field_name} must be a finite float in [0.0, 1.0], got {value!r}.")
    float_val = float(value)
    if not math.isfinite(float_val) or not (0.0 <= float_val <= 1.0):
        raise ValueError(f"{field_name} must be finite and in [0.0, 1.0], got {float_val!r}.")
    return float_val


def _parse_vq_type_config(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"vq_type must be a string in {sorted(SUPPORTED_VQ_TYPES)}, got {value!r}.")
    normalized = value.strip().lower()
    if normalized not in SUPPORTED_VQ_TYPES:
        raise ValueError(f"vq_type must be one of {sorted(SUPPORTED_VQ_TYPES)}, got {value!r}.")
    return normalized


@dataclass(frozen=True)
class MidiVisionVQSpec:
    """Immutable value object describing MidiVision quantizer configuration and invariants."""

    vq_type: str = "grouped"
    encoder_wout: int = 128
    vq_groups: int = 4
    num_quantizers: int = 4
    codebook_dim: int = 32
    codebook_size: int = 2048
    quantizer_dropout: float = 0.0
    use_pre_vq_norm: bool = True
    onset_velocity_bins: int = 0

    def __post_init__(self) -> None:
        vq_type = _parse_vq_type_config(self.vq_type)
        encoder_wout = _parse_positive_int_config(self.encoder_wout, "encoder_wout")
        vq_groups = _parse_positive_int_config(self.vq_groups, "vq_groups")
        num_quantizers = _parse_positive_int_config(self.num_quantizers, "num_quantizers")
        codebook_dim = _parse_positive_int_config(self.codebook_dim, "codebook_dim")
        codebook_size = _parse_positive_int_config(self.codebook_size, "codebook_size")
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {codebook_size}.")
        quantizer_dropout = _parse_unit_float_config(self.quantizer_dropout, "quantizer_dropout")
        use_pre_vq_norm = bool(self.use_pre_vq_norm)
        onset_velocity_bins = _parse_onset_velocity_bins_config(self.onset_velocity_bins)

        if encoder_wout % vq_groups != 0:
            raise ValueError(
                f"encoder_wout ({encoder_wout}) must be divisible by vq_groups ({vq_groups})."
            )
        group_dim = encoder_wout // vq_groups
        if vq_type == "factorized" and vq_groups != 1:
            raise ValueError(
                f"vq_type='factorized' requires vq_groups == 1, got {vq_groups}."
            )
        if vq_type == "l2_rvq":
            if vq_groups != 1:
                raise ValueError(
                    f"vq_type='l2_rvq' requires vq_groups == 1, got {vq_groups}."
                )
            if codebook_dim != encoder_wout:
                raise ValueError(
                    f"vq_type='l2_rvq' requires codebook_dim == encoder_wout "
                    f"({encoder_wout}), got {codebook_dim}."
                )
        if vq_type == "grouped":
            if codebook_dim != group_dim:
                raise ValueError(
                    f"vq_type='grouped' requires codebook_dim == encoder_wout // vq_groups "
                    f"({group_dim}), got {codebook_dim}."
                )
            if quantizer_dropout != 0.0:
                raise ValueError(
                    f"vq_type='grouped' requires quantizer_dropout == 0.0, got {quantizer_dropout}."
                )

        object.__setattr__(self, "vq_type", vq_type)
        object.__setattr__(self, "encoder_wout", encoder_wout)
        object.__setattr__(self, "vq_groups", vq_groups)
        object.__setattr__(self, "num_quantizers", num_quantizers)
        object.__setattr__(self, "codebook_dim", codebook_dim)
        object.__setattr__(self, "codebook_size", codebook_size)
        object.__setattr__(self, "quantizer_dropout", quantizer_dropout)
        object.__setattr__(self, "use_pre_vq_norm", use_pre_vq_norm)
        object.__setattr__(self, "onset_velocity_bins", onset_velocity_bins)

    @property
    def pre_vq_norm_dim(self) -> int:
        return self.encoder_wout // self.vq_groups

    @classmethod
    def from_args(cls, args: Any) -> "MidiVisionVQSpec":
        existing = getattr(args, "vq_spec", None)
        if isinstance(existing, cls):
            return existing

        encoder_wout = _parse_positive_int_config(getattr(args, "encoder_wout", 512), "encoder_wout")
        vq_groups = _parse_positive_int_config(getattr(args, "vq_groups", 4), "vq_groups")
        if encoder_wout % vq_groups != 0:
            raise ValueError(
                f"encoder_wout ({encoder_wout}) must be divisible by vq_groups ({vq_groups})."
            )
        raw_num_q = getattr(args, "encoder_layer", None)
        if raw_num_q is None:
            raw_num_q = getattr(args, "vq_layers", 2)
        raw_vq_type = getattr(args, "vq_type", "grouped")
        vq_type = "grouped" if raw_vq_type is None else raw_vq_type
        if isinstance(vq_type, str) and not vq_type.strip():
            vq_type = "grouped"
        raw_cb_dim = getattr(args, "codebook_dim", None)
        codebook_dim = encoder_wout // vq_groups if raw_cb_dim is None else raw_cb_dim
        raw_cb_size = getattr(args, "codebook_size", 1024)
        codebook_size = 1024 if raw_cb_size is None else raw_cb_size
        raw_qd = getattr(args, "quantizer_dropout", 0.0)
        quantizer_dropout = 0.0 if raw_qd is None else raw_qd
        raw_pre_norm = getattr(args, "use_pre_vq_norm", True)
        use_pre_vq_norm = True if raw_pre_norm is None else bool(raw_pre_norm)
        raw_vel_bins = getattr(args, "onset_velocity_bins", 0)
        onset_velocity_bins = 0 if raw_vel_bins is None else raw_vel_bins

        return cls(
            vq_type=vq_type,
            encoder_wout=encoder_wout,
            vq_groups=vq_groups,
            num_quantizers=raw_num_q,
            codebook_dim=codebook_dim,
            codebook_size=codebook_size,
            quantizer_dropout=quantizer_dropout,
            use_pre_vq_norm=use_pre_vq_norm,
            onset_velocity_bins=onset_velocity_bins,
        )


@dataclass(frozen=True)
class MidiVisionBackboneSpec:
    """Immutable value object describing MidiVision ResNet encoder/decoder topology."""

    track_size: int = 4
    first_channel: int = 64
    max_channel: int = 256
    bottle_channel: int = 128
    extra_bottle_blocks: int = 0
    roll_h: int = 128
    roll_w: int = 24
    init_h: int = 8
    init_w: int = 3
    encoder_wout: int = 512

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_size", _parse_positive_int_config(self.track_size, "track_size"))
        object.__setattr__(self, "first_channel", _parse_positive_int_config(self.first_channel, "first_channel"))
        object.__setattr__(self, "max_channel", _parse_positive_int_config(self.max_channel, "max_channel"))
        object.__setattr__(self, "bottle_channel", _parse_positive_int_config(self.bottle_channel, "bottle_channel"))
        object.__setattr__(
            self,
            "extra_bottle_blocks",
            _parse_non_negative_int_config(self.extra_bottle_blocks, "extra_bottle_blocks"),
        )
        object.__setattr__(self, "roll_h", _parse_positive_int_config(self.roll_h, "roll_h"))
        object.__setattr__(self, "roll_w", _parse_positive_int_config(self.roll_w, "roll_w"))
        object.__setattr__(self, "init_h", _parse_positive_int_config(self.init_h, "init_h"))
        object.__setattr__(self, "init_w", _parse_positive_int_config(self.init_w, "init_w"))
        object.__setattr__(self, "encoder_wout", _parse_positive_int_config(self.encoder_wout, "encoder_wout"))

    @property
    def io_channels(self) -> int:
        return self.track_size * 2

    @property
    def mid_channel(self) -> int:
        return max(self.first_channel, self.max_channel // 2)

    @property
    def flatten_dim(self) -> int:
        return self.bottle_channel * self.init_h * self.init_w

    @classmethod
    def from_args(cls, args: Any) -> "MidiVisionBackboneSpec":
        existing = getattr(args, "backbone_spec", None)
        if isinstance(existing, cls):
            return existing

        def _get_or_default(name: str, default: Any) -> Any:
            val = getattr(args, name, None)
            return default if val is None else val

        return cls(
            track_size=_get_or_default("track_size", 4),
            first_channel=_get_or_default("first_channel", 64),
            max_channel=_get_or_default("max_channel", 256),
            bottle_channel=_get_or_default("bottle_channel", 128),
            extra_bottle_blocks=_get_or_default("extra_bottle_blocks", 0),
            roll_h=_get_or_default("roll_h", 128),
            roll_w=_get_or_default("roll_w", 24),
            init_h=_get_or_default("init_h", 8),
            init_w=_get_or_default("init_w", 3),
            encoder_wout=_get_or_default("encoder_wout", 512),
        )


@dataclass(frozen=True)
class DepthBottleneckSpec:
    """Immutable value object governing QMORTMDecoderLayer bottleneck scaling and head alignment."""

    dim_divisor: int = 4
    ffn_divisor: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dim_divisor", _parse_positive_int_config(self.dim_divisor, "depth_dim_divisor")
        )
        if self.ffn_divisor is not None:
            object.__setattr__(
                self, "ffn_divisor", _parse_positive_int_config(self.ffn_divisor, "depth_ffn_divisor")
            )

    def resolve_dims(
        self,
        d_model: int,
        dim_feedforward: int,
        num_heads: int,
        use_rope: bool = False,
    ) -> Tuple[int, int, int]:
        base_d = _parse_positive_int_config(d_model, "d_model")
        base_ffn = _parse_positive_int_config(dim_feedforward, "dim_feedforward")
        base_heads = _parse_positive_int_config(num_heads, "num_heads")

        q_d_model = max(1, base_d // self.dim_divisor)
        q_num_heads = max(1, base_heads // self.dim_divisor)
        q_ffn = (
            max(1, base_d // self.dim_divisor)
            if self.ffn_divisor is None
            else max(1, base_ffn // self.ffn_divisor)
        )
        if q_d_model % q_num_heads != 0:
            raise ValueError(
                f"Resolved depth d_model ({q_d_model}) must be divisible by resolved depth num_heads "
                f"({q_num_heads}) for d_model={base_d}, num_heads={base_heads}, "
                f"depth_dim_divisor={self.dim_divisor}."
            )
        if use_rope:
            head_dim = q_d_model // q_num_heads
            if head_dim < 2 or head_dim % 2 != 0:
                raise ValueError(
                    f"RoPE requires an even depth head_dim >= 2, got head_dim={head_dim} "
                    f"(q_d_model={q_d_model}, q_num_heads={q_num_heads})."
                )
        return q_d_model, q_ffn, q_num_heads


def _make_ablation_preset(
    name: str,
    tokenizer_key: str,
    model_mode: str,
    separate_rvq_layers: bool,
    vq_groups: int,
    vq_layers: int,
    encoder_wout: int,
    vocab_size: int,
    position_length: int,
) -> Dict[str, Any]:
    return {
        "name": name,
        "tokenizer_key": tokenizer_key,
        "model_mode": model_mode,
        "separate_rvq_layers": separate_rvq_layers,
        "use_instrument_tokens": True,
        "token_offset": 133,
        "vocab_size": vocab_size,
        "vq_groups": vq_groups,
        "vq_layers": vq_layers,
        "encoder_layer": vq_layers,
        "encoder_wout": encoder_wout,
        "codebook_size": 2048,
        "d_model": 768,
        "d_layer": 12,
        "num_heads": 12,
        "dim_feedforward": 2048,
        "dropout": 0.1,
        "position_length": position_length,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    }


MORTM5_ABLATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "m3_flat_shared": _make_ablation_preset(
        "MORTM5_M3_Flat_Shared", "m3_g8l2", "flat", False, 8, 2, 256, 16517, 4096
    ),
    "m3_flat_separated": _make_ablation_preset(
        "MORTM5_M3_Flat_Separated", "m3_g8l2", "flat", True, 8, 2, 256, 32901, 4096
    ),
    "m3_grouped_shared": _make_ablation_preset(
        "MORTM5_M3_Grouped_Shared", "m3_g8l2", "grouped", False, 8, 2, 256, 16517, 1024
    ),
    "m3_grouped_separated": _make_ablation_preset(
        "MORTM5_M3_Grouped_Separated", "m3_g8l2", "grouped", True, 8, 2, 256, 32901, 1024
    ),
    "m4_flat_shared": _make_ablation_preset(
        "MORTM5_M4_Flat_Shared", "m4_g4l4", "flat", False, 4, 4, 128, 8325, 4096
    ),
    "m4_flat_separated": _make_ablation_preset(
        "MORTM5_M4_Flat_Separated", "m4_g4l4", "flat", True, 4, 4, 128, 32901, 4096
    ),
    "m4_grouped_shared": _make_ablation_preset(
        "MORTM5_M4_Grouped_Shared", "m4_g4l4", "grouped", False, 4, 4, 128, 8325, 2048
    ),
    "m4_grouped_separated": _make_ablation_preset(
        "MORTM5_M4_Grouped_Separated", "m4_g4l4", "grouped", True, 4, 4, 128, 32901, 2048
    ),
}

_MORTM5_PRESET_ALIASES: Dict[str, str] = {
    "#1": "m3_flat_shared",
    "1": "m3_flat_shared",
    "#2": "m3_flat_separated",
    "2": "m3_flat_separated",
    "#3": "m3_grouped_shared",
    "3": "m3_grouped_shared",
    "#4": "m3_grouped_separated",
    "4": "m3_grouped_separated",
    "#5": "m4_flat_shared",
    "5": "m4_flat_shared",
    "#6": "m4_flat_separated",
    "6": "m4_flat_separated",
    "#7": "m4_grouped_shared",
    "7": "m4_grouped_shared",
    "#8": "m4_grouped_separated",
    "8": "m4_grouped_separated",
    "symic": "symic_g4l4_160m",
    "symic_160m": "symic_g4l4_160m",
    "symic_600m": "symic_g4l4_600m",
    "mortm5_symic_g4l4_600m": "symic_g4l4_600m",
    "symic_chunk": "symic_chunk_600m",
    "symic_chunk_600m": "symic_chunk_600m",
    "mortm5_symic_chunk_600m": "symic_chunk_600m",
    "symic_chunk_600m_d2": "symic_chunk_600m_d2",
    "mortm5_symic_chunk_600m_d2": "symic_chunk_600m_d2",
    "symic_chunk_m6_320m": "symic_chunk_m6_320m",
    "mortm5_symic_chunk_m6_320m": "symic_chunk_m6_320m",
    "symic_m6_320m": "symic_chunk_m6_320m",
    "symic_chunk_m6_600m": "symic_chunk_m6_600m",
    "mortm5_symic_chunk_m6_600m": "symic_chunk_m6_600m",
    "symic_m6_600m": "symic_chunk_m6_600m",
    "symic_chunk_1.4b": "symic_chunk_1.4b",
    "symic_chunk_1_4b": "symic_chunk_1.4b",
    "mortm5_symic_chunk_1.4b": "symic_chunk_1.4b",
    "mortm5_symic_chunk_1_4b": "symic_chunk_1.4b",
    "octuple": "octuple_160m",
    "octuple_mmt": "octuple_160m",
    "remi": "remi_160m",
    "multitrack_remi": "remi_160m",
}

_MORTM5_ABLATION_SUBDIR_MAP: Dict[str, str] = {
    "#1": "1", "1": "1", "m3_flat_shared": "1", "mortm5_m3_flat_shared": "1",
    "#2": "2", "2": "2", "m3_flat_separated": "2", "mortm5_m3_flat_separated": "2",
    "#3": "3", "3": "3", "m3_grouped_shared": "3", "mortm5_m3_grouped_shared": "3",
    "#4": "4", "4": "4", "m3_grouped_separated": "4", "mortm5_m3_grouped_separated": "4",
    "#5": "5", "5": "5", "m4_flat_shared": "5", "mortm5_m4_flat_shared": "5",
    "#6": "6", "6": "6", "m4_flat_separated": "6", "mortm5_m4_flat_separated": "6",
    "#7": "7", "7": "7", "m4_grouped_shared": "7", "mortm5_m4_grouped_shared": "7",
    "#8": "8", "8": "8", "m4_grouped_separated": "8", "mortm5_m4_grouped_separated": "8",
    "symic": "symic_g4l4_160m", "symic_160m": "symic_g4l4_160m", "symic_g4l4_160m": "symic_g4l4_160m", "mortm5_symic_g4l4_160m": "symic_g4l4_160m",
    "symic_600m": "symic_g4l4_600m", "symic_g4l4_600m": "symic_g4l4_600m", "mortm5_symic_g4l4_600m": "symic_g4l4_600m",
    "symic_chunk": "symic_chunk_600m", "symic_chunk_600m": "symic_chunk_600m", "mortm5_symic_chunk_600m": "symic_chunk_600m",
    "symic_chunk_600m_d2": "symic_chunk_600m_d2", "mortm5_symic_chunk_600m_d2": "symic_chunk_600m_d2",
    "symic_chunk_m6_320m": "symic_chunk_m6_320m", "mortm5_symic_chunk_m6_320m": "symic_chunk_m6_320m", "symic_m6_320m": "symic_chunk_m6_320m",
    "symic_chunk_m6_600m": "symic_chunk_m6_600m", "mortm5_symic_chunk_m6_600m": "symic_chunk_m6_600m", "symic_m6_600m": "symic_chunk_m6_600m",
    "symic_chunk_1.4b": "symic_chunk_1_4b", "symic_chunk_1_4b": "symic_chunk_1_4b",
    "mortm5_symic_chunk_1.4b": "symic_chunk_1_4b", "mortm5_symic_chunk_1_4b": "symic_chunk_1_4b",
    "octuple": "octuple_160m", "octuple_mmt": "octuple_160m", "octuple_160m": "octuple_160m", "mortm5_octuple_mmt_160m": "octuple_160m",
    "remi": "remi_160m", "multitrack_remi": "remi_160m", "remi_160m": "remi_160m",
    "mortm5_remi_160m": "remi_160m", "mortm5_multitrack_remi_160m": "remi_160m",
}
ABLATION_SUBDIR_MAP = _MORTM5_ABLATION_SUBDIR_MAP


def resolve_ablation_subdir(model_name: str = "", ablation_id: str = "") -> str:
    """アブレーション識別子 ('#1'〜'#8', '1'〜'8') またはカスタム実験ID・モデル名から保存サブディレクトリ名を解決する。"""
    import re
    for raw in (ablation_id, model_name):
        raw_str = str(raw or "").strip()
        if not raw_str or "/" in raw_str or "\\" in raw_str or raw_str.lower().endswith(".json"):
            continue
        key = raw_str.lower()
        if key in _MORTM5_ABLATION_SUBDIR_MAP:
            return _MORTM5_ABLATION_SUBDIR_MAP[key]
        stripped = key.lstrip("#")
        if stripped in {"1", "2", "3", "4", "5", "6", "7", "8"}:
            return stripped
        safe = re.sub(r"[^a-z0-9_\-]+", "_", stripped).strip("_")
        if safe:
            return safe
    return "default"


MORTM5_SYMIC_MAIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "symic_g4l4_160m": {
        "name": "MORTM5_SyMIc_G4L4_160M",
        "tokenizer_key": "m4_g4l4",
        "model_mode": "grouped",
        "separate_rvq_layers": True,
        "use_instrument_tokens": True,
        "token_offset": 133,
        "vocab_size": 32901,
        "vq_groups": 4,
        "vq_layers": 4,
        "encoder_layer": 4,
        "encoder_wout": 128,
        "codebook_size": 2048,
        "d_model": 1024,
        "d_layer": 12,
        "num_heads": 16,
        "dim_feedforward": 3072,
        "dropout": 0.1,
        "position_length": 518,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
    "symic_g4l4_600m": {
        "name": "MORTM5_SyMIc_G4L4_600M",
        "tokenizer_key": "m4_g4l4",
        "model_mode": "grouped",
        "separate_rvq_layers": True,
        "use_instrument_tokens": True,
        "token_offset": 133,
        "vocab_size": 32901,
        "vq_groups": 4,
        "vq_layers": 4,
        "encoder_layer": 4,
        "encoder_wout": 128,
        "codebook_size": 2048,
        "d_model": 1536,
        "d_layer": 22,
        "num_heads": 24,
        "dim_feedforward": 4096,
        "dropout": 0.0,
        "position_length": 518,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
    "symic_chunk_600m": {
        "name": "MORTM5_SyMIc_Chunk_600M",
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
        "codebook_size": 2048,
        "d_model": 1536,
        "d_layer": 22,
        "num_heads": 24,
        "dim_feedforward": 4096,
        "dropout": 0.0,
        "position_length": 134,
        "depth_layers": 4,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
    "symic_chunk_600m_d2": {
        "name": "MORTM5_SyMIc_Chunk_600M_D2",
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
        "codebook_size": 2048,
        "d_model": 1536,
        "d_layer": 22,
        "num_heads": 24,
        "dim_feedforward": 4096,
        "dropout": 0.0,
        "position_length": 134,
        "depth_layers": 4,
        "depth_dim_divisor": 2,
        "depth_ffn_divisor": 2,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
    "symic_chunk_m6_320m": {
        "name": "MORTM5_SyMIc_Chunk_M6_320M",
        "tokenizer_key": "m6_g1l8",
        "model_mode": "chunk",
        "separate_rvq_layers": True,
        "use_instrument_tokens": True,
        "token_offset": 133,
        "vocab_size": 32901,
        "vq_groups": 1,
        "vq_layers": 8,
        "encoder_layer": 8,
        "encoder_wout": 32,
        "codebook_size": 4096,
        "d_model": 1024,
        "d_layer": 16,
        "num_heads": 16,
        "dim_feedforward": 3072,
        "dropout": 0.0,
        "position_length": 134,
        "depth_layers": 4,
        "depth_dim_divisor": 1,
        "depth_ffn_divisor": 1,
        "depth_input_mode": "cumsum",
        "coarse_temp_layers": 2,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
    "symic_chunk_m6_600m": {
        "name": "MORTM5_SyMIc_Chunk_M6_600M",
        "tokenizer_key": "m6_g1l8",
        "model_mode": "chunk",
        "separate_rvq_layers": True,
        "use_instrument_tokens": True,
        "token_offset": 133,
        "vocab_size": 32901,
        "vq_groups": 1,
        "vq_layers": 8,
        "encoder_layer": 8,
        "encoder_wout": 32,
        "codebook_size": 4096,
        "d_model": 1536,
        "d_layer": 22,
        "num_heads": 24,
        "dim_feedforward": 4096,
        "dropout": 0.0,
        "position_length": 134,
        "depth_layers": 4,
        "depth_dim_divisor": 1,
        "depth_ffn_divisor": 1,
        "depth_input_mode": "cumsum",
        "coarse_temp_layers": 2,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
    "symic_chunk_1.4b": {
        "name": "MORTM5_SyMIc_Chunk_1_4B",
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
        "codebook_size": 2048,
        "d_model": 2048,
        "d_layer": 28,
        "num_heads": 32,
        "dim_feedforward": 5632,
        "dropout": 0.0,
        "position_length": 134,
        "depth_layers": 4,
        "depth_dim_divisor": 2,
        "depth_ffn_divisor": 2,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
    "octuple_160m": {
        "name": "MORTM5_Octuple_MMT_160M",
        "tokenizer_key": "octuple_mmt",
        "model_mode": "octuple",
        "symbolic_vocab": True,
        "tuple_size": 6,
        "octuple_attr_sizes": [16, 192, 4, 128, 312, 32],
        "use_instrument_tokens": True,
        "token_offset": 133,
        "vocab_size": 817,
        "d_model": 1024,
        "d_layer": 12,
        "num_heads": 16,
        "dim_feedforward": 3072,
        "dropout": 0.1,
        "position_length": 2048,
        "grad_checkpoint_tokens": 16384,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
    "remi_160m": {
        "name": "MORTM5_Multitrack_REMI_160M",
        "tokenizer_key": "multitrack_remi",
        "model_mode": "remi",
        "symbolic_vocab": True,
        "remi_attr_sizes": [1, 192, 4, 128, 312, 32],
        "use_instrument_tokens": True,
        "token_offset": 133,
        "vocab_size": 802,
        "d_model": 1024,
        "d_layer": 12,
        "num_heads": 16,
        "dim_feedforward": 3072,
        "dropout": 0.1,
        "position_length": 4096,
        "grad_checkpoint_tokens": 16384,
        "norm_type": "rmsnorm",
        "use_rope": True,
        "use_silu": True,
        "use_bias": False,
        "use_moe_decoder": False,
    },
}


def resolve_mortm_config_dict(source: Union[str, os.PathLike, Dict[str, Any]]) -> Dict[str, Any]:
    """辞書、内蔵アブレーション/本実験プリセット名 ('m4_grouped_shared' / '#7' / 'octuple_160m' 等)、または JSON パスから設定辞書を解決する。"""
    if isinstance(source, dict):
        return copy.deepcopy(source)
    key = str(source).strip()
    lower_key = key.lower()
    if lower_key in _MORTM5_PRESET_ALIASES:
        lower_key = _MORTM5_PRESET_ALIASES[lower_key]
    if lower_key in MORTM5_ABLATION_PRESETS and not os.path.isfile(key):
        return copy.deepcopy(MORTM5_ABLATION_PRESETS[lower_key])
    if lower_key in MORTM5_SYMIC_MAIN_PRESETS and not os.path.isfile(key):
        return copy.deepcopy(MORTM5_SYMIC_MAIN_PRESETS[lower_key])
    with open(source, "r") as f:
        return json.load(f)


class MORTMArgs:
    def __init__(self, json_directory: Union[str, os.PathLike, Dict[str, Any]], log_scale=False):
        data: dict = resolve_mortm_config_dict(json_directory)
        self._raw_config: dict = copy.deepcopy(data)

        self.name = "MORTM"
        self.vocab_size = data['vocab_size'] if data.get('vocab_size') else 128
        self.d_layer = data['d_layer'] if data.get('d_layer') else 12
        self.e_layer = data['e_layer'] if data.get('e_layer') else 12
        self.num_heads = data['num_heads'] if data.get('num_heads') else 12
        self.d_model: int = data['d_model'] if data.get('d_model') else 768
        self.dim_feedforward = data['dim_feedforward'] if data.get('dim_feedforward') else 2048
        self.dropout = 0.1 if data.get('dropout') is None else float(data['dropout'])
        self.position_length = data['position_length'] if data.get('position_length') else 512
        self.min_length = data['min_length'] if data.get("min_length") else 90
        self.num_experts = data['num_experts'] if data.get('num_experts') else 12
        self.topk_experts = data['topk_experts'] if data.get('topk_experts') else 2
        self.num_groups = data['num_groups'] if data.get('num_groups') else 1
        self.topk_groups = data['topk_groups'] if data.get('topk_groups') else 1
        self.route_scale = data['route_scale'] if data.get('route_scale') else 1
        self.score_type = data['score_type'] if data.get('score_type') else "softmax"
        self.use_moe_encoder = False if data.get('use_moe_encoder') is None else data['use_moe_encoder']
        self.use_moe_decoder = True if data.get('use_moe_decoder') is None else data['use_moe_decoder']
        self.is_not_flash = data.get("is_not_flash")
        self.use_silu = False if data.get('use_silu') is None else data['use_silu']
        self.use_rope = False if data.get('use_rope') is None else data['use_rope']
        self.use_cross_attention = False if data.get('use_cross_attention') is None else data['use_cross_attention']
        self.use_bias = True if data.get('use_bias') is None else data['use_bias']
        self.use_gate_bias = True if data.get('use_gate_bias') is None else data['use_gate_bias']

        self.normalize_type = "tanh" if data.get('norm_type') is None else data['norm_type']
        self.layer_arc: str = "normal" if data.get("layer_arc") is None else str(data["layer_arc"])

        self.use_attn_lora: bool = False if data.get('use_attn_lora') is None else data['use_attn_lora']
        self.use_gate_lora: bool = False if data.get('use_gate_lora') is None else data['use_gate_lora']
        self.use_ffn_lora: bool = False if data.get('use_ffn_lora') is None else data['use_ffn_lora']
        _shared_lora = data.get('use_shared_expert_lora')
        if _shared_lora is None:
            _shared_lora = data.get('use_shared_ffn_lora', False)
        self.use_shared_expert_lora: bool = bool(_shared_lora)
        self.lora_r = data['lora_r'] if data.get('lora_r') else 8
        self.lora_alpha = data['lora_alpha'] if data.get('lora_alpha') else 16

        # デバッグ用: Trueにすると観察用Attentionに切り替わりweightを保存する
        self.debug_attention: bool = False
        # 長系列マイクロバッチおよび外れ値 (Black MIDI 等) 向けの自動 Activation Checkpointing 発動閾値 (0 以下で無効)
        self.grad_checkpoint_tokens: int = (
            16384 if data.get("grad_checkpoint_tokens") is None else int(data["grad_checkpoint_tokens"])
        )
        self.depth_dim_divisor: int = (
            4
            if data.get("depth_dim_divisor") is None
            else _parse_positive_int_config(data["depth_dim_divisor"], "depth_dim_divisor")
        )
        self.depth_ffn_divisor: Optional[int] = (
            None
            if data.get("depth_ffn_divisor") is None
            else _parse_positive_int_config(data["depth_ffn_divisor"], "depth_ffn_divisor")
        )
        _ = self.depth_bottleneck

    @property
    def depth_bottleneck(self) -> DepthBottleneckSpec:
        return DepthBottleneckSpec(
            dim_divisor=getattr(self, "depth_dim_divisor", 4),
            ffn_divisor=getattr(self, "depth_ffn_divisor", None),
        )

    def build_depth_sublayer_args(self) -> "MORTMArgs":
        q_d_model, q_ffn, q_heads = self.depth_bottleneck.resolve_dims(
            d_model=self.d_model,
            dim_feedforward=self.dim_feedforward,
            num_heads=self.num_heads,
            use_rope=bool(getattr(self, "use_rope", False)),
        )
        q_args = copy.deepcopy(self)
        q_args.d_model = q_d_model
        q_args.dim_feedforward = q_ffn
        q_args.num_heads = q_heads
        return q_args

    def to_dict(self) -> Dict[str, Any]:
        """設定を JSON シリアライズ可能な辞書として返す。"""
        out = copy.deepcopy(getattr(self, "_raw_config", {}))
        out.update({
            "name": self.name,
            "vocab_size": int(self.vocab_size),
            "d_layer": int(self.d_layer),
            "e_layer": int(self.e_layer),
            "num_heads": int(self.num_heads),
            "d_model": int(self.d_model),
            "dim_feedforward": int(self.dim_feedforward),
            "dropout": float(self.dropout),
            "position_length": int(self.position_length),
            "min_length": int(self.min_length),
            "norm_type": str(self.normalize_type),
            "use_rope": bool(self.use_rope),
            "use_silu": bool(self.use_silu),
            "use_bias": bool(self.use_bias),
            "use_moe_decoder": bool(self.use_moe_decoder),
            "layer_arc": str(self.layer_arc),
        })
        if self.grad_checkpoint_tokens != 16384 or "grad_checkpoint_tokens" in out:
            out["grad_checkpoint_tokens"] = int(self.grad_checkpoint_tokens)
        spec = self.depth_bottleneck
        if spec.dim_divisor != 4 or "depth_dim_divisor" in out:
            out["depth_dim_divisor"] = int(spec.dim_divisor)
        if spec.ffn_divisor is not None:
            out["depth_ffn_divisor"] = int(spec.ffn_divisor)
        else:
            out.pop("depth_ffn_divisor", None)
        return out


PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
RVQ_TOKEN_OFFSET = 3

# 楽器条件付け（4スロット: Slot 0=Drums, Slot 1..3=Melodic Tracks）用の特殊トークン定数
INST_PROGRAM_OFFSET = 3          # MIDI Program 0..127 -> Token ID 3..130 (<INST_0> .. <INST_127>)
INST_DRUMS_TOKEN_ID = 131        # Drums Slot -> Token ID 131 (<INST_DRUMS>)
INST_EMPTY_TOKEN_ID = 132        # Empty Slot -> Token ID 132 (<INST_EMPTY>)
NUM_SLOT_TOKENS = 4              # Slot 0, Slot 1, Slot 2, Slot 3
INST_RVQ_TOKEN_OFFSET = 133      # 楽器トークン有効時の RVQ 開始オフセット (3 + 130)

SLOT_CODE_DRUMS = 128            # slots.npy 内での Drums 識別コード
SLOT_CODE_EMPTY = -1             # slots.npy 内での空スロット識別コード
OCTUPLE_DEFAULT_ATTR_SIZES = (16, 192, 4, 128, 312, 32)  # (bar, pos, slot, pitch, dur, vel) = 684
REMI_DEFAULT_ATTR_SIZES = (1, 192, 4, 128, 312, 32)      # (<BAR>, <POS>, <SLOT>, <PITCH>, <DUR>, <VEL>) = 669


def slot_code_to_token_id(code: int) -> int:
    """slots.npy のスロットコード (-1: 空, 0..127: Program, 128: Drums) を特殊トークンID (3..132) に変換する。"""
    c = int(code)
    if c == SLOT_CODE_DRUMS:
        return INST_DRUMS_TOKEN_ID
    if 0 <= c <= 127:
        return INST_PROGRAM_OFFSET + c
    if c == SLOT_CODE_EMPTY:
        return INST_EMPTY_TOKEN_ID
    raise ValueError(f"Invalid slot code {code}: expected -1 (empty), 0..127 (MIDI program), or 128 (drums).")


def token_id_to_slot_code(token_id: int) -> int:
    """楽器特殊トークンID (3..132) をスロットコード (-1, 0..127, 128) に逆変換する。"""
    tid = int(token_id)
    if tid == INST_DRUMS_TOKEN_ID:
        return SLOT_CODE_DRUMS
    if tid == INST_EMPTY_TOKEN_ID:
        return SLOT_CODE_EMPTY
    if INST_PROGRAM_OFFSET <= tid < INST_PROGRAM_OFFSET + 128:
        return tid - INST_PROGRAM_OFFSET
    raise ValueError(
        f"Token ID {token_id} is not a valid instrument token in [{INST_PROGRAM_OFFSET}, {INST_EMPTY_TOKEN_ID}]."
    )


class MORTM5Args(MORTMArgs):
    def __init__(self, json_directory: Union[str, os.PathLike, Dict[str, Any]] = "m4_grouped_shared"):
        super().__init__(json_directory)

        data: dict = resolve_mortm_config_dict(json_directory)
        self.name = str(data.get("name", "MORTM5"))
        self.tokenizer_key: Optional[str] = data.get("tokenizer_key")

        # MORTM5 の Transformer デコーダ標準設定（JSON未指定時は RMSNorm + RoPE + SwiGLU Dense を既定とする）
        if data.get("use_moe_decoder") is None:
            self.use_moe_decoder = False
        if data.get("norm_type") is None:
            self.normalize_type = "rmsnorm"
        if data.get("use_rope") is None:
            self.use_rope = True
        if data.get("use_silu") is None:
            self.use_silu = True
        if data.get("use_bias") is None:
            self.use_bias = False

        self.roll_w = 24 if data.get("roll_w") is None else int(data["roll_w"])
        self.roll_h = 128 if data.get("roll_h") is None else int(data["roll_h"])
        self.track_size = 4 if data.get("track_size") is None else int(data["track_size"])
        self.first_channel = 64 if data.get("first_channel") is None else int(data["first_channel"])
        self.max_channel = 256 if data.get("max_channel") is None else int(data["max_channel"])
        self.bottle_channel = 128 if data.get("bottle_channel") is None else int(data["bottle_channel"])
        raw_extra_bottle = data.get("extra_bottle_blocks")
        self.extra_bottle_blocks: int = (
            0
            if raw_extra_bottle is None
            else _parse_non_negative_int_config(raw_extra_bottle, "extra_bottle_blocks")
        )
        self.encoder_wout = 512 if data.get("encoder_wout") is None else int(data["encoder_wout"])
        self.vq_groups = 4 if data.get("vq_groups") is None else int(data["vq_groups"])
        self.encoder_layer = 2 if data.get("encoder_layer") is None else int(data["encoder_layer"])
        self.vq_layers = int(data.get("vq_layers", self.encoder_layer))
        raw_vq_type = data.get("vq_type")
        self.vq_type: str = "grouped" if raw_vq_type is None else _parse_vq_type_config(raw_vq_type)
        raw_quantizer_dropout = data.get("quantizer_dropout")
        self.quantizer_dropout: float = (
            0.0
            if raw_quantizer_dropout is None
            else _parse_unit_float_config(raw_quantizer_dropout, "quantizer_dropout")
        )
        self.codebook_size = 1024 if data.get("codebook_size") is None else int(data["codebook_size"])
        self.use_pre_vq_norm = True if data.get("use_pre_vq_norm") is None else bool(data["use_pre_vq_norm"])
        raw_vel_bins = data.get("onset_velocity_bins")
        self.onset_velocity_bins: int = (
            0 if raw_vel_bins is None else _parse_onset_velocity_bins_config(raw_vel_bins)
        )
        raw_depth_input_mode = data.get("depth_input_mode")
        self.depth_input_mode: str = (
            "prev" if raw_depth_input_mode is None else _parse_depth_input_mode_config(raw_depth_input_mode)
        )
        raw_coarse_layers = data.get("coarse_temp_layers")
        self.coarse_temp_layers: int = (
            1 if raw_coarse_layers is None else _parse_positive_int_config(raw_coarse_layers, "coarse_temp_layers")
        )

        self.pad_token_id = PAD_TOKEN_ID
        self.bos_token_id = BOS_TOKEN_ID
        self.eos_token_id = EOS_TOKEN_ID
        if data.get("position_length") is None:
            self.position_length = 4096

        self.model_mode: str = str(data.get("model_mode", "flat"))
        if self.model_mode not in ("flat", "grouped", "chunk", "octuple", "remi"):
            raise ValueError(
                f"model_mode must be 'flat', 'grouped', 'chunk', 'octuple', or 'remi', got {self.model_mode}"
            )

        self.octuple_attr_sizes: tuple[int, ...] = tuple(
            int(x) for x in data.get("octuple_attr_sizes", OCTUPLE_DEFAULT_ATTR_SIZES)
        )
        self.remi_attr_sizes: tuple[int, ...] = tuple(
            int(x) for x in data.get("remi_attr_sizes", REMI_DEFAULT_ATTR_SIZES)
        )
        if self.model_mode == "octuple":
            default_tuple_size = len(self.octuple_attr_sizes)
        elif self.model_mode == "remi":
            default_tuple_size = 1
        else:
            default_tuple_size = self.vq_groups
        self.tuple_size: int = int(data.get("tuple_size", default_tuple_size))
        if self.model_mode == "octuple" and data.get("vq_groups") is None:
            self.vq_groups = self.tuple_size
        self.symbolic_vocab: bool = bool(
            data.get(
                "symbolic_vocab",
                self.model_mode in ("octuple", "remi")
                or str(self.tokenizer_key or "").lower() in {"octuple", "octuple_mmt", "remi", "multitrack_remi"},
            )
        )
        raw_codebook_dim = data.get("codebook_dim")
        if raw_codebook_dim is None:
            self.codebook_dim: int = (
                max(1, self.encoder_wout // self.vq_groups) if self.vq_groups > 0 else 1
            )
        else:
            self.codebook_dim = _parse_positive_int_config(raw_codebook_dim, "codebook_dim")
        if not self.symbolic_vocab and self.model_mode not in ("octuple", "remi"):
            self.vq_spec: Optional[MidiVisionVQSpec] = MidiVisionVQSpec(
                vq_type=self.vq_type,
                encoder_wout=self.encoder_wout,
                vq_groups=self.vq_groups,
                num_quantizers=self.encoder_layer,
                codebook_dim=self.codebook_dim,
                codebook_size=self.codebook_size,
                quantizer_dropout=self.quantizer_dropout,
                use_pre_vq_norm=self.use_pre_vq_norm,
                onset_velocity_bins=self.onset_velocity_bins,
            )
            self.backbone_spec: Optional[MidiVisionBackboneSpec] = MidiVisionBackboneSpec.from_args(self)
        else:
            self.vq_spec = None
            self.backbone_spec = None

        self.separate_rvq_layers: bool = bool(data.get("separate_rvq_layers", False))
        self.depth_layers: int = int(data.get("depth_layers", 4))
        self.freeze_backbone: bool = bool(data.get("freeze_backbone", False))
        self.use_instrument_tokens: bool = bool(
            data.get("use_instrument_tokens", data.get("token_offset") == INST_RVQ_TOKEN_OFFSET)
        )
        self._explicit_token_offset: Optional[int] = (
            int(data["token_offset"]) if data.get("token_offset") is not None else None
        )
        self._explicit_vocab_size: Optional[int] = (
            int(data["vocab_size"]) if data.get("vocab_size") is not None else None
        )
        self.recompute_vocab()

    @property
    def step_unit_width(self) -> int:
        if self.model_mode in ("flat", "remi"):
            return 1
        if self.model_mode == "octuple":
            return int(self.tuple_size)
        if self.model_mode == "chunk":
            return int(self.vq_layers) * int(self.vq_groups)
        return int(self.vq_groups)

    def recompute_vocab(self) -> int:
        """model_mode / separate_rvq_layers / use_instrument_tokens の変更に応じて token_offset と vocab_size を再計算して返す。"""
        cur_mode = getattr(self, "model_mode", "flat")
        if cur_mode in ("octuple", "remi"):
            attr_tuple = (
                getattr(self, "octuple_attr_sizes", OCTUPLE_DEFAULT_ATTR_SIZES)
                if cur_mode == "octuple"
                else getattr(self, "remi_attr_sizes", REMI_DEFAULT_ATTR_SIZES)
            )
            attr_sum = int(sum(int(s) for s in attr_tuple))
            self.rvq_vocab_size = attr_sum
            if getattr(self, "use_instrument_tokens", False):
                self.token_offset = (
                    max(INST_RVQ_TOKEN_OFFSET, int(self._explicit_token_offset))
                    if getattr(self, "_explicit_token_offset", None) is not None
                    else INST_RVQ_TOKEN_OFFSET
                )
            elif getattr(self, "_explicit_token_offset", None) is not None:
                self.token_offset = int(self._explicit_token_offset)
            else:
                self.token_offset = RVQ_TOKEN_OFFSET
            min_vocab = int(self.token_offset + attr_sum)
            if getattr(self, "_explicit_vocab_size", None) is not None and int(self._explicit_vocab_size) >= min_vocab:
                self.vocab_size = int(self._explicit_vocab_size)
            else:
                self.vocab_size = min_vocab
            return self.vocab_size

        layer_factor = self.vq_layers if getattr(self, "separate_rvq_layers", False) else 1
        self.rvq_vocab_size = int(layer_factor * self.vq_groups * self.codebook_size)

        if getattr(self, "use_instrument_tokens", False):
            self.token_offset = (
                max(INST_RVQ_TOKEN_OFFSET, int(self._explicit_token_offset))
                if getattr(self, "_explicit_token_offset", None) is not None
                else INST_RVQ_TOKEN_OFFSET
            )
        elif getattr(self, "_explicit_token_offset", None) is not None and int(self._explicit_token_offset) < INST_RVQ_TOKEN_OFFSET:
            self.token_offset = int(self._explicit_token_offset)
        elif getattr(self, "_explicit_vocab_size", None) is not None and not getattr(self, "separate_rvq_layers", False):
            self.token_offset = max(0, int(self._explicit_vocab_size) - self.rvq_vocab_size)
        else:
            self.token_offset = RVQ_TOKEN_OFFSET

        if getattr(self, "symbolic_vocab", False) and getattr(self, "_explicit_vocab_size", None) is not None:
            self.vocab_size = int(self._explicit_vocab_size)
        elif (
            getattr(self, "_explicit_vocab_size", None) is not None
            and not getattr(self, "separate_rvq_layers", False)
            and not getattr(self, "use_instrument_tokens", False)
        ):
            self.vocab_size = int(self._explicit_vocab_size)
        else:
            self.vocab_size = int(self.token_offset + self.rvq_vocab_size)
        return self.vocab_size

    def to_dict(self) -> Dict[str, Any]:
        out = super().to_dict()
        out.update({
            "name": self.name,
            "tokenizer_key": self.tokenizer_key,
            "model_mode": self.model_mode,
            "tuple_size": int(self.tuple_size),
            "separate_rvq_layers": bool(self.separate_rvq_layers),
            "use_instrument_tokens": bool(self.use_instrument_tokens),
            "token_offset": int(self.token_offset),
            "vocab_size": int(self.vocab_size),
            "vq_groups": int(self.vq_groups),
            "vq_layers": int(self.vq_layers),
            "encoder_layer": int(self.encoder_layer),
            "encoder_wout": int(self.encoder_wout),
            "codebook_size": int(self.codebook_size),
            "roll_w": int(self.roll_w),
            "roll_h": int(self.roll_h),
            "track_size": int(self.track_size),
            "first_channel": int(self.first_channel),
            "max_channel": int(self.max_channel),
            "bottle_channel": int(self.bottle_channel),
            "use_pre_vq_norm": bool(self.use_pre_vq_norm),
        })
        if self.extra_bottle_blocks != 0 or "extra_bottle_blocks" in out:
            out["extra_bottle_blocks"] = int(self.extra_bottle_blocks)
        default_codebook_dim = self.encoder_wout // self.vq_groups if self.vq_groups > 0 else 0
        if self.vq_type != "grouped" or "vq_type" in out:
            out["vq_type"] = str(self.vq_type)
        if self.codebook_dim != default_codebook_dim or "codebook_dim" in out:
            out["codebook_dim"] = int(self.codebook_dim)
        if self.quantizer_dropout != 0.0 or "quantizer_dropout" in out:
            out["quantizer_dropout"] = float(self.quantizer_dropout)
        if self.onset_velocity_bins != 0 or "onset_velocity_bins" in out:
            out["onset_velocity_bins"] = int(self.onset_velocity_bins)
        if self.depth_input_mode != "prev" or "depth_input_mode" in out:
            out["depth_input_mode"] = str(self.depth_input_mode)
        if self.coarse_temp_layers != 1 or "coarse_temp_layers" in out:
            out["coarse_temp_layers"] = int(self.coarse_temp_layers)
        if self.model_mode == "octuple":
            out["octuple_attr_sizes"] = [int(x) for x in self.octuple_attr_sizes]
        if self.model_mode == "remi":
            out["remi_attr_sizes"] = [int(x) for x in self.remi_attr_sizes]
        if self.symbolic_vocab:
            out["symbolic_vocab"] = True
        if self.depth_layers != 4 or "depth_layers" in out:
            out["depth_layers"] = int(self.depth_layers)
        if self.freeze_backbone or "freeze_backbone" in out:
            out["freeze_backbone"] = bool(self.freeze_backbone)
        return out