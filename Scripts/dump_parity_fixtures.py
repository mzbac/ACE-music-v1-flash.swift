"""Export numerical parity fixtures from the upstream Python MLX backend to .safetensors.

Usage:
  python Scripts/dump_parity_fixtures.py --mode synthetic --out Tests/Fixtures/synthetic [--upstream /path/to/ACE-Music-V1-Flash]
  python Scripts/dump_parity_fixtures.py --mode full --models /path/to/models --out Tests/Fixtures/full [--upstream /path/to/ACE-Music-V1-Flash]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _ensure_upstream_on_path(explicit_upstream: Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit_upstream is not None:
        candidates.append(explicit_upstream.expanduser())
    env_upstream = os.environ.get("ACEMUSIC_UPSTREAM_DIR", "").strip()
    if env_upstream:
        candidates.append(Path(env_upstream).expanduser())
    candidates.append(Path(__file__).resolve().parents[1] / "upstream")

    for c in candidates:
        resolved = c.resolve()
        if (resolved / "acemusic").is_dir():
            if str(resolved) not in sys.path:
                sys.path.insert(0, str(resolved))
            return resolved
    raise RuntimeError(
        "Could not locate upstream ACE-Music-V1-Flash checkout. "
        "Pass --upstream /path/to/ACE-Music-V1-Flash or set ACEMUSIC_UPSTREAM_DIR."
    )


def dump_synthetic(out_dir: Path, upstream_dir: Path | None = None) -> None:
    _ensure_upstream_on_path(upstream_dir)
    from acemusic.backend.mlx.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.backend.mlx.dit import Tower, _apg, _apply_refiner
    from acemusic.lm.flash_loop import Model as LoopModel, ModelArgs as LoopModelArgs
    from acemusic.solver import ab3
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from mlx_lm.models.cache import ArraysCache, KVCache

    out_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(1234)

    # ------------------------------------------------------------------
    # 1. Synthetic Gate 1: Looped Qwen3.5 LM at loop_depth = 1, 2, 3
    # ------------------------------------------------------------------
    lm_dir = out_dir / "lm_synth"
    (lm_dir / "loop").mkdir(parents=True, exist_ok=True)

    hidden = 64
    inter = 128
    vocab = 256
    text_cfg = {
        "model_type": "qwen3_5_text",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "full_attention_interval": 4,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
        },
    }
    lm_cfg = {
        "model_type": "qwen3_5",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "tie_word_embeddings": True,
        "text_config": text_cfg,
    }
    (lm_dir / "config.json").write_text(json.dumps(lm_cfg, indent=2))
    (lm_dir / "loop" / "config.json").write_text(
        json.dumps({"layout": [8, 8, 8], "depth": 2, "injection": "orthoinj", "ortho_eps": 1e-6})
    )

    # Create deterministic BF16 weights matching HF checkpoint layout (conv1d [C, 1, K], zero-centered norms).
    rng = np.random.default_rng(42)

    def rand_bf16(shape, scale=0.05):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        return mx.array(arr).astype(mx.bfloat16)

    lm_weights: dict[str, mx.array] = {
        "model.language_model.embed_tokens.weight": rand_bf16((vocab, hidden), 0.1),
        "model.language_model.norm.weight": rand_bf16((hidden,), 0.05),
    }
    for i in range(24):
        p = f"model.language_model.layers.{i}"
        lm_weights[f"{p}.input_layernorm.weight"] = rand_bf16((hidden,), 0.05)
        lm_weights[f"{p}.post_attention_layernorm.weight"] = rand_bf16((hidden,), 0.05)
        lm_weights[f"{p}.mlp.gate_proj.weight"] = rand_bf16((inter, hidden))
        lm_weights[f"{p}.mlp.up_proj.weight"] = rand_bf16((inter, hidden))
        lm_weights[f"{p}.mlp.down_proj.weight"] = rand_bf16((hidden, inter))
        if (i + 1) % 4 == 0:
            lm_weights[f"{p}.self_attn.q_proj.weight"] = rand_bf16((4 * 32 * 2, hidden))
            lm_weights[f"{p}.self_attn.k_proj.weight"] = rand_bf16((2 * 32, hidden))
            lm_weights[f"{p}.self_attn.v_proj.weight"] = rand_bf16((2 * 32, hidden))
            lm_weights[f"{p}.self_attn.o_proj.weight"] = rand_bf16((hidden, 4 * 32))
            lm_weights[f"{p}.self_attn.q_norm.weight"] = rand_bf16((32,), 0.05)
            lm_weights[f"{p}.self_attn.k_norm.weight"] = rand_bf16((32,), 0.05)
        else:
            conv_dim = 4 * 32 * 2 + 4 * 32
            lm_weights[f"{p}.linear_attn.conv1d.weight"] = rand_bf16((conv_dim, 1, 4))
            lm_weights[f"{p}.linear_attn.in_proj_qkv.weight"] = rand_bf16((conv_dim, hidden))
            lm_weights[f"{p}.linear_attn.in_proj_z.weight"] = rand_bf16((4 * 32, hidden))
            lm_weights[f"{p}.linear_attn.in_proj_b.weight"] = rand_bf16((4, hidden))
            lm_weights[f"{p}.linear_attn.in_proj_a.weight"] = rand_bf16((4, hidden))
            lm_weights[f"{p}.linear_attn.dt_bias"] = rand_bf16((4,), 0.1)
            lm_weights[f"{p}.linear_attn.A_log"] = mx.array(rng.uniform(-2.0, 0.5, (4,)).astype(np.float32))
            lm_weights[f"{p}.linear_attn.norm.weight"] = mx.ones((32,), dtype=mx.bfloat16) + rand_bf16((32,), 0.05)
            lm_weights[f"{p}.linear_attn.out_proj.weight"] = rand_bf16((hidden, 4 * 32))

    mx.save_safetensors(str(lm_dir / "model.safetensors"), lm_weights)

    loop_weights = {
        "projection.weight": rand_bf16((hidden, hidden), 0.05),
        "dt_bias": mx.array(rng.standard_normal((1,)).astype(np.float32) * 0.2),
        "log_a": mx.array(rng.standard_normal((1,)).astype(np.float32) * 0.2),
    }
    mx.save_safetensors(str(lm_dir / "loop" / "weights.safetensors"), loop_weights)

    import os
    input_ids = mx.array(rng.integers(0, vocab, size=(1, 16), dtype=np.int32))
    next_token = mx.array(rng.integers(0, vocab, size=(1, 1), dtype=np.int32))
    gate1_out: dict[str, mx.array] = {
        "input_ids": input_ids,
        "next_token": next_token,
    }

    for depth in (1, 2, 3):
        os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
        args = LoopModelArgs.from_dict({**lm_cfg, "checkpoint": str(lm_dir)})
        model = LoopModel(args)
        sanitized = model.sanitize(dict(lm_weights))
        model.load_weights(list(sanitized.items()), strict=True)
        mx.eval(model.parameters())

        # Full sequence without cache
        logits = model(input_ids)
        # Cached prefill + 1-token decode step
        caches = model.make_cache()
        prefill_logits = model(input_ids, cache=caches)
        step_logits = model(next_token, cache=caches)
        mx.eval(logits, prefill_logits, step_logits)
        gate1_out[f"logits_depth_{depth}"] = logits.astype(mx.float32)
        gate1_out[f"prefill_depth_{depth}"] = prefill_logits.astype(mx.float32)
        gate1_out[f"step_depth_{depth}"] = step_logits.astype(mx.float32)

    mx.save_safetensors(str(out_dir / "gate1_lm_synthetic.safetensors"), gate1_out)

    # ------------------------------------------------------------------
    # 2. Synthetic Gate 2: DiT Tower + Refiner + APG + AB3 Solver
    # ------------------------------------------------------------------
    dit_cfg = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 2048,
        "rope_parameters": {"type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
    }
    tower_weights: dict[str, mx.array] = {}
    for i in range(4):
        p = f"layers.{i}"
        tower_weights[f"{p}.input_layernorm.weight"] = rand_bf16((64,), 0.05)
        tower_weights[f"{p}.post_attention_layernorm.weight"] = rand_bf16((64,), 0.05)
        tower_weights[f"{p}.mlp.gate_proj.weight"] = rand_bf16((128, 64))
        tower_weights[f"{p}.mlp.up_proj.weight"] = rand_bf16((128, 64))
        tower_weights[f"{p}.mlp.down_proj.weight"] = rand_bf16((64, 128))
        if (i + 1) % 4 == 0:
            tower_weights[f"{p}.self_attn.q_proj.weight"] = rand_bf16((4 * 32 * 2, 64))
            tower_weights[f"{p}.self_attn.k_proj.weight"] = rand_bf16((2 * 32, 64))
            tower_weights[f"{p}.self_attn.v_proj.weight"] = rand_bf16((2 * 32, 64))
            tower_weights[f"{p}.self_attn.o_proj.weight"] = rand_bf16((64, 4 * 32))
            tower_weights[f"{p}.self_attn.q_norm.weight"] = rand_bf16((32,), 0.05)
            tower_weights[f"{p}.self_attn.k_norm.weight"] = rand_bf16((32,), 0.05)
        else:
            cdim = 4 * 32 * 2 + 4 * 32
            tower_weights[f"{p}.linear_attn.conv1d.weight"] = rand_bf16((cdim, 1, 4))
            tower_weights[f"{p}.linear_attn.in_proj_qkv.weight"] = rand_bf16((cdim, 64))
            tower_weights[f"{p}.linear_attn.in_proj_z.weight"] = rand_bf16((4 * 32, 64))
            tower_weights[f"{p}.linear_attn.in_proj_b.weight"] = rand_bf16((4, 64))
            tower_weights[f"{p}.linear_attn.in_proj_a.weight"] = rand_bf16((4, 64))
            tower_weights[f"{p}.linear_attn.dt_bias"] = rand_bf16((4,), 0.1)
            tower_weights[f"{p}.linear_attn.A_log"] = mx.array(rng.uniform(-2.0, 0.5, (4,)).astype(np.float32))
            tower_weights[f"{p}.linear_attn.norm.weight"] = mx.ones((32,), dtype=mx.bfloat16) + rand_bf16((32,), 0.05)
            tower_weights[f"{p}.linear_attn.out_proj.weight"] = rand_bf16((64, 4 * 32))
    norm_w = rand_bf16((64,), 0.05)
    tower = Tower(dit_cfg, dict(tower_weights), norm=norm_w, bidirectional=False)
    dit_x = rand_bf16((1, 20, 64), 0.3)
    dit_out = tower.forward(dit_x, "causal")

    # Test APG & AB3 ODE on deterministic linear velocity field
    cond_v = rand_bf16((20, 128), 0.2)
    uncond_v = rand_bf16((20, 128), 0.2)
    prev_m = rand_bf16((20, 128), 0.1)
    valid_m = mx.ones((20, 1), dtype=mx.bool_)
    valid_m[16:] = False
    apg_guided, apg_delta = _apg(cond_v, uncond_v, prev_m, valid_m, -0.75, 0.0, 2.5, 2.0)

    noise0 = mx.array(rng.standard_normal((20, 128)).astype(np.float32))
    grid = mx.linspace(1.0, 0.0, 16).tolist()
    mom = mx.zeros((20, 128), dtype=mx.float32)

    def toy_vel(x, t, step, midpoint):
        return (x * 0.7 - cond_v.astype(mx.float32) * (1.0 + 0.5 * t)) * valid_m.astype(mx.float32)

    def toy_upd(s, v, d):
        r = s - d * v
        mx.eval(r)
        return r

    ode_out = ab3(noise0, grid, toy_vel, toy_upd)
    mx.eval(dit_out, apg_guided, apg_delta, ode_out)

    gate2_out = {
        **{f"tower.{k}": v for k, v in tower_weights.items()},
        "tower.final_norm.weight": norm_w,
        "dit_x": dit_x,
        "dit_out": dit_out.astype(mx.float32),
        "apg_cond": cond_v,
        "apg_uncond": uncond_v,
        "apg_prev": prev_m,
        "apg_valid": valid_m.astype(mx.int32),
        "apg_guided": apg_guided,
        "apg_delta": apg_delta,
        "ab3_noise": noise0,
        "ab3_out": ode_out,
    }
    mx.save_safetensors(str(out_dir / "gate2_dit_synthetic.safetensors"), gate2_out)

    # ------------------------------------------------------------------
    # 3. Synthetic Gate 3: Spectral Audio Decoder + iSTFT
    # ------------------------------------------------------------------
    dec_dir = out_dir / "decoder_synth"
    dec_dir.mkdir(parents=True, exist_ok=True)
    w = 16
    dec_cfg = {
        "width": w,
        "latent_channels": 128,
        "fft_size": 4096,
        "hop_size": 480,
        "samples_per_latent": 1920,
        "chunk_frames": 16,
        "chunk_overlap": 4,
    }
    (dec_dir / "config.json").write_text(json.dumps(dec_cfg))

    def rand_f16(shape, scale=0.05):
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.float16)

    dec_weights: dict[str, mx.array] = {
        "bottleneck_block.act.alpha": mx.ones((128,), dtype=mx.float16),
        "bottleneck_block.act.inverse_beta": mx.ones((128,), dtype=mx.float16) * 0.5,
        "bottleneck_block.conv1.weight": rand_f16((8 * w * 8, 128)),
        "bottleneck_block.conv1.bias": rand_f16((8 * w * 8,)),
        "bottleneck_block.act2.alpha": mx.ones((8 * w * 8,), dtype=mx.float16),
        "bottleneck_block.act2.inverse_beta": mx.ones((8 * w * 8,), dtype=mx.float16) * 0.5,
        "bottleneck_block.conv2.weight": rand_f16((8 * w * 8, 8 * w * 8)),
        "bottleneck_block.conv2.bias": rand_f16((8 * w * 8,)),
        "bottleneck_block.shortcut.weight": rand_f16((8 * w * 8, 128)),
        "bottleneck_block.shortcut.bias": rand_f16((8 * w * 8,)),
    }

    def add_res_block(prefix: str, in_ch: int, out_ch: int, freq_bins: int, stride: tuple[int, int]):
        kt = 3 if stride[0] == 1 else stride[0] * 2
        kf = 3 if stride[1] == 1 else stride[1] * 2
        dec_weights[f"{prefix}.projection.weight"] = rand_f16((out_ch, in_ch))
        dec_weights[f"{prefix}.projection.bias"] = rand_f16((out_ch,))
        dec_weights[f"{prefix}.act.alpha"] = mx.ones((freq_bins,), dtype=mx.float16)
        dec_weights[f"{prefix}.act.inverse_beta"] = mx.ones((freq_bins,), dtype=mx.float16) * 0.5
        dec_weights[f"{prefix}.conv1.weight"] = rand_f16((out_ch, 3, 3, in_ch))
        dec_weights[f"{prefix}.conv1.bias"] = rand_f16((out_ch,))
        dec_weights[f"{prefix}.transposed_conv.weight"] = rand_f16((out_ch, kt, kf, out_ch))
        dec_weights[f"{prefix}.transposed_conv.bias"] = rand_f16((out_ch,))

    # pre_split_block: [B, F, 8, 8*w] -> [B, F, 8, 16*w], then split into 2 halves of 8*w channels
    add_res_block("pre_split_block", 8 * w, 16 * w, 8, (1, 1))
    strides = ((2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2))
    freq = 8
    ch = 8 * w
    for idx, st in enumerate(strides):
        out_ch = max(4, ch // 2) if idx in (1, 4, 6) else ch
        add_res_block(f"decoder_stream.{idx}", ch, out_ch, freq, st)
        freq *= st[1]
        ch = out_ch
    # freq is now 8 * 256 = 2048
    dec_weights["output_conv.weight"] = rand_f16((2, 7, 7, ch))
    dec_weights["output_conv.bias"] = rand_f16((2,))
    mx.save_safetensors(str(dec_dir / "weights.safetensors"), dec_weights)

    decoder = AceMusicFlashAudioDecoder(dec_dir, dtype=mx.float32)
    latent = mx.array(rng.standard_normal((22, 128)).astype(np.float32) * 0.25)
    pcm = decoder.decode(latent)
    mx.eval(pcm)
    mx.save_safetensors(
        str(out_dir / "gate3_decoder_synthetic.safetensors"),
        {"latent": latent, "pcm": pcm},
    )
    print(f"Exported synthetic parity fixtures to {out_dir}")


def dump_full(models_dir: Path, out_dir: Path, upstream_dir: Path | None = None) -> None:
    upstream_root = _ensure_upstream_on_path(upstream_dir)
    from acemusic.backend.mlx.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.backend.mlx.dit import AceMusicFlashDiT
    from acemusic.lm.flash_loop import Model as LoopModel, ModelArgs as LoopModelArgs
    from mlx_lm import load as lm_load

    out_dir.mkdir(parents=True, exist_ok=True)

    # Gate 1: Looped LM logits on fixed [1, 64] sequence at loop_depth = 1, 2, 3
    lm_path = models_dir / "lm"
    prompt_ids = mx.array([[100 + (i * 17) % 1000 for i in range(64)]], dtype=mx.int32)
    gate1_tensors: dict[str, mx.array] = {"input_ids": prompt_ids}
    for depth in (1, 2, 3):
        os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
        model, _ = lm_load(
            str(lm_path),
            trust_remote_code=True,
            model_config={
                "model_file": str(upstream_root / "acemusic" / "lm" / "flash_loop.py"),
                "checkpoint": str(lm_path),
            },
        )
        logits = model(prompt_ids)
        mx.eval(logits)
        gate1_tensors[f"logits_depth_{depth}"] = logits.astype(mx.float32)
        del model
        mx.clear_cache()
    mx.save_safetensors(str(out_dir / "gate1_lm_full.safetensors"), gate1_tensors)

    # Gate 2: DiT Single Step & Full 15-Step AB3 ODE
    os.environ["ACEMUSIC_WEIGHT_BITS"] = "16"
    dit = AceMusicFlashDiT(models_dir / "dit")
    rng = np.random.default_rng(2026)
    music_tokens = [int(x) for x in rng.integers(0, 32768, size=(128,))]
    condition = {
        "caption": "Warm acoustic piano trio with upright bass and brushed drums",
        "lyrics": "[Instrumental]",
        "duration_seconds": 5.12,
        "bpm": 110,
        "timesignature": "4",
        "keyscale": "C major",
        "vocal_language": "zxx",
    }
    noise = mx.array(rng.standard_normal((128, 128)).astype(np.float32))
    # Single ODE step
    single_latent, _ = dit.generate(
        music_tokens,
        condition,
        mx.zeros((0, 128), dtype=mx.float32),
        seed=42,
        redo=0,
        steps=1,
        scale=1.0,
        sampler="euler",
        noise=noise,
        full_context=True,
    )
    # Full 15-step AB3 ODE
    full_latent, _ = dit.generate(
        music_tokens,
        condition,
        mx.zeros((0, 128), dtype=mx.float32),
        seed=42,
        redo=0,
        steps=15,
        scale=1.0,
        sampler="ab3",
        noise=noise,
        full_context=True,
    )
    mx.eval(single_latent, full_latent)
    mx.save_safetensors(
        str(out_dir / "gate2_dit_full.safetensors"),
        {
            "music_tokens": mx.array(music_tokens, dtype=mx.int32),
            "noise": noise,
            "single_step_latent": single_latent.astype(mx.float32),
            "full_ode_latent": full_latent.astype(mx.float32),
        },
    )
    (out_dir / "gate2_condition.json").write_text(json.dumps(condition, indent=2))
    del dit
    mx.clear_cache()

    # Gate 3: Audio Decoder 48 kHz Stereo Waveform
    decoder = AceMusicFlashAudioDecoder(models_dir / "decoder", dtype=mx.float16)
    pcm = decoder.decode(full_latent)
    mx.eval(pcm)
    mx.save_safetensors(
        str(out_dir / "gate3_decoder_full.safetensors"),
        {"latent": full_latent.astype(mx.float32), "pcm": pcm.astype(mx.float32)},
    )
    print(f"Exported full-checkpoint parity fixtures to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "full"), required=True)
    parser.add_argument("--models", type=Path, help="Path to downloaded models/ directory (for --mode full)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--upstream",
        type=Path,
        help="Path to upstream ACE-Music-V1-Flash Python repository (or set ACEMUSIC_UPSTREAM_DIR)",
    )
    args = parser.parse_args()
    if args.mode == "synthetic":
        dump_synthetic(args.out, upstream_dir=args.upstream)
    else:
        if not args.models:
            parser.error("--models is required for --mode full")
        dump_full(args.models, args.out, upstream_dir=args.upstream)


if __name__ == "__main__":
    main()
