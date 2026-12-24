#!/usr/bin/env python3
"""Convert prism-ml/Ternary-Bonsai-2 / 2.5 (prism_hadamard_qwen35) into binary .bq35 format."""
import argparse
import json
import pathlib
import struct
import numpy as np
from safetensors import safe_open

MAGIC = b"BQ350001"


def mlx_u32_to_swar_u32(w_u32: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(w_u32, dtype=np.uint32)
    out = np.zeros_like(u)
    for k in range(4):
        for j in range(4):
            src_elem = j * 4 + k
            out |= ((u >> (2 * src_elem)) & np.uint32(3)) << np.uint32(8 * k + 2 * j)
    return out


def write_q2_g128(fh, w_u32: np.ndarray, scales: np.ndarray, biases: np.ndarray) -> None:
    diff = float(np.max(np.abs(biases.astype(np.float32) + scales.astype(np.float32))))
    assert diff == 0.0, f"Expected symmetric ternary bias==-scale, got max|b+s|={diff}"
    sw = mlx_u32_to_swar_u32(w_u32)
    sc = np.ascontiguousarray(scales, dtype=np.float16)
    n, k16 = sw.shape
    k = k16 * 16
    assert sc.shape == (n, k // 128), f"Bad scale shape {sc.shape} for ({n}, {k})"
    fh.write(struct.pack("<II", n, k))
    fh.write(sw.tobytes())
    fh.write(sc.tobytes())


def write_f16(fh, arr: np.ndarray) -> None:
    fh.write(np.ascontiguousarray(arr, dtype=np.float16).tobytes())


def write_f32(fh, arr: np.ndarray) -> None:
    fh.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model_dir = pathlib.Path(args.model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["text_config"]
    blk_map = {m["path"]: int(m["block"]) for m in cfg["modules"]}

    num_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    inter = int(tc["intermediate_size"])
    nh = int(tc["num_attention_heads"])
    nkv = int(tc["num_key_value_heads"])
    hd = int(tc["head_dim"])
    nk = int(tc["linear_num_key_heads"])
    nv = int(tc["linear_num_value_heads"])
    dk = int(tc["linear_key_head_dim"])
    dv = int(tc["linear_value_head_dim"])
    conv_k = int(tc["linear_conv_kernel_dim"])
    vocab = int(tc["vocab_size"])
    tie_emb = 1 if tc.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True)) else 0
    if "tie_word_embeddings" in cfg and not cfg["tie_word_embeddings"]:
        tie_emb = 0
    eps = float(tc.get("rms_norm_eps", 1e-6))
    rp = tc["rope_parameters"]
    rope_theta = float(rp["rope_theta"])
    rotary_dim = int(round(hd * float(rp.get("partial_rotary_factor", 0.25))))
    eos_raw = tc.get("eos_token_id", 248044)
    eos = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)
    had_block = int(blk_map.get("model.embed_tokens", 512))
    layer_types = tc["layer_types"]
    assert len(layer_types) == num_layers

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with safe_open(str(model_dir / "model.safetensors"), framework="np") as sf, open(out_path, "wb") as fh:
        # 80-byte header
        hdr = struct.pack(
            "<8s15Iff",
            MAGIC, 1, num_layers, hidden, inter, nh, nkv, hd,
            nk, nv, dk, dv, conv_k, vocab, tie_emb, had_block,
            eps, rope_theta,
        )
        # append rotary_dim, eos
        hdr += struct.pack("<II", rotary_dim, eos)
        assert len(hdr) == 84
        fh.write(hdr)
        # layer_is_linear flags [num_layers] bytes
        flags = bytes(1 if lt == "linear_attention" else 0 for lt in layer_types)
        fh.write(flags)

        # Tied/untied embed_tokens & final_norm (& lm_head if untied)
        write_q2_g128(
            fh,
            sf.get_tensor("language_model.model.embed_tokens.weight"),
            sf.get_tensor("language_model.model.embed_tokens.scales"),
            sf.get_tensor("language_model.model.embed_tokens.biases"),
        )
        write_f16(fh, sf.get_tensor("language_model.model.embed_tokens.signs"))
        write_f16(fh, sf.get_tensor("language_model.model.norm.weight"))
        if tie_emb == 0:
            write_q2_g128(
                fh,
                sf.get_tensor("language_model.lm_head.weight"),
                sf.get_tensor("language_model.lm_head.scales"),
                sf.get_tensor("language_model.lm_head.biases"),
            )
            write_f16(fh, sf.get_tensor("language_model.lm_head.signs"))

        for i, lt in enumerate(layer_types):
            wp = f"language_model.model.layers.{i}"
            write_f16(fh, sf.get_tensor(f"{wp}.input_layernorm.weight"))
            write_f16(fh, sf.get_tensor(f"{wp}.post_attention_layernorm.weight"))
            if lt == "linear_attention":
                la = f"{wp}.linear_attn"
                write_f16(fh, sf.get_tensor(f"{la}.in_proj_qkv.signs"))
                assert np.array_equal(sf.get_tensor(f"{la}.in_proj_qkv.signs"), sf.get_tensor(f"{la}.in_proj_z.signs"))
                write_q2_g128(fh, sf.get_tensor(f"{la}.in_proj_qkv.weight"), sf.get_tensor(f"{la}.in_proj_qkv.scales"), sf.get_tensor(f"{la}.in_proj_qkv.biases"))
                write_q2_g128(fh, sf.get_tensor(f"{la}.in_proj_z.weight"), sf.get_tensor(f"{la}.in_proj_z.scales"), sf.get_tensor(f"{la}.in_proj_z.biases"))
                write_f16(fh, sf.get_tensor(f"{la}.in_proj_a.weight"))
                write_f16(fh, sf.get_tensor(f"{la}.in_proj_b.weight"))
                write_f32(fh, sf.get_tensor(f"{la}.conv1d.weight").squeeze(-1)) # [conv_dim, conv_k]
                write_f32(fh, sf.get_tensor(f"{la}.A_log"))
                write_f32(fh, sf.get_tensor(f"{la}.dt_bias"))
                write_f16(fh, sf.get_tensor(f"{la}.norm.weight"))
                write_f16(fh, sf.get_tensor(f"{la}.out_proj.signs"))
                write_q2_g128(fh, sf.get_tensor(f"{la}.out_proj.weight"), sf.get_tensor(f"{la}.out_proj.scales"), sf.get_tensor(f"{la}.out_proj.biases"))
            else:
                sa = f"{wp}.self_attn"
                assert np.array_equal(sf.get_tensor(f"{sa}.q_proj.signs"), sf.get_tensor(f"{sa}.k_proj.signs"))
                assert np.array_equal(sf.get_tensor(f"{sa}.q_proj.signs"), sf.get_tensor(f"{sa}.v_proj.signs"))
                write_f16(fh, sf.get_tensor(f"{sa}.q_proj.signs"))
                write_q2_g128(fh,
                    np.concatenate([sf.get_tensor(f"{sa}.{p}.weight") for p in ("q_proj", "k_proj", "v_proj")], axis=0),
                    np.concatenate([sf.get_tensor(f"{sa}.{p}.scales") for p in ("q_proj", "k_proj", "v_proj")], axis=0),
                    np.concatenate([sf.get_tensor(f"{sa}.{p}.biases") for p in ("q_proj", "k_proj", "v_proj")], axis=0))
                write_f16(fh, sf.get_tensor(f"{sa}.q_norm.weight"))
                write_f16(fh, sf.get_tensor(f"{sa}.k_norm.weight"))
                write_f16(fh, sf.get_tensor(f"{sa}.o_proj.signs"))
                write_q2_g128(fh, sf.get_tensor(f"{sa}.o_proj.weight"), sf.get_tensor(f"{sa}.o_proj.scales"), sf.get_tensor(f"{sa}.o_proj.biases"))

            mp = f"{wp}.mlp"
            assert np.array_equal(sf.get_tensor(f"{mp}.gate_proj.signs"), sf.get_tensor(f"{mp}.up_proj.signs"))
            write_f16(fh, sf.get_tensor(f"{mp}.gate_proj.signs"))
            write_q2_g128(fh,
                np.concatenate([sf.get_tensor(f"{mp}.{p}.weight") for p in ("gate_proj", "up_proj")], axis=0),
                np.concatenate([sf.get_tensor(f"{mp}.{p}.scales") for p in ("gate_proj", "up_proj")], axis=0),
                np.concatenate([sf.get_tensor(f"{mp}.{p}.biases") for p in ("gate_proj", "up_proj")], axis=0))
            write_f16(fh, sf.get_tensor(f"{mp}.down_proj.signs"))
            write_q2_g128(fh, sf.get_tensor(f"{mp}.down_proj.weight"), sf.get_tensor(f"{mp}.down_proj.scales"), sf.get_tensor(f"{mp}.down_proj.biases"))
            if (i + 1) % 8 == 0 or i == 0:
                print(f"  Converted layer {i + 1}/{num_layers} ({lt})")

    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e9:.2f} GB) | had_block={had_block} tie={tie_emb} rotary_dim={rotary_dim}")


if __name__ == "__main__":
    main()
