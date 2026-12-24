#!/usr/bin/env python3
"""Convert prism-ml/Ternary-Bonsai-1.7B-mlx-2bit (Qwen3, group-128) into LazyOctopus .loct v2."""
import argparse
import json
import math
import pathlib
import struct
import numpy as np
from safetensors import safe_open

MAGIC = b"LOCT0001"


def mlx_u32_to_swar_u32(w_u32: np.ndarray) -> np.ndarray:
    """Repack MLX 2-bit uint32 (bits 2*i = elem i, i=0..15) into SWAR uint32:
    byte c (c=0..3) holds elems {c, c+4, c+8, c+12} at bit positions {0,2,4,6}
    Wait: our kernel reads (u >> (2*j)) & 0x03030303u -> byte c holds {c*4+j}!
    So byte c holds elems {4*c+0, 4*c+1, 4*c+2, 4*c+3} at shifts {0,2,4,6} ->
    that IS identical to MLX's native uint32 layout! Verify:
      (u >> 0) & 0x03030303u -> bytes [elem0, elem4, elem8, elem12] (non-contiguous!)
    So to make (u >> (2*j)) & 0x03030303u select [elem(4*j+0..3)]:
      byte k (k=0..3) must hold elem {4*0+k, 4*1+k, 4*2+k, 4*3+k} at bits {0,2,4,6}.
    """
    u = np.ascontiguousarray(w_u32, dtype=np.uint32)
    out = np.zeros_like(u)
    for k in range(4):        # byte index k -> xp[k]
        for j in range(4):    # shift 2*j -> j-th half4 within this u32
            src_elem = j * 4 + k
            bit_val = (u >> (2 * src_elem)) & np.uint32(3)
            out |= bit_val << np.uint32(8 * k + 2 * j)
    return out


def compute_yarn_inv_freq(cfg: dict) -> tuple[np.ndarray, float]:
    hd = int(cfg["head_dim"])
    base = float(cfg["rope_theta"])
    rs = cfg.get("rope_scaling") or {}
    if rs.get("rope_type") == "yarn":
        factor = float(rs["factor"])
        orig = float(rs["original_max_position_embeddings"])
        beta_fast, beta_slow = 32.0, 1.0
        def corr_dim(nr: float) -> float:
            return (hd * math.log(orig / (nr * 2.0 * math.pi))) / (2.0 * math.log(base))
        low = max(math.floor(corr_dim(beta_fast)), 0)
        high = min(math.ceil(corr_dim(beta_slow)), hd - 1)
        if low == high:
            high += 0.001
        pos_freqs = base ** (np.arange(0, hd, 2, dtype=np.float32) / hd)
        inv_ext = 1.0 / pos_freqs
        inv_int = 1.0 / (factor * pos_freqs)
        lin = np.clip((np.arange(0, hd // 2, dtype=np.float32) - low) / (high - low), 0.0, 1.0)
        ext_f = 1.0 - lin
        inv_freq = (inv_int * (1.0 - ext_f) + inv_ext * ext_f).astype(np.float32)
        mscale = float(0.1 * math.log(factor) + 1.0)
        return inv_freq, mscale
    inv_freq = (1.0 / (base ** (np.arange(0, hd, 2, dtype=np.float32) / hd))).astype(np.float32)
    return inv_freq, 1.0


def write_g128_proj(fh, w_list: list[np.ndarray], s_list: list[np.ndarray]) -> None:
    w_u32 = mlx_u32_to_swar_u32(np.concatenate(w_list, axis=0))
    s_f16 = np.ascontiguousarray(np.concatenate(s_list, axis=0), dtype=np.float16)
    n, k16 = w_u32.shape
    k = k16 * 16
    assert s_f16.shape == (n, k // 128), f"Scale shape mismatch: {s_f16.shape} vs {(n, k // 128)}"
    fh.write(struct.pack("<II", n, k))
    fh.write(w_u32.tobytes())
    fh.write(s_f16.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default="models/ternary-bonsai-1.7b.loct")
    args = ap.parse_args()

    model_dir = pathlib.Path(args.model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", hidden // n_heads))
    inter = int(cfg["intermediate_size"])
    vocab = int(cfg["vocab_size"])
    ffn_act = 1 if cfg.get("hidden_act", "silu") == "relu2" else 0
    has_subln = 0
    tie_emb = 1 if cfg.get("tie_word_embeddings", True) else 0
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(cfg.get("rope_theta", 1000000.0))
    bos = int(cfg.get("bos_token_id") or 0)
    eos_raw = cfg.get("eos_token_id", 151645)
    eos = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)
    inv_freq, mscale = compute_yarn_inv_freq(cfg)

    st_path = model_dir / "model.safetensors"
    with safe_open(str(st_path), framework="np") as sf, open(out_path, "wb") as fh:
        # Check exact symmetric ternary invariant on embeddings first
        eb = sf.get_tensor("model.embed_tokens.biases")
        es = sf.get_tensor("model.embed_tokens.scales")
        assert np.max(np.abs(eb.astype(np.float32) + es.astype(np.float32))) == 0.0, "Non-symmetric bias!"

        # v1 68-byte header with version=2
        header = struct.pack(
            "<8s11IffII",
            MAGIC, 2, num_layers, hidden, n_heads, n_kv, head_dim, inter,
            vocab, ffn_act, has_subln, tie_emb, eps, theta, bos, eos,
        )
        assert len(header) == 68
        fh.write(header)
        # v2 extension: has_qk_norm, group_size, has_weight_bias, quant_embed, attn_mscale, rope_inv_freq[head_dim/2]
        fh.write(struct.pack("<4If", 1, 128, 0, 1, mscale))
        fh.write(inv_freq.tobytes())

        write_g128_proj(fh, [sf.get_tensor("model.embed_tokens.weight")], [es])
        fh.write(np.ascontiguousarray(sf.get_tensor("model.norm.weight"), dtype=np.float16).tobytes())
        if tie_emb == 0:
            lb = sf.get_tensor("lm_head.biases")
            ls = sf.get_tensor("lm_head.scales")
            assert np.max(np.abs(lb.astype(np.float32) + ls.astype(np.float32))) == 0.0, "Non-symmetric lm_head bias!"
            write_g128_proj(fh, [sf.get_tensor("lm_head.weight")], [ls])

        for i in range(num_layers):
            px = f"model.layers.{i}"
            for nk in (f"{px}.input_layernorm.weight", f"{px}.post_attention_layernorm.weight",
                       f"{px}.self_attn.q_norm.weight", f"{px}.self_attn.k_norm.weight"):
                fh.write(np.ascontiguousarray(sf.get_tensor(nk), dtype=np.float16).tobytes())

            write_g128_proj(fh,
                [sf.get_tensor(f"{px}.self_attn.{p}.weight") for p in ("q_proj", "k_proj", "v_proj")],
                [sf.get_tensor(f"{px}.self_attn.{p}.scales") for p in ("q_proj", "k_proj", "v_proj")])
            write_g128_proj(fh, [sf.get_tensor(f"{px}.self_attn.o_proj.weight")], [sf.get_tensor(f"{px}.self_attn.o_proj.scales")])
            write_g128_proj(fh,
                [sf.get_tensor(f"{px}.mlp.{p}.weight") for p in ("gate_proj", "up_proj")],
                [sf.get_tensor(f"{px}.mlp.{p}.scales") for p in ("gate_proj", "up_proj")])
            write_g128_proj(fh, [sf.get_tensor(f"{px}.mlp.down_proj.weight")], [sf.get_tensor(f"{px}.mlp.down_proj.scales")])
            if (i + 1) % 7 == 0 or i == 0:
                print(f"  Converted layer {i + 1}/{num_layers}")

    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) | mscale={mscale:.6f}")


if __name__ == "__main__":
    main()
