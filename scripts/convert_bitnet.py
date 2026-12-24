#!/usr/bin/env python3
"""Convert microsoft/bitnet-b1.58-2B-4T-bf16 safetensors into LazyOctopus .loct v1."""
import argparse
import json
import pathlib
import struct
import numpy as np
import torch
from safetensors import safe_open

MAGIC = b"LOCT0001"


def quantize_bitnet_ternary(w_bf16: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Official BitNet b1.58 weight quantization: absmean per-tensor scale -> {-1, 0, +1}."""
    w = w_bf16.float()
    scale = float(w.abs().mean().clamp(min=1e-5).item())
    trits = (w / scale).round().clamp(-1.0, 1.0).to(torch.int8).numpy()
    scales = np.full((trits.shape[0],), scale, dtype=np.float16)
    return np.ascontiguousarray(trits), np.ascontiguousarray(scales)


def write_proj(fh, trits: np.ndarray, scales: np.ndarray) -> None:
    n, k = trits.shape
    fh.write(struct.pack("<II", n, k))
    fh.write(trits.tobytes())
    fh.write(scales.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="HF snapshot directory")
    ap.add_argument("--out", default="models/bitnet-2b-4t.loct")
    args = ap.parse_args()

    model_dir = pathlib.Path(args.model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = hidden // n_heads
    inter = int(cfg["intermediate_size"])
    vocab = int(cfg["vocab_size"])
    ffn_act = 1 if cfg.get("hidden_act", "relu2") == "relu2" else 0
    has_subln = 1
    tie_emb = 1 if cfg.get("tie_word_embeddings", True) else 0
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    theta = float(cfg.get("rope_theta", 500000.0))
    bos = int(cfg.get("bos_token_id", 128000))
    eos_raw = cfg.get("eos_token_id", 128001)
    eos = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)

    st_path = model_dir / "model.safetensors"
    with safe_open(str(st_path), framework="pt") as sf, open(out_path, "wb") as fh:
        header = struct.pack(
            "<8s11IffII",
            MAGIC, 1, num_layers, hidden, n_heads, n_kv, head_dim, inter,
            vocab, ffn_act, has_subln, tie_emb, eps, theta, bos, eos,
        )
        assert len(header) == 68
        fh.write(header)

        emb = sf.get_tensor("model.embed_tokens.weight").to(torch.float16).numpy()
        fh.write(np.ascontiguousarray(emb).tobytes())
        final_norm = sf.get_tensor("model.norm.weight").to(torch.float16).numpy()
        fh.write(np.ascontiguousarray(final_norm).tobytes())

        for i in range(num_layers):
            px = f"model.layers.{i}"
            for norm_key in (
                f"{px}.input_layernorm.weight",
                f"{px}.post_attention_layernorm.weight",
                f"{px}.self_attn.attn_sub_norm.weight",
                f"{px}.mlp.ffn_sub_norm.weight",
            ):
                nw = sf.get_tensor(norm_key).to(torch.float16).numpy()
                fh.write(np.ascontiguousarray(nw).tobytes())

            # Fused QKV: quantize q, k, v independently using each tensor's absmean scale
            tq, sq = quantize_bitnet_ternary(sf.get_tensor(f"{px}.self_attn.q_proj.weight"))
            tk, sk = quantize_bitnet_ternary(sf.get_tensor(f"{px}.self_attn.k_proj.weight"))
            tv, sv = quantize_bitnet_ternary(sf.get_tensor(f"{px}.self_attn.v_proj.weight"))
            write_proj(fh, np.concatenate([tq, tk, tv], axis=0), np.concatenate([sq, sk, sv], axis=0))

            to, so = quantize_bitnet_ternary(sf.get_tensor(f"{px}.self_attn.o_proj.weight"))
            write_proj(fh, to, so)

            # Fused Gate+Up: quantize gate and up independently using each tensor's absmean scale
            tg, sg = quantize_bitnet_ternary(sf.get_tensor(f"{px}.mlp.gate_proj.weight"))
            tu, su = quantize_bitnet_ternary(sf.get_tensor(f"{px}.mlp.up_proj.weight"))
            write_proj(fh, np.concatenate([tg, tu], axis=0), np.concatenate([sg, su], axis=0))

            td, sd = quantize_bitnet_ternary(sf.get_tensor(f"{px}.mlp.down_proj.weight"))
            write_proj(fh, td, sd)

            if (i + 1) % 10 == 0 or i == 0:
                print(f"  Converted layer {i + 1}/{num_layers}")

    size_gb = out_path.stat().st_size / 1e9
    print(f"Wrote {out_path} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
