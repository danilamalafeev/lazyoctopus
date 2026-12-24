#!/usr/bin/env python3
"""Convert tiiuae/Falcon-E-1B-Instruct (or 3B) BitNet safetensors into LazyOctopus .loct v1."""
import argparse
import json
import pathlib
import struct
import numpy as np
import torch
from safetensors import safe_open

MAGIC = b"LOCT0001"


def unpack_falcon_bitnet(packed_u8: torch.Tensor, scale_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Unpack HuggingFace BitNet 2-bit uint8 [N/4, K] -> int8 trits [N, K] + FP16 row scales.
    Matches transformers.integrations.bitnet.unpack_weights + BitLinear.post_quant_process:
      out = (x @ trits^T) / weight_scale  ==>  effective scale = 1.0 / weight_scale
    """
    u = packed_u8.to(torch.uint8)
    parts = [((u >> (2 * i)) & 3).to(torch.int8) - 1 for i in range(4)]
    trits = torch.cat(parts, dim=0).contiguous().numpy()
    inv_scale = 1.0 / float(scale_t.float().clamp(min=1e-6).item())
    scales = np.full((trits.shape[0],), inv_scale, dtype=np.float16)
    return np.ascontiguousarray(trits), np.ascontiguousarray(scales)


def write_proj(fh, trits: np.ndarray, scales: np.ndarray) -> None:
    n, k = trits.shape
    fh.write(struct.pack("<II", n, k))
    fh.write(trits.tobytes())
    fh.write(scales.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="HF snapshot directory")
    ap.add_argument("--out", default="models/falcon-e-1b.loct")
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
    tie_emb = 1 if cfg.get("tie_word_embeddings", False) else 0
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    theta = float(cfg.get("rope_theta", 1000000.0))
    bos = int(cfg.get("bos_token_id", 1))
    eos_raw = cfg.get("eos_token_id", 11)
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
        if tie_emb == 0:
            lm_head = sf.get_tensor("lm_head.weight").to(torch.float16).numpy()
            fh.write(np.ascontiguousarray(lm_head).tobytes())

        for i in range(num_layers):
            px = f"model.layers.{i}"
            for norm_key in (
                f"{px}.input_layernorm.weight",
                f"{px}.post_attention_layernorm.weight",
            ):
                nw = sf.get_tensor(norm_key).to(torch.float16).numpy()
                fh.write(np.ascontiguousarray(nw).tobytes())

            tq, sq = unpack_falcon_bitnet(
                sf.get_tensor(f"{px}.self_attn.q_proj.weight"),
                sf.get_tensor(f"{px}.self_attn.q_proj.weight_scale"),
            )
            tk, sk = unpack_falcon_bitnet(
                sf.get_tensor(f"{px}.self_attn.k_proj.weight"),
                sf.get_tensor(f"{px}.self_attn.k_proj.weight_scale"),
            )
            tv, sv = unpack_falcon_bitnet(
                sf.get_tensor(f"{px}.self_attn.v_proj.weight"),
                sf.get_tensor(f"{px}.self_attn.v_proj.weight_scale"),
            )
            write_proj(fh, np.concatenate([tq, tk, tv], axis=0), np.concatenate([sq, sk, sv], axis=0))

            to, so = unpack_falcon_bitnet(
                sf.get_tensor(f"{px}.self_attn.o_proj.weight"),
                sf.get_tensor(f"{px}.self_attn.o_proj.weight_scale"),
            )
            write_proj(fh, to, so)

            tg, sg = unpack_falcon_bitnet(
                sf.get_tensor(f"{px}.mlp.gate_proj.weight"),
                sf.get_tensor(f"{px}.mlp.gate_proj.weight_scale"),
            )
            tu, su = unpack_falcon_bitnet(
                sf.get_tensor(f"{px}.mlp.up_proj.weight"),
                sf.get_tensor(f"{px}.mlp.up_proj.weight_scale"),
            )
            write_proj(fh, np.concatenate([tg, tu], axis=0), np.concatenate([sg, su], axis=0))

            td, sd = unpack_falcon_bitnet(
                sf.get_tensor(f"{px}.mlp.down_proj.weight"),
                sf.get_tensor(f"{px}.mlp.down_proj.weight_scale"),
            )
            write_proj(fh, td, sd)

            if (i + 1) % 8 == 0 or i == 0:
                print(f"  Converted layer {i + 1}/{num_layers}")

    size_gb = out_path.stat().st_size / 1e9
    print(f"Wrote {out_path} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
