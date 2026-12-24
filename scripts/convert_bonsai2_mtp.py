#!/usr/bin/env python3
"""Convert Bonsai 2.5 27B MTP v2 head (mtp-v2-head.safetensors) into binary .bm2 format."""
import argparse
import pathlib
import struct
import numpy as np
from safetensors import safe_open

MAGIC = b"BM2MTP01"


def mlx_q4_u32_to_swar_u32(w_u32: np.ndarray) -> np.ndarray:
    """Repack MLX 4-bit uint32 (bits 4*i = elem i, i=0..7) so:
      (u >> 0) & 0x0F0F0F0Fu -> elems [0, 1, 2, 3]
      (u >> 4) & 0x0F0F0F0Fu -> elems [4, 5, 6, 7]
    """
    u = np.ascontiguousarray(w_u32, dtype=np.uint32)
    out = np.zeros_like(u)
    for k in range(4):
        lo = (u >> (4 * k)) & np.uint32(0xF)
        hi = (u >> (4 * (k + 4))) & np.uint32(0xF)
        out |= (lo | (hi << np.uint32(4))) << np.uint32(8 * k)
    return out


def write_q4_g32(fh, w_u32: np.ndarray, scales: np.ndarray, biases: np.ndarray) -> None:
    sw = mlx_q4_u32_to_swar_u32(w_u32)
    sc = np.ascontiguousarray(scales, dtype=np.float16)
    bi = np.ascontiguousarray(biases, dtype=np.float16)
    n, k8 = sw.shape
    k = k8 * 8
    assert sc.shape == (n, k // 32) and bi.shape == (n, k // 32), f"Shape mismatch ({n},{k}): {sc.shape} {bi.shape}"
    fh.write(struct.pack("<II", n, k))
    fh.write(sw.tobytes())
    fh.write(sc.tobytes())
    fh.write(bi.tobytes())


def write_f16(fh, arr: np.ndarray) -> None:
    fh.write(np.ascontiguousarray(arr, dtype=np.float16).tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mtp-file", required=True)
    ap.add_argument("--out", default="models/bonsai-2.5-27b-mtp.bm2")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with safe_open(args.mtp_file, framework="np") as sf, open(out_path, "wb") as fh:
        enorm = sf.get_tensor("nextn.enorm.weight")
        D = int(enorm.shape[0])
        q_w = sf.get_tensor("attn_q.weight")
        k_w = sf.get_tensor("attn_k.weight")
        g_w = sf.get_tensor("ffn_gate.weight")
        hd = int(sf.get_tensor("attn_q_norm.weight").shape[0])
        nh = int(q_w.shape[0]) // (2 * hd)
        nkv = int(k_w.shape[0]) // hd
        dff = int(g_w.shape[0])
        fh.write(struct.pack("<8s6I", MAGIC, 1, D, dff, nh, nkv, hd))

        # Norms
        write_f16(fh, enorm)
        write_f16(fh, sf.get_tensor("nextn.hnorm.weight"))
        write_f16(fh, sf.get_tensor("nextn.shared_head_norm.weight"))
        write_f16(fh, sf.get_tensor("attn_norm.weight"))
        write_f16(fh, sf.get_tensor("post_attention_norm.weight"))
        write_f16(fh, sf.get_tensor("attn_q_norm.weight"))
        write_f16(fh, sf.get_tensor("attn_k_norm.weight"))

        # Q4 g32 linear projections (fuse q+k+v and gate+up along rows)
        write_q4_g32(fh, sf.get_tensor("nextn.eh_proj.weight"), sf.get_tensor("nextn.eh_proj.scales"), sf.get_tensor("nextn.eh_proj.biases"))
        write_q4_g32(fh,
            np.concatenate([sf.get_tensor(f"attn_{p}.weight") for p in ("q", "k", "v")], axis=0),
            np.concatenate([sf.get_tensor(f"attn_{p}.scales") for p in ("q", "k", "v")], axis=0),
            np.concatenate([sf.get_tensor(f"attn_{p}.biases") for p in ("q", "k", "v")], axis=0))
        write_q4_g32(fh, sf.get_tensor("attn_output.weight"), sf.get_tensor("attn_output.scales"), sf.get_tensor("attn_output.biases"))
        write_q4_g32(fh,
            np.concatenate([sf.get_tensor(f"ffn_{p}.weight") for p in ("gate", "up")], axis=0),
            np.concatenate([sf.get_tensor(f"ffn_{p}.scales") for p in ("gate", "up")], axis=0),
            np.concatenate([sf.get_tensor(f"ffn_{p}.biases") for p in ("gate", "up")], axis=0))
        write_q4_g32(fh, sf.get_tensor("ffn_down.weight"), sf.get_tensor("ffn_down.scales"), sf.get_tensor("ffn_down.biases"))

    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) | D={D} Dff={dff} nh={nh} nkv={nkv} hd={hd}")


if __name__ == "__main__":
    main()
