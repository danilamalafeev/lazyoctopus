#!/usr/bin/env python3
"""Run LazyOctopus ternary_llm on a text prompt using the HF Rust tokenizer."""
import argparse
import pathlib
import subprocess
from tokenizers import Tokenizer

DEFAULT_SNAP = str(
    pathlib.Path.home()
    / ".cache/huggingface/hub/"
    "models--microsoft--bitnet-b1.58-2B-4T-bf16/snapshots/"
    "276681394656abdadb8e80e5b2c3db5e5d7fcaff"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--model", default="models/bitnet-2b-4t.loct")
    ap.add_argument("--tokenizer-dir", default=DEFAULT_SNAP)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--lm-head", choices=["q4", "q8", "fp16"], default="q8")
    ap.add_argument("--decode-mode", choices=["2bit", "base243"], default="base243")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--chat-format", choices=["bitnet", "qwen"], default="bitnet")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(pathlib.Path(args.tokenizer_dir) / "tokenizer.json"))
    if args.chat and args.chat_format == "qwen":
        text = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    elif args.chat:
        text = f"<|begin_of_text|>User: {args.prompt}<|eot_id|>Assistant: "
    else:
        text = args.prompt
    enc = tok.encode(text)
    ids_csv = ",".join(str(i) for i in enc.ids)
    print(f"Prompt ({len(enc.ids)} tok): {args.prompt!r}")

    proc = subprocess.run(
        [
            "./build/ternary_llm",
            "--model", args.model,
            "--prompt-ids", ids_csv,
            "--max-new", str(args.max_new),
            "--lm-head", args.lm_head,
            "--decode-mode", args.decode_mode,
            "--temp", str(args.temp),
            "--top-p", str(args.top_p),
            "--seed", str(args.seed),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(proc.stderr.strip())
    gen_ids = [int(x) for x in proc.stdout.strip().split(",") if x]
    gen_text = tok.decode(gen_ids, skip_special_tokens=True)
    print(f"\n>>> OUTPUT:\n{gen_text if args.chat else args.prompt + gen_text}")


if __name__ == "__main__":
    main()
