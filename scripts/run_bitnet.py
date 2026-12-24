#!/usr/bin/env python3
"""Run LazyOctopus ternary_llm on a text prompt using the HF Rust tokenizer."""
import argparse
import pathlib
import subprocess
from tokenizers import Tokenizer

DEFAULT_SNAP = (
    "/Users/danilamalafeev/.cache/huggingface/hub/"
    "models--microsoft--bitnet-b1.58-2B-4T-bf16/snapshots/"
    "276681394656abdadb8e80e5b2c3db5e5d7fcaff"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--model", default="models/bitnet-2b-4t.loct")
    ap.add_argument("--tokenizer-dir", default=DEFAULT_SNAP)
    ap.add_argument("--max-new", type=int, default=48)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(pathlib.Path(args.tokenizer_dir) / "tokenizer.json"))
    enc = tok.encode(args.prompt)
    ids = enc.ids
    ids_csv = ",".join(str(i) for i in ids)
    print(f"Prompt ({len(ids)} tok): {args.prompt!r}")

    proc = subprocess.run(
        ["./build/ternary_llm", "--model", args.model, "--prompt-ids", ids_csv, "--max-new", str(args.max_new)],
        capture_output=True,
        text=True,
        check=True,
    )
    print(proc.stderr.strip())
    gen_ids = [int(x) for x in proc.stdout.strip().split(",") if x]
    gen_text = tok.decode(gen_ids, skip_special_tokens=False)
    print(f"\n>>> OUTPUT:\n{args.prompt}{gen_text}")


if __name__ == "__main__":
    main()
