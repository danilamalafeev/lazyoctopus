#!/usr/bin/env python3
"""W8-T2 (w8_narrow_mpp): slot-invariance + greedy-agreement tests for the M=8 narrow MPP
matmul2d batched-decode path (int2b_format weights, FP32 per-group epilogue).

Modes (run under the single-GPU lock via .research/gpu_locked.py):
  slotinv  B=8 (M=8 MMA kernel) and B=4: prompt P in slot b alongside dummy peer prompts
           vs alongside distinct peer prompts must be 100% bit-exact identical, and P in
           slot 0 vs slot 7 (different M row of the 8-row MMA tile) must be identical.
  agree    B=8 greedy token agreement: default narrow-MMA path vs --batch-exact-scalar
           (Wave-7 scalar M=8 GEMV) over 8 prompts x 16 tokens, per model.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import test_batched_decode as tbd  # noqa: E402


def lcg(n: int, seed: int) -> list[int]:
    return tbd.lcg_prompt(n, seed)


def run_batch_slots(model, specs, slots=8, max_seq=1024, extra=None, env_extra=None):
    r = tbd.run_batch(model, specs, slots, max_seq, prefill_chunk=512,
                      extra=extra, env_extra=env_extra, timeout=1800)
    if r["rc"] != 0:
        raise RuntimeError(f"batch rc={r['rc']} stderr={r['stderr'][-500:]}")
    return {i: r["slots"][i]["tokens"] for i in range(len(specs))}


def mode_slotinv(_args) -> int:
    overall = True
    for mname, model in (("v1", tbd.V1_MODEL), ("v2", tbd.V2_MODEL)):
        print(f"\n=== slotinv model={mname} ===")
        P = lcg(300, 21)
        dummy = [7] * 300
        distinct = [lcg(320 + 13 * k, 40 + k) for k in range(7)]
        maxn = 24
        # B=8: P in slot 0 (and slot 7) + dummy peers vs + distinct peers
        base_specs = [{"prompt": dummy, "max_new": maxn} for _ in range(8)]
        base_specs[0] = {"prompt": P, "max_new": maxn}
        ref = run_batch_slots(model, base_specs, 8)[0]
        # (1) P in slot 3 + 7 distinct peers
        specs = [{"prompt": p, "max_new": maxn} for p in distinct]
        specs.insert(3, {"prompt": P, "max_new": maxn})
        got3 = run_batch_slots(model, specs, 8)[3]
        ok1 = (got3 == ref)
        print(f"{'PASS' if ok1 else 'FAIL'} {mname} B=8 P slot3 + 7 distinct peers == P+dummy peers")
        overall &= ok1
        # (2) P in slot 7 + dummy peers (row 7 of the M=8 MMA tile)
        specs = [{"prompt": dummy, "max_new": maxn} for _ in range(8)]
        specs[7] = {"prompt": P, "max_new": maxn}
        got7 = run_batch_slots(model, specs, 8)[7]
        ok2 = (got7 == ref)
        print(f"{'PASS' if ok2 else 'FAIL'} {mname} B=8 P slot7 (row 7) == P slot0 (row 0)")
        overall &= ok2
        # (3) P in slot 0 + 7 distinct peers
        specs = [{"prompt": p, "max_new": maxn} for p in distinct] + [{"prompt": P, "max_new": maxn}]
        got0d = run_batch_slots(model, specs, 8)[7]
        ok3 = (got0d == ref)
        print(f"{'PASS' if ok3 else 'FAIL'} {mname} B=8 P slot7 + 7 distinct peers == P+dummy peers")
        overall &= ok3
        # (4) B=4: P + 3 distinct peers vs P + 3 dummy peers (scalar M=4 path)
        maxn4 = 20
        d4 = [{"prompt": dummy, "max_new": maxn4}, {"prompt": dummy, "max_new": maxn4},
              {"prompt": dummy, "max_new": maxn4}, {"prompt": P, "max_new": maxn4}]
        r4 = run_batch_slots(model, d4, 4)[3]
        x4 = [{"prompt": distinct[0], "max_new": maxn4}, {"prompt": distinct[1], "max_new": maxn4},
              {"prompt": distinct[2], "max_new": maxn4}, {"prompt": P, "max_new": maxn4}]
        g4 = run_batch_slots(model, x4, 4)[3]
        ok4 = (g4 == r4)
        print(f"{'PASS' if ok4 else 'FAIL'} {mname} B=4 P + 3 distinct peers == P + dummy peers")
        overall &= ok4
    print(f"\nSLOTINV_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


def mode_agree(_args) -> int:
    res = {}
    overall = True
    for mname, model in (("v1", tbd.V1_MODEL), ("v2", tbd.V2_MODEL)):
        print(f"\n=== agree model={mname} ===")
        prompts = [lcg(300 + 17 * k, 70 + k) for k in range(8)]
        maxn = 16
        specs = [{"prompt": p, "max_new": maxn} for p in prompts]
        a = run_batch_slots(model, specs, 8)
        b = run_batch_slots(model, specs, 8, extra=["--batch-exact-scalar"])
        tot = same = 0
        slot_same = 0
        for i in range(8):
            ta, tb = a[i], b[i]
            tot += min(len(ta), len(tb))
            eq = sum(1 for x, y in zip(ta, tb) if x == y)
            same += eq
            if ta == tb:
                slot_same += 1
            else:
                diff = next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), 0)
                print(f"  slot {i} differs at {diff}: mma={ta[diff:diff+3]} scalar={tb[diff:diff+3]}")
        pct = 100.0 * same / max(tot, 1)
        print(f"{mname} greedy agreement {same}/{tot} = {pct:.2f}% | bit-exact slots {slot_same}/8")
        res[mname] = {"agree_pct": pct, "same": same, "total": tot, "exact_slots": slot_same}
        overall &= (pct >= 99.0)
    print(json.dumps(res))
    print(f"\nAGREE_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "slotinv"
    if mode == "slotinv":
        return mode_slotinv(None)
    if mode == "agree":
        return mode_agree(None)
    print("usage: test_w8_narrow_m8.py [slotinv|agree]")
    return 2


if __name__ == "__main__":
    sys.exit(main())
