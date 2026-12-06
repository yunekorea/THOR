#!/usr/bin/env python3
"""Decrypt open-source bootstrap outputs with COMMERCIAL desilofhe and compare
them with the recorded commercial run.

    python bs_capture/compare_open.py <capture dir> <open out dir> [replay log]

For each <open out dir>/open_NNNN.bin: deserialize with the commercial engine
(this is itself the format check), decrypt with the THOR secret key (test only),
and compare against msg/in_NNNN.npy (what bootstrap must reproduce) and
msg/out_NNNN.npy (what commercial bootstrap produced). Writes
<open out dir>/compare.jsonl and prints a table.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from desilofhe import Engine

cap, od = Path(sys.argv[1]), Path(sys.argv[2])
times = {}
if len(sys.argv) > 3:
    for m in re.finditer(r"call (\d+) L(\d+) -> L(\d+) ([\d.]+) s", Path(sys.argv[3]).read_text()):
        times[int(m[1])] = float(m[4])

calls = {json.loads(l)["call"]: json.loads(l) for l in (cap / "calls.jsonl").read_text().splitlines()}
eng = Engine(use_bootstrap_to_14_levels=True, mode="cpu")
sk = eng.read_secret_key("/mnt/nvmf/THOR_test/THOR/keys_desilo/default/secret_key")


def bits(e):
    return float(-np.log2(e)) if e > 0 else float("inf")


rows = []
for f in sorted(od.glob("open_*.bin")):
    n = int(f.stem.split("_")[1])
    r = calls[n]
    ct = eng.deserialize_ciphertext(f.read_bytes())
    got = np.asarray(eng.decrypt(ct, sk))
    m_in = np.load(cap / "msg" / f"in_{n:04d}.npy")
    m_out = np.load(cap / "msg" / f"out_{n:04d}.npy")
    e_open = float(np.max(np.abs(got - m_in)))
    e_com = float(np.max(np.abs(m_out - m_in)))
    rows.append(dict(call=n, caller=f"{r['caller']}:{r['line']}", level_in=r["level_in"],
                     level_out=ct.level, xmax=max(r["max_abs_re"], r["max_abs_im"]),
                     open_bits=bits(e_open), commercial_bits=bits(e_com),
                     open_vs_commercial_bits=bits(float(np.max(np.abs(got - m_out)))),
                     open_seconds=times.get(n), commercial_gpu_seconds=r["seconds"]))

with open(od / "compare.jsonl", "w") as fo:
    for x in rows:
        fo.write(json.dumps(x) + "\n")

print(f"{'call':>5} {'site':34} {'Lin':>3} {'Lout':>4} {'|x|max':>8} {'open b':>7} {'comm b':>7} {'o-c b':>6} {'open s':>7}")
for x in rows:
    print(f"{x['call']:5d} {x['caller']:34} {x['level_in']:3d} {x['level_out']:4d} {x['xmax']:8.3g} "
          f"{x['open_bits']:7.1f} {x['commercial_bits']:7.1f} {x['open_vs_commercial_bits']:6.1f} "
          f"{x['open_seconds'] if x['open_seconds'] is not None else float('nan'):7.2f}")
if rows:
    ob = np.array([x["open_bits"] for x in rows]); cb = np.array([x["commercial_bits"] for x in rows])
    print(f"\n{len(rows)} calls  open bits min {ob.min():.1f} median {np.median(ob):.1f}  "
          f"commercial min {cb.min():.1f} median {np.median(cb):.1f}  "
          f"open worse than commercial by >1 bit: {int(np.sum(ob < cb - 1))}")
