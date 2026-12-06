#!/usr/bin/env python3
"""Summarize an end-to-end open-source-bootstrap THOR run against the
commercial GPU reference (bs_capture/run1) and the commercial local CPU run
(local_parallel_results/c1_1s1w_20261105_133159).

    python bs_capture/e2e_summary.py <e2e run dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
here = Path(__file__).resolve().parent
ref_dir = here / "run1"
c1 = here.parent / "local_parallel_results" / "c1_1s1w_20261105_133159" / "local_parallel_result.json"

print(f"== {run} ==")
res_f = run / "local_parallel_result.json"
res = json.loads(res_f.read_text()) if res_f.exists() else None
if res is None:
    print("no local_parallel_result.json: Main did not finish (see main.log)")
else:
    print(f"completed {res['completed']}/{res['streams']}, wall {res['wall_seconds']:.0f}s, "
          f"bootstraps {res['bootstrap_calls']} mean {res['bootstrap_mean_seconds']:.2f}s "
          f"(sum {res['bootstrap_seconds']:.0f}s)")

print("\n-- final logits (slot 0) --")
ref = np.load(ref_dir / "logits_0.npy")
got_f = run / "logits_s0.npy"
if got_f.exists():
    got = np.load(got_f)
    r, g = np.real(ref[:, 0]), np.real(got[:, 0])
    print(f"commercial GPU bootstrap (run1): {r.round(6).tolist()}  class {int(np.argmax(r))}")
    print(f"open-source CPU bootstrap      : {g.round(6).tolist()}  class {int(np.argmax(g))}")
    print(f"difference                     : {(g - r).round(6).tolist()}  "
          f"(max |diff| {np.max(np.abs(g - r)):.3e})")
    print(f"same predicted class: {int(np.argmax(r)) == int(np.argmax(g))}")
else:
    print("no logits_s0.npy")

print("\n-- per-call bootstrap error (decrypted output vs decrypted input) --")
cf = run / "calls.jsonl"
if cf.exists():
    rows = [json.loads(l) for l in cf.read_text().splitlines()]
    refs = [json.loads(l) for l in (ref_dir / "calls.jsonl").read_text().splitlines()]
    b = np.array([x["bits"] for x in rows])
    rb = np.array([x["commercial_bits"] for x in refs])
    print(f"open-source  : {len(rows)} calls, bits min {b.min():.1f} p10 {np.percentile(b, 10):.1f} "
          f"median {np.median(b):.1f}, levels out {sorted({x['level_out'] for x in rows})}")
    print(f"commercial   : {len(refs)} calls, bits min {rb.min():.1f} p10 {np.percentile(rb, 10):.1f} "
          f"median {np.median(rb):.1f}")
    lv = [(x["level_in"], y["level_in"]) for x, y in zip(rows, refs)]
    print(f"input level sequence identical to commercial run: {all(a == c for a, c in lv) and len(rows) == len(refs)}")
    # inputs drift because errors accumulate; show how far call inputs moved
    drift = []
    for x in rows:
        p = ref_dir / "msg" / f"in_{x['call']:04d}.npy"
        q = run / "msg" / f"in_{x['call']:04d}.npy"
        if p.exists() and q.exists():
            a, c = np.load(p), np.load(q)
            scale = max(np.max(np.abs(a)), 1e-30)
            drift.append(float(np.max(np.abs(a - c)) / scale))
    if drift:
        d = np.array(drift)
        print(f"input drift vs commercial run (max|diff| / max|x|): median {np.median(d):.2e}, "
              f"max {d.max():.2e} (call {int(np.argmax(d)) + 1})")
else:
    print("no calls.jsonl")

if c1.exists() and res is not None:
    c = json.loads(c1.read_text())
    print("\n-- time vs commercial local CPU run, same config (1 stream, 8 threads, NUMA node 0) --")
    print(f"commercial: wall {c['wall_seconds']:.0f}s, bootstrap mean {c['bootstrap_mean_seconds']:.2f}s")
    print(f"open      : wall {res['wall_seconds']:.0f}s, bootstrap mean {res['bootstrap_mean_seconds']:.2f}s "
          f"(x{res['bootstrap_mean_seconds'] / c['bootstrap_mean_seconds']:.2f})")
