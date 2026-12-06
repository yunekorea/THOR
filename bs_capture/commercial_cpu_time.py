#!/usr/bin/env python3
"""Time COMMERCIAL desilofhe bootstrap on the CPU for recorded calls.

    python bs_capture/commercial_cpu_time.py <capture dir> <threads> <call ids...>

Engine(mode="parallel", thread_count=threads) is desilofhe's multi-threaded CPU
engine (one bootstrap split over threads), the same kind of engine as the
open-source CPU_PARALLEL processor. Each call is bootstrapped twice; the
output is checked against msg/in_NNNN.npy.
"""
import sys
import time
from pathlib import Path

import numpy as np
from desilofhe import Engine

cap, threads, ids = Path(sys.argv[1]), int(sys.argv[2]), [int(a) for a in sys.argv[3:]]
K = Path("/mnt/nvmf/THOR_test/THOR/keys_desilo/default")
t0 = time.perf_counter()
eng = Engine(use_bootstrap_to_14_levels=True, mode="parallel", thread_count=threads)
sk = eng.read_secret_key(str(K / "secret_key"))
rlk = eng.read_relinearization_key(str(K / "relinearization_key"))
conj = eng.read_conjugation_key(str(K / "conjugation_key"))
bk = eng.read_bootstrap_key(str(K / "bootstrap_key"))
print(f"commercial CPU engine threads={threads}, keys read in {time.perf_counter() - t0:.1f}s", flush=True)

for n in ids:
    ct = eng.deserialize_ciphertext((cap / "ct" / f"in_{n:04d}.bin").read_bytes())
    m_in = np.load(cap / "msg" / f"in_{n:04d}.npy")
    for rep in range(2):
        t1 = time.perf_counter()
        out = eng.bootstrap(ct, rlk, conj, bk)
        dt = time.perf_counter() - t1
        err = float(np.max(np.abs(np.asarray(eng.decrypt(out, sk)) - m_in)))
        print(f"call {n} L{ct.level} -> L{out.level} rep {rep}: {dt:.3f} s  ({-np.log2(err):.1f} bits)", flush=True)
