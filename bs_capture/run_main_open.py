#!/usr/bin/env python3
"""
run_main_open.py -- THOR_Local_Main.py, unmodified, plus result recording for
the open-source bootstrap end-to-end test.

Adds, without touching THOR's files:
  <output-dir>/logits_<sample>.npy   decrypted classifier output (secret key; test only)
  <output-dir>/calls.jsonl           per bootstrap: level in/out, |x| range,
                                     error of the returned ciphertext vs its input
  <output-dir>/msg/{in,out}_NNNN.npy decrypted bootstrap input / output
The decryptions run outside HENDPParallel.bootstrap's own timing.

All arguments are THOR_Local_Main.py's; run from anywhere:

    python bs_capture/run_main_open.py --streams 1 --sock /tmp/thor_local_bs.sock \
        --output-dir bs_capture/e2e_open --dataset-path ./datasets/mrpc
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

THOR_ROOT = Path(__file__).resolve().parent.parent
os.chdir(THOR_ROOT)
for p in (THOR_ROOT, THOR_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import THOR_Local_Main as lm  # noqa: E402
from thor.he import HE  # noqa: E402
from thor.ndp_parallel import HENDPParallel  # noqa: E402

out_dir = Path(sys.argv[sys.argv.index("--output-dir") + 1]) if "--output-dir" in sys.argv \
    else Path("./local_parallel_results")
(out_dir / "msg").mkdir(parents=True, exist_ok=True)
log = open(out_dir / "calls.jsonl", "a", buffering=1)
log_lock = threading.Lock()
counter = [0]

_orig_bootstrap = HENDPParallel.bootstrap


def recording_bootstrap(self, ciphertext):
    eng, sk = self.engine, self.secret_key
    m_in = np.asarray(eng.decrypt(ciphertext, sk))
    level_in = ciphertext.level
    t0 = time.perf_counter()
    out = _orig_bootstrap(self, ciphertext)
    dt = time.perf_counter() - t0
    m_out = np.asarray(eng.decrypt(out, sk))
    with log_lock:
        counter[0] += 1
        n = counter[0]
    np.save(out_dir / "msg" / f"in_{n:04d}.npy", m_in)
    np.save(out_dir / "msg" / f"out_{n:04d}.npy", m_out)
    err = float(np.max(np.abs(m_out - m_in)))
    rec = dict(call=n, stream=threading.current_thread().name, level_in=level_in,
               level_out=out.level, seconds=round(dt, 4),
               max_abs_re=float(np.max(np.abs(np.real(m_in)))),
               max_abs_im=float(np.max(np.abs(np.imag(m_in)))),
               err=err, bits=float(-np.log2(err)) if err > 0 else None)
    log.write(json.dumps(rec) + "\n")
    print(f"    rec #{n:04d} L{level_in}->L{out.level} |x|max "
          f"{max(rec['max_abs_re'], rec['max_abs_im']):.3g} err {err:.2e} "
          f"({rec['bits']:.1f} bits)", flush=True)
    return out


_orig_classifier = HE.stage_18_classifier


def recording_classifier(self, x):
    output = _orig_classifier(self, x)
    logits = np.stack([np.asarray(self.engine.decrypt(ct, self.secret_key)) for ct in output])
    stream = threading.current_thread().name
    np.save(out_dir / f"logits_{stream}.npy", logits)
    print(f"  [{stream}] logits[slot 0] = {[complex(l[0]) for l in logits]}", flush=True)
    return output


HENDPParallel.bootstrap = recording_bootstrap
HE.stage_18_classifier = recording_classifier

if __name__ == "__main__":
    lm.main()
