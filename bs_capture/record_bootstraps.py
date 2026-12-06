#!/usr/bin/env python3
"""
record_bootstraps.py -- THOR_baseline.py with every bootstrap call recorded.

Runs the unmodified commercial THOR forward pass (THOR_baseline.main) and, for
each HE.bootstrap() call, saves:

    <capture-dir>/ct/in_NNNN.bin    commercial serialize_ciphertext() of the input
    <capture-dir>/ct/out_NNNN.bin   ... of the commercial bootstrap output
    <capture-dir>/msg/in_NNNN.npy   decrypted input  (secret key; test only)
    <capture-dir>/msg/out_NNNN.npy  decrypted output
    <capture-dir>/calls.jsonl       one line per call: layer, caller, levels,
                                    blob headers, time, value ranges, error

plus <capture-dir>/logits_<sample>.npy (decrypted classifier output) and the
usual baseline_result.json. The bootstrap time in calls.jsonl covers only the
engine.bootstrap() call; serialization and decryption happen outside it.

Run from anywhere (it changes into the THOR root):

    /home/yunekorea/.venv/314THOR/bin/python bs_capture/record_bootstraps.py \
        --capture-dir bs_capture/run1 --dataset-path ./datasets/mrpc

All other arguments are THOR_baseline.py's. --output-dir defaults to the
capture dir so baseline_results/ is not overwritten.
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

THOR_ROOT = Path(__file__).resolve().parent.parent
os.chdir(THOR_ROOT)
for p in (THOR_ROOT, THOR_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import THOR_baseline as tb  # noqa: E402
from thor.he import HE  # noqa: E402


def pop_arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        value = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return value
    return default


CAPTURE = Path(pop_arg("--capture-dir", "bs_capture/run_" + time.strftime("%Y%m%d_%H%M%S")))
if "--output-dir" not in sys.argv:
    sys.argv += ["--output-dir", str(CAPTURE)]
(CAPTURE / "ct").mkdir(parents=True, exist_ok=True)
(CAPTURE / "msg").mkdir(parents=True, exist_ok=True)

HE_FILE = Path(sys.modules["thor.he"].__file__).resolve()


def blob_header(blob: bytes) -> dict:
    """Per-unit header of a commercial ciphertext blob (bytes 12..25)."""
    b = blob[:34]
    return dict(
        preset=b[12], type=b[14], flag=b[15],
        moduli_id=int.from_bytes(b[16:18], "little"),
        level=b[18], chains=b[20], polys=b[21], ext=b[22],
        head_hex=b[:26].hex(),
    )


def caller_of_bootstrap():
    """First frame in thor/he.py above the bootstrap wrapper: (function, line)."""
    for frame in reversed(traceback.extract_stack()[:-3]):
        if Path(frame.filename).resolve() == HE_FILE and frame.name != "bootstrap":
            return frame.name, frame.lineno
    for frame in reversed(traceback.extract_stack()[:-3]):
        if "thor" in frame.filename:
            return f"{Path(frame.filename).name}:{frame.name}", frame.lineno
    return None, None


def bits(err):
    return float(-np.log2(err)) if err > 0 else float("inf")


class RecordingTimer(tb.BootstrapTimer):
    def __init__(self, he, verbose=True):
        super().__init__(he, verbose)
        self.he = he
        self.log = open(CAPTURE / "calls.jsonl", "a")

    def _call(self, ciphertext):
        eng, sk = self.he.engine, self.he.secret_key
        n = self.calls + 1
        func, line = caller_of_bootstrap()

        blob_in = bytes(eng.serialize_ciphertext(ciphertext))
        (CAPTURE / "ct" / f"in_{n:04d}.bin").write_bytes(blob_in)
        m_in = np.asarray(eng.decrypt(ciphertext, sk))

        t0 = time.perf_counter()
        out = super()._call(ciphertext)  # the timed commercial bootstrap
        dt = time.perf_counter() - t0

        blob_out = bytes(eng.serialize_ciphertext(out))
        (CAPTURE / "ct" / f"out_{n:04d}.bin").write_bytes(blob_out)
        m_out = np.asarray(eng.decrypt(out, sk))
        np.save(CAPTURE / "msg" / f"in_{n:04d}.npy", m_in)
        np.save(CAPTURE / "msg" / f"out_{n:04d}.npy", m_out)

        err = float(np.max(np.abs(m_out - m_in)))
        rec = dict(
            call=n, layer=self._layer, caller=func, line=line,
            level_in=ciphertext.level, level_out=out.level, seconds=round(dt, 4),
            bytes_in=len(blob_in), bytes_out=len(blob_out),
            hdr_in=blob_header(blob_in), hdr_out=blob_header(blob_out),
            msg_dtype=str(m_in.dtype),
            max_abs_re=float(np.max(np.abs(np.real(m_in)))),
            max_abs_im=float(np.max(np.abs(np.imag(m_in)))),
            rms=float(np.sqrt(np.mean(np.abs(m_in) ** 2))),
            commercial_err=err, commercial_bits=bits(err),
        )
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        if self.verbose:
            print(f"    rec #{n:04d} {func}:{line} |re|max {rec['max_abs_re']:.3g} "
                  f"|im|max {rec['max_abs_im']:.3g} err {err:.2e} ({rec['commercial_bits']:.1f} bits)")
        return out


_orig_classifier = HE.stage_18_classifier


def recording_classifier(self, x):
    output = _orig_classifier(self, x)
    logits = [np.asarray(self.engine.decrypt(ct, self.secret_key)) for ct in output]
    np.save(CAPTURE / f"logits_{RecordingTimer.sample}.npy", np.stack(logits))
    print(f"  logits[slot 0] = {[complex(l[0]) for l in logits]}")
    return output


RecordingTimer.sample = None
_orig_run_inference = tb.run_inference


def run_inference(item, he, timer, bootstrap_timer):
    RecordingTimer.sample = item["sample"]
    return _orig_run_inference(item, he, timer, bootstrap_timer)


HE.stage_18_classifier = recording_classifier
tb.run_inference = run_inference
tb.BootstrapTimer = RecordingTimer

if __name__ == "__main__":
    print(f"Recording bootstraps to {CAPTURE.resolve()}")
    tb.main()
