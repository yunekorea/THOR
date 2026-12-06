#!/usr/bin/env python3
"""Send recorded THOR bootstrap inputs to a running bootstrap service and check
each reply against a reference set of serialized outputs, byte for byte
(e.g. bs_capture/open_rep/open_NNNN.bin from the earlier replay).

Also decrypts the reply with commercial desilofhe and the THOR secret key to
report precision (test-side only; the service itself never sees that key).

    python bs_capture/ab_check_service.py <capture dir> <reference dir> <sock> <call ids...>
"""
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
from desilofhe import Engine

HDR = struct.Struct("<8sQQIIddd")
cap, ref, sock_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ids = [int(a) for a in sys.argv[4:]]
eng = Engine(use_bootstrap_to_14_levels=True, mode="cpu")
sk = eng.read_secret_key("/mnt/nvmf/THOR_test/THOR/keys_desilo/default/secret_key")


def recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        k = s.recv(n - len(buf))
        if not k:
            raise ConnectionError("service closed the connection")
        buf += k
    return bytes(buf)


s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(sock_path)
same = 0
for req, n in enumerate(ids, 1):
    payload = (cap / "ct" / f"in_{n:04d}.bin").read_bytes()
    t0 = time.perf_counter()
    s.sendall(HDR.pack(b"THORLBS1", req, len(payload), 0, 0, 0.0, 0.0, 0.0) + payload)
    _, rid, length, status, _, q, c, b = HDR.unpack(recv_exact(s, HDR.size))
    body = recv_exact(s, length)
    if status != 0:
        print(f"call {n}: service error: {body.decode(errors='replace')}", flush=True)
        continue
    expect = (ref / f"open_{n:04d}.bin").read_bytes()
    identical = body == expect
    same += identical
    ct = eng.deserialize_ciphertext(body)
    got = np.asarray(eng.decrypt(ct, sk))
    err = float(np.max(np.abs(got - np.load(cap / "msg" / f"in_{n:04d}.npy"))))
    print(f"call {n:4d}: L{payload[19]} -> L{ct.level}  bootstrap {b:.2f}s  {-np.log2(err):.1f} bits  "
          f"bytes identical to reference: {identical}", flush=True)
s.close()
print(f"{same}/{len(ids)} replies byte-identical to {ref}")
