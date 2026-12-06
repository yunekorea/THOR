#!/usr/bin/env python3
"""Send recorded bootstrap inputs to a running bootstrap service over the
THOR_Local_* Unix-socket protocol and check the replies with commercial
desilofhe (CPU engine, THOR secret key -- test only).

    python bs_capture/probe_bs_service.py <capture dir> <sock> <call ids...>
"""
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
from desilofhe import Engine

HDR = struct.Struct("<8sQQIIddd")
MAGIC = b"THORLBS1"

cap, sock_path, ids = Path(sys.argv[1]), sys.argv[2], [int(a) for a in sys.argv[3:]]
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
for req, n in enumerate(ids, 1):
    payload = (cap / "ct" / f"in_{n:04d}.bin").read_bytes()
    t0 = time.perf_counter()
    s.sendall(HDR.pack(MAGIC, req, len(payload), 0, 0, 0.0, 0.0, 0.0) + payload)
    magic, rid, length, status, _, q, c, b = HDR.unpack(recv_exact(s, HDR.size))
    body = recv_exact(s, length)
    rtt = time.perf_counter() - t0
    if status != 0:
        print(f"call {n}: service error: {body.decode(errors='replace')}")
        continue
    ct = eng.deserialize_ciphertext(body)
    got = np.asarray(eng.decrypt(ct, sk))
    m_in = np.load(cap / "msg" / f"in_{n:04d}.npy")
    err = float(np.max(np.abs(got - m_in)))
    print(f"call {n}: req {rid} L? -> L{ct.level}  rtt {rtt:.2f}s compute {c:.2f}s bootstrap {b:.2f}s  "
          f"{-np.log2(err):.1f} bits", flush=True)
s.close()
