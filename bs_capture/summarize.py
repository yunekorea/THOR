#!/usr/bin/env python3
"""Summarize a record_bootstraps.py capture: levels, blob shapes, value ranges,
commercial precision and time, grouped by call site.

    python3 bs_capture/summarize.py bs_capture/run1
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

cap = Path(sys.argv[1])
rows = [json.loads(l) for l in (cap / "calls.jsonl").read_text().splitlines()]


def hdr(hexstr):
    # bytes 12..25 of a commercial blob: 12-13 ?, 14 type, 15 flag, 16 ?,
    # 17-18 moduli_id (u16 LE), 19 level, 20 chains, 21 polys, 22 ext
    b = bytes.fromhex(hexstr)
    return dict(preset=b[4], type=b[14], flag=b[15],
                moduli_id=b[17] | (b[18] << 8), level=b[19], chains=b[20], polys=b[21])


for r in rows:
    r["hi"], r["ho"] = hdr(r["hdr_in"]["head_hex"]), hdr(r["hdr_out"]["head_hex"])

print(f"calls: {len(rows)}")
print("\n== blob shapes (in -> out) ==")
shapes = defaultdict(int)
for r in rows:
    hi, ho = r["hi"], r["ho"]
    shapes[(r["level_in"], hi["moduli_id"], hi["chains"], hi["polys"], hi["flag"], hi["preset"],
            r["level_out"], ho["moduli_id"], ho["chains"], ho["polys"], ho["flag"])] += 1
print("lvl_in mod ch po flag preset -> lvl_out mod ch po flag : count")
for k, v in sorted(shapes.items()):
    print(f"  L{k[0]:<2} {k[1]:>3} {k[2]:>2} {k[3]} {k[4]} 0x{k[5]:02x} -> L{k[6]:<2} {k[7]:>3} {k[8]:>2} {k[9]} {k[10]} : {v}")

print("\n== per call site ==")
site = defaultdict(list)
for r in rows:
    site[f"{r['caller']}:{r['line']}"].append(r)
print(f"{'site':40} {'n':>4} {'|re|max':>9} {'|im|max':>9} {'rms':>9} {'bits min':>8} {'bits med':>8} {'sec mean':>8}")
for s, rs in sorted(site.items(), key=lambda kv: kv[1][0]["call"]):
    b = [r["commercial_bits"] for r in rs]
    print(f"{s:40} {len(rs):4d} {max(r['max_abs_re'] for r in rs):9.3g} "
          f"{max(r['max_abs_im'] for r in rs):9.3g} {max(r['rms'] for r in rs):9.3g} "
          f"{min(b):8.1f} {np.median(b):8.1f} {np.mean([r['seconds'] for r in rs]):8.2f}")

b = np.array([r["commercial_bits"] for r in rows])
t = np.array([r["seconds"] for r in rows])
print(f"\nall: |re|max {max(r['max_abs_re'] for r in rows):.4g}  |im|max {max(r['max_abs_im'] for r in rows):.4g}")
print(f"commercial bits: min {b.min():.1f}  p10 {np.percentile(b, 10):.1f}  median {np.median(b):.1f}  max {b.max():.1f}")
print(f"commercial time: total {t.sum():.1f}s  mean {t.mean():.3f}s  min {t.min():.3f}s  max {t.max():.3f}s")
worst = sorted(rows, key=lambda r: r["commercial_bits"])[:5]
print("worst calls:", [(r["call"], f"{r['commercial_bits']:.1f}", f"{max(r['max_abs_re'], r['max_abs_im']):.3g}") for r in worst])
