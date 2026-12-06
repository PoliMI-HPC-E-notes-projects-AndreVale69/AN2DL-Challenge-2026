#!/usr/bin/env python3
"""Replay S-next-12 using the original 12 component probability CSVs.

Usage: python replay_s_next12.py WAVE11_ROOT OUTPUT.csv
WAVE11_ROOT is the archived wave11_foundation_optimization_20261128
directory containing the five final_* subdirectories.
"""
import argparse
import csv
import hashlib
import io
import math
from contextlib import ExitStack
from pathlib import Path

EXPECTED_SHA256 = "7aab07ae2de0fe0b9c9fbf068f278298f5183e7e051b38ecc0541b9f0f442c23"

def replay(root: Path) -> bytes:
    groups = [[root / "final_s_next7_20261130/hp6_rgb_probabilities.csv"]]
    groups += [
        [root / folder / f"d2_s{seed}_probabilities.csv" for seed in seeds]
        for folder, seeds in [
            ("final_lp_20261201", (42, 43, 44)),
            ("final_cnb_20261130", (42, 43)),
            ("final_cnl_20261130", (42, 43, 44)),
            ("final_lpl_20261201", (42, 43, 44)),
        ]
    ]
    with ExitStack() as stack:
        readers = [[csv.DictReader(stack.enter_context(p.open())) for p in group] for group in groups]
        out = io.StringIO(newline="")
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "label"])
        for i in range(14736):
            image_id = f"test_{i:05d}"
            members = []
            for group in readers:
                rows = [next(reader) for reader in group]
                if not all(row["id"] == image_id for row in rows):
                    raise ValueError(f"ID mismatch: {image_id}")
                probabilities = [[float(row[f"p{j}"]) for j in range(10)] for row in rows]
                if not all(all(math.isfinite(x) and x >= 0 for x in p) and abs(sum(p) - 1) < 1e-4 for p in probabilities):
                    raise ValueError(f"Invalid probabilities: {image_id}")
                members.append([sum(p[j] for p in probabilities) / len(rows) for j in range(10)])
            prediction = [0.35 * members[0][j] + 0.65 * sum(m[j] for m in members[1:]) / 4 for j in range(10)]
            writer.writerow([image_id, max(range(10), key=prediction.__getitem__)])
        if any(next(reader, None) is not None for group in readers for reader in group):
            raise ValueError("Unexpected extra prediction rows")
    result = out.getvalue().encode()
    if hashlib.sha256(result).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Reconstruction does not match the recorded submission SHA-256")
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave11_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("xb") as file:
        file.write(replay(args.wave11_root))
    print(EXPECTED_SHA256)

if __name__ == "__main__":
    main()
