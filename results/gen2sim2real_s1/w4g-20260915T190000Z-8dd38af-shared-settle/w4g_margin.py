"""Identification margin, the way W3 defined it, for two probe runs."""
import json
import sys

import numpy as np


def load(p):
    with open(p) as f:
        d = json.load(f)
    return d, np.array([r["qpos"] for r in d["rows"]], np.float64)


def main():
    (da, a), (db, b) = load(sys.argv[1]), load(sys.argv[2])
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    D = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    diag = np.diag(D)
    off = D + np.eye(n) * 1e9
    nearest_is_diag = int((off.argmin(axis=1) == np.arange(n)).sum()
                          if diag.max() > 0 else n)
    nearest_ok = sum(1 for i in range(n) if D[i].argmin() == i)
    margin = (float(off.min()) / float(diag.max())) if diag.max() > 0 else float("inf")
    print("%-8s vs %-8s  n=%d" % (da["mode"], db["mode"], n))
    print("   diagonal  max %.6e   mean %.6e" % (diag.max(), diag.mean()))
    print("   off-diag  min %.6e" % off.min())
    print("   nearest neighbour on the diagonal: %d/%d" % (nearest_ok, n))
    print("   identification margin: %s" % (
        "infinite (diagonal is exactly zero)" if diag.max() == 0
        else "%.2fx" % margin))
    print("   identical post-settle sha: %d/%d" % (
        sum(1 for x, y in zip(da["rows"], db["rows"])
            if x["post_sha"] == y["post_sha"]), n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
