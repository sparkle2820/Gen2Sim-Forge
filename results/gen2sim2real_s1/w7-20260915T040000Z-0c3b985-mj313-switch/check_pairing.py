"""Check the two N=20 arms started each episode from the same bank state.

`w3_probe_reset.py` established the mechanism on a replica of the closed loop's
config. This reads the real runs instead, so the pairing claim rests on the
artifacts the success numbers came from rather than on a probe that resembles
them.

The test is the one the probe used: for every episode i, the nearest settled
qpos in the other arm must be episode i, and the diagonal must sit well below
the separation between distinct bank states. Identity is not expected -- settle
is not reproducible across processes -- so a tolerance would be the wrong shape
of test. Nearest-neighbour assignment is the right one.
"""
import json
import sys

import numpy as np


def load(path):
    d = json.load(open(path))
    rows = d.get("rows", [])
    if not rows or "reset" not in rows[0]:
        raise SystemExit(f"{path}: no reset fingerprints; the run predates the patch")
    q = np.array([r["reset"]["settled_qpos"] for r in rows], np.float64)
    sha = [r["reset"]["settled_qpos_sha256"] for r in rows]
    cpu = [bool(r["cpu_judge"]) for r in rows]
    warp = [bool(r["warp_judge"]) for r in rows]
    return d, q, sha, cpu, warp


def main(a_path, b_path):
    da, qa, sa, ca, wa = load(a_path)
    db, qb, sb, cb, wb = load(b_path)
    n = min(len(qa), len(qb))
    print(f"arms: {da.get('config')} (n={len(qa)})  vs  {db.get('config')} (n={len(qb)})")

    M = np.linalg.norm(qa[:n, None, :] - qb[None, :n, :], axis=2)
    diag = np.array([M[i, i] for i in range(n)])
    off = np.array([M[i, j] for i in range(n) for j in range(n) if i != j])
    argmin = [int(M[i].argmin()) for i in range(n)]
    ok = argmin == list(range(n))

    print(f"diagonal  L2: max {diag.max():.5f}  mean {diag.mean():.5f}")
    print(f"off-diag  L2: min {off.min():.5f}")
    print(f"nearest-neighbour is the diagonal for every episode: {ok}")
    if not ok:
        bad = [(i, argmin[i]) for i in range(n) if argmin[i] != i]
        print(f"  MISMATCHED episodes (i -> nearest j): {bad}")
    print(f"separation margin (off-diag min / diagonal max): "
          f"{off.min() / diag.max():.2f}x")

    # Within-arm separation confirms the sweep visited distinct states at all.
    for name, q, sha in (("A", qa[:n], sa[:n]), ("B", qb[:n], sb[:n])):
        d = [np.linalg.norm(q[i] - q[j]) for i in range(n) for j in range(i + 1, n)]
        print(f"{name}: distinct sha {len(set(sha))}/{n}, "
              f"within-arm pairwise L2 min {min(d):.5f}")

    print(f"\ncpu_judge  A {sum(ca)}/{len(ca)}   B {sum(cb)}/{len(cb)}")
    print(f"warp_judge A {sum(wa)}/{len(wa)}   B {sum(wb)}/{len(wb)}")
    agree = sum(1 for i in range(n) if ca[i] == cb[i])
    print(f"per-episode cpu_judge agreement: {agree}/{n}")
    print(f"A cpu per-episode: {[int(x) for x in ca[:n]]}")
    print(f"B cpu per-episode: {[int(x) for x in cb[:n]]}")

    for tag, d in (("A", da), ("B", db)):
        if "timing_s" in d:
            print(f"{tag} timing_s: {json.dumps(d['timing_s'])}")
        if "gs_service" in d:
            g = d["gs_service"]
            print(f"{tag} gs_service: renders={g.get('renders')} "
                  f"sha={g.get('distinct_artifact_sha256')} "
                  f"backends={g.get('distinct_backends')}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
