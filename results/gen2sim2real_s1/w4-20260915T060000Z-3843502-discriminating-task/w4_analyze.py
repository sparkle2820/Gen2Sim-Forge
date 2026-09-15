"""W4: compare the native and gsplat arms on one task, and say what n supports.

Three things this refuses to do, because the repo has paid for each of them:

* quote a bare point estimate -- every rate carries a Wilson interval;
* call the comparison paired -- W3 established the two arms share the bank
  entry per episode but not the settled state, so per-episode agreement is
  reported as an observation, never used as a paired test;
* claim a difference the sample cannot resolve -- the detectable effect at this
  n is printed next to the observed one.
"""
import json
import math
import sys

import numpy as np


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0)
    z = (p1 - p2) / se
    # two-sided normal tail
    pv = math.erfc(abs(z) / math.sqrt(2))
    return (z, pv)


def detectable_gap(n: int, p: float = 0.7, z_a: float = 1.96, z_b: float = 0.84) -> float:
    """Smallest difference this n could resolve at ~80% power, two arms of n."""
    se = math.sqrt(2 * p * (1 - p) / n)
    return (z_a + z_b) * se


def load(path: str):
    d = json.load(open(path))
    rows = d["rows"]
    return d, rows


def main(native_path: str, gsplat_path: str) -> int:
    dn, rn = load(native_path)
    dg, rg = load(gsplat_path)
    n = min(len(rn), len(rg))
    print(f"task {dn['suite']}/t{dn['task_id']}  steps={dn['steps']}  episodes={n} per arm")
    print(f"channels: {dn['config']}  vs  {dg['config']}")
    print(f"language: {dn.get('language')}\n")

    for judge in ("cpu_judge", "warp_judge"):
        kn = sum(bool(r[judge]) for r in rn[:n])
        kg = sum(bool(r[judge]) for r in rg[:n])
        ln, hn = wilson(kn, n)
        lg, hg = wilson(kg, n)
        z, pv = two_proportion_z(kn, n, kg, n)
        print(f"[{judge}]")
        print(f"  native {kn:3d}/{n} = {kn/n:.3f}  Wilson 95% [{ln:.3f}, {hn:.3f}]")
        print(f"  gsplat {kg:3d}/{n} = {kg/n:.3f}  Wilson 95% [{lg:.3f}, {hg:.3f}]")
        print(f"  difference {(kn-kg)/n:+.3f}   two-proportion z={z:+.2f}  p={pv:.3f}")
        print(f"  smallest gap this n could resolve at ~80% power: "
              f"{detectable_gap(n, max(kn, kg)/n if n else 0.7):.3f}\n")

    # Per-episode agreement is an observation, not a paired test: the two arms
    # share the bank entry but not the settled state (W3 section 3).
    agree = sum(1 for i in range(n) if bool(rn[i]["cpu_judge"]) == bool(rg[i]["cpu_judge"]))
    flips = [(i, bool(rn[i]["cpu_judge"]), bool(rg[i]["cpu_judge"]))
             for i in range(n) if bool(rn[i]["cpu_judge"]) != bool(rg[i]["cpu_judge"])]
    print(f"per-episode cpu_judge agreement: {agree}/{n}")
    if flips:
        print(f"  episodes that differ (native, gsplat): {flips[:12]}")
    print("  ⚠️ not a paired test: the arms share the bank entry per episode, "
          "not the settled state.\n")

    # Pairing evidence, if the runs carry reset fingerprints.
    if "reset" in rn[0] and "reset" in rg[0]:
        qn = np.array([r["reset"]["settled_qpos"] for r in rn[:n]])
        qg = np.array([r["reset"]["settled_qpos"] for r in rg[:n]])
        M = np.linalg.norm(qn[:, None] - qg[None], axis=2)
        diag = np.array([M[i, i] for i in range(n)])
        off = np.array([M[i, j] for i in range(n) for j in range(n) if i != j])
        nearest_ok = [int(M[i].argmin()) for i in range(n)] == list(range(n))
        print(f"initial-state pairing: nearest-neighbour is the diagonal for every "
              f"episode: {nearest_ok}")
        print(f"  diagonal max {diag.max():.5f}  mean {diag.mean():.5f}  "
              f"off-diagonal min {off.min():.5f}  margin {off.min()/diag.max():.2f}x")
        print(f"  distinct settled sha: native {len({r['reset']['settled_qpos_sha256'] for r in rn[:n]})}/{n}, "
              f"gsplat {len({r['reset']['settled_qpos_sha256'] for r in rg[:n]})}/{n}\n")

    for tag, d in (("native", dn), ("gsplat", dg)):
        if "timing_s" in d:
            print(f"{tag} timing_s: {json.dumps(d['timing_s'])}")
        if "gs_service" in d:
            g = d["gs_service"]
            print(f"{tag} gs_service: renders={g.get('renders')} "
                  f"sha={g.get('distinct_artifact_sha256')} "
                  f"backends={g.get('distinct_backends')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
