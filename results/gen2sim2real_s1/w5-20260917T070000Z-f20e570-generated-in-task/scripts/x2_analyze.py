#!/usr/bin/env python
"""W5 step 7: N-arm comparison on one task (generalises w4_analyze.py).
usage: x2_analyze.py name=path.json [name=path.json ...]   (first arm is the reference)
Each arm: k/n with Wilson 95%; vs the reference: two-proportion z and p, per-episode
agreement; timing and gs-service identity summary; JSON to stdout's sibling file."""
import json
import math
import sys
from pathlib import Path


def wilson(k, n, z=1.959963985):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def two_prop_z(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2); se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if 0 < p < 1 else 0.0
    z = (k1 / n1 - k2 / n2) / se if se else 0.0
    pv = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, pv


def detectable_gap(n, p=0.6, z_a=1.96, z_b=0.84):
    return (z_a + z_b) * math.sqrt(2 * p * (1 - p) / n)


def main(specs):
    arms = []
    for s in specs:
        name, path = s.split("=", 1)
        d = json.load(open(path)); arms.append((name, d))
    ref_name, ref = arms[0]
    n = ref["episodes"]
    print("task %s/t%d  steps=%d  episodes=%d per arm  language: %s" % (ref["suite"], ref["task_id"], ref["steps"], n, ref.get("language")))
    out = {"task": "%s/t%d" % (ref["suite"], ref["task_id"]), "episodes": n, "arms": {}}
    for judge in ("cpu_judge", "warp_judge"):
        print("\n[%s]" % judge)
        for name, d in arms:
            rows = d["rows"][:n]; k = sum(1 for r in rows if r[judge]); lo, hi = wilson(k, n)
            line = "  %-14s %3d/%d = %.3f  Wilson 95%% [%.3f, %.3f]" % (name, k, n, k / n, lo, hi)
            a = out["arms"].setdefault(name, {}); a[judge] = {"k": k, "n": n, "rate": k / n, "wilson95": [lo, hi], "config": d["config"], "swap": d.get("swap_object")}
            if name != ref_name:
                kr = sum(1 for r in ref["rows"][:n] if r[judge]); z, pv = two_prop_z(k, n, kr, n)
                agree = sum(1 for r1, r2 in zip(ref["rows"][:n], rows) if r1[judge] == r2[judge])
                flips = [ep for ep, (r1, r2) in enumerate(zip(ref["rows"][:n], rows)) if r1[judge] != r2[judge]]
                line += "   vs %s %+.3f  z=%+.2f p=%.3f  agree %d/%d  flips %s" % (ref_name, (k - kr) / n, z, pv, agree, n, flips[:10])
                a[judge].update({"diff_vs_ref": (k - kr) / n, "z": z, "p": pv, "agree": agree, "flips": flips})
            print(line)
        print("  smallest gap this n resolves at ~80%% power (p~0.6): %.2f" % detectable_gap(n))
    print("\ntiming_s per arm:")
    for name, d in arms:
        t = d.get("timing_s", {}); print("  %-14s %s" % (name, json.dumps(t)))
        out["arms"][name]["timing_s"] = t
        g = d.get("gs_service")
        if g:
            print("  %-14s gs: renders=%s distinct_sha=%s backends=%s identity_checks=%s" % ("", g.get("renders"), [s[:12] for s in g.get("distinct_artifact_sha256", [])], g.get("distinct_backends"), g.get("identity_checks")))
            out["arms"][name]["gs_service"] = {k: v for k, v in g.items() if k in ("renders", "distinct_artifact_sha256", "distinct_backends", "identity_checks", "render_ms_total", "wire_ms_total")}
    # pairing evidence: settled qpos hashes per episode
    ref_sha = [r["reset"]["settled_qpos_sha256"] for r in ref["rows"][:n]]
    for name, d in arms[1:]:
        sha = [r["reset"]["settled_qpos_sha256"] for r in d["rows"][:n]]
        same = sum(1 for a_, b_ in zip(ref_sha, sha) if a_ == b_)
        print("  %-14s settled-qpos identical to %s: %d/%d (differs by construction when the geometry differs)" % (name, ref_name, same, n))
        out["arms"][name]["settled_identical_to_ref"] = same
    outp = Path(specs[0].split("=", 1)[1]).parent / "x2_analysis.json"
    outp.write_text(json.dumps(out, indent=1)); print("\nwrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
