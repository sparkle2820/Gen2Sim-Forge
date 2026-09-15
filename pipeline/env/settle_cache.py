#!/usr/bin/env python3
"""Share one settled state between the arms of an A/B, instead of settling twice.

W3 established the two layers separately. The bank draw is exact: the qpos
`reset` writes is byte-identical across processes and across GPUs (five
episodes, two cards, same sha256, qvel exactly zero). The qpos **after**
`settle()` is not -- two runs of the same arm on the same card differed by up to
0.053 L2, more than two different cards did. So the arms of a paired comparison
could be said to sweep the same bank entries and could NOT be said to start from
identical conditions.

That gap is not a bug to hunt: `settle()` runs contact-resolving physics, and
that physics is not bit-reproducible between processes. The fix is to stop
running it twice. One process settles, writes the resulting world state here,
and every arm restores it -- so the states are identical by construction rather
than by hope.

The cache records the PRE-settle fingerprint of every world it holds, and
`load` refuses to restore into a run whose bank draw does not match. Without
that check a stale cache would silently start the policy from another task's
scene, which is exactly the failure mode `CLAUDE.md` records for
`use_fixed_reset_state_ids`: a key that is written, never verified, and
therefore wrong in a way nothing reports.
"""
from __future__ import annotations

import hashlib

import numpy as np

SCHEMA = "settle_cache_v1"


def fingerprint(qpos) -> str:
    """sha256 of one world's qpos, as the reset probe fingerprints it."""
    a = np.ascontiguousarray(np.asarray(qpos, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def save(env, path, idx, pre_settle_qpos) -> dict:
    """Write the settled state of `idx`, tagged with its pre-settle fingerprints.

    Call AFTER `settle()`, passing the qpos those worlds had BEFORE it: the
    fingerprint is what a later run checks itself against, so it has to describe
    the draw, not the result.
    """
    idx = np.asarray(idx, dtype=np.int64).ravel()
    pre = np.asarray(pre_settle_qpos, dtype=np.float64)
    if pre.ndim != 2 or len(pre) != len(idx):
        raise ValueError("pre_settle_qpos must be one row per world in idx, "
                         "got %s for %d worlds" % (pre.shape, len(idx)))
    snap = env.snapshot_worlds(idx)
    payload = {"__schema__": np.array(SCHEMA),
               "__idx__": idx,
               "__pre__": np.array([fingerprint(q) for q in pre])}
    for k, v in snap.items():
        payload["state__" + k] = np.asarray(v)
    np.savez(str(path), **payload)
    return {"path": str(path), "worlds": int(len(idx)),
            "fields": sorted(snap.keys()),
            "pre_settle_sha": [s[:12] for s in payload["__pre__"]]}


def load(env, path, idx, pre_settle_qpos) -> dict:
    """Restore the cached settled state into `idx`, or refuse and say why.

    The refusal is the point.  A cache that does not describe this draw is worse
    than no cache: the run would proceed, the manifest would say the arms were
    paired, and the policy would be looking at a different scene.
    """
    idx = np.asarray(idx, dtype=np.int64).ravel()
    pre = np.asarray(pre_settle_qpos, dtype=np.float64)
    with np.load(str(path), allow_pickle=False) as z:
        schema = str(z["__schema__"])
        if schema != SCHEMA:
            raise ValueError("%s holds schema %r, expected %r"
                             % (path, schema, SCHEMA))
        want = [str(s) for s in z["__pre__"]]
        got = [fingerprint(q) for q in pre]
        if len(want) != len(got):
            raise ValueError("%s holds %d worlds, this run has %d"
                             % (path, len(want), len(got)))
        bad = [i for i, (w, g) in enumerate(zip(want, got)) if w != g]
        if bad:
            raise ValueError(
                "%s was written for a different bank draw: world %d expected "
                "pre-settle %s, this run drew %s"
                % (path, bad[0], want[bad[0]][:12], got[bad[0]][:12]))
        snap = {k[len("state__"):]: z[k] for k in z.files
                if k.startswith("state__")}
    env.restore_worlds(snap, idx)
    return {"path": str(path), "worlds": int(len(idx)),
            "fields": sorted(snap.keys()),
            "pre_settle_sha": [s[:12] for s in got]}
