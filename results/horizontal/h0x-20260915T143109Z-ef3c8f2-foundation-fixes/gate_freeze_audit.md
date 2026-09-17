# Gate-suite freeze audit (H0x X2a)

## Correction (2026-09-17, H0y)

The conclusion below is wrong. All "actual" hashes in this file were computed on
Python 3.13.  `compute_gate_suite_semantic_sha256()` hashed `ast.dump(...)`,
whose output differs between interpreter versions; on Python 3.10 (every
vertical-line environment) the v1 value `6a41800f…` always matched.  Commit
`5ad4a27` (v2) was reverted in H0y and the hash was replaced by an
interpreter-independent canonical form (v3).  See `results/horizontal/h0y-*/`.

Date: 2026-09-15

## Conclusion

The v1 frozen hash never matched any committed implementation. The executable
gate AST has not changed since `b1a490d`; therefore this is a bad recorded
constant, not a semantic drift. Refreeze as v2 with the computed hash.

## Recomputed hashes

| commit | frozen | actual |
|---|---|---|
| `b1a490d` | `6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46` | `969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79` |
| `af8d6b5` | `6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46` | `969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79` |
| `ef3c8f2` | `6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46` | `969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79` |

The actual hash was computed from a temporary worktree copy of each commit with
the import-time `assert_gate_suite_frozen()` call disabled. The hash function
only includes top-level functions/classes plus `THRESHOLDS`/`GATE_FUNCS`
assignments in its AST payload, so removing the trailing call does not change
the hash.

Each audited commit has exactly one import-time call site:

| commit | path | line |
|---|---|---:|
| `b1a490d` | `pipeline/scripts/asset_gates.py` | 970 |
| `af8d6b5` | `pipeline/assets/asset_gates.py` | 970 |
| `ef3c8f2` | `pipeline/assets/asset_gates.py` | 970 |

## `b1a490d` diff review

Files:

- `pipeline/scripts/asset_gates.py`
- `pipeline/scripts/ingest_contracts.py`

| file | hunk | what changed | affects gate decision? |
|---|---|---|---|
| `asset_gates.py` | import block | adds `ast`, `hashlib`, `json`, gate-suite constants, `frozen_gate_threshold` import | no |
| `asset_gates.py` | `_result` threshold | wraps threshold payload with frozen suite metadata | no; metadata only |
| `asset_gates.py` | new functions | adds `compute_gate_suite_semantic_sha256`, `gate_suite_manifest`, `assert_gate_suite_frozen` | no; adds identity/refusal |
| `asset_gates.py` | module tail | calls `assert_gate_suite_frozen()` at import time | no threshold change; adds refusal |
| `ingest_contracts.py` | constants | adds version/hash keys | no |
| `ingest_contracts.py` | `GateResult` validation | requires suite version/hash in threshold payload | admission metadata; no threshold change |
| `ingest_contracts.py` | helpers | adds `frozen_gate_threshold`, `assert_gate_result_current` | rejection policy only |
| `ingest_contracts.py` | gate list | adds `REQUIRED_CPU_GATES`, `passed_gate_set` | no change to `REQUIRED_GATES` |
| `ingest_contracts.py` | `assert_ingested` | refuses stale suite verdicts | rejection policy only |

No hunk changes a threshold value, a measurement semantic, or the required gate
list. The import-time assertion is the only behavior that can fail on these
commits, and it fails because the recorded hash was wrong from the start.

## Persisted-verdict search

Command searched:

```bash
grep -rIl --include='*.json' -E '6a41800f1d4c6c37|_gate_suite_semantic_sha256' \
  <lxc>/cwmj-horizontal <lxc>/ConvexWarp-MJ <lxc>/embodied-data <lxc>/assets_upstream
```

Result: no matching files. No persisted v1 verdict needs migration.

Temporary worktrees `/tmp/gf_b1a490d`, `/tmp/gf_af8d6b5`, `/tmp/gf_ef3c8f2`
were removed after the audit.
