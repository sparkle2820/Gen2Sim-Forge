# External source catalogs

These manifests admit **source metadata**, not dataset bytes or unvalidated
MuJoCo assets.  They are intentionally separate from the geometry registry.

- `overlay_sources.json` records task, perturbation, evaluation, and appearance
  layers that attach to an existing benchmark, scene, or geometry identity.
- `data_sources.json` records real trajectories, embodiment/interface metadata,
  cameras, actions, modalities, time alignment, provenance, and licence policy.

Every source and component has one explicit operational status:

- `PASS`: the named, narrowly scoped component is evidenced and contract-complete.
- `REFUSED`: the validator made a negative admission decision.
- `BLOCKED`: a named external or prerequisite action is still required.
- `INCOMPLETE`: required fields or evidence are absent.
- `ERROR`: collection or parsing failed; this is never interpreted as rejection
  or success.

`PASS` is layer-specific.  For example, LIBERO-plus perturbation metadata may
be `PASS` while its new physical meshes remain `ROOT/BLOCKED`.  Gaussian splats
are `APPEARANCE`, never collision geometry.  DATA records never create a
simulation-asset root; DexYCB references the existing YCB lineage.

Validate adjudication completeness:

```bash
python3 pipeline/scripts/source_catalog.py \
  pipeline/catalogs/overlay_sources.json \
  pipeline/catalogs/data_sources.json
```

Require every source to be immediately usable (currently expected to fail on
Open X-Embodiment until concrete subsets and their individual licences are
pinned):

```bash
python3 pipeline/scripts/source_catalog.py --require-pass \
  pipeline/catalogs/data_sources.json
```

The manifests contain pinned upstream revisions or content hashes, access
dates, and claim-level evidence.  They deliberately do not download large
archives.  Any future physical geometry component must enter `ROOT`, preserve
licence lineage, deduplicate against the registry, and pass the eight asset
gates before its status can become `PASS`.

## Identity and dedup audit

`asset_identity_fixtures.json` exercises cross-source identities through the
same persistent resolver used by future ingests. `asset_identity_ledger.json`
is its schema-versioned result; `asset_identity_audit.json` records the verdicts,
before/after counts, catalog audit, and the current local LIBERO mesh measurement.
`libero_collision_identity_audit.json` is the fail-closed audit of compiled,
contact-enabled MJCF geom schemes.  It records every standalone compile failure
and inventories loose `*_col.obj` files separately instead of pretending each
file is a complete collision family.

Regenerate without downloading upstream data:

```bash
python3 pipeline/scripts/asset_registry.py \
  --mesh-audit '/path/to/LIBERO/libero/libero/assets/**/*.obj' \
  --identity-claims pipeline/catalogs/asset_identity_fixtures.json \
  --source-catalog pipeline/catalogs/overlay_sources.json \
  --source-catalog pipeline/catalogs/data_sources.json \
  --identity-ledger pipeline/catalogs/asset_identity_ledger.json \
  --audit-output pipeline/catalogs/asset_identity_audit.json
```

Delete or move the generated ledger before a from-empty regeneration. Replaying
the same records is intentionally idempotent and returns their original verdicts.

Regenerate the collision audit against an installed LIBERO tree:

```bash
python3 pipeline/scripts/asset_registry.py \
  --mjcf-collision-audit '/path/to/LIBERO/libero/assets/**/*.xml' \
  --loose-collision-parts '/path/to/LIBERO/libero/assets/**/*_col.obj' \
  --audit-output pipeline/catalogs/libero_collision_identity_audit.json
```

The YCB and GSO importers now admit accepted object, collision, and CoACD-derived
claims atomically through a sidecar `IdentityLedger` before mutating the legacy
registry. Pass `--identity-ledger`; otherwise `registry.json` uses the deterministic
sidecar `registry.identity.json`.

The audit has three intentionally different evidence levels:

- local LIBERO visual meshes are actual files (`*_col` parts are counted but not
  misreported as visual objects or grouped collision schemes);
- OVERLAY/DATA results are an audit of the shipped metadata catalogs only;
- cross-source hashes are executable fixtures that prove policy mechanics, not
  full-mesh coverage of undownloaded YCB/DexYCB/BEHAVIOR/RLBench collections.

`DISTINCT` means a new identity candidate. It never means the eight asset gates
ran or the candidate is an ingested asset.

New identity-bearing catalog and ingest records must be adjudicated through
`IdentityLedger.resolve()`. `AssetRegistry.add()` remains a compatibility API
for historical registry files; it does not enforce canonical object-id claims
and must not be treated as the identity-admission seam.
