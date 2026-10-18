#!/usr/bin/env python3
"""Back up LIBERO's object assets once, and restore them between swap conditions.

Swap experiments edit LIBERO's installed asset tree in place (the benchmark loads
objects by path, so there is no other hook).  Every condition must therefore start
from byte-identical originals, and "restored" has to be checked, not assumed: a
condition once ran on a half-restored tree, and an evaluation once read an XML
that was being rewritten under it (plan risk 19).

``restore`` is incremental: it only looks at what a swap can touch -- each object
directory's ``*.xml``, ``visual/*.msh`` and textures (``*.png/*.jpg/*.jpeg``) --
compares size+mtime first and bytes second, and removes the ``collision_coacd/``
directory a swap adds.  That took a full-tree restore from ~70 min to 0.3 s.
Textures were added to the list after a round whose generated textures survived a
"restore" (C6).  ``diff_objects`` is the check: an empty list means restored.
"""
from __future__ import annotations

import filecmp
import glob
import os
import shutil
from pathlib import Path

TOUCHED = ("*.xml", os.path.join("visual", "*.msh"), "*.png", "*.jpg", "*.jpeg")
ADDED_DIRS = ("collision_coacd",)


def object_dir(assets: str | Path, name: str) -> Path:
    """Resolve one operable object, excluding LIBERO's independent scene copies.

    ``scenes/black_book`` duplicates the name of the runtime object loaded from
    ``turbosquid_objects``. Choosing the first directory would make swap, status
    and restore agree on a file the benchmark never reads. Multiple object
    candidates remain an identity error rather than an alphabetical choice.
    """
    assets = Path(assets)
    hits = sorted(
        p for p in assets.rglob(name)
        if p.is_dir() and p.relative_to(assets).parts[0] != "scenes"
    )
    if not hits:
        raise FileNotFoundError(f"no object directory named {name!r} under {assets}")
    if len(hits) != 1:
        raise ValueError(f"ambiguous object directory for {name!r}: {hits}")
    return hits[0]


def backup_once(assets: str | Path, backup: str | Path) -> bool:
    """Copy the whole asset tree to ``backup`` unless it already exists."""
    if Path(backup).exists():
        return False
    shutil.copytree(assets, backup, symlinks=True)
    return True


def _pairs(assets: Path, backup: Path, name: str):
    d = object_dir(assets, name)
    bdir = backup / d.relative_to(assets)
    for pat in TOUCHED:
        for src in glob.glob(str(bdir / pat)):
            yield Path(src), d / Path(src).relative_to(bdir)


def _same(a: Path, b: Path) -> bool:
    if not b.exists():
        return False
    sa, sb = a.stat(), b.stat()
    if sa.st_size == sb.st_size and abs(sa.st_mtime - sb.st_mtime) < 1e-6:
        return True
    return filecmp.cmp(a, b, shallow=False)


def diff_objects(assets: str | Path, backup: str | Path, names) -> list[str]:
    """Files (and added dirs) that differ from the backup; empty means restored."""
    assets, backup = Path(assets), Path(backup)
    out = []
    for name in names:
        for src, dst in _pairs(assets, backup, name):
            if not _same(src, dst):
                out.append(str(dst))
        d = object_dir(assets, name)
        for extra in ADDED_DIRS:
            if (d / extra).is_dir() and not (backup / d.relative_to(assets) / extra).is_dir():
                out.append(str(d / extra))
    return out


def restore(assets: str | Path, backup: str | Path, names) -> dict[str, int]:
    """Bring the named objects back to the backup; returns counts of what was done."""
    assets, backup = Path(assets), Path(backup)
    if not backup.exists():
        raise FileNotFoundError(f"no backup at {backup}")
    restored = removed = 0
    for name in names:
        for src, dst in _pairs(assets, backup, name):
            if not _same(src, dst):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst); restored += 1
        d = object_dir(assets, name)
        for extra in ADDED_DIRS:
            if (d / extra).is_dir() and not (backup / d.relative_to(assets) / extra).is_dir():
                shutil.rmtree(d / extra); removed += 1
    return {"restored_files": restored, "removed_dirs": removed}
