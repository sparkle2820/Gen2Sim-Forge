"""Build an A07 asset package around the rebuilt 11-hull decomposition.

The package is the unit the grasp sweep loads, and `load_package` verifies every
file against the sha256 recorded in package.json -- so the hull list cannot just
be pointed at new files, it has to be rewritten with their real hashes. The
visual mesh, mass, inertia and the appearance artifact are carried over
untouched: the only thing that differs between the two packages is the
collision decomposition, which is what makes the comparison a comparison.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

SRC = Path("/root/asset_packages/A07")
DST = Path("/root/asset_packages_rebuilt/A07")
HULLS = Path("/root/a07_official/assets/canonical-5a6ff19153")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    pkg = json.loads((DST / "package.json").read_text())
    parts = sorted(HULLS.glob("part_*.obj"))
    pkg["physics"]["collision_hulls"] = [
        {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in parts]
    pkg["physics"]["coacd_parameters"] = json.loads(
        (Path("/root/a07_official") / "index.json").read_text()
    )["assets"][0]["parameters"]
    (DST / "package.json").write_text(json.dumps(pkg, indent=1))

    xml = (DST / "A07.xml").read_text()
    head, rest = xml.split('<mesh name="A07_hull0"', 1)
    assets = "".join('<mesh name="A07_hull%d" file="%s"/>\n    ' % (i, p)
                     for i, p in enumerate(parts))
    after_assets = rest.split("</asset>", 1)[1]
    body_head, body_rest = after_assets.split('<geom name="A07_hull0"', 1)
    geoms = "".join('<geom name="A07_hull%d" type="mesh" mesh="A07_hull%d" '
                    'group="3"/>\n      ' % (i, i) for i in range(len(parts)))
    tail = body_rest.split("</body>", 1)[1]
    (DST / "A07.xml").write_text(
        head + assets.rstrip() + "\n  </asset>" + body_head
        + geoms.rstrip() + "\n    </body>" + tail)

    print(f"wrote {DST} with {len(parts)} hulls")
    print(f"  visual sha unchanged: {pkg['physics']['canonical_mesh']['sha256'][:16]}")
    print(f"  params: threshold={pkg['physics']['coacd_parameters']['threshold']} "
          f"merge={pkg['physics']['coacd_parameters']['merge']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
