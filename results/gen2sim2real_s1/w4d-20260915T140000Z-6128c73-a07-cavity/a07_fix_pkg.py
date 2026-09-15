"""Re-stamp the rebuilt package's MJCF hash after the hull list was rewritten.

`load_package` checks the MJCF's own sha256 as well as each hull's, which is the
point of the package format: a hand-edited scene is rejected rather than
silently run. The hash has to be recomputed from the file that is actually
there, and only after the file is final.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DST = Path("/root/asset_packages_rebuilt/A07")


def main() -> int:
    xml = DST / "A07.xml"
    data = xml.read_bytes()
    pkg = json.loads((DST / "package.json").read_text())
    pkg["physics"]["mjcf"] = {"path": "A07.xml", "bytes": len(data),
                              "sha256": hashlib.sha256(data).hexdigest()}
    (DST / "package.json").write_text(json.dumps(pkg, indent=1))
    print(f"mjcf {len(data)} bytes sha {pkg['physics']['mjcf']['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
