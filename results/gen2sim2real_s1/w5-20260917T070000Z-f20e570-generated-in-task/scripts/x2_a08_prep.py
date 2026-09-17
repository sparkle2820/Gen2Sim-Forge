"""A08 = LIBERO's tomato_sauce as a Stage-1A asset (inventory entry only; the MJCF
and meshes are LIBERO's own, as for A01)."""
import json, sys
from pathlib import Path
for d in ("assets", "appearance", "env", ""):
    sys.path.insert(0, "/root/a07_testrepo/pipeline/" + d)
from asset_registry import geometry_hash
L = Path("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce")
inv = {"schema": "asset_inventory_v1_addendum", "code_baseline": "f20e570",
       "note": "A08 is LIBERO's tomato_sauce benchmark can, imported through the same S3 chain as G01 (its generation) so the two appearance faces are comparable; W5 step 4/7.",
       "assets": [{"id": "A08", "candidate_id": "tomato_sauce", "mesh_path": str(L / "textured.obj"), "mjcf_path": str(L / "tomato_sauce.xml"),
                   "texture_path": str(L / "texture_map.png"), "source_family": "LIBERO", "mjcf_mesh_scale": [0.01, 0.01, 0.01],
                   "candidate_geometry_hash": geometry_hash(str(L / "textured.obj")), "source_asset_license": "UNDECLARED (LIBERO)", "cpu_xml_compile": "NOT_RUN"}]}
Path("/root/x2").mkdir(exist_ok=True)
Path("/root/x2/asset-inventory-A08.json").write_text(json.dumps(inv, indent=2)); print("wrote inventory, hash", inv["assets"][0]["candidate_geometry_hash"])
