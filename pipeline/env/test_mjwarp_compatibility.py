#!/usr/bin/env python3
"""Unit checks for explicit runtime-only MJWarp compatibility policies."""

from __future__ import annotations

import mujoco

from warp_vec_env import apply_mjwarp_compatibility


XML = """
<mujoco>
  <asset>
    <mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
  </asset>
  <worldbody>
    <body><freejoint/><geom name="box" type="box" size=".1 .1 .1" margin=".01"/></body>
    <body pos="0 0 .5"><freejoint/><geom name="mesh" type="mesh" mesh="tetra" margin=".02"/></body>
    <body pos="0 0 1"><freejoint/><geom name="sphere" type="sphere" size=".1" margin=".03"/></body>
  </worldbody>
  <contact><pair geom1="box" geom2="mesh" margin=".04"/></contact>
</mujoco>
"""


def fresh_model():
    return mujoco.MjModel.from_xml_string(XML)


def main() -> None:
    strict = fresh_model()
    strict_margins = strict.geom_margin.copy()
    strict_record = apply_mjwarp_compatibility(strict, "strict")
    assert (strict.geom_margin == strict_margins).all()
    assert not strict_record["runtime_model_mutated"]

    zeroed = fresh_model()
    zero_record = apply_mjwarp_compatibility(zeroed, "zero_box_mesh_margins")
    names = {item["name"] for item in zero_record["changed_geoms"]}
    assert names == {"box", "mesh"}
    sphere_id = mujoco.mj_name2id(zeroed, mujoco.mjtObj.mjOBJ_GEOM, "sphere")
    assert float(zeroed.geom_margin[sphere_id]) == 0.03
    assert len(zero_record["changed_pairs"]) == 1
    assert float(zeroed.pair_margin[0]) == 0.0
    assert not zero_record["source_assets_modified"]

    disabled = fresh_model()
    disable_record = apply_mjwarp_compatibility(
        disabled, "disable_multiccd_nativeccd"
    )
    assert disable_record["multiccd_disabled"]
    assert disable_record["nativeccd_disabled"]
    assert float(disabled.geom_margin[0]) == 0.01
    print("MJWarp runtime compatibility policies PASS")


if __name__ == "__main__":
    main()
