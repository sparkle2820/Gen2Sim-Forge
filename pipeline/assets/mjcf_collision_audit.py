#!/usr/bin/env python3
"""Audit and interactively compare MJCF visual and collision geometry."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np


GEOM_TYPE_NAMES = {
    int(value): name.removeprefix("mjGEOM_").lower()
    for name, value in vars(mujoco.mjtGeom).items()
    if name.startswith("mjGEOM_")
}
VIEW_MODES = ("collision", "visual", "overlay")


def object_name(model: mujoco.MjModel, obj_type, index: int, fallback: str) -> str:
    return mujoco.mj_id2name(model, obj_type, index) or f"{fallback}_{index}"


def mesh_complexity(model: mujoco.MjModel, mesh_id: int) -> dict:
    if mesh_id < 0:
        return {"vertices": 0, "faces": 0}
    return {
        "vertices": int(model.mesh_vertnum[mesh_id]),
        "faces": int(model.mesh_facenum[mesh_id]),
    }


def audit_model(model: mujoco.MjModel) -> dict:
    groups = defaultdict(
        lambda: {
            "geoms": 0,
            "mesh_geoms": 0,
            "primitive_geoms": 0,
            "mesh_vertices": 0,
            "mesh_faces": 0,
        }
    )
    bodies = defaultdict(
        lambda: {
            "visual_geoms": 0,
            "collision_geoms": 0,
            "visual_mesh_faces": 0,
            "collision_mesh_faces": 0,
            "collision_primitives": 0,
        }
    )
    geoms = []

    for geom_id in range(model.ngeom):
        group = int(model.geom_group[geom_id])
        geom_type = int(model.geom_type[geom_id])
        body_id = int(model.geom_bodyid[geom_id])
        mesh_id = int(model.geom_dataid[geom_id]) if geom_type == mujoco.mjtGeom.mjGEOM_MESH else -1
        complexity = mesh_complexity(model, mesh_id)
        body_name = object_name(
            model, mujoco.mjtObj.mjOBJ_BODY, body_id, "body"
        )
        geom_name = object_name(
            model, mujoco.mjtObj.mjOBJ_GEOM, geom_id, "geom"
        )
        is_collision = bool(
            model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]
        )

        group_record = groups[group]
        group_record["geoms"] += 1
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            group_record["mesh_geoms"] += 1
            group_record["mesh_vertices"] += complexity["vertices"]
            group_record["mesh_faces"] += complexity["faces"]
        else:
            group_record["primitive_geoms"] += 1

        body_record = bodies[body_name]
        if is_collision:
            body_record["collision_geoms"] += 1
            body_record["collision_mesh_faces"] += complexity["faces"]
            if geom_type != mujoco.mjtGeom.mjGEOM_MESH:
                body_record["collision_primitives"] += 1
        else:
            body_record["visual_geoms"] += 1
            body_record["visual_mesh_faces"] += complexity["faces"]

        geoms.append(
            {
                "id": geom_id,
                "name": geom_name,
                "body": body_name,
                "group": group,
                "type": GEOM_TYPE_NAMES.get(geom_type, str(geom_type)),
                "collision_enabled": is_collision,
                **complexity,
            }
        )

    body_records = []
    warnings = []
    for body_name, record in sorted(bodies.items()):
        record = {"body": body_name, **record}
        if (
            record["collision_mesh_faces"] > 0
            and record["visual_mesh_faces"] > 0
            and record["collision_mesh_faces"] > record["visual_mesh_faces"]
        ):
            warning = (
                f"{body_name}: collision mesh faces "
                f"{record['collision_mesh_faces']} exceed visual mesh faces "
                f"{record['visual_mesh_faces']}"
            )
            record["warning"] = warning
            warnings.append(warning)
        body_records.append(record)

    return {
        "summary": {
            "nbody": int(model.nbody),
            "ngeom": int(model.ngeom),
            "nmesh": int(model.nmesh),
            "collision_geoms": int(
                np.count_nonzero(
                    (model.geom_contype != 0) | (model.geom_conaffinity != 0)
                )
            ),
            "warnings": len(warnings),
        },
        "groups": {str(key): value for key, value in sorted(groups.items())},
        "bodies": body_records,
        "geoms": geoms,
        "warnings": warnings,
    }


def set_data_from_flattened_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    state: np.ndarray,
) -> None:
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    expected = 1 + model.nq + model.nv
    if state.size < expected:
        raise ValueError(
            f"flattened state is too short: {state.size} < {expected} "
            f"(time + nq={model.nq} + nv={model.nv})"
        )
    data.time = state[0]
    data.qpos[:] = state[1 : 1 + model.nq]
    data.qvel[:] = state[1 + model.nq : expected]


def load_model(args: argparse.Namespace) -> tuple[mujoco.MjModel, mujoco.MjData, str]:
    if args.mjcf:
        path = Path(args.mjcf).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        return model, data, str(path)

    from warp_vec_env import libero_model_and_inits

    model, inits, _task, _ = libero_model_and_inits(args.suite, args.task_id)
    data = mujoco.MjData(model)
    if len(inits):
        state = inits[args.init_index % len(inits)]
        set_data_from_flattened_state(model, data, state)
    mujoco.mj_forward(model, data)
    return model, data, f"{args.suite}/task_{args.task_id}"


def geomgroup_mask(
    mode: str,
    collision_groups: tuple[int, ...],
    visual_groups: tuple[int, ...],
) -> tuple[int, ...]:
    selected = set()
    if mode in ("collision", "overlay"):
        selected.update(collision_groups)
    if mode in ("visual", "overlay"):
        selected.update(visual_groups)
    return tuple(int(index in selected) for index in range(6))


def set_view_mode(
    handle,
    mode: str,
    collision_groups: tuple[int, ...],
    visual_groups: tuple[int, ...],
) -> None:
    values = geomgroup_mask(mode, collision_groups, visual_groups)
    with handle.lock():
        handle.opt.geomgroup[:] = values


def run_viewer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    mode: str,
    collision_groups: tuple[int, ...],
    visual_groups: tuple[int, ...],
) -> None:
    if not os.environ.get("DISPLAY"):
        raise RuntimeError("interactive viewer requires DISPLAY")
    gl = os.environ.get("MUJOCO_GL", "").lower()
    if gl and gl not in ("glfw", "gl"):
        raise RuntimeError(
            f"interactive viewer requires MUJOCO_GL=glfw, got {gl!r}"
        )

    import mujoco.viewer

    state = {"handle": None, "mode": mode}

    def key_callback(keycode: int) -> None:
        selected = {
            ord("1"): "collision",
            ord("2"): "visual",
            ord("3"): "overlay",
        }.get(keycode)
        if selected and state["handle"] is not None:
            state["mode"] = selected
            set_view_mode(
                state["handle"], selected, collision_groups, visual_groups
            )
            print(f"viewer mode: {selected}")

    handle = mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=key_callback,
        show_left_ui=True,
        show_right_ui=True,
    )
    state["handle"] = handle
    set_view_mode(handle, mode, collision_groups, visual_groups)
    print("viewer keys: 1=collision, 2=visual, 3=overlay")
    while handle.is_running():
        handle.sync()
        time.sleep(1.0 / 30.0)
    handle.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mjcf")
    source.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--init_index", type=int, default=0)
    parser.add_argument("--json")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--mode", choices=VIEW_MODES, default="overlay"
    )
    parser.add_argument("--collision-groups", nargs="+", type=int, default=(0,))
    parser.add_argument("--visual-groups", nargs="+", type=int, default=(1,))
    parser.add_argument("--fail-on-warning", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    collision_groups = tuple(sorted(set(args.collision_groups)))
    visual_groups = tuple(sorted(set(args.visual_groups)))
    all_groups = collision_groups + visual_groups
    if not all_groups or any(group < 0 or group > 5 for group in all_groups):
        raise ValueError("viewer geom groups must be in [0, 5]")
    overlap = set(collision_groups) & set(visual_groups)
    if overlap:
        raise ValueError(f"collision and visual geom groups overlap: {sorted(overlap)}")
    model, data, source = load_model(args)
    report = audit_model(model)
    report.update(
        {
            "schema_version": 1,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "tool": "mjcf_collision_audit.py",
            "mujoco_version": mujoco.__version__,
            "source": source,
            "viewer_groups": {
                "collision": list(collision_groups),
                "visual": list(visual_groups),
            },
        }
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    for group, values in report["groups"].items():
        print(f"group {group}: {values}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")

    if args.json:
        output = Path(args.json).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, output)
        print(f"wrote {output}")

    if args.fail_on_warning and report["warnings"]:
        raise SystemExit(2)
    if args.viewer:
        run_viewer(
            model, data, args.mode, collision_groups, visual_groups
        )


if __name__ == "__main__":
    main()
