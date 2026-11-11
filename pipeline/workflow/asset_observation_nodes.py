"""Known-camera observations of an admitted generated textured mesh."""
from pathlib import Path
import math
import os
import xml.etree.ElementTree as ET

from .engine import Artifact, Context, NodeType, WorkflowError, read_json, sha256, write_json


def camera_rows():
    import numpy as np
    rows = []
    for split, count in (("train", 24), ("heldout", 8)):
        for i in range(count):
            t = i / count
            az = 45 + 360*t if split == "train" else 15 + 360*t
            polar = 60 + 25*math.sin(2*math.pi*t) if split == "train" else 30 + 5*i
            a, p = math.radians(az), math.radians(polar)
            eye = np.array([math.sin(p)*math.cos(a), math.sin(p)*math.sin(a), math.cos(p)])
            forward = -eye
            right = np.cross(forward, [0., 0., 1.])
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            T = np.eye(4)
            T[:3, :3] = np.column_stack((right, up, -forward))
            T[:3, 3] = eye
            rows.append({"split": split, "index": i, "unit_T_world_camera": T.tolist(),
                         "azimuth_deg": az, "polar_deg": polar})
    return rows


def _parameters(value):
    if value:
        raise WorkflowError("Known-camera mesh rendering takes its metric frame from the asset")


def source_identity(record: dict) -> str:
    source = record["source"]
    if "identity" in source:
        return source["identity"]["sha256"]
    if source.get("schema") == "gen2sim_textured_mesh_source_v1":
        return source["files"][source["mesh"]]["sha256"]
    raise WorkflowError("Unsupported mesh source identity")


def backend_identity(parameters: dict, base: Path) -> dict:
    return {name: os.environ.get(name) for name in (
        'MUJOCO_GL', 'PYOPENGL_PLATFORM', 'CUDA_VISIBLE_DEVICES',
        'MUJOCO_EGL_DEVICE_ID', '__EGL_VENDOR_LIBRARY_FILENAMES',
        '__EGL_VENDOR_LIBRARY_DIRS', 'LD_LIBRARY_PATH', 'GEN2SIM_EXPECT_EGL_VENDOR')}


def render_backend() -> dict:
    identity = backend_identity({}, Path('.'))
    vendor = None
    if os.environ.get('MUJOCO_GL') == 'egl':
        from OpenGL import EGL
        from mujoco.egl import EGL_DISPLAY
        raw = EGL.eglQueryString(EGL_DISPLAY, EGL.EGL_VENDOR)
        vendor = raw.decode() if isinstance(raw, bytes) else str(raw)
    expected = os.environ.get('GEN2SIM_EXPECT_EGL_VENDOR')
    if expected and vendor != expected:
        raise WorkflowError(f'Required EGL vendor {expected!r}, observed {vendor!r}')
    return {'environment': identity, 'backend': os.environ.get('MUJOCO_GL'),
            'EGL_VENDOR': vendor}


def render(parameters: dict, inputs: dict, context: Context) -> Artifact:
    import numpy as np
    import mujoco
    from PIL import Image
    source = inputs["mesh"]
    record = read_json(source.root / "mesh.json")
    if record["units"] != "m" or record["frame"] != "asset local, +Z up":
        raise WorkflowError("Render requires admitted metric +Z-up mesh")
    bounds = np.asarray(record["bounds"], float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise WorkflowError("Invalid metric mesh bounds")
    center = bounds.mean(axis=0)
    diagonal = float(np.linalg.norm(bounds[1]-bounds[0]))
    textured = record.get('schema') == 'gen2sim_textured_mesh_asset_v1'
    if not textured and record.get('schema') != 'gen2sim_mesh_asset_v1':
        raise WorkflowError('Known-camera rendering requires a textured or declared solid-colour mesh')
    visual_path = source.root/('visual.msh' if textured else 'visual.obj')
    root = ET.Element("mujoco", model="generated_asset")
    ET.SubElement(root, "compiler", angle="degree")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "mesh", name="visual", file=str(visual_path))
    if textured:
        ET.SubElement(assets, "texture", name="base", type="2d", file=str(source.root/record["base_color"]))
        ET.SubElement(assets, "material", name="mat", texture="base", texuniform="false", rgba="1 1 1 1")
    else:
        ET.SubElement(assets, "material", name="mat", rgba=' '.join(str(x) for x in record['rgba']))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 1", diffuse="0.8 0.8 0.8", ambient="0.4 0.4 0.4")
    ET.SubElement(world, "geom", name="visual", type="mesh", mesh="visual",
                  material="mat", contype="0", conaffinity="0")
    plans = camera_rows()
    def nums(a): return " ".join(format(float(x), ".17g") for x in a)
    for n, row in enumerate(plans):
        T = np.asarray(row["unit_T_world_camera"])
        T[:3, 3] = center + T[:3, 3] * diagonal * 2.4
        row["T_world_camera"] = T.tolist()
        ET.SubElement(world, "camera", name=f"c{n}", pos=nums(T[:3, 3]),
                      xyaxes=nums(np.r_[T[:3, 0], T[:3, 1]]), fovy="45")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "visual")
    train, held, identities, geometry_checks = [], [], {}, []
    with mujoco.Renderer(model, 256, 256) as renderer:
        backend = render_backend()
        for n, row in enumerate(plans):
            split = row["split"]
            folder = context.output/split
            folder.mkdir(exist_ok=True)
            renderer.update_scene(data, camera=f"c{n}")
            rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=f"c{n}")
            seg = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            mask = ((seg[..., 0] == geom) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
            if not 50 < mask.sum() < 256*256*.95:
                raise WorkflowError("Object silhouette is empty or clipped")
            alpha = mask.astype(np.uint8)*255
            rgb_name = f"{split}/{row['index']:03d}.png"
            rgba_name = f"{split}/{row['index']:03d}-rgba.png"
            Image.fromarray(rgb).save(context.output/rgb_name)
            Image.fromarray(np.dstack((rgb, alpha))).save(context.output/rgba_name)
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"c{n}")
            actual = np.eye(4)
            actual[:3, :3] = data.cam_xmat[cid].reshape(3, 3)
            actual[:3, 3] = data.cam_xpos[cid]
            focal = 128/math.tan(math.radians(float(model.cam_fovy[cid]))/2)
            K = [[focal, 0, 128], [0, focal, 128], [0, 0, 1]]
            np.testing.assert_allclose(actual, row["T_world_camera"], atol=1e-12, rtol=0)
            rec = {"index": row["index"], "T_world_camera": actual.tolist(), "K": K}
            if split == "train":
                rec.update(rgb=rgb_name, matte_rgba=rgba_name)
                train.append(rec)
            else:
                rec.update(rgba=rgba_name)
                held.append(rec)
            for name in (rgb_name, rgba_name):
                p = context.output/name
                identities[name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
            geometry_checks.append({"split": split, "index": row["index"],
                                    "mask_pixels": int(mask.sum()),
                                    "camera_distance_m": float(np.linalg.norm(actual[:3,3]-center))})
    for a in train:
        if any(np.allclose(a["T_world_camera"], b["T_world_camera"], atol=1e-6) for b in held):
            raise WorkflowError("Held-out camera overlaps training camera")
    document = {"schema": "gen2sim_calibrated_observations_v1",
                "scheme": "textured_generated_mesh_multi_elevation" if textured else "solid_generated_mesh_multi_elevation",
                "kind": "generated_asset_known_camera_render",
                "mesh_sha256": source_identity(record), "calibrated_bounds_m": bounds.tolist(),
                "background_srgb": [0., 0., 0.], "units": "m", "frame": "asset local, +Z up",
                "source_visual_sha256": sha256(visual_path),
                "train": train, "heldout": held, "files": identities,
                "allowed_uses": list(source.allowed_uses),
                "auxiliary_input": "Known MuJoCo mesh-render cameras, native segmentation and metric mesh bounds; native asset rendering, not video-model efficacy"}
    from .gaussian_metadata import snapshot_mesh_properties
    snapshot_mesh_properties(source.root,record,document)
    write_json(context.output/"observations.json", document)
    write_json(context.output/"render-contract.json",
               {"status": "PASS", "render_backend": backend, "train": 24, "heldout": 8, "metric_diagonal_m": diagonal,
                "visual_bounds_m": bounds.tolist(),
                "source_texture_sha256": sha256(source.root/record["base_color"]) if textured else None,
                "source_rgba": None if textured else record['rgba'],
                "checks": geometry_checks, "visual_colour": "original base-color texture" if textured else "declared solid RGBA"})
    return Artifact("CalibratedObservations", context.output, source.allowed_uses)


def registry():
    return {"render_textured_observations": NodeType({"mesh": "TexturedMeshAsset"},
            "CalibratedObservations", render, _parameters, backend_identity),
            "render_mesh_observations": NodeType({"mesh": "MeshAsset"},
            "CalibratedObservations", render, _parameters, backend_identity)}
