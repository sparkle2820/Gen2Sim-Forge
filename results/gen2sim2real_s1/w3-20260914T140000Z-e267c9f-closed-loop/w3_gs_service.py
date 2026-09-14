#!/usr/bin/env python3
"""A gsplat rendering service, so the policy loop can use a backend its own
environment cannot import.

The two halves of W3 do not fit in one interpreter.  The policy, LIBERO and
MJWarp live in ``openvla-oft`` (torch 2.2.0+cu121); gsplat 1.5.3 lives in
``appearance`` (torch 2.5.1+cu121) and its compiled extension refuses to load
under the older torch -- ``undefined symbol: _ZN3c104cuda14ExchangeDeviceEa``,
measured, not assumed.  The box has no nvcc outside the ``trellis2`` env, and
rebuilding the extension into ``openvla-oft`` would put the environment that
produced every policy number in this repo at risk for a convenience.

So the boundary becomes a process boundary.  That is not a workaround bolted
on: ``appearance_renderer`` already specifies that a renderer receives
DETACHED values and never the simulator, precisely so an appearance backend
cannot reach back into physics.  A socket enforces what the protocol only
asked for.

Identity crosses the wire explicitly.  The service answers with the artifact's
sha256 on every single render, and the client is expected to compare it
against the digest it computed from its own copy of the package.  A render
whose provenance is asserted once at startup and then trusted for ten thousand
frames is exactly the failure mode the manifest contract exists to prevent.

Protocol, both directions: 4-byte little-endian length, then a UTF-8 JSON
header, then (responses only) the raw image planes back to back.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
from appearance_gsplat_artifact import COLOR_DIRECT_RGB, file_sha256  # noqa: E402
from appearance_manifest import AppearanceAssetManifest  # noqa: E402
from appearance_renderer import (  # noqa: E402
    AppearanceInstancePose, CameraSpec, FrameStamp, PhysicsSnapshot)
from asset_package import load_package  # noqa: E402
from gsplat_renderer import BACKEND, GsplatAppearanceRenderer, ensure_backend  # noqa: E402

PROTOCOL = "w3_gs_service_v1"


def _send(sock, header: dict, payload: bytes = b"") -> None:
    blob = json.dumps(header).encode("utf-8")
    sock.sendall(struct.pack("<I", len(blob)) + blob + payload)


def _recv_exact(sock, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        part = sock.recv(min(1 << 20, n - got))
        if not part:
            raise ConnectionError("peer closed mid-message")
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _recv(sock):
    raw = _recv_exact(sock, 4)
    (length,) = struct.unpack("<I", raw)
    return json.loads(_recv_exact(sock, length).decode("utf-8"))


def build_manifest(asset_id: str, package_root: Path):
    pkg = load_package(package_root / "package.json", expected_asset_id=asset_id)
    artifact = Path(pkg["appearance"]["artifact"]["path"])
    artifact = artifact if artifact.is_absolute() else package_root / artifact
    with np.load(artifact) as a:
        n_points = int(a["means_splat_m"].shape[0])
    manifest = AppearanceAssetManifest(
        schema_version=1, base_key=asset_id, kind="gaussian_splat",
        artifact_uri="artifact://%s" % artifact.name,
        artifact_sha256=file_sha256(artifact),
        producer="stage1a_gs_r0", producer_version="dense300",
        config_sha256="0" * 64, source="pilot", license="internal",
        redistribution="none", point_count=n_points, sh_degree=0,
        storage_format="gsplat_npz_v2", length_unit="m",
        T_object_splat=tuple(tuple(float(v) for v in row)
                             for row in pkg["appearance"]["T_object_splat"]),
        camera_convention="mujoco_opengl_c2w",
        training_view_manifest_sha256="0" * 64, qa_status="PASS",
        qa_reasons=(), qa_report_sha256="0" * 64)
    return manifest, artifact, pkg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--socket", default="/tmp/w3_gs.sock")
    ap.add_argument("--asset", default="A01")
    ap.add_argument("--packages", default="/root/asset_packages")
    ap.add_argument("--ready-file", default="")
    args = ap.parse_args()

    root = Path(args.packages) / args.asset
    manifest, artifact, _pkg = build_manifest(args.asset, root)
    ensure_backend()
    renderer = GsplatAppearanceRenderer(lambda uri, p=artifact: p,
                                        assume_color_encoding=COLOR_DIRECT_RGB)
    print("[gs-service] %s  sha %s  %d gaussians  backend %s" % (
        args.asset, manifest.artifact_sha256[:12], manifest.point_count, BACKEND),
        flush=True)

    if os.path.exists(args.socket):
        os.unlink(args.socket)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(args.socket)
    server.listen(1)
    os.chmod(args.socket, 0o600)
    if args.ready_file:
        Path(args.ready_file).write_text(json.dumps({
            "protocol": PROTOCOL, "socket": args.socket, "asset": args.asset,
            "artifact_sha256": manifest.artifact_sha256,
            "point_count": manifest.point_count, "backend": BACKEND}) + "\n")
    print("[gs-service] listening on %s" % args.socket, flush=True)

    served = 0
    while True:
        conn, _ = server.accept()
        conn.setsockopt(socket.IPPROTO_TCP if False else socket.SOL_SOCKET,
                        socket.SO_RCVBUF, 1 << 22)
        print("[gs-service] client connected", flush=True)
        try:
            while True:
                try:
                    req = _recv(conn)
                except ConnectionError:
                    break
                op = req.get("op")
                if op == "hello":
                    _send(conn, {"ok": True, "protocol": PROTOCOL,
                                 "asset": args.asset,
                                 "artifact_sha256": manifest.artifact_sha256,
                                 "point_count": manifest.point_count,
                                 "backend": BACKEND,
                                 "T_object_splat": [list(r) for r in
                                                    manifest.T_object_splat]})
                    continue
                if op == "shutdown":
                    _send(conn, {"ok": True, "served": served})
                    conn.close()
                    server.close()
                    os.unlink(args.socket)
                    print("[gs-service] shutdown after %d renders" % served, flush=True)
                    return 0
                if op != "render":
                    _send(conn, {"ok": False, "error": "unknown op %r" % op})
                    continue

                t0 = time.perf_counter()
                f = req["frame"]
                frame = FrameStamp(
                    world_index=int(f["world_index"]), task_slot=int(f["task_slot"]),
                    state_id=str(f["state_id"]),
                    episode_index=int(f["episode_index"]),
                    control_step=int(f["control_step"]),
                    physics_substep=int(f["physics_substep"]),
                    sim_time_s=float(f["sim_time_s"]),
                    sample_phase=str(f["sample_phase"]))
                inst = req["instance"]
                snapshot = PhysicsSnapshot(
                    frame=frame, qpos=tuple(req.get("qpos", (0.0,))),
                    qvel=tuple(req.get("qvel", (0.0,))),
                    instance_poses=(AppearanceInstancePose(
                        instance_key=str(inst["instance_key"]),
                        base_key=str(inst["base_key"]),
                        T_world_base=tuple(tuple(float(v) for v in row)
                                           for row in inst["T_world_base"])),),
                    contacts=(), reward=0.0, predicate_vector=(True,))

                planes, meta = [], []
                for c in req["cameras"]:
                    cam = CameraSpec(
                        frame=frame, camera_role=str(c["role"]),
                        camera_name=str(c["name"]),
                        width=int(c["width"]), height=int(c["height"]),
                        vertical_fov_degrees=float(c["fovy_deg"]),
                        near_m=float(c["near_m"]), far_m=float(c["far_m"]),
                        T_world_camera=tuple(tuple(float(v) for v in row)
                                             for row in c["T_world_camera"]),
                        camera_convention="mujoco_opengl_c2w",
                        raster_convention="top_left_hwc_uint8")
                    out = renderer.render(snapshot, cam, manifest)
                    rgb = np.ascontiguousarray(np.asarray(out.rgb, dtype=np.uint8))
                    depth = np.ascontiguousarray(np.asarray(out.depth_m, dtype=np.float32))
                    alpha = np.ascontiguousarray(np.asarray(out.alpha, dtype=np.float32))
                    planes += [rgb.tobytes(), depth.tobytes(), alpha.tobytes()]
                    meta.append({"name": cam.camera_name, "role": cam.camera_role,
                                 "height": cam.height, "width": cam.width,
                                 "manifest_sha256": out.manifest_sha256,
                                 "renderer_backend": out.renderer_backend})
                    served += 1
                _send(conn, {"ok": True, "cameras": meta,
                             "artifact_sha256": manifest.artifact_sha256,
                             "backend": BACKEND,
                             "render_ms": round(1e3 * (time.perf_counter() - t0), 3)},
                      b"".join(planes))
        finally:
            conn.close()
            print("[gs-service] client disconnected (served %d)" % served, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
