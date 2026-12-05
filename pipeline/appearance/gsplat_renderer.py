#!/usr/bin/env python3
"""A real gsplat-backed ``AppearanceRenderer``.

Until now the only implementation of the protocol was
``CpuFakeAppearanceRenderer``, which the module itself calls a contract probe.
Every actual gsplat call lived in training, calibration and results scripts, so
nothing in the project could take a physics snapshot and a camera and produce a
rendered asset through the interface the rest of the system is written against.
This is that implementation.

What it deliberately does NOT do is take a simulator.  The protocol hands it a
``PhysicsSnapshot`` -- detached, immutable, already-computed values -- so an
appearance backend cannot reach back and change physics.  That boundary is the
reason a rendering bug here can never be mistaken for a dynamics bug.

Three identity checks run before anything is rasterised, because a renderer that
silently draws the wrong asset is worse than one that fails:

    the manifest's ``base_key`` must appear in the snapshot's instance poses;
    the artifact's bytes must hash to the manifest's ``artifact_sha256``;
    the camera's frame must be the snapshot's frame.

The gaussians are stored in the splat frame, so the pose applied is
``T_world_base @ T_object_splat`` -- the instance's world pose composed with the
asset's own object-to-splat transform, both of which the manifest and the
snapshot supply rather than this module inventing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup  # noqa: E402
_modpath_setup()

from appearance_gsplat_adapter import (  # noqa: E402
    PROJECTION_MUJOCO_FOVY,
    camera_spec_to_gsplat,
)
from appearance_gsplat_artifact import (  # noqa: E402
    colors_for_rasterization,
    file_sha256,
    load_gsplat_npz,
)
from appearance_manifest import AppearanceAssetManifest  # noqa: E402
from appearance_renderer import (  # noqa: E402
    CameraSpec,
    PhysicsSnapshot,
    RenderedAppearance,
)

BACKEND = "gsplat_cuda"

# A configured extension can be loaded even when the system compiler cannot
# build against the project CUDA toolkit.
CACHED_EXTENSION = Path(os.environ.get(
    "GEN2SIM_GSPLAT_EXTENSION",
    str(Path(os.environ.get("TORCH_EXTENSIONS_DIR",
                            str(Path.home()/".cache/torch_extensions/py310_cu121")))
        / "gsplat_cuda/gsplat_cuda.so")))
_BACKEND_STATE: dict = {}


def _load_cached_extension():
    import importlib.util

    import torch  # noqa: F401  # Load the shared libraries linked by the extension.

    spec = importlib.util.spec_from_file_location("gsplat_cuda", CACHED_EXTENSION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["gsplat_cuda"] = module
    return module


def ensure_backend() -> dict:
    """Make gsplat's CUDA rasteriser importable; record which binary served."""
    global CACHED_EXTENSION
    if _BACKEND_STATE:
        return _BACKEND_STATE
    import hashlib
    configured = os.environ.get("GEN2SIM_GSPLAT_EXTENSION")
    if configured and Path(configured).is_file():
        CACHED_EXTENSION = Path(configured)
        module = _load_cached_extension()
        # gsplat checks its packaged extension before considering a JIT build.
        packaged_name = "gsplat.csrc"
        previous = sys.modules.get(packaged_name)
        sys.modules[packaged_name] = module
        try:
            import gsplat.cuda._backend as backend
        finally:
            if previous is None:
                sys.modules.pop(packaged_name, None)
            else:
                sys.modules[packaged_name] = previous
        backend._C = module
        _BACKEND_STATE.update({
            "mode": "preloaded_cached_extension",
            "sha256": hashlib.sha256(CACHED_EXTENSION.read_bytes()).hexdigest()})
        return _BACKEND_STATE

    import gsplat.cuda._backend as backend
    if getattr(backend, "_C", None) is not None:
        loaded_path = getattr(backend._C, "__file__", None)
        if loaded_path:
            CACHED_EXTENSION = Path(loaded_path)
        _BACKEND_STATE.update({"mode": "jit_loaded", "sha256": "n/a"})
        return _BACKEND_STATE
    if not CACHED_EXTENSION.exists():
        raise RuntimeError(
            "gsplat's CUDA backend is unavailable and no cached extension exists "
            "at %s; a renderer that silently produced nothing would be worse"
            % CACHED_EXTENSION)
    backend._C = _load_cached_extension()
    _BACKEND_STATE.update({
        "mode": "preloaded_cached_extension",
        "sha256": hashlib.sha256(CACHED_EXTENSION.read_bytes()).hexdigest()})
    return _BACKEND_STATE


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product, wxyz, ``a`` broadcast over the rows of ``b``."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=1).astype(np.float32)


def matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """Rotation matrix to a unit wxyz quaternion, via the largest component.

    Picking the largest diagonal term first avoids the near-zero divide the
    naive ``w`` formula hits at 180 degrees.
    """
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
             (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s,
             (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s,
             (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
             (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return (q / np.linalg.norm(q)).astype(np.float32)


def place_gaussians(means_splat: np.ndarray, quats_splat: np.ndarray,
                    T_world_splat: np.ndarray):
    """Move gaussians from the splat frame into the world.

    Pure and separable so the pose composition can be tested without a GPU --
    the arithmetic is where a frame convention goes wrong, not the rasteriser.
    """
    T = np.asarray(T_world_splat, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("T_world_splat must be 4x4; got %s" % (T.shape,))
    rotation, translation = T[:3, :3], T[:3, 3]
    scale = float(np.cbrt(abs(np.linalg.det(rotation))))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("T_world_splat has a degenerate rotation block")
    unit = rotation / scale
    # positions carry the FULL transform including any scale; only the
    # orientation is taken from the unit part, since a quaternion has no scale
    means = (np.asarray(means_splat, dtype=np.float64) @ rotation.T + translation)
    quats = quat_mul(matrix_to_quat(unit).astype(np.float64),
                     np.asarray(quats_splat, dtype=np.float64))
    return means.astype(np.float32), quats, scale


class GsplatAppearanceRenderer:
    """Render one manifest's gaussians for one camera at one physics state."""

    def __init__(self, resolve_artifact: Callable[[str], str | Path],
                 device: str = "cuda",
                 assume_color_encoding: Optional[str] = None):
        self._resolve_artifact = resolve_artifact
        self._device = device
        # only used for artifacts that predate the colour contract; a v2 file
        # states its own encoding and this is ignored
        self._assume_color_encoding = assume_color_encoding
        self._cache: dict = {}

    # -- identity -----------------------------------------------------------
    @staticmethod
    def _pose_for(snapshot: PhysicsSnapshot, base_key: str) -> np.ndarray:
        matches = [p for p in snapshot.instance_poses if p.base_key == base_key]
        if not matches:
            raise ValueError(
                "no instance in this snapshot has base_key %r; the snapshot "
                "carries %r" % (base_key,
                                sorted({p.base_key for p in snapshot.instance_poses})))
        if len(matches) > 1:
            raise ValueError(
                "base_key %r appears on %d instances; the caller must say which "
                "instance to render" % (base_key, len(matches)))
        return np.asarray(matches[0].T_world_base, dtype=np.float64)

    def _artifact(self, manifest: AppearanceAssetManifest):
        key = manifest.artifact_sha256
        if key in self._cache:
            return self._cache[key]
        path = Path(self._resolve_artifact(manifest.artifact_uri))
        if not path.is_file():
            raise ValueError("appearance artifact %s does not resolve to a file "
                             "(%s)" % (manifest.artifact_uri, path))
        observed = file_sha256(path)
        if observed != manifest.artifact_sha256:
            raise ValueError(
                "appearance artifact content does not match the manifest: "
                "declared %s, found %s" % (manifest.artifact_sha256[:12],
                                           observed[:12]))
        artifact = load_gsplat_npz(
            path, expected_sha256=observed,
            assume_color_encoding=self._assume_color_encoding)
        self._cache[key] = artifact
        return artifact

    # -- protocol -----------------------------------------------------------
    def render(self, physics_snapshot: PhysicsSnapshot, camera_spec: CameraSpec,
               appearance_manifest: AppearanceAssetManifest) -> RenderedAppearance:
        if not isinstance(physics_snapshot, PhysicsSnapshot):
            raise TypeError("physics_snapshot must be a PhysicsSnapshot")
        if not isinstance(camera_spec, CameraSpec):
            raise TypeError("camera_spec must be a CameraSpec")
        if not isinstance(appearance_manifest, AppearanceAssetManifest):
            raise TypeError("appearance_manifest must be an AppearanceAssetManifest")
        if camera_spec.frame != physics_snapshot.frame:
            raise ValueError(
                "camera and snapshot identities disagree; rendering a camera "
                "sampled at a different frame is how stale observations happen")

        appearance_manifest.assert_runtime_ready(self._resolve_artifact)

        T_world_base = self._pose_for(physics_snapshot, appearance_manifest.base_key)
        artifact = self._artifact(appearance_manifest)
        T_object_splat = np.asarray(appearance_manifest.T_object_splat, dtype=np.float64)
        means, quats, scale = place_gaussians(
            artifact.means_splat_m, artifact.quats_wxyz,
            T_world_base @ T_object_splat)
        rgb, depth, alpha = self._rasterize(artifact, means, quats, scale,
                                            camera_spec)
        return RenderedAppearance(
            frame=physics_snapshot.frame, camera=camera_spec,
            renderer_backend=BACKEND,
            manifest_sha256=appearance_manifest.content_sha256(), rgb=rgb,
            depth_m=depth, alpha=alpha)

    def _rasterize(self, artifact, means, quats, scale, camera_spec) -> np.ndarray:
        ensure_backend()
        import torch
        from gsplat import rasterization

        colors, sh_degree = colors_for_rasterization(artifact)
        cam = camera_spec_to_gsplat(camera_spec,
                                    projection_source=PROJECTION_MUJOCO_FOVY)
        dev = self._device
        t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32,  # noqa: E731
                                   device=dev)
        kwargs = {}
        if sh_degree is not None:
            kwargs["sh_degree"] = int(sh_degree)
        with torch.no_grad():
            # RGB+ED also yields the expected depth, which compositing needs:
            # without it there is no way to say whether this asset is in front
            # of the gripper or behind it
            out, alphas, _ = rasterization(
                t(means), t(quats), t(artifact.scales_m * scale),
                t(artifact.opacities), t(colors),
                t(np.asarray(cam.viewmat_world_to_camera))[None],
                t(np.asarray(cam.K))[None],
                camera_spec.width, camera_spec.height,
                near_plane=camera_spec.near_m, far_plane=camera_spec.far_m,
                render_mode="RGB+ED", **kwargs)
            image = out[0, :, :, :3].clamp(0.0, 1.0).cpu().numpy()
            depth = out[0, :, :, 3].clamp(min=0.0).cpu().numpy()
            alpha = alphas[0, :, :, 0].clamp(0.0, 1.0).cpu().numpy()
        return ((image * 255.0 + 0.5).astype(np.uint8),
                depth.astype(np.float32), alpha.astype(np.float32))
