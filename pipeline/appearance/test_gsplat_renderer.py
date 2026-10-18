#!/usr/bin/env python3
"""W2: the real renderer's identity checks and pose composition.

The rasteriser needs a GPU; the parts that decide WHICH asset is drawn and
WHERE do not, and those are where a frame convention or a swapped artifact
goes wrong.  They are tested here on CPU.

Every rejection below corresponds to a way the wrong picture could reach a
policy while looking perfectly plausible.
"""
import os
import sys

import numpy as np
import pytest

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline":
    _parent = os.path.dirname(_p)
    if _parent == _p:
        raise RuntimeError("could not locate the pipeline/ root from %s" % __file__)
    _p = _parent
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, "appearance"))

from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB,
    file_sha256,
    write_gsplat_npz_v2,
)
from appearance_manifest import AppearanceAssetManifest  # noqa: E402
from appearance_renderer import (  # noqa: E402
    AppearanceInstancePose,
    AppearanceRenderer,
    CameraSpec,
    FrameStamp,
    PhysicsSnapshot,
)
from gsplat_renderer import (  # noqa: E402
    GsplatAppearanceRenderer,
    matrix_to_quat,
    place_gaussians,
    quat_mul,
)

IDENTITY = tuple(tuple(r) for r in np.eye(4).tolist())


def stamp(control_step=0):
    return FrameStamp(world_index=0, task_slot=0, state_id="canonical_rest",
                      episode_index=0, control_step=control_step,
                      physics_substep=0, sim_time_s=0.0, sample_phase="post_reset")


def snapshot(base_key="mug", frame=None, pose=IDENTITY):
    return PhysicsSnapshot(
        frame=frame or stamp(), qpos=(0.0,), qvel=(0.0,),
        instance_poses=(AppearanceInstancePose(
            instance_key=base_key + "_1", base_key=base_key, T_world_base=pose),),
        contacts=(), reward=0.0, predicate_vector=(True,))


def camera(frame=None):
    return CameraSpec(
        frame=frame or stamp(), camera_role="main", camera_name="cam000",
        width=32, height=32, vertical_fov_degrees=45.0, near_m=0.01, far_m=10.0,
        T_world_camera=((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0),
                        (0.0, 0.0, 1.0, 0.5), (0.0, 0.0, 0.0, 1.0)),
        camera_convention="mujoco_opengl_c2w",
        raster_convention="top_left_hwc_uint8")


def artifact(tmp_path, count=4):
    q = np.zeros((count, 4), np.float32)
    q[:, 0] = 1.0
    path = tmp_path / "gs.npz"
    sha = write_gsplat_npz_v2(
        path, color_encoding=COLOR_DIRECT_RGB,
        means_splat_m=np.zeros((count, 3), np.float32), quats_wxyz=q,
        scales_m=np.full((count, 3), 0.01, np.float32),
        opacities=np.full((count,), 0.5, np.float32),
        sh_coefficients=np.full((count, 1, 3), 0.5, np.float32))
    return path, sha


def manifest(sha, base_key="mug", uri="artifact://gs.npz", T=IDENTITY):
    return AppearanceAssetManifest(
        schema_version=1, base_key=base_key, kind="gaussian_splat",
        artifact_uri=uri, artifact_sha256=sha, producer="stage1a_gs_r0",
        producer_version="1", config_sha256="1" * 64, source="pilot",
        license="internal", redistribution="none", point_count=4, sh_degree=0,
        storage_format="gsplat_npz_v2", length_unit="m", T_object_splat=T,
        camera_convention="mujoco_opengl_c2w",
        training_view_manifest_sha256="2" * 64, qa_status="PASS",
        qa_reasons=(), qa_report_sha256="3" * 64)


def test_the_real_renderer_satisfies_the_protocol(tmp_path):
    path, sha = artifact(tmp_path)
    r = GsplatAppearanceRenderer(lambda uri: path)
    assert isinstance(r, AppearanceRenderer)


def test_a_manifest_whose_base_is_not_in_the_snapshot_is_rejected(tmp_path):
    """Rendering an asset the scene does not contain."""
    path, sha = artifact(tmp_path)
    r = GsplatAppearanceRenderer(lambda uri: path)
    with pytest.raises(ValueError, match="no instance in this snapshot"):
        r.render(snapshot(base_key="bowl"), camera(), manifest(sha, base_key="mug"))


def test_a_swapped_artifact_is_rejected(tmp_path):
    """Same URI, different bytes -- the hash is what notices."""
    path, sha = artifact(tmp_path)
    r = GsplatAppearanceRenderer(lambda uri: path)
    path.write_bytes(b"a different rendering face entirely")
    with pytest.raises(ValueError, match="artifact_sha256 mismatch"):
        r.render(snapshot(), camera(), manifest(sha))


def test_a_camera_from_a_different_frame_is_rejected(tmp_path):
    """A stale observation is the failure this exists to prevent."""
    path, sha = artifact(tmp_path)
    r = GsplatAppearanceRenderer(lambda uri: path)
    with pytest.raises(ValueError, match="identities disagree"):
        r.render(snapshot(frame=stamp(0)), camera(frame=stamp(7)), manifest(sha))


def test_an_unresolvable_artifact_is_rejected(tmp_path):
    r = GsplatAppearanceRenderer(lambda uri: tmp_path / "absent.npz")
    _, sha = artifact(tmp_path)
    with pytest.raises(ValueError, match="cannot read appearance artifact"):
        r.render(snapshot(), camera(), manifest(sha))


def test_an_ambiguous_base_key_is_rejected(tmp_path):
    """Two instances of the same asset: the caller must say which one."""
    path, sha = artifact(tmp_path)
    snap = PhysicsSnapshot(
        frame=stamp(), qpos=(0.0,), qvel=(0.0,),
        instance_poses=(
            AppearanceInstancePose("mug_1", "mug", IDENTITY),
            AppearanceInstancePose("mug_2", "mug", IDENTITY)),
        contacts=(), reward=0.0, predicate_vector=(True,))
    r = GsplatAppearanceRenderer(lambda uri: path)
    with pytest.raises(ValueError, match="appears on 2 instances"):
        r.render(snap, camera(), manifest(sha))


def test_a_simulator_cannot_be_passed_in_place_of_a_snapshot(tmp_path):
    path, sha = artifact(tmp_path)
    r = GsplatAppearanceRenderer(lambda uri: path)
    with pytest.raises(TypeError, match="must be a PhysicsSnapshot"):
        r.render(object(), camera(), manifest(sha))


# --- pose composition, which is where frame conventions go wrong -----------

def test_identity_pose_leaves_gaussians_alone():
    means = np.array([[1.0, 2.0, 3.0]], np.float32)
    quats = np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)
    out_m, out_q, scale = place_gaussians(means, quats, np.eye(4))
    np.testing.assert_allclose(out_m, means, atol=1e-6)
    np.testing.assert_allclose(np.abs(out_q), np.abs(quats), atol=1e-6)
    assert abs(scale - 1.0) < 1e-9


def test_translation_moves_the_cloud_and_leaves_orientation():
    means = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], np.float32)
    quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (2, 1))
    T = np.eye(4)
    T[:3, 3] = (0.1, -0.2, 0.3)
    out_m, out_q, _ = place_gaussians(means, quats, T)
    np.testing.assert_allclose(out_m[0], (0.1, -0.2, 0.3), atol=1e-6)
    np.testing.assert_allclose(out_m[1], (1.1, -0.2, 0.3), atol=1e-6)
    np.testing.assert_allclose(np.abs(out_q), np.abs(quats), atol=1e-6)


def test_a_ninety_degree_yaw_rotates_positions_and_orientations():
    means = np.array([[1.0, 0.0, 0.0]], np.float32)
    quats = np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    out_m, out_q, _ = place_gaussians(means, quats, T)
    np.testing.assert_allclose(out_m[0], (0.0, 1.0, 0.0), atol=1e-6)
    # 90 deg about z is (cos45, 0, 0, sin45)
    np.testing.assert_allclose(np.abs(out_q[0]),
                               np.abs([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]),
                               atol=1e-6)


def test_a_scaled_transform_reports_its_scale_for_the_gaussian_sizes():
    """A uniformly scaled pose must scale the gaussians too, not just move them."""
    means = np.array([[1.0, 0.0, 0.0]], np.float32)
    quats = np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)
    T = np.eye(4)
    T[:3, :3] *= 2.0
    out_m, _, scale = place_gaussians(means, quats, T)
    assert abs(scale - 2.0) < 1e-6
    np.testing.assert_allclose(out_m[0], (2.0, 0.0, 0.0), atol=1e-6)


def test_a_degenerate_pose_is_rejected():
    with pytest.raises(ValueError, match="degenerate"):
        place_gaussians(np.zeros((1, 3), np.float32),
                        np.array([[1.0, 0, 0, 0]], np.float32), np.zeros((4, 4)))
    with pytest.raises(ValueError, match="4x4"):
        place_gaussians(np.zeros((1, 3), np.float32),
                        np.array([[1.0, 0, 0, 0]], np.float32), np.eye(3))


def test_matrix_to_quat_survives_a_180_degree_rotation():
    """The naive w-first formula divides by ~0 here."""
    R = np.diag([1.0, -1.0, -1.0])          # 180 deg about x
    q = matrix_to_quat(R)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-6
    assert abs(abs(q[1]) - 1.0) < 1e-6, "expected a pure x rotation, got %s" % q


def test_quaternion_product_composes_rotations():
    half = np.sqrt(0.5)
    z90 = np.array([half, 0.0, 0.0, half])
    out = quat_mul(z90, np.array([[half, 0.0, 0.0, half]]))
    np.testing.assert_allclose(np.abs(out[0]), np.abs([0.0, 0.0, 0.0, 1.0]), atol=1e-6)


@pytest.mark.parametrize("status", ["INCOMPLETE", "ERROR"])
def test_unadmitted_manifest_is_rejected_before_rasterization(tmp_path, monkeypatch, status):
    """Real render admission rejects QA failures before any GPU work.

    The NPZ and decoder are real. The forbidden rasterizer is a tripwire for
    a missing guard, so this test fails if an unadmitted manifest reaches it.
    """
    from dataclasses import replace
    path, sha = artifact(tmp_path)
    renderer = GsplatAppearanceRenderer(lambda uri: path)
    def forbidden(*args, **kwargs):
        pytest.fail("unadmitted manifest reached the rasterizer")
    monkeypatch.setattr(renderer, "_rasterize", forbidden)
    incomplete = replace(manifest(sha), qa_status=status,
                         qa_reasons=("purpose-specific geometry QA requires a verdict",))
    with pytest.raises(ValueError, match="not runtime-ready"):
        renderer.render(snapshot(), camera(), incomplete)


def test_cached_artifact_is_reverified_at_render_consumption(tmp_path, monkeypatch):
    """A warmed decoder cache retains the current-byte admission contract."""
    path, sha = artifact(tmp_path)
    renderer = GsplatAppearanceRenderer(lambda uri: path)
    renderer._artifact(manifest(sha))
    path.write_bytes(b"changed after the decoder cache was populated")
    def forbidden(*args, **kwargs):
        pytest.fail("changed cached artifact reached the rasterizer")
    monkeypatch.setattr(renderer, "_rasterize", forbidden)
    with pytest.raises(ValueError, match="artifact_sha256 mismatch"):
        renderer.render(snapshot(), camera(), manifest(sha))


def test_real_gpu_render_emits_complete_manifest_identity(tmp_path):
    """Rasterize the test-owned Gaussian fixture through the public API.

    A frame must identify the complete manifest: the same NPZ can have distinct
    object bindings or provenance. This runs actual CUDA, with an explicit
    dependency skip when the target backend is unavailable.
    """
    import json
    torch = pytest.importorskip("torch")
    pytest.importorskip("gsplat")
    if not torch.cuda.is_available():
        pytest.skip("real gsplat render requires CUDA")
    path, sha = artifact(tmp_path)
    model = manifest(sha)
    renderer = GsplatAppearanceRenderer(lambda uri: path)
    rendered = renderer.render(snapshot(), camera(), model)
    (tmp_path / "public-render.json").write_text(json.dumps({
        "artifact_sha256": sha, "expected_manifest_sha256": model.content_sha256(),
        "rendered_manifest_sha256": rendered.manifest_sha256,
        "backend": rendered.renderer_backend, "rgb_shape": list(rendered.rgb.shape),
        "alpha_max": float(rendered.alpha.max()),
    }, indent=2))
    assert rendered.manifest_sha256 == model.content_sha256()
    assert rendered.manifest_sha256 != model.artifact_sha256
    assert rendered.rgb.shape == (32, 32, 3)
    assert np.isfinite(rendered.depth_m).all() and np.isfinite(rendered.alpha).all()
    assert rendered.alpha.max() > 0
