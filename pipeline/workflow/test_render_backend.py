from pathlib import Path
import pytest
from workflow.asset_observation_nodes import backend_identity, render_backend
from workflow.artifact_handoff import KINDS, registry
from workflow.engine import WorkflowError


def test_textured_mesh_handoff_registration():
    assert 'TexturedMeshAsset' in KINDS
    assert registry()['import_job_textured_mesh'].output_type == 'TexturedMeshAsset'


def test_render_cache_changes_with_backend_device_and_icd(monkeypatch):
    baseline = backend_identity({}, Path('.'))
    for name in ('MUJOCO_GL', 'PYOPENGL_PLATFORM', 'CUDA_VISIBLE_DEVICES',
                 'MUJOCO_EGL_DEVICE_ID', '__EGL_VENDOR_LIBRARY_FILENAMES',
                 '__EGL_VENDOR_LIBRARY_DIRS', 'GEN2SIM_EXPECT_EGL_VENDOR'):
        with monkeypatch.context() as m:
            m.setenv(name, 'changed')
            assert backend_identity({}, Path('.')) != baseline


def test_gpu_requirement_rejects_software_backend(monkeypatch):
    monkeypatch.setenv('MUJOCO_GL', 'osmesa')
    monkeypatch.setenv('GEN2SIM_EXPECT_EGL_VENDOR', 'NVIDIA')
    with pytest.raises(WorkflowError, match='Required EGL vendor'):
        render_backend()


def test_cpu_render_backend_stays_supported(monkeypatch):
    monkeypatch.setenv('MUJOCO_GL', 'osmesa')
    monkeypatch.delenv('GEN2SIM_EXPECT_EGL_VENDOR', raising=False)
    assert render_backend()['backend'] == 'osmesa'
