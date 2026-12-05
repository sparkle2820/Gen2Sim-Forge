"""device_identity must name the physical card the episode ran on (checked against nvidia-smi, no mocks)."""
import shutil
import subprocess

import pytest

torch = pytest.importorskip("torch")   # the evaluator's own environment; the CPU workflow env has no torch
from workflow.policy_evaluation import device_identity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_device_identity_matches_nvidia_smi():
    record = device_identity(torch)
    assert record["gpu_name"] == torch.cuda.get_device_name(record["torch_device_index"])
    assert record["host"]
    if shutil.which("nvidia-smi") and record["gpu_uuid"] is not None:
        rows = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip().splitlines()
        uuids = {line.split(", ")[1] for line in rows}
        assert record["gpu_uuid"] in uuids
    if record["gpu_uuid"] is None:
        assert record["gpu_uuid_unavailable"]
