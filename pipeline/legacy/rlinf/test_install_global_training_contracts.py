from __future__ import annotations

import os
from pathlib import Path

import pytest

from install_global_training_contracts import (
    install_observation_metadata,
    install_optimizer_roles,
    install_task_slots,
)


VENDOR = Path(os.environ.get("RLINF_VENDOR", "/home/sparkle1128/vendor/RLinf"))


@pytest.mark.skipif(not VENDOR.exists(), reason="RLinf checkout is unavailable")
def test_real_worker_sources_accept_task_slot_patch_and_still_compile():
    cases = [
        ("rlinf/workers/env/env_worker.py", "EnvWorker", "rollout_batch"),
        ("rlinf/workers/actor/fsdp_actor_worker.py", "EmbodiedFSDPActor", "self.rollout_batch"),
        ("rlinf/workers/actor/async_ppo_fsdp_worker.py", "AsyncPPOEmbodiedFSDPActor", "self.rollout_batch"),
    ]
    for rel, class_name, batch_expr in cases:
        source = (VENDOR / rel).read_text()
        updated = install_task_slots(
            source, class_name, "compute_advantages_and_returns", batch_expr
        )
        compile(updated, rel, "exec")
        assert "global-task-slot-v1" in updated
        assert '"task_slots"' in updated
        assert install_task_slots(
            updated, class_name, "compute_advantages_and_returns", batch_expr
        ) == updated


@pytest.mark.skipif(not VENDOR.exists(), reason="RLinf checkout is unavailable")
def test_real_optimizer_source_accepts_explicit_role_patch_and_still_compiles():
    rel = "rlinf/hybrid_engines/fsdp/fsdp_model_manager.py"
    source = (VENDOR / rel).read_text()
    updated = install_optimizer_roles(source)
    compile(updated, rel, "exec")
    assert "global-optimizer-roles-v1" in updated
    assert "_global_optimizer_role" in updated
    assert install_optimizer_roles(updated) == updated


@pytest.mark.skipif(not VENDOR.exists(), reason="RLinf checkout is unavailable")
def test_real_env_output_preserves_global_observation_metadata_and_compiles():
    rel = "rlinf/data/schema/embodied_types.py"
    source = (VENDOR / rel).read_text()
    updated = install_observation_metadata(source)
    compile(updated, rel, "exec")
    assert "global-observation-metadata-v1" in updated
    assert install_observation_metadata(updated) == updated


def test_task_slot_installer_refuses_a_worker_without_the_kwargs_anchor():
    source = "class EnvWorker:\n    def compute_advantages_and_returns(self, rollout_batch):\n        return {}\n"
    with pytest.raises(ValueError, match="loss-mask anchor"):
        install_task_slots(
            source, "EnvWorker", "compute_advantages_and_returns", "rollout_batch"
        )


def test_optimizer_installer_refuses_name_heuristic_drift():
    source = (
        "class FSDPModelManager:\n"
        "    def setup_model_and_optimizer(self):\n"
        "        module = object()\n"
        "        self.param_names_need_sync = collect_param_names_need_sync(module)\n"
        "    def build_optimizer(self, model):\n"
        "        pass\n"
    )
    with pytest.raises(ValueError, match="parameter-name heuristic"):
        install_optimizer_roles(source)


def test_observation_metadata_installer_preserves_task_slot_and_is_idempotent():
    source = (
        "class EnvOutput:\n"
        "    def prepare_observations(self, obs):\n"
        "        states = obs['states'] if 'states' in obs else None\n"
        "        return {\n"
        "            \"states\": states,\n"
        "        }\n"
    )
    updated = install_observation_metadata(source)
    namespace = {}
    exec(updated, namespace)
    got = namespace["EnvOutput"]().prepare_observations(
        {"states": "state", "training_task_slot": "slot"}
    )
    assert got == {"states": "state", "training_task_slot": "slot"}
    assert install_observation_metadata(updated) == updated


def test_observation_metadata_installer_refuses_schema_drift():
    source = (
        "class EnvOutput:\n"
        "    def prepare_observations(self, obs):\n"
        "        return dict(obs)\n"
    )
    with pytest.raises(ValueError, match="states return anchor"):
        install_observation_metadata(source)
