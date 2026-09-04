"""Red/green proof for the embodied metric-validity source installer."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import install_embodied_metric_validity_fix as FIX  # noqa: E402


SOURCE = '''\
class OtherActor:
    def run_training(self):
        return "must remain untouched"

class EmbodiedFSDPActor:
    def run_training(self):
        rollout_size = self.rollout_batch["prev_logprobs"].size(0)
        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size
        metrics = {}
        explained_variance_stats = pop_critic_explained_variance_stats(metrics)
        mean_metric_dict = {key: np.mean(value) for key, value in metrics.items()}
        mean_metric_dict = all_reduce_dict(
            mean_metric_dict, op=torch.distributed.ReduceOp.AVG
        )
        if explained_variance_stats:
            pass
        return mean_metric_dict
'''


def test_unpatched_executed_path_is_red():
    with pytest.raises(ValueError, match="lacks valid-only"):
        FIX.check_source(SOURCE)


def test_install_is_green_idempotent_and_scoped():
    patched = FIX.install(SOURCE)
    FIX.check_source(patched)
    assert FIX.install(patched) == patched
    assert patched.count(FIX.MARKER) == 1
    assert 'return "must remain untouched"' in patched
    compile(patched, "<patched-worker>", "exec")
