"""Launch entrypoint for the t0-oversampled multi-epoch SFT sweep.

Thin wrapper, same role as `train_turbovla.py` plays for the RLinf entry
point: install our patch, then hand off to the vendored trainer's own
`main()` unmodified. Must run under `torchrun` (DDP), matching how
`turbovla_step_2200.pth` itself was produced -- see
`train_turbovla_oversample_t0_sweep.sh` for the full launch command and
`pipeline/rlinf_run/README_oversample_t0_sweep.md` for why these particular
knobs (oversample weight, checkpoint cadence, step ceiling) were chosen.
"""
import sys

sys.path.insert(0, "/root/openvla-oft/scripts")
sys.path.insert(0, "/root/TurboVLA")

import turbovla_task_oversample  # noqa: E402

turbovla_task_oversample.install()

from turbovla.training.train_mixed import main  # noqa: E402

if __name__ == "__main__":
    main()
