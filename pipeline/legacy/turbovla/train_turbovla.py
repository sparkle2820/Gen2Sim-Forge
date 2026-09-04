"""RLinf 训练入口的薄封装：先注册 TurboVLA，再走它自己的 main。

复制 examples/embodiment/train_embodied_agent.py 的做法而不是改它 ——
RLinf 的 checkout 保持原样，我们的东西全在本目录，随时可整目录删掉。
"""
import os, sys

sys.path.insert(0, "/root/openvla-oft/scripts")
sys.path.insert(0, "/root/TurboVLA")

import rlinf_turbovla_policy as tv
tv.register_with_rlinf("turbovla", force=True)
print("[reg] turbovla registered ->", tv.build_from_cfg, flush=True)

sys.path.insert(0, os.environ["EMBODIED_PATH"])
import hydra
from train_embodied_agent import main as _rlinf_main

if __name__ == "__main__":
    # 换掉 hydra 的 config_path/name，指向我们的目录
    _rlinf_main.__wrapped__  # noqa: B018  (确认它确实被 @hydra.main 装饰过)
    inner = _rlinf_main.__wrapped__
    hydra.main(version_base="1.1",
               config_path=os.path.join(os.environ["RLINF_RUN_DIR"], "config"),
               config_name=os.environ.get("RLINF_CONFIG_NAME", "turbovla_ppo_libero_tiny"))(inner)()
