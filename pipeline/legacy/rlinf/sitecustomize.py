"""在【每个】Python 进程里注册 TurboVLA —— 包括 Ray 起的 worker 进程。

为什么需要：`register_model` 写的是进程内的 `_MODEL_REGISTRY`。在 driver 里注册，
Ray 的 worker 是独立进程、各自重新 import rlinf，注册表是空的 —— `get_model` 于是
返回 None，报出来是 `AttributeError: 'NoneType' object has no attribute 'eval'`，
离真正的原因隔着好几层。

RLinf 没有暴露 ray 的 worker_process_setup_hook，而 `sitecustomize` 是 CPython 在
启动时自动导入的模块，只要它在 PYTHONPATH 上就对所有子进程生效。这样既不用改
RLinf 的 checkout，也不用改它的 ray 初始化。

失败时打印而不是静默：注册没成功的表现（模型变成 None）跟真正的原因毫无相似之处。
"""
import os
import sys

if os.environ.get("RLINF_REGISTER_TURBOVLA", "1") == "1":
    try:
        for p in ("/root/openvla-oft/scripts", "/root/TurboVLA"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import rlinf_turbovla_policy as _tv

        _tv.register_with_rlinf("turbovla", force=True)

        # env_type "libero" now resolves to the MJWarp backend. Same reason as
        # the model: Ray workers are separate processes with their own registry.
        import mjwarp_libero_env as _mj

        _mj.register_with_rlinf("libero")
    except Exception as _e:                       # noqa: BLE001
        print(f"[sitecustomize] turbovla 注册失败: {type(_e).__name__}: {_e}",
              file=sys.stderr, flush=True)

# Optional diagnostic, off unless asked for: wraps the PPO actor loss to report
# where approx_kl comes from. Must live here, not in the driver -- the loss runs
# inside the Ray actor worker, a separate process.
if os.environ.get("RLINF_KL_PROBE", "0") == "1":
    try:
        import kl_probe as _kp
        _kp.install()
    except Exception as _e:                    # noqa: BLE001
        print(f"[klprobe] install failed: {type(_e).__name__}: {_e}",
              file=sys.stderr, flush=True)

# Report approx_kl / clip_fraction at their true per-element scale. Unlike the
# probe above this is ON by default: the whole point is that the number we read
# by habit should be the one that means what its name says.
try:
    import rlinf_metric_fix as _mf
    _mf.install(verbose=False)
except Exception as _e:                        # noqa: BLE001
    print(f"[metricfix] install failed: {type(_e).__name__}: {_e}",
          file=sys.stderr, flush=True)

# Registry-wide training is an explicit lane. Importing this module in a
# diagnostic t2/t3/t8/t9 evaluator must not alter its GAE semantics.
if os.environ.get("RLINF_GLOBAL_TRAINING", "0") == "1":
    try:
        import rlinf_global_runtime as _global_runtime

        _global_runtime.install()
    except Exception as _e:                    # noqa: BLE001
        print(f"[global-gae] install failed: {type(_e).__name__}: {_e}",
              file=sys.stderr, flush=True)
