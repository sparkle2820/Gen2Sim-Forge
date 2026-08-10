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
        for p in ("$PROJECT_ROOT/scripts", "$TURBOVLA"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import rlinf_turbovla_policy as _tv

        _tv.register_with_rlinf("turbovla", force=True)
    except Exception as _e:                       # noqa: BLE001
        print(f"[sitecustomize] turbovla 注册失败: {type(_e).__name__}: {_e}",
              file=sys.stderr, flush=True)
