"""端到端：RLinf 格式 obs -> 真 TurboVLA 权重 -> 动作 + logprob + value。

这是「接口能绑定」之后的下一步：证明真实预处理链路接得上，且更新遍能重打分。
用的是域内后训练那个 checkpoint（94.0% 的起点）。
"""
import sys, numpy as np, torch
sys.path.insert(0, "$PROJECT_ROOT/scripts")
from turbovla.evaluation.policy import TurboVLAPolicy
from rlinf_turbovla_policy import TurboVLAForRLActionPrediction, make_obs_bridge

CKPT = "$ARTIFACTS/turbovla_mjwarp_ft_20260809/ckpt/turbovla_step_2200.pth"
A = "$TURBOVLA_WEIGHTS"
import inspect
sig = set(inspect.signature(TurboVLAPolicy.__init__).parameters)
kw = dict(ckpt_path=CKPT, dinov3_path=f"{A}/dinov3-vitb16-pretrain-lvd1689m",
          bert_path=f"{A}/bert-base-uncased", device="cuda:0")
for k, v in (("stats_path", "experiments/libero/configs/libero_all4_stats.json"),
             ("stats_key", "libero_all4_no_noops"), ("precision", "bf16"),
             ("verbose", False)):
    if k in sig:
        kw[k] = v
ev = TurboVLAPolicy(**kw)
print("[1] TurboVLAPolicy 加载 OK, model=", type(ev.model).__name__)

pol = TurboVLAForRLActionPrediction(ev.model, add_value_head=True).to("cuda:0").eval()
pol.set_obs_bridge(make_obs_bridge(ev))
print("[2] RL 策略包装 OK; 新增参数",
      sum(p.numel() for p in pol.rl_parameters()), "/ 主干",
      sum(p.numel() for p in pol.backbone_parameters()))

B, H, W = 4, 256, 256
obs = {                                   # 与 LiberoEnv._wrap_obs 同键同布局
    "main_images":  torch.randint(0, 255, (B, H, W, 3), dtype=torch.uint8),
    "wrist_images": torch.randint(0, 255, (B, H, W, 3), dtype=torch.uint8),
    "states":       torch.randn(B, 8),
    "task_descriptions": ["pick up the black bowl and place it on the plate"] * B,
}
actions, res = pol.predict_action_batch(env_obs=obs, do_sample=True)
print(f"[3] rollout OK  action{tuple(actions.shape)} 范围[{actions.min():.3f},{actions.max():.3f}]"
      f"  logprob{tuple(res['prev_logprobs'].shape)}  value{tuple(res['prev_values'].shape)}")

with torch.no_grad():
    out = pol.default_forward(forward_inputs=res["forward_inputs"],
                              compute_logprobs=True, compute_entropy=True, compute_values=True)
d = (out["logprobs"] - res["prev_logprobs"]).abs().max().item()
print(f"[4] update 遍重打分  max|Δlogprob| = {d:.3e}  -> PPO ratio = "
      f"{torch.exp(out['logprobs']-res['prev_logprobs']).max().item():.6f}")
assert d < 1e-2, "同参数下 logprob 必须一致"

det, _ = pol.predict_action_batch(env_obs=obs, do_sample=False)
ins, samples, st = pol._obs_bridge(obs)
with torch.no_grad():
    sft = ev.model(ins, samples, st)
same = torch.equal(det.float(), sft.float())
print(f"[5] deterministic == SFT 头输出: {same}  (max|Δ|={(det.float()-sft.float()).abs().max():.3e})")
assert same, "确定性路径必须与 SFT 逐位相同"
print("\n端到端通过：RLinf 格式 obs -> 真权重 -> 动作/logprob/value，且确定性路径逐位还原 SFT")
