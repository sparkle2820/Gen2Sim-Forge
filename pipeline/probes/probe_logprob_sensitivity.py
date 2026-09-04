"""approx_kl 需要多大的均值差才做得出来？（上一版扫描是退化的：m1==m2）

RLinf 的 approx_kl 在 token_level 下是【逐元素】平均的 -log_ratio。
逐元素 dlogprob/dmu = (u-mu)/sigma^2。抽样时 u-mu ~ sigma，所以量级是 1/sigma。
"""
import torch, math
from turbovla_stochastic_head import tanh_normal_log_prob
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

torch.manual_seed(0)
B, H, A = 8, 12, 7
mu = torch.randn(B, H, A) * 0.5
for log_std in (-1.6, -1.0, 0.0):
    ls = torch.full_like(mu, log_std)
    pre = mu + ls.exp() * torch.randn_like(mu)
    print(f"\nsigma = {math.exp(log_std):.3f}")
    print("  Δmu        逐元素|Δlogprob|均值(=approx_kl 量级)   整chunk|Δlogprob|")
    for dmu in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        mu2 = mu + dmu * torch.randn_like(mu)
        e1 = tanh_normal_log_prob(pre, mu,  ls)
        e2 = tanh_normal_log_prob(pre, mu2, ls)
        d = (e1 - e2)
        print(f"  {dmu:<10.0e} {d.abs().mean().item():>28.3f} {d.sum(dim=(-2,-1)).abs().mean().item():>18.1f}")
print("\n观测到的 actor/approx_kl = 26.775（逐元素口径）")
