"""Wrap RLinf's PPO actor loss to measure, not infer, where approx_kl comes from.

Reads nothing back into training: it only prints. Loaded from sitecustomize so
it also applies inside the Ray actor worker, where the loss actually runs.
"""
import os, torch

def install():
    import rlinf.algorithms.losses as L
    orig = L.compute_ppo_actor_loss
    state = {"n": 0}

    def wrapped(*a, **kw):
        loss, metrics = orig(*a, **kw)
        if state["n"] >= 2:
            return loss, metrics
        state["n"] += 1
        lp = kw.get("logprobs"); olp = kw.get("old_logprobs"); m = kw.get("loss_mask")
        if lp is None or olp is None or m is None:
            print("[klprobe] args not by keyword; skipped", flush=True)
            return loss, metrics
        lr = (lp - olp).detach().float()
        mb = m.bool()
        mexp = mb.expand_as(lr) if mb.shape != lr.shape else mb
        el = lr[mexp]                       # per-element, properly masked
        n_num = int(mexp.sum())             # elements the numerator sums over
        n_den = int(mb.count_nonzero())     # what the denominator divides by
        q = torch.tensor([0.0, .01, .05, .5, .95, .99, 1.0], device=lr.device)
        print(f"[klprobe] logprobs{tuple(lp.shape)} loss_mask{tuple(m.shape)} "
              f"ratio_last_dim={lr.shape[-1]}", flush=True)
        print(f"[klprobe] numerator elems={n_num}  denominator={n_den}  "
              f"INFLATION={n_num / max(n_den,1):.3f}x", flush=True)
        print(f"[klprobe] true mean(-log_ratio)={-el.mean():.6f}  "
              f"reported approx_kl={float(metrics['actor/approx_kl']):.6f}  "
              f"mean|ratio-1|={ (el.exp()-1).abs().mean():.6f}", flush=True)
        print(f"[klprobe] log_ratio quantiles {[round(float(v),4) for v in torch.quantile(el, q)]}",
              flush=True)
        neg = el < -1.0
        print(f"[klprobe] elems with log_ratio<-1: {int(neg.sum())}/{el.numel()} "
              f"({100*float(neg.float().mean()):.2f}%), they contribute "
              f"{float(-el[neg].sum()/el.numel()):.4f} of {float(-el.mean()):.4f} "
              f"= {100*float(el[neg].sum()/el.sum()) if float(el.sum())!=0 else float('nan'):.1f}%",
              flush=True)
        return loss, metrics

    L.compute_ppo_actor_loss = wrapped
    # the dispatchers captured the symbol at def time? they call by module attr:
    for name in ("compute_ppo_actor_critic_loss", "compute_grpo_actor_loss_fn"):
        pass
    print("[klprobe] installed", flush=True)
