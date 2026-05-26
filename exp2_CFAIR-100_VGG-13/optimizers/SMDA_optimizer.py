import math

import torch
from torch.optim import Optimizer


class SMDA(Optimizer):

    def __init__(
        self,
        params,
        lr=1.0,
        alpha=0.2,
        gamma=0.2,
        beta_scale=1.0,
        weight_decay=0.0,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if alpha <= 0.0:
            raise ValueError(f"Invalid alpha: {alpha}, must be > 0")
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"Invalid gamma: {gamma}, must be in (0, 1)")
        if beta_scale <= 0.0:
            raise ValueError(f"Invalid beta_scale: {beta_scale}, must be > 0")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}, must be >= 0")

        defaults = dict(
            lr=lr,
            alpha=alpha,
            gamma=gamma,
            beta_scale=beta_scale,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            alpha0 = group["alpha"]
            gamma = group["gamma"]
            beta_scale = group["beta_scale"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("SMDA does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["s"] = torch.zeros_like(p)
                    state["x0"] = p.detach().clone()
                    state["N"] = torch.zeros_like(p)
                    state["S"] = 0.0
                    state["q"] = 1.0

                k = state["step"]
                q_k = state["q"]
                s = state["s"]
                N = state["N"]
                x0 = state["x0"]

                g_k = grad.detach()
                if weight_decay != 0.0:
                    g_k = g_k.add(p, alpha=weight_decay)


                w_k = math.sqrt(k + 1)
                s.add_(g_k, alpha=lr * w_k)

                state["S"] += q_k
                N.add_(p, alpha=q_k)

                S_k1 = state["S"]
                Mbar_k = N / S_k1
                state["q"] = gamma * q_k

                alpha_k = alpha0 / (k + 1)
                beta_k1 = beta_scale * math.sqrt(k + 2)
                lambda_k = alpha_k * S_k1
                denom = 1.0 + 2.0 * lambda_k

                new_param = x0.clone()
                new_param.add_(Mbar_k, alpha=2.0 * lambda_k)
                new_param.div_(denom)
                new_param.add_(s, alpha=-(1.0 / (beta_k1 * denom)))

                p.copy_(new_param)
                state["step"] = k + 1
                state["last_alpha_k"] = alpha_k
                state["last_beta_k1"] = beta_k1
                state["last_lambda_k"] = lambda_k

        return loss
