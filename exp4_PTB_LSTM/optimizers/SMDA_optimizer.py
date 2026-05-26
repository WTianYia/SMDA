import math

import torch
from torch.optim import Optimizer


class SMDA(Optimizer):
    """
    Stochastic Memory Dual Averaging for Nonconvex Optimization (SMDA-NC).

    与 `exp5_xiaorong/3.ablation_schedule_compare` 中 SMDA_decay (★ proposed)
    完全一致的实现:

        梯度按 sqrt(k+1) 加权累积
        proximal 锚点 = x_0
        alpha_k 按 1/(k+1) 衰减
        beta_{k+1} = beta_scale * sqrt(k+2)
        memory 项: 几何加权 (q_k = gamma^k) 的历史 iterate 平均

    更新公式:

        s_{k+1}    = s_k + lr * sqrt(k+1) * g_k        # ★ sqrt(k+1) 加权
        beta_{k+1} = beta_scale * sqrt(k+2)
        alpha_k    = alpha0 / (k+1)                    # decay schedule
        S_{k+1}    = S_k + q_k
        N_{k+1}    = N_k + q_k * x_k
        Mbar_k     = N_{k+1} / S_{k+1}
        q_{k+1}    = gamma * q_k
        lambda_k   = alpha_k * S_{k+1}
        x_{k+1}    = (x_0 + 2 lambda_k * Mbar_k) / (1 + 2 lambda_k)
                     - s_{k+1} / (beta_{k+1} * (1 + 2 lambda_k))

    ``lr`` 作为新梯度进入 ``s`` 的工程乘子。milestone / cosine 衰减只影响
    后续梯度, 不会重缩放已经累计的历史 ``s``。
    """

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

                # ★ sqrt(k+1) 加权梯度累积 (与 SMDA_decay proposed 对齐)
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
