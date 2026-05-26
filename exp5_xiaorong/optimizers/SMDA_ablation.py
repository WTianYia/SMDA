"""
SMDA-NC 消融优化器 (扩展版: 4 种 alpha schedule)。

相比 0.CIFAR-10_RESNET-18_quick/optimizers/SMDA_ablation.py 的变化:

    新增 alpha_schedule 选项:
        "sqrt_decay"  : alpha_k = alpha0 / sqrt(k+1)        (慢衰减)
        "exp_decay"   : alpha_k = alpha0 * exp(-k / tau)    (指数衰减, tau 需指定)

    其余字段 (grad_weighting / prox_center / decay / const) 保持兼容。

更新公式 (与 SMDA_optimizer.py 对齐):

    s_{k+1}      = s_k + w_k * lr * g_k         w_k = 1 或 sqrt(k+1)
    beta_{k+1}   = beta_scale * sqrt(k+2)
    alpha_k:
        "decay"       -> alpha0 / (k + 1)
        "const"       -> alpha0
        "sqrt_decay"  -> alpha0 / sqrt(k + 1)
        "exp_decay"   -> alpha0 * exp(-k / alpha_tau)
    S_{k+1}      = S_k + q_k
    N_{k+1}      = N_k + q_k * x_k
    Mbar_k       = N_{k+1} / S_{k+1}
    q_{k+1}      = gamma * q_k
    lambda_k     = alpha_k * S_{k+1}
    c            = x_0 (默认) 或 0 (prox_center='zero')
    x_{k+1}      = (c + 2 lambda_k Mbar_k) / (1 + 2 lambda_k)
                   - s_{k+1} / (beta_{k+1} (1 + 2 lambda_k))

当 alpha0 = 0 时，lambda_k 恒为 0，更新退化为
    x_{k+1} = c - s_{k+1} / beta_{k+1}
也就是以 c 为锚点的标准对偶平均 (DA)。
"""

import math

import torch
from torch.optim import Optimizer


_GRAD_WEIGHTING = {"unit", "sqrt_k"}
_PROX_CENTER = {"x0", "zero"}
_ALPHA_SCHEDULE = {"decay", "const", "sqrt_decay", "exp_decay"}


class SMDAAblation(Optimizer):
    def __init__(
        self,
        params,
        lr=1.0,
        alpha=0.2,
        gamma=0.2,
        beta_scale=1.0,
        weight_decay=0.0,
        grad_weighting="unit",
        prox_center="x0",
        alpha_schedule="decay",
        alpha_tau=None,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if alpha < 0.0:
            raise ValueError(f"Invalid alpha: {alpha}, must be >= 0 (0 disables memory)")
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"Invalid gamma: {gamma}, must be in (0, 1)")
        if beta_scale <= 0.0:
            raise ValueError(f"Invalid beta_scale: {beta_scale}, must be > 0")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}, must be >= 0")
        if grad_weighting not in _GRAD_WEIGHTING:
            raise ValueError(f"Invalid grad_weighting: {grad_weighting}, choose from {_GRAD_WEIGHTING}")
        if prox_center not in _PROX_CENTER:
            raise ValueError(f"Invalid prox_center: {prox_center}, choose from {_PROX_CENTER}")
        if alpha_schedule not in _ALPHA_SCHEDULE:
            raise ValueError(f"Invalid alpha_schedule: {alpha_schedule}, choose from {_ALPHA_SCHEDULE}")
        if alpha_schedule == "exp_decay":
            if alpha_tau is None or alpha_tau <= 0:
                raise ValueError(
                    "alpha_tau must be a positive number when alpha_schedule='exp_decay'"
                )

        defaults = dict(
            lr=lr,
            alpha=alpha,
            gamma=gamma,
            beta_scale=beta_scale,
            weight_decay=weight_decay,
            grad_weighting=grad_weighting,
            prox_center=prox_center,
            alpha_schedule=alpha_schedule,
            alpha_tau=alpha_tau,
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
            grad_weighting = group["grad_weighting"]
            prox_center = group["prox_center"]
            alpha_schedule = group["alpha_schedule"]
            alpha_tau = group["alpha_tau"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("SMDAAblation does not support sparse gradients")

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

                if grad_weighting == "sqrt_k":
                    w_k = math.sqrt(k + 1)
                else:
                    w_k = 1.0
                s.add_(g_k, alpha=lr * w_k)

                state["S"] += q_k
                N.add_(p, alpha=q_k)
                S_k1 = state["S"]
                Mbar_k = N / S_k1
                state["q"] = gamma * q_k

                if alpha_schedule == "const":
                    alpha_k = alpha0
                elif alpha_schedule == "sqrt_decay":
                    alpha_k = alpha0 / math.sqrt(k + 1)
                elif alpha_schedule == "exp_decay":
                    alpha_k = alpha0 * math.exp(-k / alpha_tau)
                else:  # "decay" (default, paper version)
                    alpha_k = alpha0 / (k + 1)

                beta_k1 = beta_scale * math.sqrt(k + 2)
                lambda_k = alpha_k * S_k1
                denom = 1.0 + 2.0 * lambda_k

                if prox_center == "zero":
                    new_param = torch.zeros_like(x0)
                else:
                    new_param = x0.clone()
                if lambda_k > 0.0:
                    new_param.add_(Mbar_k, alpha=2.0 * lambda_k)
                new_param.div_(denom)
                new_param.add_(s, alpha=-(1.0 / (beta_k1 * denom)))

                p.copy_(new_param)
                state["step"] = k + 1
                state["last_alpha_k"] = alpha_k
                state["last_beta_k1"] = beta_k1
                state["last_lambda_k"] = lambda_k

        return loss
