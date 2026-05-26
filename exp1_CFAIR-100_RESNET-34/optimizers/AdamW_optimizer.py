import torch


def create_adamw(params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, **kwargs):
    return torch.optim.AdamW(
        params,
        lr=lr,
        betas=tuple(betas),
        eps=eps,
        weight_decay=weight_decay,
    )
