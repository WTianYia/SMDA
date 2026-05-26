import torch


def create_sgdm(params, lr=0.1, momentum=0.9, weight_decay=0.0005, **kwargs):
    return torch.optim.SGD(
        params,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
