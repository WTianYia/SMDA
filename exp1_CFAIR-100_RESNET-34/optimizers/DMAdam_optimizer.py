import math
import torch
from torch.optim.optimizer import Optimizer


class DMAdam(Optimizer):
    def __init__(self, params, lr=1e-3, ct=0.9, beta=0.999, eps=1e-8,
                 weight_decay=0, amsgrad=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if beta < 0 or beta >= 1:
            raise ValueError("Invalid beta parameter: {}".format(beta))
        if ct < 0:
            raise ValueError("Invalid momentum parameter: {}".format(ct))

        defaults = dict(lr=lr, ct=ct, beta=beta, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad)
        super(DMAdam, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(DMAdam, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()


        if 'k' not in self.state:
            self.state['k'] = torch.tensor([0], dtype=torch.long)
        self.state['k'] += 1
        k = self.state['k'].item()

        for group in self.param_groups:

            lr, decay = group["lr"], group["weight_decay"]
            ct, beta, eps = group["ct"], group["beta"], group["eps"]

            lamb = lr * math.sqrt(k + 1)

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                amsgrad = group['amsgrad']

                state = self.state[p]


                if len(state) == 0:

                    state["exp_avg"] = torch.zeros_like(p.data).detach()
                    state["grad_sum_sq"] = torch.zeros_like(p.data).detach()

                    if amsgrad:
                        state['max_grad_sum_sq'] = torch.zeros_like(p.data, memory_format=torch.preserve_format)

                grad_sum_sq = state["grad_sum_sq"]
                exp_avg = state["exp_avg"]

                if amsgrad:
                    max_grad_sum_sq = state['max_grad_sum_sq']


                if decay != 0:
                    grad.add_(p.data, alpha=decay)


                exp_avg.data.add_(grad, alpha=lamb)
                exp_avg.data.div_(math.sqrt(k + 1))

                grad_sum_sq.mul_(beta).addcmul_(grad, grad, value=1 - beta).add_(eps)

                if amsgrad:

                    torch.max(max_grad_sum_sq, grad_sum_sq, out=max_grad_sum_sq)

                    rms = (max_grad_sum_sq.sqrt() / math.sqrt(1 - beta ** (k + 1))).add_(eps)
                else:
                    rms = (grad_sum_sq.sqrt() / math.sqrt(1 - beta ** (k + 1))).add_(eps)


                p.data.addcdiv_(-ct, exp_avg, rms)



        return loss
