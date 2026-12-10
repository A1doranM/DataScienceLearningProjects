"""Optimizers (handout section 4.3): the rule that turns each gradient into a change of the weights."""

import math
from collections.abc import Callable, Iterable
from typing import overload

import torch


# STEP IN PROGRESS (§4 adamw): replace each ________ with your code, then this comment goes.
class AdamW(torch.optim.Optimizer):
    """AdamW (handout Algorithm 1): a step of about lr for every number, plus weight decay kept apart from it.

    Handout section 4.3, problem `adamw`. For every parameter, self.state keeps the step count t and two running
    averages that survive between steps: m (of the gradients) and v (of the squared gradients).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)  # fills self.param_groups: the parameters, each group with these settings

    @overload  # the two call forms the base class promises: step() returns None ...
    def step(self, closure: None = None) -> None: ...

    @overload  # ... and step(closure) returns the loss the closure computed
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()  # the update is bookkeeping, not part of the model's maths: no gradients through it
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # α
            beta1, beta2 = group["betas"]  # β1, β2
            eps = group["eps"]  # ε
            weight_decay = group["weight_decay"]  # λ
            for p in group["params"]:
                if p.grad is None:
                    continue  # this parameter got no gradient this step
                g = p.grad  # line 6: the gradient of the loss for this parameter
                state = self.state[p]  # this parameter's memory between steps
                if not state:  # its first step: both averages start at 0 (lines 2-3)
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"] += 1  # t starts at 1 (line 4)
                t = state["t"]
                lr_t = ________  # ① line 7: the adjusted step size.  uses: lr, math.sqrt, beta1, beta2, t
                p -= ________  # ② line 8: pull every weight a little toward 0.  uses: lr, weight_decay, p
                m = ________  # ③ line 9: running average of the gradients.  uses: beta1, state["m"], g
                v = ________  # ④ line 10: running average of the squared gradients.  uses: beta2, state["v"], g
                state["m"] = m  # keep both averages for the next step
                state["v"] = v
                p -= ________  # ⑤ line 11: the step itself.  uses: lr_t, m, torch.sqrt, v, eps
        return loss
