"""Optimizers (handout section 4.3): the rule that turns each gradient into a change of the weights."""

import math
from collections.abc import Callable, Iterable
from typing import overload

import torch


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
                lr_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)  # α_t: makes up for m and v starting at 0
                p -= lr * weight_decay * p  # uses lr, not lr_t: the decay is kept apart from the gradient step
                m = beta1 * state["m"] + (1 - beta1) * g  # mostly the old average, a little of the new gradient
                v = beta2 * state["v"] + (1 - beta2) * g**2  # the same for g²: how big this number's gradients are
                state["m"] = m  # keep both averages for the next step
                state["v"] = v
                p -= lr_t * m / (torch.sqrt(v) + eps)  # m / sqrt(v) is about ±1, so each number moves about lr_t
        return loss


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """The learning rate for step `it`: climb from 0 to max, glide down a half cosine to min, then stay at min.

    Handout section 4.4, problem `learning_rate_schedule` (the LLaMA schedule). The training loop calls it before
    every optimizer step and writes the result into each param group's "lr".
    """
    if it < warmup_iters:  # warm-up
        return max_learning_rate * it / warmup_iters  # it / warmup_iters goes 0 -> 1, so this goes 0 -> max
    if it > cosine_cycle_iters:  # after the cosine part
        return min_learning_rate  # stay at the minimum
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)  # 0 at warm-up's end, 1 at the cosine's end
    cosine = 0.5 * (1 + math.cos(math.pi * progress))  # cos goes 1 -> -1, so this goes 1 -> 0
    return min_learning_rate + (max_learning_rate - min_learning_rate) * cosine  # max (cosine 1) -> min (cosine 0)
