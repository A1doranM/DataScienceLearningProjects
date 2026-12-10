"""Training helpers (handout section 4): the loss that tells the model how wrong its guesses were, and the cap on
how big one step's gradients may be."""

from collections.abc import Iterable

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Average cross-entropy: how surprised the model was by each true next word, averaged over all positions.

    Handout section 4.1, problem `cross_entropy`: loss = -log softmax(logits)[target], computed without
    overflow as log(sum of exp(logits - largest)) - (logits[target] - largest).
    logits: (..., vocab_size), batch-like dimensions first. targets: (...), the true word ID at each position.
    """
    largest = logits.amax(dim=-1, keepdim=True)  # (..., 1): each row's biggest score
    shifted = logits - largest  # (..., vocab): the biggest score is now 0, the rest are negative
    total = torch.exp(shifted).sum(dim=-1, keepdim=True)  # (..., 1): softmax's denominator, never overflows
    index = targets.unsqueeze(-1)  # (...) -> (..., 1): each row's true-word ID, shaped like a column
    target_score = shifted.gather(dim=-1, index=index)  # (..., 1): the true word's shifted score
    losses = torch.log(total) - target_score  # (..., 1): -log p(true word), with log and exp cancelled
    return losses.mean()  # one number: the average over every position


# STEP IN PROGRESS (§4 gradient_clipping): replace each ________ with your code, then this comment goes.
def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None:
    """If all the gradients together are longer than max_l2_norm, shrink them all by the same factor, in place.

    Handout section 4.5, problem `gradient_clipping`. "Length" is the L2 norm of every gradient number in the
    model as one long vector: sqrt(sum of squares). Runs after loss.backward() and before optimizer.step().
    """
    grads = [p.grad for p in parameters if p.grad is not None]  # a frozen parameter has no gradient: skip it
    squares = ________  # ① one number per gradient: the sum of its squared entries.  uses: grads, g**2, .sum()
    total = ________  # ② all of them added up: one number for the whole model.  uses: torch.stack, squares, .sum()
    norm = ________  # ③ the length: the square root of the total.  uses: torch.sqrt, total
    if ________:  # ④ only when the gradients are too long.  uses: norm, max_l2_norm
        scale = ________  # ⑤ the shrink factor.  uses: max_l2_norm, norm, eps
        for g in grads:
            ________  # ⑥ shrink this gradient in place, so p.grad itself changes.  uses: g, scale
