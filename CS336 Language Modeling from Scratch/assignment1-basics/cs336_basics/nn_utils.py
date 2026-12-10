"""Training helpers (handout section 4): the loss that tells the model how wrong its guesses were."""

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
