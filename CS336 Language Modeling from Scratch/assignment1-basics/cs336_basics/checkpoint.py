"""Checkpointing (handout section 5.2): save a training run to one file, and later resume it exactly."""

import os
from typing import IO, BinaryIO

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    """Write everything needed to resume training into `out` (a path or an open binary file).

    Handout section 5.2, problem `checkpointing`: the model's weights, the optimizer's per-parameter memory
    (AdamW's t, m and v) and the step reached, which the learning-rate schedule needs.
    """
    checkpoint = {
        "model": model.state_dict(),  # every weight, by name
        "optimizer": optimizer.state_dict(),  # AdamW's t, m and v for every parameter, plus its settings
        "iteration": iteration,  # the step to resume from: the learning-rate schedule needs it
    }
    torch.save(checkpoint, out)  # one file: tensors and plain Python values together


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """Read a checkpoint written by save_checkpoint back into `model` and `optimizer`; return the saved step."""
    checkpoint = torch.load(src)  # the same dictionary save_checkpoint wrote
    model.load_state_dict(checkpoint["model"])  # copies the saved weights into the existing model
    optimizer.load_state_dict(checkpoint["optimizer"])  # restores t, m, v and the settings
    return checkpoint["iteration"]  # the step the run had reached
