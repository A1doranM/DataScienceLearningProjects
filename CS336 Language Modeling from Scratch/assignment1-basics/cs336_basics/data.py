"""Data loading (handout section 5.1): random training windows cut from one long array of token IDs."""

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows of token IDs (inputs) and the same windows one token later (targets): the next ID everywhere.

    Handout section 5.1, problem `data_loading`. `dataset` can be an np.memmap of the whole training file: slicing
    it reads only the windows from disk. Both tensors are int64 (what Embedding needs), shape
    (batch_size, context_length), on `device`.
    """
    starts = np.random.randint(0, len(dataset) - context_length, size=batch_size)  # high is excluded: last start fits y
    x = np.stack([dataset[s : s + context_length] for s in starts])  # (batch_size, context_length)
    y = np.stack([dataset[s + 1 : s + 1 + context_length] for s in starts])  # x shifted one token right
    inputs = torch.tensor(x, dtype=torch.long, device=device)  # int64: Embedding can index with it
    targets = torch.tensor(y, dtype=torch.long, device=device)  # int64: cross_entropy's gather needs it
    return inputs, targets
