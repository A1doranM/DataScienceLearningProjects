"""The Transformer language model (handout section 3), built one module at a time.

Every module keeps its weights in nn.Parameter, so model.parameters() finds them and the optimizer (section 4)
can train them.
"""

import math

import torch
from torch import nn


class Linear(nn.Module):
    """y = x Wᵀ: a learned matrix multiply without a bias (handout section 3.3.2, problem `linear`).

    W is stored as (out_features, in_features), the way PyTorch's own nn.Linear stores it.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()  # nn.Module's own setup; without it, assigning an nn.Parameter below fails
        std = math.sqrt(2 / (in_features + out_features))  # the handout's σ: σ² = 2 / (d_in + d_out)
        weight = torch.empty(out_features, in_features, device=device, dtype=dtype)  # one row per output
        weight = nn.init.trunc_normal_(weight, mean=0.0, std=std, a=-3 * std, b=3 * std)  # fills it in place
        self.weight = nn.Parameter(weight)  # registered: parameters() and state_dict() now include "weight"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x of shape (..., in_features) -> shape (..., out_features)."""
        return x @ self.weight.T  # each output = one row of W times x


class Embedding(nn.Module):
    """One learned vector per token ID: a lookup table (handout section 3.3, problem `embedding`).

    The table has shape (num_embeddings, embedding_dim): row i is the vector of token ID i.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        weight = torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)  # one row per token ID
        weight = nn.init.trunc_normal_(weight, mean=0.0, std=1, a=-3, b=3)  # the handout's fixed start values
        self.weight = nn.Parameter(weight)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids of shape (...) -> vectors of shape (..., embedding_dim)."""
        return self.weight[token_ids]  # pick row ID for every ID: (4,) -> (4, 512), (4, 12) -> (4, 12, 64)


# STEP IN PROGRESS (§3 RMSNorm): blanks ④ and ⑤ below.
class RMSNorm(nn.Module):
    """Rescale every vector to RMS 1, then multiply by learned gains (handout section 3.4.1, problem `rmsnorm`).

    RMS(a) = sqrt(mean of a_i² + eps), and output_i = a_i / RMS(a) * g_i.
    The gains g live in self.weight, one per position, and start at 1.
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.eps = eps  # kept for forward: it stops a division by 0 when a vector is all zeros
        weight = torch.ones(d_model, device=device, dtype=dtype)  # the handout: every gain starts at 1
        self.weight = nn.Parameter(weight)  # the gains, registered under the name "weight"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x of shape (..., d_model) -> the same shape: each vector divided by its own RMS, times the gains."""
        in_dtype = x.dtype  # given by the handout: remember the input's type
        x = x.to(torch.float32)  # given by the handout: the squares of float16 numbers can overflow
        squares = x**2  # every number squared: shape (..., d_model)
        mean_squares = squares.mean(dim=-1, keepdim=True)  # one mean per vector: shape (..., 1)
        rms = ________  # ④ uses: mean_squares, self.eps
        result = ________  # ⑤ uses: x, rms, self.weight
        return result.to(in_dtype)  # given by the handout: back to the input's type
