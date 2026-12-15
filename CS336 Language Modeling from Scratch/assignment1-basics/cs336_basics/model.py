"""The Transformer language model (handout section 3), built one module at a time.

Every module keeps its weights in nn.Parameter, so model.parameters() finds them and the optimizer (section 4)
can train them.
"""

import math
from typing import Literal

import torch
from einops import rearrange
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
        rms = torch.sqrt(mean_squares + self.eps)  # the Root, with eps so a zero vector never divides by 0
        result = x / rms * self.weight  # each vector to RMS 1, then each position times its gain
        return result.to(in_dtype)  # given by the handout: back to the input's type


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU(x) = x · sigmoid(x), applied to every number on its own (handout section 3.4.2, equation 5)."""
    return x * torch.sigmoid(x)  # each number times its own 0-to-1 confidence


class SwiGLU(nn.Module):
    """The feed-forward network of every block: W2(SiLU(W1 x) ⊙ W3 x).

    Handout section 3.4.2, problem `positionwise_feedforward`. W1 and W3 widen each vector from d_model to d_ff
    numbers, the gate keeps or silences each one, and W2 brings the vector back to d_model.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)  # d_model -> d_ff; goes through SiLU
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)  # d_ff -> d_model: brings the vector back
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)  # d_model -> d_ff; gets multiplied by the gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x of shape (..., d_model) -> the same shape."""
        w1_out = self.w1(x)  # shape (..., d_ff)
        gate = silu(w1_out)  # the dimmers: strong yes passes, no is nearly shut
        w3_out = self.w3(x)  # shape (..., d_ff)
        hidden = gate * w3_out  # number by number: each fact's value, let through by its gate
        return self.w2(hidden)  # run the w2 module: shape (..., d_ff) -> (..., d_model)


class FFNSiLU(nn.Module):
    """The feed-forward network without a gate: W2 SiLU(W1 x) (handout section 7.3, equation 29).

    Problem `swiglu_ablation`: SwiGLU without its gated branch W3. It has two weight matrices instead of three, so it
    is meant for d_ff = 4 * d_model (2048 for d_model 512), which roughly matches SwiGLU's parameter count.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)  # d_model -> d_ff; goes through SiLU
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)  # d_ff -> d_model: brings the vector back

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x of shape (..., d_model) -> the same shape."""
        w1_out = self.w1(x)  # shape (..., d_ff)
        hidden = silu(w1_out)  # every number through SiLU on its own; nothing multiplies it by a gate
        return self.w2(hidden)  # shape (..., d_ff) -> (..., d_model)


class RotaryPositionalEmbedding(nn.Module):
    """Turn each pair of numbers in a query or key by an angle that grows with the token's position.

    Handout section 3.4.3, problem `rope`. Pair k holds numbers 2k and 2k+1 and turns at its own speed,
    1 / theta ** (2k / d_k) radians per position: pair 0 the fastest, the last pair the slowest. The angles are
    fixed, not learned, so cos and sin are computed once here and kept as buffers.
    """

    cos: torch.Tensor  # made by register_buffer in __init__; this line tells the type checker it is a Tensor
    sin: torch.Tensor

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        super().__init__()
        pair_starts = torch.arange(0, d_k, 2, device=device)  # 0, 2, 4, ..., d_k - 2: the handout's 2k - 2
        exponents = pair_starts / d_k  # 0 for the first pair, just under 1 for the last
        speeds = 1 / (theta**exponents)  # radians per position, one per pair: 1.0 for pair 0, then slower and slower
        positions = torch.arange(max_seq_len, device=device)  # 0, 1, ..., max_seq_len - 1
        angles = torch.outer(positions, speeds)  # every position times every speed: (max_seq_len, d_k / 2)
        self.register_buffer("cos", torch.cos(angles), persistent=False)  # moves with .to(device), never trained
        self.register_buffer("sin", torch.sin(angles), persistent=False)  # persistent=False: not in state_dict

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """x of shape (..., seq_len, d_k), token_positions of shape (..., seq_len) -> the same shape as x."""
        cos = self.cos[token_positions]  # the cos table's rows for these positions: (..., seq_len, d_k / 2)
        sin = self.sin[token_positions]  # the same rows of the sin table
        x_even = x[..., 0::2]  # the 1st number of every pair: numbers 0, 2, 4, ...
        x_odd = x[..., 1::2]  # the 2nd number of every pair: numbers 1, 3, 5, ...
        rot_even = x_even * cos - x_odd * sin  # a' = a*cos - b*sin for every pair at once
        rot_odd = x_even * sin + x_odd * cos  # b' = a*sin + b*cos for every pair at once
        pairs = torch.stack((rot_even, rot_odd), dim=-1)  # (..., seq_len, d_k / 2, 2): each pair side by side
        return pairs.flatten(-2)  # (..., seq_len, d_k): every pair back in its place


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Turn the scores along dimension `dim` into weights that are positive and add up to 1.

    Handout section 3.4.4, problem `softmax`: softmax(v)_i = exp(v_i) / sum_j exp(v_j). The largest score is
    subtracted first: the answer stays the same, and exp never sees a number big enough to overflow.
    """
    largest = x.amax(dim=dim, keepdim=True)  # m = max_j v_j along dim; size 1 kept, so it lines up with its row
    shifted = x - largest  # s_j = v_j - m: the largest becomes 0, all others negative
    exps = torch.exp(shifted)  # e_j = exp(s_j): each between 0 and 1, the largest gives exactly 1
    total = exps.sum(dim=dim, keepdim=True)  # Z = sum_j e_j along dim, size 1 kept
    return exps / total  # p_j = e_j / Z: each one's share of the total, so they add up to 1


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Give every query a weighted mix of the values: softmax(q @ k^T / sqrt(d_k)) @ v.

    Handout section 3.4.4, problem `scaled_dot_product_attention`. Shapes: q (..., n, d_k), k (..., m, d_k),
    v (..., m, d_v), mask (..., n, m) of bools, where True means "query i may look at key j". Returns (..., n, d_v).
    """
    d_k = q.shape[-1]  # the length of each query and key vector
    scores = q @ k.transpose(-2, -1)  # S = Q K^T: S[i, j] = q_i . k_j, shape (..., n, m)
    scaled = scores / math.sqrt(d_k)  # keeps the scores near size 1, so softmax does not turn one-hot
    if mask is not None:
        scaled = scaled.masked_fill(~mask, -math.inf)  # a forbidden key gets -inf, so exp gives weight 0
    weights = softmax(scaled, dim=-1)  # W: softmax along the keys, so each query's row adds up to 1
    return weights @ v  # out_i = sum_j W[i, j] * v_j, shape (..., n, d_v)


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention: each token gathers information from itself and the tokens before it.

    Handout section 3.4.5, problem `multihead_self_attention`: W_O Concat(head_1, ..., head_h), where
    head_i = Attention(Q_i, K_i, V_i) runs on slice i (d_k = d_model / num_heads numbers) of W_Q x, W_K x, W_V x.
    With theta and max_seq_len given, RoPE turns every head's queries and keys, never the values.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float | None = None,
        max_seq_len: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # numbers per head: 512 // 16 = 32
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # W_Q: every head's queries in one matmul
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # W_K
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # W_V
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # W_O: mixes the joined heads
        self.rope: RotaryPositionalEmbedding | None = None  # no RoPE unless theta and max_seq_len are given
        if theta is not None and max_seq_len is not None:
            self.rope = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device=device)  # per head (d_k)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        """x of shape (..., seq_len, d_model) -> the same shape; token_positions of shape (..., seq_len)."""
        seq_len = x.shape[-2]
        # split (..., seq, d_model) into (..., heads, seq, d_k): head h gets numbers h*d_k .. (h+1)*d_k - 1
        q = rearrange(self.q_proj(x), "... seq (heads d_k) -> ... heads seq d_k", heads=self.num_heads)
        k = rearrange(self.k_proj(x), "... seq (heads d_k) -> ... heads seq d_k", heads=self.num_heads)
        v = rearrange(self.v_proj(x), "... seq (heads d_k) -> ... heads seq d_k", heads=self.num_heads)
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)  # 0, 1, ..., seq_len - 1
            positions = token_positions.unsqueeze(-2)  # (..., 1, seq): the same turn for every head
            q = self.rope(q, positions)  # queries and keys are turned, values never
            k = self.rope(k, positions)
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))  # True where j <= i
        out = scaled_dot_product_attention(q, k, v, mask)  # every head at once: (..., heads, seq, d_k)
        out = rearrange(out, "... heads seq d_k -> ... seq (heads d_k)")  # Concat: (..., seq, heads*d_k)
        return self.output_proj(out)  # W_O mixes the joined heads: (..., seq, d_model)


class TransformerBlock(nn.Module):
    """One layer of the model: talk (attention), then think (SwiGLU), each result added onto the notes.

    Handout section 3.5, problem `transformer_block` (the pre-norm block of Figure 2):
    y = x + MultiHeadSelfAttention(RMSNorm(x)), then z = y + SwiGLU(RMSNorm(y)).
    The section 7.3 ablations change it; the defaults keep the block above:
    - norm_type "post" (problem `pre_norm_ablation`, equations 27-28): y = RMSNorm(x + MultiHeadSelfAttention(x)),
      then z = RMSNorm(y + FFN(y)). norm_type "none" (problem `layer_norm_ablation`): no RMSNorm at all.
    - theta None (problem `no_pos_emb`, NoPE): no RoPE, so attention gets no position information.
    - ffn_type "silu" (problem `swiglu_ablation`): FFNSiLU instead of SwiGLU.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float | None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: Literal["pre", "post", "none"] = "pre",
        ffn_type: Literal["swiglu", "silu"] = "swiglu",
    ):
        super().__init__()
        self.norm_type = norm_type  # forward reads it: "post" adds first, then levels the sum
        norm_class = nn.Identity if norm_type == "none" else RMSNorm  # nn.Identity ignores its arguments, returns x
        self.ln1 = norm_class(d_model, device=device, dtype=dtype)  # levels the notes before talking
        self.attn = MultiHeadSelfAttention(  # talk: every word gathers from itself and the words before it
            d_model, num_heads, theta=theta, max_seq_len=max_seq_len, device=device, dtype=dtype
        )
        self.ln2 = norm_class(d_model, device=device, dtype=dtype)  # levels the notes before thinking
        ffn_class = FFNSiLU if ffn_type == "silu" else SwiGLU  # which feed-forward network to build
        self.ffn = ffn_class(d_model, d_ff, device=device, dtype=dtype)  # think: each word on its own

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        """x of shape (..., seq_len, d_model) -> the same shape."""
        if self.norm_type == "post":  # equations 27-28: add first, then level the sum
            attn_out = self.attn(x, token_positions)  # talk, straight from the notes as they are
            y = self.ln1(x + attn_out)  # equation 27: level the notes plus what was heard
            ffn_out = self.ffn(y)  # think: each word on its own
            return self.ln2(y + ffn_out)  # equation 28: level again, so the block's output is levelled
        # pre-norm (Figure 2); with norm_type "none", ln1 and ln2 are nn.Identity and level nothing
        normed1 = self.ln1(x)  # level the notes with the leveller built in __init__
        attn_out = self.attn(normed1, token_positions)  # talk: what the earlier words tell each word
        y = x + attn_out  # add what was heard to the ORIGINAL notes
        normed2 = self.ln2(y)  # level again, now the notes that include what was heard
        ffn_out = self.ffn(normed2)  # think: each word on its own
        return y + ffn_out  # add what was thought


class TransformerLM(nn.Module):
    """The whole language model: word IDs in, one score per vocabulary word out, at every position.

    Handout section 3.5, problem `transformer_lm` (Figure 1): token embeddings -> num_layers Transformer blocks
    -> final RMSNorm -> LM head (a Linear to vocab_size). The output is logits: raw scores, no softmax.
    The section 7.3 ablation switches go to every block (see TransformerBlock): rope_theta None gives NoPE,
    norm_type "post" or "none" (which also decides the final RMSNorm), ffn_type "silu".
    The defaults build the model above.
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float | None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: Literal["pre", "post", "none"] = "pre",
        ffn_type: Literal["swiglu", "silu"] = "swiglu",
    ):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)  # ID -> d_model numbers
        blocks = [
            TransformerBlock(
                d_model,
                num_heads,
                d_ff,
                context_length,
                rope_theta,
                device=device,
                dtype=dtype,
                norm_type=norm_type,
                ffn_type=ffn_type,
            )
            for _ in range(num_layers)
        ]  # num_layers separate blocks, each with its own weights
        self.layers = nn.ModuleList(blocks)  # registered: parameters(), state_dict() and .to() see every block
        # The final RMSNorm is there for pre-norm (handout section 3.1): pre-norm blocks add onto notes that nothing
        # levels. A post-norm block already ends with RMSNorm (equation 28), so post-norm gets no extra one here.
        final_norm_class = RMSNorm if norm_type == "pre" else nn.Identity  # "none": no RMSNorm anywhere
        self.ln_final = final_norm_class(d_model, device=device, dtype=dtype)  # one last levelling after the blocks
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)  # notes -> a score per word

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids of shape (..., seq_len) -> logits of shape (..., seq_len, vocab_size)."""
        x = self.token_embeddings(token_ids)  # (..., seq) -> (..., seq, d_model)
        for block in self.layers:
            x = block(x)  # one round of talk + think; the next block reads its output
        x = self.ln_final(x)  # level the notes one last time
        return self.lm_head(x)  # logits (..., seq, vocab_size): raw scores, no softmax
