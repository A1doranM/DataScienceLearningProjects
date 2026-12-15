# CS336 Assignment 1: write-up

Answers to the handout's written deliverables, in the handout's order.

## Problem (unicode1): Understanding Unicode

Checked on 2026-12-15 with Python 3.12.16 (the project's `uv` environment in WSL2); every output quoted in this section
and the next comes from that run.

**(a)** `chr(0)` returns `'\x00'`, the null character U+0000 (code point 0), an invisible control character (Unicode
category `Cc`).

**(b)** Its `__repr__()` is the escape sequence `'\x00'` (six visible characters, quotes included), while printing it
writes the character itself, the single byte `0x00`, which terminals normally display as nothing.

**(c)** It stays in the string as a real character that you cannot see: `"this is a test" + chr(0) + "string"` (call
it `s`) is 21 characters long and its repr is `'this is a test\x00string'`, but `print` writes the null byte itself
(`cat -v` shows the output as `this is a test^@string`), so a terminal typically shows `this is a teststring`, even
though `"teststring" in s` is `False`.

## Problem (unicode2): Unicode Encodings

**(a)** UTF-8 is the most compact encoding for our mostly-English data, since an ASCII character takes 1 byte instead of
2 (UTF-16) or 4 (UTF-32): the first 1,000,000 characters of `owt_valid.txt` (99.6% ASCII) take 1,007,739 bytes in UTF-8
but 2,000,004 in UTF-16 and 4,000,000 in UTF-32 (little-endian, no byte-order mark), where 49.8% and 74.9% of the bytes
are zeros that carry no information (`"hi!"` is `[104, 105, 33]` in UTF-8 but `[104, 0, 105, 0, 33, 0]` in UTF-16), so
every sequence would start about 2 or 4 times longer and BPE would spend merges just re-attaching zero bytes to
characters. UTF-8 also has a single byte order and needs no byte-order mark (Python's `"utf-16"` and `"utf-32"` codecs
prepend 2 and 4 BOM bytes), and it is the encoding the web and our data files already use; UTF-16 is shorter only for
scripts such as Japanese (`"こんにちは"` is 15 bytes in UTF-8 and 10 in UTF-16), which are rare in our corpora.

**(b)** Example: `"é".encode("utf-8")`, i.e. `b'\xc3\xa9'`, for which the function raises
`UnicodeDecodeError: 'utf-8' codec can't decode byte 0xc3 in position 0: unexpected end of data` instead of returning
`'é'`. It is wrong because it decodes each byte on its own, while UTF-8 writes every non-ASCII character as 2 to 4 bytes
that only mean something together (`é` is `11000011 10101001`), so any input with a non-ASCII character breaks it and
only pure ASCII, like the `"hello"` example, works.

**(c)** Example: `b'\x80\x80'`, for which `b'\x80\x80'.decode("utf-8")` raises
`UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 0: invalid start byte`. `0x80` is `10000000`, a
continuation byte, which is valid only after a lead byte (`110xxxxx`, `1110xxxx` or `11110xxx`) that announces it, so a
sequence that starts with a continuation byte cannot begin any character.

## Problem (train_bpe_tinystories): BPE Training on TinyStories

Measured on 2026-11-19 in WSL2 (16 logical CPUs, 16.6 GB RAM) with
`uv run python -m cs336_basics.train_bpe_tinystories`. The vocabulary and merges were saved to
`~/cs336/out/tinystories_vocab.json` and `~/cs336/out/tinystories_merges.txt`.

**(a)** Training on the 2.2 GB TinyStories training set with a 10,000-token vocabulary took 84.6 s and at most 2.76 GB
of memory across all processes. The longest token is `' accomplishment'` (15 bytes, with its leading space), tied with
`' disappointment'` and `' responsibility'`. It makes sense: it's a real English word that appears 1,516 times in the
data, typical of the lessons many TinyStories end with ("a sense of accomplishment"), and BPE built it from pieces it
had already learned.

**(b)** Pre-tokenization takes the most time: 67% (55.5 s of 83.1 s, in a separate profiled run of the same code),
even with 16 processes, because the regex has to run over all 2.2 GB of text. The merge loop takes the other 33%
(27.6 s), and about 95% of that goes to `max()`, which scans all ~38,000 pairs every round to find the most frequent
one.

## Problem (train_bpe_expts_owt): BPE Training on OpenWebText

Measured on 2026-11-27 in WSL2 (16 logical CPUs, 16.6 GB RAM) with `uv run python -m cs336_basics.train_bpe_owt` (log
`~/cs336/out/owt_train.log`). Training on the 11.9 GB OpenWebText training set with a 32,000-token vocabulary (31,743
merges) took 5,963.5 s (1 h 39 min) and at most 10.56 GB of memory across all processes, within the handout's budget of
12 hours and 100 GB. The vocabulary and merges were saved to `~/cs336/out/owt_vocab.json` and
`~/cs336/out/owt_merges.txt`; the token and text counts below were computed from those files and the training text on
2026-12-15.

**(a)** The longest tokens are two 64-byte ties, `'ÃÂ'` repeated 16 times (`b'\xc3\x83\xc3\x82' * 16`, ID 25,822) and a
run of 64 dashes (ID 25,836), each learned by merging two copies of its 32-byte half. Both make sense as frequent
strings of scraped web pages (the training text holds 4,679 and 7,330 non-overlapping copies of them): 64 dashes is a
common separator line, and the `'ÃÂ'` run is mojibake that doubles each time UTF-8 text is wrongly decoded as Latin-1
and saved again (it shows up, for example, in user reviews where the apostrophe of "can’t" became a long `ÃÂ` run; six
such passes over `"can’t"` give a 16-pair run once the invisible control characters they add are removed at the end),
so that token is junk the tokenizer learned only because the corpus was not cleaned of such encoding errors.

**(b)** The TinyStories vocabulary is almost all simple English (99.3% of its 9,743 learned tokens are ASCII letters
with an optional leading space, its longest are 15-byte words such as `' accomplishment'`, and names like `' Lily'` and
`' Timmy'` exist only there), while the OpenWebText vocabulary shares 7,062 of those tokens (72.5%) and adds 24,681 more
for the much wider range of web text: news words and names (`' government'`, `' percent'`, `' Trump'`), numbers (572
tokens with digits against 6, e.g. `' 2016'`), URLs and code (`'http'`, `'://'`, `'();'`; 184 tokens with symbols such
as `{`, `=`, `<`, `/`, `#` or `%`, against 0) and non-ASCII characters (431 tokens against 20). Training it also cost
far more, 5,963.5 s and 10.56 GB against 84.6 s and 2.76 GB for TinyStories, because its text is 5.35 times larger, it
learns 3.26 times more merges, and it is far more varied (627,486 distinct pre-tokens in `owt_valid` alone against
59,933 in the whole TinyStories training set).

## Problem (tokenizer_experiments): Experiments with tokenizers

Measured on 2026-11-27 in WSL2 (16 logical CPUs, 16.6 GB RAM), with no other jobs running, by
`uv run python -m cs336_basics.tokenizer_experiments` (log `~/cs336/out/texp_main.log`); the OpenWebText training split
was encoded in a separate run of the same `encode_file` (log `~/cs336/out/owt_train_encode.log`). The samples are 10
documents drawn with seed 0 from each validation file. Rechecked on 2026-12-15: the four compression ratios came out the
same, every `.bin` file holds exactly 2 bytes per logged ID, and the throughput of (c), measured again while other work
kept the PC busy (54-75% total CPU on the Windows host), dropped to 3.71-4.83 MB/s (TinyStories, two runs) and 2.53 MB/s
(OpenWebText), so single-process speed depends strongly on load.

**(a)** On the sampled documents, the TinyStories tokenizer compresses TinyStories text to 4.14 bytes per token (7,610
bytes into 1,839 tokens) and the OpenWebText tokenizer compresses OpenWebText text to 4.51 bytes per token (39,691 bytes
into 8,794 tokens); over the whole encoded datasets the ratios are 4.12 and 4.37.

**(b)** The TinyStories tokenizer needs 39% more tokens for the OpenWebText sample (12,236 instead of 8,794, i.e. 3.24
instead of 4.51 bytes per token), while the OpenWebText tokenizer needs only 3.5% more on TinyStories text (4.00 instead
of 4.14), because the small TinyStories vocabulary covers simple story words but not the numbers, names and specialised
words of web text, which it breaks into short pieces. For example, the sampled sentence
`"I'd Like to Buy the World a Coke" had its origins on January 18, 1971, in a London fog.` takes 39 TinyStories tokens
instead of 25, with `' January 18, 1971'` cut into `[' Jan', 'u', 'ary', ' 1', '8', ',', ' 1', '9', '7', '1']` instead
of `[' January', ' 18', ',', ' 1971']`.

**(c)** In one process our tokenizer encodes 6.74 MB/s with the TinyStories vocabulary and 3.77 MB/s with the
OpenWebText one (measured on 20 M characters of each validation file, starting from an empty pre-token cache), so the
825 GB Pile would take 1.4 days with the first and 2.5 days with the second. Split over 16 processes, as when we encoded
the 11.9 GB OpenWebText training set at 42.4 MB/s, it would take about 5.4 hours.

**(d)** Token IDs run from 0 to the vocabulary size minus 1, and the largest ID in the encoded files is exactly 9,999
for TinyStories and 31,999 for OpenWebText (checked by reading all four `.bin` files), which fits uint16's range of 0 to
65,535, while uint8 (at most 255) is too small. At 2 bytes per token, uint16 also halves the storage of int32
(`owt_train.bin` is 5,454,240,904 bytes instead of 10,908,481,808; all four files 6.7 GB instead of 13.4 GB), which
matters because training reads these files through `np.memmap`, and `get_batch` converts only each small batch to int64
for the model.

The four encoded files, written by `encode_file` with up to 16 processes (raw uint16 IDs with no header, read back with
`np.memmap(path, dtype=np.uint16, mode="r")`):

| File | Text (bytes) | Token IDs | Bytes per token | Time | File (bytes) |
|---|---:|---:|---:|---:|---:|
| `tinystories_valid.bin` | 22,502,601 | 5,465,883 | 4.12 | 4 s | 10,931,766 |
| `tinystories_train.bin` | 2,227,753,162 | 541,229,347 | 4.12 | 67 s | 1,082,458,694 |
| `owt_valid.bin` | 289,998,753 | 66,401,098 | 4.37 | 21 s | 132,802,196 |
| `owt_train.bin` | 11,920,511,059 | 2,727,120,452 | 4.37 | 281 s | 5,454,240,904 |

## Problem (transformer_accounting): Transformer LM resource accounting

All counts below are exact, computed by a script from the architecture in `cs336_basics/model.py`: no biases, an untied
token embedding and LM head, one gain vector per RMSNorm (two per block plus a final one), Q, K, V and output
projections of d_model × d_model, a SwiGLU feed-forward network (W1 and W3 of d_ff × d_model, W2 of d_model × d_ff), and
RoPE, which has no parameters. FLOPs use the handout's rule that an (m × n) @ (n × p) product costs 2mnp, count only
matrix multiplies, and cover one forward pass of a single sequence of context_length tokens (T). Cross-check: the repo's
`TransformerLM` built on PyTorch's `meta` device has exactly these parameter counts (22,696,448 for the handout's
TinyStories model), and `torch.utils.flop_counter.FlopCounterMode` counts exactly these FLOPs on its forward pass.

**(a)** The model has **1,640,452,800** trainable parameters: 80,411,200 each in the token embedding and the untied LM
head (50,257 × 1,600), 30,825,600 in each of the 48 blocks (Q, K, V and output projections: 4 × 2,560,000; W1, W2,
W3: 3 × 6,860,800; two RMSNorms: 2 × 1,600), and 1,600 in the final RMSNorm. In single precision (4 bytes each), just
loading them takes 6,561,811,200 bytes ≈ 6.56 GB (6.11 GiB); the RoPE cos/sin tables, which are not parameters, add
another 12.6 MB in our code because every block keeps its own copy.

**(b)** With T = 1,024, d_model = 1,600, d_ff = 4,288, 25 heads of d_k = 64 and a vocabulary of 50,257 (the right-hand
matrix of each projection is the weight transposed, as `Linear` computes x Wᵀ):

| Matrix multiply | Shapes | What it computes | FLOPs each | Count | Total FLOPs |
|---|---|---|---:|---:|---:|
| Q projection | (1,024 × 1,600) @ (1,600 × 1,600) | queries for all 25 heads, from the RMSNorm output | 5,242,880,000 | 48 | 251,658,240,000 |
| K projection | (1,024 × 1,600) @ (1,600 × 1,600) | keys for all 25 heads | 5,242,880,000 | 48 | 251,658,240,000 |
| V projection | (1,024 × 1,600) @ (1,600 × 1,600) | values for all 25 heads | 5,242,880,000 | 48 | 251,658,240,000 |
| Attention scores QKᵀ | 25 heads × (1,024 × 64) @ (64 × 1,024) | every query dotted with every key | 3,355,443,200 | 48 | 161,061,273,600 |
| Weighted sum AV | 25 heads × (1,024 × 1,024) @ (1,024 × 64) | softmax weights times the values | 3,355,443,200 | 48 | 161,061,273,600 |
| Output projection | (1,024 × 1,600) @ (1,600 × 1,600) | mixes the concatenated heads | 5,242,880,000 | 48 | 251,658,240,000 |
| FFN W1 | (1,024 × 1,600) @ (1,600 × 4,288) | widens to d_ff; goes through SiLU to form the gate | 14,050,918,400 | 48 | 674,444,083,200 |
| FFN W3 | (1,024 × 1,600) @ (1,600 × 4,288) | widens to d_ff; multiplied by the gate | 14,050,918,400 | 48 | 674,444,083,200 |
| FFN W2 | (1,024 × 4,288) @ (4,288 × 1,600) | brings the gated vector back to d_model | 14,050,918,400 | 48 | 674,444,083,200 |
| LM head | (1,024 × 1,600) @ (1,600 × 50,257) | logits from the final RMSNorm output | 164,682,137,600 | 1 | 164,682,137,600 |
| **Total** | | | | | **3,516,769,894,400** |

One block costs 69,835,161,600 FLOPs (3,352,087,756,800 for all 48), so one forward pass needs **3,516,769,894,400
FLOPs ≈ 3.52 × 10¹²**, which is L(8Td² + 4T²d + 6T·d·d_ff) + 2T·d·V with L layers, d = d_model and V = vocabulary
size. The embedding lookup (row indexing), RMSNorm, RoPE, softmax, SiLU, the gate product and the residual additions
are not matrix multiplies and are not counted. Our attention computes the full 1,024 × 1,024 score matrix and masks it
afterwards, so the causal mask saves no FLOPs.

**(c)** The SwiGLU feed-forward networks need the most FLOPs, 57.5% of the total (2.02 × 10¹²), followed by the Q, K,
V and output projections at 28.6%, so the weight matrices inside the blocks account for 86.2%. The attention-score and
weighted-sum multiplies (9.2%) and the LM head (4.7%) are much smaller at this context length.

**(d)** The rule "the multiple of 64 nearest to 8/3 × d_model" gives d_ff = 2,048 for small (8/3 × 768 = 2,048
exactly), 2,752 for medium (8/3 × 1,024 ≈ 2,730.67) and 3,392 for large (8/3 × 1,280 ≈ 3,413.33); it also gives the
handout's 4,288 for XL and 1,344 for the TinyStories model. Vocabulary 50,257 and context 1,024 throughout, with XL from
(b) for comparison; the shares are rounded, and QKᵀ and AV are each half of their row:

| Component | GPT-2 small | GPT-2 medium | GPT-2 large | GPT-2 XL |
|---|---:|---:|---:|---:|
| Config: layers / d_model / heads / d_ff | 12 / 768 / 12 / 2,048 | 24 / 1,024 / 16 / 2,752 | 36 / 1,280 / 20 / 3,392 | 48 / 1,600 / 25 / 4,288 |
| Attention projections (Q, K, V, O) | 19.9% | 24.8% | 27.3% | 28.6% |
| Attention QKᵀ + AV | 13.3% | 12.4% | 10.9% | 9.2% |
| FFN (W1, W2, W3) | 39.8% | 50.1% | 54.3% | 57.5% |
| LM head | 27.1% | 12.7% | 7.4% | 4.7% |
| Total forward FLOPs | 291,648,307,200 | 830,172,299,264 | 1,768,530,903,040 | 3,516,769,894,400 |
| Trainable parameters | 162,148,608 | 406,539,264 | 833,591,040 | 1,640,452,800 |

As the model grows, the parts whose cost per layer grows with d_model² take a larger share (FFN 39.8% → 57.5%, Q/K/V/O
projections 19.9% → 28.6%), while the parts that grow only linearly with d_model shrink: the LM head, which runs only
once, falls from 27.1% to 4.7%, and QKᵀ + AV falls from 13.3% to 9.2% at the fixed 1,024-token context.

**(e)** With a 16,384-token context, one forward pass of GPT-2 XL costs 133,577,729,638,400 FLOPs ≈ 1.34 × 10¹⁴,
38.0× the 3.52 × 10¹² at 1,024 tokens although there are only 16× more tokens: every multiply by a weight matrix grows
16×, but QKᵀ and AV grow 256× (T²). QKᵀ + AV goes from 9.2% to 61.7% of the total and becomes the largest part, while
the FFN falls from 57.5% to 24.2%, the Q/K/V/O projections from 28.6% to 12.1%, and the LM head from 4.7% to 2.0%.

## Problem (learning_rate_tuning): Tuning the learning rate

Measured on 2026-12-15 in WSL2 (CPU) with the handout's SGD class and toy loop (section 4.2.1) copied into a script,
seed 0, so all four runs start from the same weights. The losses quoted are the ones the loop prints at iterations
1 to 10 (before each update).

With lr = 1 (the handout's value) the loss decays slowly (26.27 to 21.74 in 10 iterations) and with lr = 1e1 faster
(to 3.53), while lr = 1e2 decays fastest: after a first step that only flips the sign of every weight, the loss
reaches zero up to float32 rounding by iteration 5 (1.1e-16; in exact arithmetic the fourth step multiplies every
weight by exactly 0) and stays there (2.35e-23 at iteration 10). With lr = 1e3 the loss diverges, growing every
iteration from 26.27 to 2.44e18.

## Problem (adamw_accounting): Resource accounting for training with AdamW

Computed on 2026-12-15 with a script: sympy for the algebra, exact fractions for the GPT-2 XL numbers, and checks
against the repo's own code (CPU and PyTorch's meta device only). Notation: B = batch_size, V = vocab_size,
T = context_length, L = num_layers, d = d_model, h = num_heads, and d_ff = (8/3)·d as the problem says. Every tensor is
float32, so each stored number takes 4 bytes.

**(a)** Peak memory is the sum of four parts, all counted as held at the same time:

- **Parameters:** P = 2Vd + L(12d² + 2d) + d numbers, so **4P bytes**. That is the token embedding (Vd); per block the
  attention matrices W_Q, W_K, W_V, W_O (4d²), the SwiGLU matrices W1, W2, W3 (3d·d_ff = 8d²) and two RMSNorm gain
  vectors (2d); the final RMSNorm (d); and the LM head (dV), which is not tied to the embedding. RoPE adds nothing:
  its cos/sin tables are fixed buffers, not parameters.
- **Gradients:** one per parameter, **4P bytes**.
- **Optimizer state:** AdamW keeps m and v for every parameter, 2P numbers, so **8P bytes** (its step count is one
  integer per parameter tensor, which is negligible).
- **Activations:** A = B·[L·((56/3)·T·d + 2·h·T²) + T·d + 2·T·V] numbers, so **4A bytes**, counted as in the table
  below.

**Total: 4P + 4P + 8P + 4A = 16P + 4A bytes** = 16·[2Vd + L(12d² + 2d) + d] + 4B·[L·((56/3)·Td + 2hT²) + Td + 2TV]
= B·(8LhT² + (224/3)LTd + 4Td + 8TV) + 192Ld² + 32Ld + 32Vd + 16d bytes. Taking this sum as the peak is the handout's
simplification: a real backward pass frees saved activations while it fills in the gradients, and temporary buffers
are not counted.

Counting convention for the activations: each component in the handout's list counts one tensor the size of its
output (for cross-entropy, whose output is a single number, the softmax over the vocabulary that it computes), and
nothing outside the list counts: not the token-embedding output, the RoPE-rotated queries and keys, the residual
sums, or RMSNorm's internal float32 copies.

| Component | Tensor counted | Numbers |
|---|---|---|
| RMSNorms (2 per block) | each norm's output, B×T×d | 2BTd |
| QKV projections | Q, K and V, each B×T×d | 3BTd |
| QKᵀ matrix multiply | the scores: a full T×T matrix per head and sequence (the causal mask does not shrink it) | BhT² |
| Softmax | the attention weights, same shape | BhT² |
| Weighted sum of values | all heads joined, B×T×d | BTd |
| Output projection | B×T×d | BTd |
| W1 and W3 | two B×T×d_ff outputs | 2BT·d_ff = (16/3)BTd |
| SiLU on the gate branch | B×T×d_ff | (8/3)BTd |
| Element-wise product | B×T×d_ff | (8/3)BTd |
| W2 | B×T×d | BTd |
| **One block** | | **(56/3)BTd + 2BhT²** |
| Final RMSNorm | B×T×d | BTd |
| Output embedding | the logits, B×T×V | BTV |
| Cross-entropy on logits | the softmax over the vocabulary, B×T×V (the B×T per-token losses are left out) | BTV |

Checks against the repo's code:

- Parameters: the repo's `TransformerLM`, built on the meta device, has exactly P parameters in two configurations
  where (8/3)·d is a whole number: d 48, d_ff 128 (V 100, L 2) with 65,136, and d 768, d_ff 2,048 (V 50,257, L 12)
  with 162,148,608. With any d_ff, the general form 2Vd + L(4d² + 3d·d_ff + 2d) + d also equals its count for the
  TinyStories model (22,696,448, d_ff 1,344) and for GPT-2 XL (1,640,452,800, d_ff 4,288).
- Activations: in a small model (d 48, d_ff 128, h 4, L 2, V 100, B 2, T 16), the tensors in the table, captured with
  forward hooks on the modules and wrappers around the repo's attention, `softmax` and `silu` functions (which are not
  modules), plus one B×T×V tensor for cross-entropy, add up to 73,472 numbers, equal to A item by item.
- The repo's `cross_entropy` actually keeps two new B×T×V tensors for its backward pass (the shifted logits and their
  exponentials, seen with saved-tensor hooks), so in this implementation its row is really 2BTV. The answer keeps the
  handout's one tensor per component.

**(b)** For GPT-2 XL, V = 50,257, T = 1,024, L = 48, d = 1,600 and h = 25. I keep the exact
d_ff = (8/3)·1,600 = 12,800/3 ≈ 4,266.67, as (a) assumes, rather than the rounded 4,288 of transformer_accounting.

- P = 1,635,537,600, so parameters and gradients take 6.54 GB each and the AdamW state 13.08 GB:
  b = 16P = 26,168,601,600 bytes ≈ 26.17 GB.
- One sequence stores A/B = 4,089,153,536 activation numbers (61.5% of them are attention scores and weights), so
  a = 16,356,614,144 bytes ≈ 16.36 GB.

**Memory ≈ 16,356,614,144 · batch_size + 26,168,601,600 bytes ≈ 16.36 · batch_size + 26.17 GB.**

The maximum batch size is **3**. With 80 GB = 80·10⁹ bytes, (80·10⁹ − b)/a = 3.29: batch 3 uses 75.24 GB and batch 4
would need 91.60 GB. With 80 GiB = 85.90·10⁹ bytes the ratio is 3.65, so the answer is still 3. With d_ff = 4,288
instead, a = 16,373,391,360 and b = 26,247,244,800 bytes, and the maximum is again 3.

**(c)** One training step with AdamW takes **3·B·F + 14·P FLOPs**, where F = L·(24Td² + 4T²d) + 2TdV is the forward
pass of one sequence and P = 2Vd + L(12d² + 2d) + d is the parameter count from (a). Expanded, that is
B·(72LTd² + 12LT²d + 6TVd) + 14·[2Vd + L(12d² + 2d) + d].

- F counts the matrix multiplies at 2mnp FLOPs each, as in transformer_accounting. Per block: the Q, K and V
  projections take 6Td², QKᵀ 2T²d (h heads × 2·T·d_k·T, and h·d_k = d, so num_heads drops out), the weighted sum of
  values 2T²d, the output projection 2Td², W1 and W3 4Td·d_ff, and W2 2Td·d_ff. With d_ff = (8/3)d that is
  24Td² + 4T²d per block, plus 2TdV for the LM head. Element-wise work (RMSNorm, RoPE, softmax, SiLU, the residual
  adds, cross-entropy) is left out, as in transformer_accounting.
- The backward pass costs 2F per sequence, because every matrix multiply needs two of the same size, one for the
  gradient of each operand. PyTorch's `FlopCounterMode` on the repo's model confirms forward plus backward = exactly
  3·B·F, both for the small model of (a) (12,128,256 FLOPs) and for one GPT-2 XL sequence on the meta device with
  d_ff 4,288 (10,550,309,683,200 = 3 × 3,516,769,894,400).
- The optimizer adds 14 FLOPs per parameter, counted in the repo's `AdamW.step` (`cs336_basics/optimizer.py`), with a
  square root or a division counted as 1 FLOP. The weight decay `p -= lr * weight_decay * p` takes 2 (multiply,
  subtract), the m update 3 (two multiplies, an add), the v update 4 (square, two multiplies, an add), and
  `p -= lr_t * m / (torch.sqrt(v) + eps)` 5 (multiply, square root, add, divide, subtract). `lr_t` and products like
  `lr * weight_decay` are Python floats, computed once per tensor, not per number. A log of the aten ops of one step on
  a 1,000-number parameter shows exactly these 14 element-wise ops, 14,000 FLOPs.

For GPT-2 XL at batch 1,024 a step takes 1.077·10¹⁶ FLOPs, of which the optimizer's 14P = 2.29·10¹⁰ is a share of
only 2.1·10⁻⁶.

**(d)** About **4,836 hours** (201.5 days). With d_ff = (8/3)·1,600 as in (a)-(c), the forward pass of one
1,024-token sequence is F = 3,506,703,564,800 FLOPs. A step on 1,024 sequences, with the backward pass at twice the
forward, is 3 × 1,024 × F = 1.0773·10¹⁶ FLOPs, plus 2.29·10¹⁰ for the optimizer, so 400,000 steps take
4.309·10²¹ FLOPs. At 50% MFU the H100 sustains 0.5 × 495·10¹² = 2.475·10¹⁴ FLOP/s, so training takes
4.309·10²¹ / 2.475·10¹⁴ = 17,410,289 s ≈ 4,836 hours, of which the optimizer accounts for 37 seconds. With
transformer_accounting's d_ff = 4,288 (F = 3,516,769,894,400) it is 4,850 hours (202.1 days). The 6·N·D shortcut would
give about 4,620 hours: it leaves out attention's T² matrix multiplies, and it counts the embedding lookup as if it
were a matrix multiply.

## Problem (experiment_log): Experiment logging

**Logging infrastructure.** The logging is part of the training script, `cs336_basics/train.py`. Every `--log_every`
steps (default 10, and always at step 1) it appends one JSON row to `<out_dir>/log.jsonl`: the step, the wall-clock
seconds since the training loop started, the learning rate, the training loss of that step's batch and the gradient L2
norm before clipping. The same values, plus the tokens per second so far, go to a console line. Every `--eval_every`
steps (default 250) and at the last step it adds a validation row (step, time, `valid_loss`): the mean loss over
`--eval_batches` (default 20) validation batches that are drawn once at start-up with a fixed seed, so every
measurement scores the same 20 x 32 x 256 tokens, computed under `torch.no_grad()`. Each row is flushed to disk at
once, so a crash or a manual stop keeps the log; that is how the stopped run below kept its curves. Every
`--ckpt_every` steps (default 1,000) and at the end the script saves `checkpoint.pt` (weights, AdamW state and step);
`--resume` reloads it, continues the step count and appends to the same `log.jsonl`. One limitation: the time column
restarts at 0 in a resumed process, so a wall-clock plot of a resumed run has to shift each segment. The figure below
was drawn from `log.jsonl` with a short matplotlib script (not part of the repository).

**Learning curves.** The only long run is the low-resource TinyStories run in the log below. It was stopped on purpose
after step 1,570 of the planned 5,000, so its curves end early.

![Loss of the stopped low-resource TinyStories run against gradient steps (left) and wall-clock time (right)](figures/ts_5k_partial.png)

The training loss falls from 9.236 at step 1 to about 2.1 (2.096 on average over the last 10 logged steps, 1,480 to
1,570), and the validation loss stays right on it, so there is no sign of overfitting: by step 1,570 the run had trained
on 12,861,440 tokens (random windows), a number equal to 2.38% of the 541,229,347 training tokens. Each validation pass
took 1.4 to 2.1 s. The validation points (from `log.jsonl`):

| Step | Wall-clock time (s) | Validation loss |
|---:|---:|---:|
| 250 | 59.1 | 2.783 |
| 500 | 121.6 | 2.491 |
| 750 | 186.3 | 2.332 |
| 1,000 | 251.3 | 2.225 |
| 1,250 | 318.3 | 2.140 |
| 1,500 | 389.9 | 2.074 |

**Experiment log.** The main things tried in this assignment that trained or ran the model, in date order. The
training runs up to 2026-12-14 use the handout's TinyStories model (vocabulary 10,000, context 256, d_model 512,
4 layers, 16 heads, d_ff 1,344, RoPE theta 10,000; 22,696,448 parameters) with batch size 32 on an RTX 3080 Laptop
GPU; the 2026-12-15 rows ran on the CPU. Validation losses are means over fixed validation batches, the same windows at
every measurement of a run: 1 batch of 32 x 256 tokens in the 2026-12-09 AdamW run, 8 in the 2026-12-10 and 2026-12-11
runs, 20 in the 2026-12-14 runs.

| Date | What was tried | Setup | Measured outcome |
|---|---|---|---|
| 2026-12-09 | Training speed: fp32 with TF32 matmuls vs bf16 autocast | PyTorch's AdamW, timed training steps | TF32: 177 ms per step = 46,188 tokens/s, peak memory 4.9 GB; at that speed the 40.96M-token low-resource budget would take about 15 min and the full 327.68M tokens about 2.0 h. bf16 autocast was slower: 36,029 tokens/s (22% fewer). |
| 2026-12-09 | AdamW at a constant learning rate | A reference AdamW outside the repository (the repository's own was finished the next day), 400 steps, constant lr 1e-3, betas (0.9, 0.999), weight decay 0.01, no clipping | Validation 8.479 (step 1), 4.210 (25), 3.740 (50), 3.268 (100), 2.836 (200), 2.517 (400), in 100 s. The optimizer state holds 45,392,896 numbers (181.6 MB). Greedy text, cut at 25 new tokens: "Once upon a time, there was a little boy named Tim. Tim loved to play with his toy car. He would run and jump all day" |
| 2026-12-10 | Constant learning rate vs warm-up + cosine | This repo's AdamW, betas (0.9, 0.95), weight decay 0.1, same initial weights and same 400 batches, no clipping. Constant 3e-3 vs 40 warm-up steps + cosine from 3e-3 to 3e-4 ending at step 400 | Validation at steps 10 / 50 / 100 / 200 / 300 / 400: constant 5.426 / 4.079 / 3.587 / 3.145 / 2.929 / 2.802; warm-up + cosine 6.927 / 3.890 / 3.370 / 2.922 / 2.672 / 2.545. The schedule is behind during warm-up, ahead from step 50 on, and ends 0.257 lower, so every later run uses it. |
| 2026-12-10 | Gradient norm before clipping | Warm-up 40 + cosine 3e-3 to 3e-4 over 400 steps, clipping at 1.0, first 200 steps | Norm 1.22 at step 1 (0.999999 after clipping), 1.17 (step 2), 1.6 (5), 2.444 (10), largest 5.406 (20), then 0.508 (50), 0.385 (100), 0.404 (150), 0.345 (200). 22 of the 200 steps were above 1.0 and got clipped; median 0.434. |
| 2026-12-11 | Checkpoint save, load and resume variants | 100 steps (warm-up 20 + cosine from 3e-3 to 3e-4 ending at step 200, clipping 1.0), then saved, reloaded in different ways and continued to step 200 | Checkpoint 272.4 MB, saved in 0.34 s, loaded in 0.14 s. Validation at step 200: never stopped 3.031; resumed from the full checkpoint 3.031 (weights identical, difference 0.00e+00); weights only, with a fresh AdamW, 3.087; step count lost, so the schedule restarts and the last step uses lr 1.91e-3 instead of 3.00e-4, 3.011 (a different run). |
| 2026-12-11 | Whole-pipeline trace | 400 steps, warm-up 40 + cosine 3e-3 to 3e-4, betas (0.9, 0.95), weight decay 0.1, clipping 1.0 | Validation 9.244 to 2.522 in 103 s. Afterwards p(" upon" after "Once") = 0.854 and p(" time" after "Once upon a") = 0.999; greedy text "Once upon a time, there was a little girl named Lily..." |
| 2026-12-14 | Training-loop bug checks | A copy of the `train.py` loop with one bug put in at a time, 150 steps, warm-up 15 | Correct loop: training loss 9.236 (step 1), 4.101 (50), 3.467 (100), 3.355 (150), final gradient norm 0.33, about 35,000 tokens/s. Without `zero_grad`: 4.806 / 4.162 / 3.977 at steps 50 / 100 / 150, gradient norm 1.39 (gradients pile up). Without `optimizer.step()`: 9.246 / 9.247 / 9.249 (nothing is learned). |
| 2026-12-14 | Validation with and without `torch.no_grad()` | 20 validation batches | Peak GPU memory 4.92 GB without it and 1.70 GB with it (2.9x less), 1.50 s either way, so `estimate_loss` uses `no_grad`. |
| 2026-12-14 | Stop and resume with `train.py --resume` | 300 steps, warm-up 30, log every 50, evaluate every 100, checkpoint every 50; stopped with SIGINT (the signal Ctrl-C sends) after about 50 s, then the same command with `--resume` | Resumed from the step-100 checkpoint. Log rows 1, 50, 100, 100 (validation), 150, 200, 200 (validation), 250, 300, 300 (validation): no duplicates. Final validation 2.675 vs 2.673 without the stop: close but not identical, because a resumed run draws new training windows. |
| 2026-12-14 | Low-resource TinyStories run (`~/cs336/runs/ts_5k`) | `train.py` defaults: 5,000 steps planned (40,960,000 tokens), AdamW max lr 3e-3, min lr 3e-4, 200 warm-up steps, cosine ending at step 5,000, betas (0.9, 0.95), eps 1e-8, weight decay 0.1, clipping 1.0, plain fp32 | Stopped on purpose after step 1,570 (the last logged step, at 411 s), because a training run makes the PC unusable for anything else. Validation 2.783 (step 250), 2.491 (500), 2.332 (750), 2.225 (1,000), 2.140 (1,250), 2.074 (1,500, at 390 s). 31,327 to 36,119 tokens/s (the console's running average since the start, from step 50 on). Only the logged steps 1, 10, 20 and 30 had a gradient norm above 1.0 (largest 2.414, at step 20). The checkpoint saved after step 1,000 was used in Problem (generate), then deleted (272 MB); `log.jsonl` is kept. |
| 2026-12-15 | Text generation from the step-1,000 checkpoint | CPU, 4 threads; greedy, temperature 0.7 with top-p 0.9, and temperature 1.0 with top-p 1.0 | See Problem (generate): greedy decoding gave the most fluent story; all 11 samples ended with `<\|endoftext\|>` within 256 tokens. |
| 2026-12-15 | Ablation switches (`--norm none`, `--norm post`, `--no_rope`, `--ffn silu`), code checks only | CPU; a tiny model (vocabulary 50, context 16, d_model 32, 2 layers, 4 heads, d_ff 64, or 128 for SiLU); 100 steps of the repo's AdamW (lr 1e-2, betas (0.9, 0.95), no weight decay) on one fixed batch of 4 x 16 random IDs; then 20 steps of `train.py` with each flag | Loss after 100 steps on the fixed batch: default 4.1333 to 0.0005, no RMSNorm 5.6370 to 0.5785, post-norm 4.1123 to 0.0005, NoPE 4.1894 to 0.0006, SiLU 4.3194 to 0.0005; every `train.py` run finished. These are not the requested learning curves (see the ablation problems). |
| 2026-12-15 | The OpenWebText generation snippet of Problem (main_experiment) | CPU; a throwaway checkpoint of an untrained 32,000-token model, 8 new tokens per setting | The snippet loaded the checkpoint and the tokenizer and printed one sample per setting (noise from random weights); the checkpoint was then deleted. |

No TinyStories-size or OpenWebText training was done for the other problems of this section: the learning-rate sweep,
the batch-size runs, the ablation runs and the OpenWebText run were not run (see those problems); the ablation switches
were only checked on a tiny CPU model (the 2026-12-15 row).

## Problem (learning_rate): Tune the learning rate

**Not run:** I chose not to run training on this PC, because a training run blocks the machine for
everything else, so the sweep, its learning curves and the divergent runs do not exist, and neither TinyStories target
was reached.

**(a)** **What was measured.** No learning-rate sweep was run. The only measured runs that bear on the learning rate
use the TinyStories model (22,696,448 parameters) with batches of 32 x 256 tokens; each validation loss is the mean over
validation batches that stay fixed within a run. Three short runs of 400 steps:

| Run | Setup | Validation loss at step 50 / 100 / 200 / 400 |
|---|---|---|
| Constant 3e-3 (2026-12-10) | This repo's AdamW, betas (0.9, 0.95), weight decay 0.1, no clipping; the same initial weights and the same 400 training batches as the next row; 8 validation batches | 4.079 / 3.587 / 3.145 / 2.802 |
| 40 warm-up steps, then cosine from 3e-3 to 3e-4 ending at step 400 (2026-12-10) | As in the row above | 3.890 / 3.370 / 2.922 / 2.545 |
| Constant 1e-3 (2026-12-09) | A reference AdamW written before the repo's own, betas (0.9, 0.999), weight decay 0.01, no clipping; 1 validation batch | 3.740 / 3.268 / 2.836 / 2.517 |

The first two rows are a controlled comparison of two schedules with the same peak learning rate: warm-up plus cosine
ends 0.257 lower, and `train.py` uses that kind of schedule. The constant 1e-3 run ended lower than the constant 3e-3
run (2.517 against 2.802), but it differs in more than the learning rate (another AdamW implementation, other betas
and weight decay, other training batches, 1 validation batch instead of 8), so it is not evidence about the best
learning rate. The one longer run is the low-resource run with the `train.py` defaults (200 warm-up steps, then cosine
from 3e-3 to 3e-4 ending at step 5,000, clipping 1.0, 20 validation batches), stopped on purpose after step 1,570 of
5,000: its validation loss was 2.783 at step 250, 2.491 at 500, 2.332 at 750, 2.225 at 1,000, 2.140 at 1,250 and 2.074
at 1,500, its best and last value (see Problem (experiment_log)). **So no model meets the deliverable:** 2.074, after
12,288,000 tokens (30.0% of the planned 40,960,000), is 0.074 above the low-resource target of 2.00 and 0.624 above
the full target of 1.45.

**Search strategy (planned).** Keep everything of the low-resource base run fixed (the `train.py` defaults: 5,000 steps
of 32 x 256 = 40,960,000 tokens, 200 warm-up steps, a cosine decay that ends at step 5,000 as the handout suggests,
AdamW betas (0.9, 0.95), weight decay 0.1, clipping 1.0) and change only the peak learning rate, with min_lr = max_lr /
10 as in the base run. Start with a roughly log-spaced grid around the 3e-3 used so far, neighbouring points 1.5 to 3.3
times apart, and compare the runs by their final validation loss: with the same seed and batch size, every run
measures it on the same 20 x 32 validation sequences, because `train.py` draws them once with a fixed seed. Then add
one point on each side of the best value. Each run's `log.jsonl` holds its learning curves (training and validation
loss against steps and wall-clock time).

```bash
for lrs in "3e-4 3e-5" "1e-3 1e-4" "2e-3 2e-4" "3e-3 3e-4" "6e-3 6e-4" "1e-2 1e-3"; do
  read -r lr min_lr <<< "$lrs"
  uv run python -m cs336_basics.train \
    --train_data ~/cs336/out/tinystories_train.bin --valid_data ~/cs336/out/tinystories_valid.bin \
    --out_dir ~/cs336/runs/lr_$lr --max_lr $lr --min_lr $min_lr
done
```

For the 1.45 target, the best learning rate would then be trained on the full budget of 327,680,000 tokens (40,000 steps
of 32 x 256, with the warm-up kept at 4% of the steps):

```bash
max_lr=3e-3; min_lr=3e-4  # replace both with the best pair from the sweep
uv run python -m cs336_basics.train \
  --train_data ~/cs336/out/tinystories_train.bin --valid_data ~/cs336/out/tinystories_valid.bin \
  --out_dir ~/cs336/runs/full_lr$max_lr --max_lr $max_lr --min_lr $min_lr --max_iters 40000 --warmup_iters 1600
```

**(b)** Not run either. The plan is to continue the grid upward, by factors of about 2 and with the same flags, until
at least one run diverges, that is, its training loss climbs back toward its starting value (9.236 at step 1 of the
base run) or becomes `nan`. Gradient clipping stays at 1.0, as in the base run, and a divergent run can be stopped as
soon as the divergence is clear.

```bash
for lrs in "2e-2 2e-3" "5e-2 5e-3" "1e-1 1e-2" "2e-1 2e-2"; do
  read -r lr min_lr <<< "$lrs"
  uv run python -m cs336_basics.train \
    --train_data ~/cs336/out/tinystories_train.bin --valid_data ~/cs336/out/tinystories_valid.bin \
    --out_dir ~/cs336/runs/lr_$lr --max_lr $lr --min_lr $min_lr
done
```

The analysis would plot the curves of (a) and (b) together, plot the final validation loss against the learning rate,
and compare the best learning rate with the smallest divergent one. Expected (not measured): by the folk wisdom the
handout quotes, the best learning rate sits "at the edge of stability", just below the first divergent one.

## Problem (batch_size_experiment): Batch size variations

**Not run:** I chose not to run training on this PC, because a training run blocks the machine for
everything else, so there are no learning curves and no findings to discuss.

**Plan.** Batch sizes 1, 2, 4, 8, 16, 32, 64, 128 and 256 (the loop below), then a bisection between the largest size
that runs and the smallest that fails with a CUDA out-of-memory error, which gives the memory limit. That limit was not
measured on this PC's 16 GiB RTX 3080 Laptop GPU; the only measured point is a peak of 4.9 GB at batch size 32 (the
2026-12-09 speed check in Problem (experiment_log)). Expected (not measured): if everything except the weights,
gradients and AdamW state (0.36 GB) grows in proportion to the batch, that peak becomes about 18.5 GB at batch size 128,
more than the card's 17.2 GB, so the limit should lie between 64 and 128 and the loop's 128 and 256 runs should fail
with that error. Every run gets the same 40,960,000 training tokens, so the number of steps is 40,960,000 /
(batch size x 256): 160,000 steps at batch size 1, 5,000 at 32 and 625 at 256. The warm-up and the validation interval
are 4% of the steps. Because `train.py` draws its validation batches with the training batch size, `--eval_batches` is
640 divided by the batch size, rounded up, so every run is scored on 640 validation sequences (768 at batch size 256).
The learning rate is tuned again for every batch size: three peak values a factor of about 3 apart (1e-3, 3e-3 and 1e-2,
each with min_lr = max_lr / 10), extended by another factor of 3 whenever one end of that range wins.

```bash
for B in 1 2 4 8 16 32 64 128 256; do
  steps=$((40960000 / (B * 256)))  # the same 40,960,000 tokens at every batch size
  for lrs in "1e-3 1e-4" "3e-3 3e-4" "1e-2 1e-3"; do
    read -r lr min_lr <<< "$lrs"
    uv run python -m cs336_basics.train \
      --train_data ~/cs336/out/tinystories_train.bin --valid_data ~/cs336/out/tinystories_valid.bin \
      --out_dir ~/cs336/runs/bs${B}_lr$lr --batch_size $B --max_iters $steps \
      --warmup_iters $((steps / 25)) --eval_every $((steps / 25)) --eval_batches $(((640 + B - 1) / B)) \
      --max_lr $lr --min_lr $min_lr
  done
done
```

The discussion would compare, for every batch size at its best learning rate, the validation loss against the number
of tokens seen and against wall-clock time, from each run's `log.jsonl`. Expected (not measured): with the token budget
fixed, batch size 1 takes 160,000 optimizer steps of only 256 tokens each, which leaves the GPU mostly idle, so it
should be the slowest in wall-clock time; larger batches process more tokens per second but take fewer steps, so past
some batch size the validation loss at the fixed 40,960,000 tokens should get worse even with a re-tuned learning rate.

## Problem (generate): Generate text

**Setup.** The samples come from the checkpoint saved after step 1,000 of the low-resource TinyStories run (validation
loss 2.225), decoded with this repo's `cs336_basics.decoding.generate` on the CPU (4 threads). The prompt is "Once upon
a time" (4 tokens); generation stops at the first `<|endoftext|>` (not printed) or after 256 new tokens. Three settings
were tried, each after `torch.manual_seed(0)`. All three samples ended with the model's own `<|endoftext|>` before the
256-token limit, which the deliverable allows ("or until the first `<|endoftext|>` token"); the three took 10.5 s of
wall-clock time, including loading the model. To check that the comparison does not hang on one seed, three more seeds
(1 to 3) of each sampled setting and greedy decoding from two other prompts were also run (46.8 s): all 11 samples
ended with `<|endoftext|>`, after 15 to 216 new tokens. **This is not the final model:** the 5,000-step run was
stopped on purpose after step 1,570, and its newest checkpoint was the one after step 1,000, trained on 8,192,000
tokens, 20% of the planned 40,960,000 (deleted after these samples were taken, to free its 272 MB).

**Most fluent sample: greedy decoding** (temperature 0, so the seed plays no role): 169 new tokens, then
`<|endoftext|>`. The line breaks are the model's own.

> Once upon a time, there was a little boy named Tim. Tim loved to play outside. One day, Tim saw a big box in the park. He was very curious and wanted to see what was inside.
>
> Tim opened the box and found a small, shiny rock. He picked it up and showed it to his friend, Sue. "Look, Tim! I found a rock!" said Tim. Sue looked at the rock and smiled. "Wow, that's a cool rock!" she said.
>
> Tim and Sue played with the rock all day. They had so much fun. But then, something unexpected happened. The rock started to glow! It turned into a big, friendly bear! The bear said, "Thank you for playing with me, Tim!" Tim and Sue were surprised but happy. They played with the bear all day long.

**The other two settings** (seed 0, excerpts):

- Temperature 0.7, top-p 0.9 (157 new tokens, then `<|endoftext|>`): "Once upon a time, there was a little boy named
  Tim. Tim loved to play with his toy toys. [...] They threw the ball at the ball, and it went too high up. Tim was
  happy, and he played with the ball all day. The moral of the story is to always help others when you are in need."
- Temperature 1.0, top-p 1.0, that is, plain sampling (153 new tokens, then `<|endoftext|>`): "Once upon a time, there
  was a kind girl named Lily. She loved to help people, but also without glowing. demand was always helpful, and
  sometimes she would hurt him and keep you safe. One day, Lily saw a tall plane near theiness. [...]"

**Fluency.** The greedy story is fluent and grammatical, with a simple plot and a twist, but it slips on consistency:
Tim shows Sue the rock, yet the line "Look, Tim! I found a rock!" is given to Tim. The sampled stories are worse. At
temperature 0.7 with top-p 0.9 the sentences stay grammatical, but the content repeats and drifts ("toy toys", "threw
the ball at the ball", a moral that does not fit the story). At temperature 1.0 without truncation the grammar breaks
and non-words appear. Overall the output resembles the handout's low-resource sample: clearly English and shaped like a
story, but less fluent than the handout's fully trained example.

**Factors that affect the quality.**

1. *Decoder settings.* After "Once upon a time, there was a little" this checkpoint gives " boy" 0.4334 and " girl"
   0.3893 at temperature 1.0, and the top-p 0.9 nucleus holds 2 tokens at temperature 0.7, 11 at 1.0 and 2,886 of the
   10,000 at 1.5. Plain sampling keeps the long tail of unlikely tokens: in the temperature-1.0 sample, 37 of the 153
   tokens had a probability below 1% under the model itself (20 below 0.1%), and 45 lay outside the set that
   temperature 0.7 with top-p 0.9 keeps. The non-word "theiness" is " the" followed by the piece "iness", to which the
   model gave a probability below 0.00001. In the temperature-0.7, top-p-0.9 sample no token was below 1% (the lowest
   was 1.03%), and in the greedy sample the lowest was 10.8%. Greedy decoding is the most fluent but has no variety:
   from the different prompt "One day, a little dog" it told the same plot (a shiny rock that "started to move! It
   turned into a big, friendly bear!"), and from "Lily and Ben were" it stopped after 15 tokens.
2. *Amount of training.* The checkpoint is from step 1,000 of 5,000, with validation loss 2.225 (perplexity 9.25),
   while the handout's low-resource reference run reaches 1.80 (perplexity 6.05) at step 5,000. The loss was still
   falling when the run was stopped (2.074 at step 1,500), so the finished run should write better text; that was not
   measured.
3. *Model size and data.* The model is small (4 layers, d_model 512; 22,696,448 parameters, 10,240,000 of them in the
   token embedding and the LM head) and saw only TinyStories, so it can only write short children's stories, and in
   these samples its errors are about keeping track of the story: who says what, and whether the moral fits. The
   256-token context was not a limit: the longest of the 11 samples used 220 tokens, prompt included.

## Problem (layer_norm_ablation): Remove RMSNorm and train

**Not run:** I chose not to run training on this PC, because a training run blocks the machine for
everything else, so there are no learning curves and no commentary from data.

**Code change.** `TransformerLM(..., norm_type="none")`, or `--norm none` for `train.py`, removes all nine RMSNorms of
the 4-layer model: the two in every block and the final one. `nn.Identity` takes their place, so a block computes
z = x + MultiHeadSelfAttention(x), then y = z + FFN(z), and the last block's output goes straight into the LM head.

**Commands.** First at the previous optimal learning rate, which here can only be the base run's 3e-3 because the
sweep of Problem (learning_rate) was not run, then lower, by factors of about 3, until a run trains stably. Each run's
`log.jsonl` gives its learning curve. The baseline for this and the next three problems is the base run, the same
command without the ablation flag; the only base run so far was stopped after step 1,570, so it would be run again to
step 5,000.

```bash
for lrs in "3e-3 3e-4" "1e-3 1e-4" "3e-4 3e-5" "1e-4 1e-5"; do
  read -r lr min_lr <<< "$lrs"
  uv run python -m cs336_basics.train \
    --train_data ~/cs336/out/tinystories_train.bin --valid_data ~/cs336/out/tinystories_valid.bin \
    --out_dir ~/cs336/runs/nonorm_lr$lr --norm none --max_lr $lr --min_lr $min_lr
done
```

**Code check, not the requested learning curve.** Measured on 2026-12-15 on the CPU with a script, on a tiny model
(vocabulary 50, context 16, d_model 32, 2 layers, 4 heads, d_ff 64) and with the same script for the next three
problems. With `norm_type="none"` no RMSNorm module is left and the state_dict has 16 keys instead of 21 (no `ln`
weights). A block's output equals z + FFN(z) with z = x + MultiHeadSelfAttention(x), computed from the block's own
modules (`torch.equal`), and every parameter gets a finite, non-zero gradient. On one fixed batch of 4 x 16 random IDs
with random targets, 100 steps of the repo's AdamW (lr 1e-2, betas (0.9, 0.95), no weight decay) take the loss from
5.6370 to 0.5785, while the default model built from the same seed goes from 4.1333 to 0.0005. The higher starting loss
matches a larger input to the LM head, which nothing rescales any more: its RMS per vector averages 2.4033 instead of
1.0000, so the logits spread more (standard deviation 2.3638 instead of 0.8706). At TinyStories size the model loses
4,608 parameters (nine gain vectors of 512): 22,691,840 instead of 22,696,448. `train.py --norm none` also ran 20 CPU
steps of a tiny model to the end.

Expected (not measured): the handout notes that "it is often said that layer normalization is important for the
stability of Transformer training", so the run at the previous optimal learning rate may diverge and need a lower one.

## Problem (pre_norm_ablation): Implement post-norm and train

**Not run:** I chose not to run training on this PC, because a training run blocks the machine for
everything else, so there is no post-norm learning curve to compare with the pre-norm one.

**Code change.** `norm_type="post"` (`--norm post`) makes every block follow equations 27-28:
z = RMSNorm(x + MultiHeadSelfAttention(x)), then y = RMSNorm(z + FFN(z)). The block keeps its modules and their weight
names (`ln1`, `attn`, `ln2`, `ffn`); only the order of the operations changes. The final RMSNorm is dropped for
post-norm: the handout adds it because of pre-norm (section 3.1: the pre-norm block "additionally requires" a layer
normalization after the final block "to ensure its outputs are properly scaled"), and a post-norm block already ends
with an RMSNorm, so a second one right after it would be redundant.

**Command**, compared with the pre-norm base run (see Problem (layer_norm_ablation)):

```bash
uv run python -m cs336_basics.train \
  --train_data ~/cs336/out/tinystories_train.bin --valid_data ~/cs336/out/tinystories_valid.bin \
  --out_dir ~/cs336/runs/postnorm --norm post
```

**Code check, not the requested learning curve** (the tiny model and script of Problem (layer_norm_ablation)). A
post-norm block's output equals RMSNorm(z + FFN(z)) with z = RMSNorm(x + MultiHeadSelfAttention(x)), computed from the
block's own modules (`torch.equal`), and its output vectors have an RMS between 0.999993 and 0.999997 while the gains
are still 1, against 0.8607 to 1.5487 for a pre-norm block. The model has 4 RMSNorms (2 per block) and 20 state_dict
keys, the default's 21 without `ln_final.weight`. Every parameter gets a finite, non-zero gradient, and 100 AdamW steps
on the fixed batch take the loss from 4.1123 to 0.0005 (default: 4.1333 to 0.0005). At TinyStories size it has
22,695,936 parameters, 512 fewer than the default. `train.py --norm post` ran 20 CPU steps of a tiny model to the end.

Expected (not measured): the handout calls pre-norm one of the few "consensus" modifications of the original
Transformer and says that "even the position of the layer normalization is important", so post-norm is expected to
train worse than pre-norm with the same settings.

## Problem (no_pos_emb): Implement NoPE

**Not run:** I chose not to run training on this PC, because a training run blocks the machine for
everything else, so there is no learning curve comparing RoPE and NoPE.

**Code change.** `rope_theta=None` in `TransformerLM` (`--no_rope` for `train.py`) gives the attention layers no theta,
so `MultiHeadSelfAttention` builds no RoPE and never rotates queries or keys. The model has no other position
embedding, so the causal mask is the only part left that depends on order. RoPE has no trainable parameters (its cos
and sin tables are non-persistent buffers), so NoPE keeps the base model's parameters and state_dict exactly (22,696,448
parameters at TinyStories size). One consequence: a NoPE checkpoint also loads without any error into a model built
with RoPE, such as the one `decoding.py` builds, so text from a NoPE run must come from a model built with
`rope_theta=None`.

**Command**, compared with the RoPE base run (see Problem (layer_norm_ablation)):

```bash
uv run python -m cs336_basics.train \
  --train_data ~/cs336/out/tinystories_train.bin --valid_data ~/cs336/out/tinystories_valid.bin \
  --out_dir ~/cs336/runs/nope --no_rope
```

**Code check, not the requested learning curve** (the tiny model and script of Problem (layer_norm_ablation)). No block
has a RoPE module (by default 2 of 2 do). In a 1-layer model, swapping the first two tokens of a 16-token input changes
the logits at positions 2 to 15 by at most 4.768e-07 without RoPE, which is float rounding, because a later token's
attention then sees the same set of earlier tokens, only in another order; with RoPE the same swap changes them by up
to 3.535e-01. On the fixed batch, 100 AdamW steps take the loss from 4.1894 to 0.0006. `train.py --no_rope` ran 20 CPU
steps of a tiny model to the end.

Expected (not measured): the handout cites work showing that decoder-only Transformers with a causal mask can in theory
infer position without position embeddings, so NoPE should still learn; the run would measure how it compares with
RoPE.

## Problem (swiglu_ablation): SwiGLU vs. SiLU

**Not run:** I chose not to run training on this PC, because a training run blocks the machine for
everything else, so there is no learning curve and there are no findings to discuss.

**Code change.** A new module, `FFNSiLU`, computes equation 29, W2 SiLU(W1 x), with two weights, `w1` (d_ff x d_model)
and `w2` (d_model x d_ff), and no gate `w3`; `ffn_type="silu"` (`--ffn silu`) puts it in every block instead of
SwiGLU. It is meant for d_ff = 4 x d_model = 2,048, which roughly matches SwiGLU's parameter count: per block
2 x 512 x 2,048 = 2,097,152 weights against 3 x 512 x 1,344 = 2,064,384 (1.59% more).

**Command**, compared with the SwiGLU base run (see Problem (layer_norm_ablation)):

```bash
uv run python -m cs336_basics.train \
  --train_data ~/cs336/out/tinystories_train.bin --valid_data ~/cs336/out/tinystories_valid.bin \
  --out_dir ~/cs336/runs/silu --ffn silu --d_ff 2048
```

**Code check, not the requested learning curve.** Parameter counts at TinyStories size (vocabulary 10,000, context
256, d_model 512, 4 layers, 16 heads), counted on models built on PyTorch's meta device:

| Feed-forward network | d_ff | Feed-forward weights (4 blocks) | Whole model |
|---|---:|---:|---:|
| SwiGLU (default) | 1,344 | 8,257,536 | 22,696,448 |
| SiLU | 2,048 | 8,388,608 | 22,827,520 |

The SiLU model has 131,072 more parameters, 0.58% more than the SwiGLU model. In the tiny model of Problem
(layer_norm_ablation) with d_ff 128 (4 x 32), the module's output equals W2 SiLU(W1 x) computed by hand
(`torch.equal`), its weights are `w1.weight` (128, 32) and `w2.weight` (32, 128), and 100 AdamW steps on the fixed
batch take the loss from 4.3194 to 0.0005. `train.py --ffn silu --d_ff 128` ran 20 CPU steps of a tiny model to the
end.

Expected (not measured): the handout follows N. Shazeer [20], whose paper is titled "GLU Variants Improve
Transformer", so SwiGLU is expected to reach a lower loss than SiLU at this matched size.

## Problem (main_experiment): Experiment on OWT

**Not run:** I chose not to run training on this PC, because a training run blocks the machine for
everything else, so there is no OpenWebText learning curve and no generated text, and neither deliverable exists.

**The data is ready.** The OpenWebText tokenizer (32,000 tokens) has already encoded both splits (see Problem
(tokenizer_experiments)): `~/cs336/out/owt_train.bin` holds 2,727,120,452 token IDs and `~/cs336/out/owt_valid.bin`
holds 66,401,098, as raw uint16.

**Training command**, with the TinyStories architecture and step count (the `train.py` defaults: 5,000 steps of
32 x 256 tokens, as in the low-resource TinyStories run; add `--max_iters 40000 --warmup_iters 1600` to match the full
TinyStories budget instead). Only the vocabulary changes, to 32,000, which gives the model 45,224,448 parameters instead
of 22,696,448, because the token embedding and the LM head grow from 10,000 to 32,000 rows:

```bash
uv run python -m cs336_basics.train \
  --train_data ~/cs336/out/owt_train.bin --valid_data ~/cs336/out/owt_valid.bin \
  --vocab_size 32000 --out_dir ~/cs336/runs/owt_main
```

**Generation command.** The command line of `cs336_basics/decoding.py` builds the 10,000-token TinyStories model with
fixed sizes, so it cannot load this checkpoint. This snippet builds the 32,000-token model, reuses the repo's
`generate`, and prints one sample for each decoding setting of Problem (generate):

```bash
uv run python - <<'EOF'
from pathlib import Path

import torch

from cs336_basics.decoding import END, generate
from cs336_basics.model import TransformerLM
from cs336_basics.tokenizer import Tokenizer

out = Path.home() / "cs336" / "out"
checkpoint = Path.home() / "cs336" / "runs" / "owt_main" / "checkpoint.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = Tokenizer.from_files(out / "owt_vocab.json", out / "owt_merges.txt", special_tokens=[END])
model = TransformerLM(32_000, 256, 512, 4, 16, 1344, 10_000.0, device=torch.device(device))
model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
prompt, end_id = "The", tokenizer.encode(END)[0]
for temperature, top_p in ((0.0, 1.0), (0.7, 0.9), (1.0, 1.0)):  # greedy, then the two sampled settings
    torch.manual_seed(0)
    new_ids = generate(model, tokenizer.encode(prompt), 256, end_id, temperature, top_p)
    print(f"--- temperature {temperature}, top-p {top_p}: {len(new_ids)} new tokens")
    print(prompt + tokenizer.decode(new_ids))
EOF
```

To check that the snippet works, it was run on the CPU against a throwaway checkpoint of an untrained 32,000-token
model saved with the repo's `save_checkpoint` (8 new tokens instead of 256, then the file was deleted): it loaded the
checkpoint and the tokenizer and printed one sample per setting. That text is noise from random weights, not a result.

**How the losses would be read.** Both losses are averages per token, but over different tokenizers, so they are not
directly comparable. A uniform guess over the vocabulary scores ln(10,000) = 9.2103 per token on TinyStories (the base
run started at 9.236) against ln(32,000) = 10.3735 on OpenWebText, and on the validation files a TinyStories token
covers 4.12 bytes against 4.37 for an OpenWebText token (Problem (tokenizer_experiments)), so dividing each loss by its
bytes per token gives a loss per byte that can be compared.

**Why the OpenWebText model should do worse.** Expected (not measured): both the loss per byte and the text should be
worse than for TinyStories, because the same architecture and the same 40,960,000 training tokens face a much harder
distribution. OpenWebText is far more varied (627,486 distinct pre-tokens in `owt_valid` alone against 59,933 in the
whole TinyStories training set, Problem (train_bpe_expts_owt)), so every word, topic and style is seen far fewer times;
much of web text (names, numbers, facts, code) cannot be predicted from its context at all, so even a perfect model
would score a higher loss per byte; and TinyStories was made for small models (the handout's reference [1] asks "How
Small Can Language Models Be and Still Speak Coherent English?"), while 4 layers are little capacity for the breadth of
the web. The 32,000-token vocabulary also spreads the same training over 3.2 times as many embedding and LM-head rows,
many of them for rare tokens.

## Problem (leaderboard): Leaderboard

**Not attempted:** the leaderboard asks for the lowest OpenWebText validation loss reached within 45 minutes
(0.75 B200-hours) on a B200 GPU; this PC has an RTX 3080 Laptop GPU and I chose not to train on it, so there
is no submission, no final validation loss, no learning curve and no run to describe. The handout's bar for a
submission is beating the naive baseline loss of 5.0.

A submission would start from the main-experiment command above, plus whatever the ablations and the learning-rate
and batch-size searches favour. `train.py` has no wall-clock limit, so the 45-minute cap would have to be enforced
around it, for example in the submission script, as the handout suggests.
