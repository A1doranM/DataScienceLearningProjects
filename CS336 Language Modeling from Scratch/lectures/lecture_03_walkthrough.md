# Lecture 3 walkthrough: architectures and hyperparameters

Tatsu's lecture asks one question: big language models are built by many teams, so which choices do they all
share, and which ones differ? Read it with `lecture_03.pdf` open beside this page; the slide numbers are in each
heading.

## The example we follow: your own A1 model

Slide 4 lists "what you implemented". That is your TinyStories model from Assignment 1, so every idea below
lands on code you wrote (`assignment1-basics/cs336_basics/model.py`):

| Setting | Your model |
|---|---|
| vocabulary / context | 10,000 tokens / 256 tokens |
| d_model / layers / heads | 512 / 4 / 16, so each head is 512 / 16 = 32 wide |
| feed-forward | SwiGLU with d_ff = 1,344 |
| norm | RMSNorm before each sub-layer (pre-norm), plus one final RMSNorm |
| position | RoPE with theta 10,000 |
| biases / dropout | none / none |
| optimizer | AdamW, weight decay 0.1, betas (0.9, 0.95), gradient clipping at 1.0 |

The original 2017 transformer (slide 3) differs in four places: post-norm with LayerNorm, ReLU, sine position
embeddings and biases everywhere. The lecture explains each switch.

## 1. Where the norm goes (slides 10–13)

Think of the residual stream `x` as a highway from the embedding to the output. Each block reads from the
highway and adds its result back.

- **Post-norm** (original): `z = Norm(x + Attention(x))`. The norm sits on the highway, so every block
  rescales everything that passes through.
- **Pre-norm** (everyone today): `z = x + Attention(Norm(x))`. The norm only cleans the copy a block reads.
  The highway itself is never touched.

With a clean highway, gradients flow straight back to the first layer. Training spikes less and tolerates larger
learning rates (slide 12). Almost every modern model is pre-norm; the lecture's one odd exception is OPT-350M.
Some new models also normalize a block's output before adding it back (Grok, Gemma 2), which still keeps the norm
off the highway.

In your code, the default path of `TransformerBlock.forward` is pre-norm. `--norm post` switches to post-norm.
The final `ln_final` exists because pre-norm never levels the highway itself.

## 2. RMSNorm, and no biases (slides 14–19)

LayerNorm subtracts the mean, divides by the standard deviation, then adds a bias. RMSNorm skips the mean and
the bias: `y = x / sqrt(mean(x²) + eps) · gamma`. Yours uses eps = 1e-5.

The obvious reason is fewer operations. But normalization is a tiny share of the FLOPs, so why care? Slide 16
gives the key lesson of the course: **FLOPs are not runtime**. In Ivanov et al. (2023), normalization is about
0.2% of a transformer's FLOPs but about a quarter of its runtime. It reads and writes the whole activation for
very little math, and moving data is slow. Dropping biases saves memory traffic the same way, and helps stability.

In your A1 accounting you counted only matrix multiplies. The norms were missing from your FLOPs, but they are
not missing from your wall-clock time.

## 3. Activations and gating (slides 20–26)

The feed-forward layer was `max(0, x W1) W2` (ReLU; original, T5, OPT), then GeLU (GPT-1/2/3). A *gated* layer
multiplies the activation by a second linear branch: `(act(x W1) ⊗ x V) W2`. With Swish (`x · sigmoid(x)`, your
`silu`) this is SwiGLU (LLaMA, PaLM, Mistral, most models after 2023); with GeLU it is GeGLU (T5 v1.1, Gemma).
Gating gives small but consistent gains (Shazeer 2020; Narang et al. 2020).

A gate adds a third matrix, so d_ff shrinks by 2/3 to keep the parameter count. A ReLU layer with d_ff = 4 ×
d_model has 2 matrices of 4d²; SwiGLU with d_ff = 8/3 × d_model has 3 matrices of 8/3·d². Your numbers:

- SwiGLU: 8/3 × 512 = 1,365, rounded to a multiple of 64 gives 1,344, so 3 × 512 × 1,344 = 2,064,384 weights
  per block.
- SiLU without the gate, d_ff = 2,048: 2 × 512 × 2,048 = 2,097,152 weights per block.

Those two match within 1.6%, which is why your `swiglu_ablation` command uses `--ffn silu --d_ff 2048`.

## 4. Serial or parallel blocks (slides 27–28)

A normal block runs attention, then the MLP on the result. GPT-J and PaLM run both on the same input:
`y = x + Attention(Norm(x)) + MLP(Norm(x))`. The two share one norm and their matrix multiplies can be fused,
so it is faster. Most models, yours included, stay serial.

## 5. Position: RoPE (slides 30–35)

Ways to tell the model where a word is: add sines and cosines (original), add a learned vector per position
(GPT-2/3), add a bias inside attention (T5), or RoPE (LLaMA and most models since 2024).

The goal (slide 31): the attention score between the word at position i and the word at position j should
depend only on the distance i − j. The trick is rotation. Turning two vectors by the same angle does not change
their dot product, so "we know" scores the same in "of course we know" and in "we know that" (slide 32). RoPE
turns each query and key by an angle proportional to its position, and the score then sees only the difference.
It works on pairs of coordinates, each pair turning at its own speed (slide 33). Because it multiplies instead
of adding, no cross terms mix content with position (slide 34). It is applied to q and k inside every
attention layer, not to the embedding at the bottom (slide 35).

In your model each head is 32 wide, so it has 16 pairs. Pair 0 turns 1 radian per position; the slowest pair
turns 10,000^(−30/32) ≈ 0.00018 radians per position. Your `--no_rope` ablation removes all of it (NoPE).

## 6. Hyperparameters most models agree on (slides 36–47)

| Question | What most models do | Your model |
|---|---|---|
| d_ff ÷ d_model | 4 without gating, about 8/3 ≈ 2.67 with it; anything from 1 to 10 works almost as well (Kaplan) | 1,344 ÷ 512 = 2.625 |
| heads × head dim ÷ d_model | 1 (some Google models go higher) | 16 × 32 ÷ 512 = 1 |
| d_model ÷ layers ("aspect ratio") | about 100 to 200; GPT-3, OPT, Mistral and Qwen use 128 | 512 ÷ 4 = 128 |
| vocabulary | 30–50k for one language, 100–250k for many | 10,000 (TinyStories); your OWT tokenizer's 32,000 equals LLaMA's |

These are safe defaults, not laws. T5 used d_ff = 64 × d_model and it still worked, but its successor T5 v1.1
went back to 2.5. Depth versus width barely changes the loss within a wide range (slide 46). The choice is set
by hardware instead: deep models must run their layers one after another, which is slower per token and harder
to split across GPUs (slide 45).

## 7. Regularization (slides 48–51)

With trillions of tokens seen once, a model cannot memorize much, so why regularize? In practice, newer
models drop dropout but keep weight decay, usually 0.1. Andriushchenko et al. (2023) show weight decay is not
there to stop overfitting. It changes how optimization goes, together with the learning-rate schedule. Your
setup (no dropout, AdamW weight decay 0.1, cosine schedule) is exactly the LLaMA row of slide 49.

## 8. Stability tricks (slides 52–56)

Training blows up mostly in softmaxes, because exponentials of large numbers explode. Your model has two: the
output softmax inside `cross_entropy`, and the attention softmax.

- **z-loss** (output softmax; PaLM, OLMo 2/3): with `log Z = log Σ exp(logits)`, add `10⁻⁴ · (log Z)²` to the
  loss. That keeps the normalizer near 1, so the logits cannot drift upward together.
- **QK-norm** (attention; OLMo 2, Gemma 2, Qwen3): RMSNorm on q and k before their dot product, so scores
  cannot grow without bound.
- **Logit soft-capping** (Gemma 2): `cap · tanh(logits / cap)` bends very large logits down smoothly. It can
  cost a little quality.

Your model already has the basic tools: softmax subtracts the max so `exp` never overflows, scores are divided
by `sqrt(d_k)`, and gradients are clipped at 1.0. In your TinyStories run, the clip fired only at logged steps
1, 10, 20 and 30 (largest norm 2.414).

## 9. Attention variants (slides 57–66)

In training, attention does a lot of math per byte it reads, so the GPU stays busy. Generation is different. It
makes one token at a time, keeping every past token's K and V in a **KV cache**. Each step reads the whole cache
for very little math, so memory speed sets the pace (slide 60).

- **MQA**: all query heads share one K head and one V head, so the cache is h times smaller (a small quality
  hit).
- **GQA**: groups of query heads share K and V, a knob between the two (little or no hit). DeepSeek's MLA
  compresses the cache further.

Your numbers: one token stores K and V of 512 numbers in each of 4 layers, 4,096 floats = 16 KB. A full
256-token context is 4 MB. With MQA (one 32-wide K/V head) it would be 256 KB; with GQA in 4 groups, 1 MB. Your
`decoding.py` has no cache at all: it reruns the whole window for every new token. That is fine at 256 tokens,
and caches exist for contexts of 100,000.

**Sliding-window attention** lets each token see only the last w tokens, so cost grows with n·w instead of n².
The current standard interleaves window layers with full ones. In Cohere Command A (slide 65), three
sliding-window layers with RoPE carry short-range detail, and every 4th layer is full attention without position
embedding (NoPE) for long range. Gemma 3/4, LLaMA 4 and OLMo 3 do something similar.

## 10. The takeaway (slide 67)

Most of the architecture is now consensus: pre-norm, RMSNorm, no biases, SwiGLU at 8/3, RoPE, heads × head dim
= d_model, aspect ratio near 128, weight decay 0.1 and no dropout. Your A1 model is that consensus at a small
scale. The real differences between labs are position embeddings, activations and tokenization. Slide 57 points
to the next lecture for the "exotic" models: state-space layers and hybrids.
