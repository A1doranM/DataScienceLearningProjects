"""Text generation (handout section 6, problem `decoding`): continue a prompt one sampled token at a time.

Run from assignment1-basics/ inside WSL once a training run has saved a checkpoint, for example:
    uv run python -m cs336_basics.decoding --checkpoint ~/cs336/runs/ts_5k/checkpoint.pt \
        --prompt "Once upon a time" --temperature 0.7 --top_p 0.9
"""

import argparse
from pathlib import Path

import torch

from cs336_basics.model import TransformerLM, softmax
from cs336_basics.tokenizer import Tokenizer

END = "<|endoftext|>"  # the marker between stories; the model writes it when a story is over
DATA = Path.home() / "cs336" / "out"  # where train_bpe_tinystories.py saved the vocabulary and the merges


def temperature_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scores (vocab_size,) -> probabilities, sharper for temperature < 1, flatter for > 1 (handout eq. 23)."""
    return softmax(logits / temperature, dim=-1)  # divide the SCORES, then softmax


def top_p_sample(probs: torch.Tensor, top_p: float) -> int:
    """Draw one token ID from the smallest set of most likely tokens whose probabilities reach top_p (eq. 24)."""
    sorted_probs, order = torch.sort(probs, descending=True)  # most likely first; order[k] = the ID at rank k
    cumulative = torch.cumsum(sorted_probs, dim=-1)  # running total: the mass of ranks 0..k
    keep = cumulative - sorted_probs < top_p  # the mass BEFORE rank k is still short of p, so rank k is needed
    kept = sorted_probs * keep  # every rank outside the nucleus becomes 0
    kept /= kept.sum()  # rescale the survivors so they add up to 1 again
    choice = torch.multinomial(kept, num_samples=1)  # one rank, drawn with these probabilities
    return int(order[choice])  # rank -> token ID


@torch.no_grad()  # generation never calls backward, so no graph is kept
def generate(
    model: TransformerLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    end_id: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    context_length: int = 256,
) -> list[int]:
    """Continue `prompt_ids`; return only the new IDs, stopping at `end_id` (left out) or after max_new_tokens.

    temperature 0 means greedy decoding: always the single most likely token.
    """
    device = next(model.parameters()).device  # the input must live where the weights are
    ids = list(prompt_ids)  # a copy: the caller's list stays as it was
    for _ in range(max_new_tokens):
        window = ids[-context_length:]  # the model knows only positions 0..context_length - 1 (its RoPE table)
        x = torch.tensor([window], device=device)  # (1, t): a batch of one
        logits = model(x)[0, -1]  # (vocab_size,): the scores after the LAST token = the next-token guess (eq. 22)
        if temperature == 0:
            next_id = int(logits.argmax())  # greedy: tau -> 0 makes the softmax one-hot at the largest score
        else:
            next_id = top_p_sample(temperature_probs(logits, temperature), top_p)
        if next_id == end_id:
            break  # the story is over; the marker itself is not part of the text
        ids.append(next_id)
    return ids[len(prompt_ids) :]


def main() -> None:
    p = argparse.ArgumentParser(description="Continue a prompt with a trained checkpoint.")
    p.add_argument("--checkpoint", type=Path, required=True, help="a checkpoint.pt written by train.py")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    p.add_argument("--top_p", type=float, default=1.0, help="1.0 = keep every token")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vocab", type=Path, default=DATA / "tinystories_vocab.json")
    p.add_argument("--merges", type=Path, default=DATA / "tinystories_merges.txt")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    torch.manual_seed(args.seed)  # the same seed draws the same story
    tokenizer = Tokenizer.from_files(args.vocab, args.merges, special_tokens=[END])
    # the handout's TinyStories model, the same sizes as train.py's defaults
    model = TransformerLM(10_000, 256, 512, 4, 16, 1344, 10_000.0, device=torch.device(args.device))
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device)["model"])  # weights only
    end_id = tokenizer.encode(END)[0]
    new_ids = generate(model, tokenizer.encode(args.prompt), args.max_new_tokens, end_id, args.temperature, args.top_p)
    print(args.prompt + tokenizer.decode(new_ids))
    print(f"[{len(new_ids)} new tokens]")


if __name__ == "__main__":
    main()
