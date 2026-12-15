"""Training script (handout section 5.3, problem `training_together`): train the Transformer LM on token-ID files.

Run from assignment1-basics/ inside WSL, for example:
    uv run python -m cs336_basics.train --train_data ~/cs336/out/tinystories_train.bin \
        --valid_data ~/cs336/out/tinystories_valid.bin --out_dir ~/cs336/runs/first
Continue a stopped run with the same command plus --resume.

Every setting has a command-line flag (see parse_args); the defaults are the handout's TinyStories model.
The section 7.3 ablations are flags too: --norm post or --norm none, --no_rope, --ffn silu (with --d_ff 2048).
Each logged step is appended to <out_dir>/log.jsonl as one JSON object, for plotting later; the latest
checkpoint is <out_dir>/checkpoint.pt.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cs336_basics.checkpoint import load_checkpoint, save_checkpoint
from cs336_basics.data import get_batch
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import cross_entropy, gradient_clipping
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the settings from the command line (or from `argv`, for tests and notebooks)."""
    p = argparse.ArgumentParser(description="Train the Transformer LM on uint16 token IDs.")
    # data and output
    p.add_argument("--train_data", type=Path, required=True, help="uint16 token-ID file, e.g. tinystories_train.bin")
    p.add_argument("--valid_data", type=Path, required=True, help="held-out token IDs, e.g. tinystories_valid.bin")
    p.add_argument("--out_dir", type=Path, required=True, help="folder for log.jsonl and checkpoint.pt")
    # the model (handout section 7.2 defaults for TinyStories)
    p.add_argument("--vocab_size", type=int, default=10_000)
    p.add_argument("--context_length", type=int, default=256)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=16)
    p.add_argument("--d_ff", type=int, default=1344)
    p.add_argument("--rope_theta", type=float, default=10_000.0)
    # the section 7.3 ablations; the defaults keep the model above
    p.add_argument("--norm", choices=["pre", "post", "none"], default="pre", help="RMSNorm placement, or none at all")
    p.add_argument("--no_rope", action="store_true", help="NoPE: no RoPE, so attention gets no position information")
    p.add_argument("--ffn", choices=["swiglu", "silu"], default="swiglu", help="silu = W2 SiLU(W1 x); use --d_ff 2048")
    # the optimizer and the schedule
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_iters", type=int, default=5000, help="training steps; the cosine glide ends here")
    p.add_argument("--max_lr", type=float, default=3e-3)
    p.add_argument("--min_lr", type=float, default=3e-4)
    p.add_argument("--warmup_iters", type=int, default=200)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0, help="max total gradient length (L2 norm)")
    # bookkeeping
    p.add_argument("--log_every", type=int, default=10, help="print and log the train loss every N steps")
    p.add_argument("--eval_every", type=int, default=250, help="measure the validation loss every N steps")
    p.add_argument("--eval_batches", type=int, default=20, help="validation batches per measurement")
    p.add_argument("--ckpt_every", type=int, default=1000, help="save <out_dir>/checkpoint.pt every N steps")
    p.add_argument("--resume", action="store_true", help="continue from <out_dir>/checkpoint.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def open_tokens(path: Path, vocab_size: int) -> np.ndarray:
    """Open a uint16 token-ID file with np.memmap (nothing is loaded yet) and check that every ID fits the vocabulary."""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    largest = int(data.max())  # reads the whole file once (~1 s for TinyStories); a wrong file or dtype shows up here
    if largest >= vocab_size:
        raise ValueError(f"{path} holds ID {largest}, but the vocabulary has only {vocab_size} IDs")
    print(f"{path.name}: {len(data):,} tokens, largest ID {largest}")
    return data


def estimate_loss(model: TransformerLM, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    """The average loss over fixed validation batches: text the model never trains on, so an honest score."""
    with torch.no_grad():  # evaluation never calls backward, so no graph is built (1.70 GB peak, not 4.92)
        losses = [cross_entropy(model(x), y).item() for x, y in batches]  # plain floats
    return sum(losses) / len(losses)


def train(args: argparse.Namespace) -> None:
    """Build everything from `args` (or resume it), then repeat the training step, logging, evaluating and saving."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)  # the same seed gives the same starting weights
    train_data = open_tokens(args.train_data, args.vocab_size)
    valid_data = open_tokens(args.valid_data, args.vocab_size)
    np.random.seed(args.seed + 1)  # the validation batches: drawn once, then the SAME windows at every measurement
    valid_batches = [
        get_batch(valid_data, args.batch_size, args.context_length, args.device) for _ in range(args.eval_batches)
    ]
    model = TransformerLM(
        args.vocab_size,
        args.context_length,
        args.d_model,
        args.num_layers,
        args.num_heads,
        args.d_ff,
        None if args.no_rope else args.rope_theta,  # NoPE: without a theta, attention builds no RoPE
        device=torch.device(args.device),
        norm_type=args.norm,
        ffn_type=args.ffn,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,  # replaced every step by the schedule
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters on {args.device}")

    ckpt_path = args.out_dir / "checkpoint.pt"
    start_iter = 0  # a fresh run starts at step 0
    if args.resume:
        start_iter = load_checkpoint(ckpt_path, model, optimizer)  # weights + AdamW back; returns the saved step
        print(f"resumed from {ckpt_path} at step {start_iter}")
    np.random.seed(args.seed + start_iter)  # training batches; a resumed run draws new windows, not the first ones

    with open(args.out_dir / "log.jsonl", "a" if args.resume else "w") as log:  # a resumed run appends to the log
        start = time.time()
        for it in range(start_iter, args.max_iters):  # a resumed run continues the count
            # the cosine glide ends at the last step (handout tip), so the run finishes at min_lr
            lr = get_lr_cosine_schedule(it, args.max_lr, args.min_lr, args.warmup_iters, args.max_iters)
            for group in optimizer.param_groups:
                group["lr"] = lr  # AdamW reads group["lr"] at the top of step()
            x, y = get_batch(train_data, args.batch_size, args.context_length, args.device)  # (batch, context) each
            logits = model(x)  # (batch, context, vocab_size): a score for every possible next word
            loss = cross_entropy(logits, y)  # one number: how surprised the model was by the true next words
            optimizer.zero_grad()  # backward() ADDS to .grad, so clear the last step's gradients first
            loss.backward()  # fills every parameter's .grad
            grad_norm = gradient_clipping(model.parameters(), args.grad_clip)  # cap the push; length goes to the log
            optimizer.step()  # move every weight about lr downhill

            step = it + 1  # steps done so far, counting the ones before a resume
            if step == 1 or step % args.log_every == 0:
                row = {
                    "step": step,
                    "time": time.time() - start,  # seconds since this process began
                    "lr": lr,
                    "train_loss": loss.item(),  # .item() waits for the GPU, so only on logged steps
                    "grad_norm": grad_norm.item(),
                }
                log.write(json.dumps(row) + "\n")
                log.flush()  # on disk right away, so a crash keeps the log
                tokens_per_s = (step - start_iter) * args.batch_size * args.context_length / row["time"]
                print(
                    f"step {step:5d} | lr {lr:.2e} | train loss {row['train_loss']:.3f} | "
                    f"grad length {row['grad_norm']:.3f} | {row['time']:.0f} s | {tokens_per_s:,.0f} tokens/s"
                )

            if step % args.eval_every == 0 or step == args.max_iters:
                valid_loss = estimate_loss(model, valid_batches)  # already the average over the fixed batches
                log.write(json.dumps({"step": step, "time": time.time() - start, "valid_loss": valid_loss}) + "\n")
                log.flush()
                print(f"step {step:5d} | valid loss {valid_loss:.3f}")

            if step % args.ckpt_every == 0 or step == args.max_iters:
                save_checkpoint(model, optimizer, step, ckpt_path)  # step = it + 1: the steps already done
                print(f"step {step:5d} | checkpoint saved to {ckpt_path}")


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
