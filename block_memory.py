"""EdgeLayer K6 · How much memory does eviction really free?

Servers like vLLM hand out cache memory in blocks of 16 tokens. A block can only be
reused when no attention head keeps any of its 16 tokens. This script counts the
blocks that come free under different eviction patterns.

Run:  python block_memory.py
      python block_memory.py --keep 0.3 --block 16 --heads 8 --tokens 32768

Simulation on random patterns, not a model result. Needs: numpy.
"""
import argparse
import numpy as np


def random_blocks_free(keep, block=16):
    """Chance that a block is empty when tokens are deleted at random (same ones in every head)."""
    return (1 - keep) ** block


def keep_mask(tokens, keep, run, rng):
    """True = kept. Keeps round(keep * tokens) tokens, in runs of `run` neighbours."""
    n = round(keep * tokens)
    mask = np.zeros(tokens, bool)
    starts = rng.permutation(tokens // run) * run
    for s in starts[: -(-n // run)]:
        mask[s:s + run] = True
    extra = mask.sum() - n
    if extra > 0:                                   # trim the last run to hit the budget
        mask[np.flatnonzero(mask)[-extra:]] = False
    return np.roll(mask, rng.integers(run))         # runs do not line up with blocks


def blocks_free(masks, block=16):
    """Share of blocks that are empty in every head. masks: heads x tokens."""
    used = np.any(masks, axis=0)
    used = used[: len(used) // block * block].reshape(-1, block)
    return 1 - used.any(axis=1).mean()


def packed_free(tokens, keep, block=16):
    """Share of blocks free once each head's kept tokens are moved together."""
    total = tokens // block
    return 1 - np.ceil(round(keep * tokens) / block) / total


def simulate(tokens, keep, block, heads, run, seeds=5):
    out = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        out.append(blocks_free(np.stack([keep_mask(tokens, keep, run, rng) for _ in range(heads)]), block))
    return float(np.mean(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=float, default=0.10, help="share of tokens kept (default 0.10)")
    ap.add_argument("--block", type=int, default=16, help="tokens per memory block (default 16, as in vLLM)")
    ap.add_argument("--heads", type=int, default=8, help="KV heads that choose on their own (default 8)")
    ap.add_argument("--tokens", type=int, default=32768)
    a = ap.parse_args()

    print(f"{a.tokens:,} tokens, {a.keep:.0%} kept, blocks of {a.block}\n")
    print(f"{'Tokens deleted':<58}{1 - a.keep:>7.1%}")
    print("Memory that comes free:")
    rows = [
        (f"  random, same tokens in every head (formula)", random_blocks_free(a.keep, a.block)),
        (f"  random, same tokens in every head (simulated)", simulate(a.tokens, a.keep, a.block, 1, 1)),
        (f"  neighbours kept together, runs of 8", simulate(a.tokens, a.keep, a.block, 1, 8)),
        (f"  random, {a.heads} heads each choosing their own", simulate(a.tokens, a.keep, a.block, a.heads, 1)),
        (f"  runs of 8, {a.heads} heads each choosing their own", simulate(a.tokens, a.keep, a.block, a.heads, 8)),
        (f"  any pattern, after packing the kept tokens together", packed_free(a.tokens, a.keep, a.block)),
    ]
    for name, v in rows:
        print(f"{name:<58}{v:>7.1%}")
