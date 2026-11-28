# Block step cache (provisional local module)

A model-agnostic step cache for transformer blocks. It lives in this host for
now and will become a separate module of its own, usable with any model. It
is not part of DDO: DDO keeps offload only.

## What it does

During denoising, a contiguous span of blocks often changes the residual
stream in almost the same way at neighbouring forwards. A
`BlockCachePolicy` lists such spans and the forwards that reuse them. On a
reuse forward the span is skipped:

```
computed forward:  delta = h_out(last block of the span) - h_in(first block)
reuse forward:     h_out(last block) = h_in(first block) + delta
```

The update comes from the computed forward just before the reuse forward
(or before a run of consecutive reuse forwards). It is kept in float32 by
default and only while a following forward needs it. This is an
approximation: the output changes, so validate every policy on the
generated media.

```python
from block_cache import BlockCachePolicy, apply_block_cache

policy = BlockCachePolicy(spans=((7, 11),), reuse_forwards=(6, 8, 10, 12, 14))
cache = apply_block_cache(transformer, transformer.transformer_blocks, policy)
...  # run the denoising loop; forwards are counted from attachment
report = cache.report()  # reused forwards, skipped block calls, fallbacks
cache.remove()           # restores the original block methods
```

## Contracts

- The cache wraps only the `forward` of the blocks in the spans, never the
  model forward. Hooks on a skipped block's submodules, such as offload
  hooks, do not run on reuse forwards. `remove()` restores each block's
  previous method, including one installed by another hook.
- A block takes the hidden states as its first argument (or
  `hidden_states=`) and returns one tensor of the same shape.
- The first block's input is kept until the last block of the span finishes.
  If the span modifies that input in place, the cache raises an error, so
  options that write residuals in place cannot be combined with it.
- When a reuse forward has no stored update, for example because the
  hidden-state shape changed, the span is computed and the forward is listed
  under `missing_delta` in the report.
- The policy is plain data (`to_dict()` / `from_dict()`, schema
  `block_step_cache_policy_v1`). Later it can be derived from a
  block-influence diagnostic and saved per model and shape. Blocks a model
  must never cache are passed as `protected_blocks` to `apply_block_cache`.
  That knowledge belongs to the model's own code, not to this module.

## Status

Experimental. It is selected in the MiniMax-H3 VMM runner with
`--block-cache-spans` and `--block-cache-reuse-forwards`, and evaluated there
as an approximate benchmark row.
