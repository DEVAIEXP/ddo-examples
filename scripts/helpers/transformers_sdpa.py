"""Keep long grouped-query attention in Transformers models off PyTorch's math SDPA kernel.

Transformers' SDPA attention passes `enable_gqa=True` to `scaled_dot_product_attention` when it can, leaving the key
and value with fewer heads than the query. Where no fused kernel accepts `enable_gqa` (the memory-efficient kernel
does not, and the PyTorch Windows wheels have no flash kernel), PyTorch falls back to the math kernel, which
materializes the whole `(heads, tokens, tokens)` score matrix: for the 8,280-token presentation of a MiniMax-H3
`ref2va` request with one image reference, 64 heads, that is a 16 GiB allocation. Expanding the key and value heads
first, which Transformers itself does when `enable_gqa` is unavailable, computes the same attention and lets the
memory-efficient kernel run.
"""

from contextlib import contextmanager


@contextmanager
def expanded_key_value_heads():
    """Within the block, Transformers' SDPA attention repeats key/value heads instead of passing `enable_gqa`."""
    from transformers.integrations import sdpa_attention

    original = sdpa_attention.use_gqa_in_sdpa
    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
    try:
        yield
    finally:
        sdpa_attention.use_gqa_in_sdpa = original
