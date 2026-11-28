"""Step cache for transformer blocks (provisional local module, model-agnostic).

Between neighbouring denoising forwards, a contiguous span of transformer blocks often changes the residual stream in
almost the same way. On the forwards a policy marks for reuse, this module skips such a span and adds the update it
made at the most recent computed forward instead:

    computed forward:  delta = h_out(last block) - h_in(first block)
    reuse forward:     h_out(last block) = h_in(first block) + delta

It is an approximation: the output changes, so every policy must be validated on the generated media. It never
replaces a model forward: it wraps the `forward` of the listed block modules only, so offload hooks registered on
their submodules see the skipped blocks as not executed, and `remove()` restores the original methods.

Blocks must take the hidden states as their first argument (or `hidden_states=`) and return one tensor of the same
shape. A block that modifies its input in place would corrupt the stored span input; that is detected through the
tensor version counter and raises.

The policy is plain data (`BlockCachePolicy.to_dict()` / `from_dict()`, schema `block_step_cache_policy_v1`) so it
can later be derived from a block-influence diagnostic and saved per model and shape. Model facts, such as which blocks
are safe to cache, belong to the model's own code or policy, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

POLICY_SCHEMA = "block_step_cache_policy_v1"
REPORT_SCHEMA = "block_step_cache_report_v1"
DELTA_DTYPES = ("float32", "bfloat16", "float16", "same")


def parse_index_list(text: str) -> tuple[int, ...]:
    """Parse `"6,8,10-12"` into `(6, 8, 10, 11, 12)` (sorted, unique, nonnegative)."""
    values: set[int] = set()
    for item in (part.strip() for part in text.split(",")):
        if not item:
            raise ValueError(f"Empty item in index list {text!r}.")
        low, _, high = item.partition("-")
        start, stop = int(low), int(high) if high else int(low)
        if start < 0 or stop < start:
            raise ValueError(f"Invalid range {item!r} in {text!r}.")
        values.update(range(start, stop + 1))
    return tuple(sorted(values))


def parse_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Parse `"7-11,13"` into `((7, 11), (13, 13))`; each item is one span with its own stored update."""
    spans = []
    for item in (part.strip() for part in text.split(",")):
        low, _, high = item.partition("-")
        spans.append((int(low), int(high) if high else int(low)))
    return tuple(spans)


@dataclass(frozen=True)
class BlockCachePolicy:
    """Which block spans are skipped on which forwards.

    Args:
        spans: Inclusive `(first, last)` block indices. Spans must not overlap; each keeps one stored update.
        reuse_forwards: Zero-based indices of the model forwards (counted from attachment) that reuse the stored
            updates. Every other forward computes the spans and refreshes the updates it may still need.
        delta_dtype: Storage and addition dtype of the update: `"float32"` (default) adds it to the input in float32
            and casts back, `"same"` keeps the hidden-state dtype.
    """

    spans: tuple[tuple[int, int], ...]
    reuse_forwards: tuple[int, ...]
    delta_dtype: str = "float32"
    name: str | None = None
    notes: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        spans = tuple(sorted((int(a), int(b)) for a, b in self.spans))
        if not spans:
            raise ValueError("A block cache policy needs at least one span.")
        for (first, last), following in zip(spans, spans[1:] + ((None, None),)):
            if first < 0 or last < first:
                raise ValueError(f"Invalid span {(first, last)}.")
            if following[0] is not None and following[0] <= last:
                raise ValueError(f"Spans {(first, last)} and {following} overlap.")
        reuse = tuple(sorted({int(f) for f in self.reuse_forwards}))
        if not reuse or reuse[0] < 1:
            raise ValueError("`reuse_forwards` must be nonempty and start at forward 1 or later (0 always computes).")
        if self.delta_dtype not in DELTA_DTYPES:
            raise ValueError(f"`delta_dtype` must be one of {DELTA_DTYPES}, got {self.delta_dtype!r}.")
        object.__setattr__(self, "spans", spans)
        object.__setattr__(self, "reuse_forwards", reuse)

    def validate(self, num_blocks: int, protected_blocks=()) -> None:
        """Check the spans against a model's block count and the blocks its code marks as never cacheable."""
        for first, last in self.spans:
            if last >= num_blocks:
                raise ValueError(f"Span {(first, last)} is outside the {num_blocks} blocks.")
            blocked = sorted(set(range(first, last + 1)) & set(protected_blocks))
            if blocked:
                raise ValueError(f"Span {(first, last)} contains protected blocks {blocked}.")

    def to_dict(self) -> dict:
        return {"schema": POLICY_SCHEMA, "name": self.name, "spans": [list(s) for s in self.spans],
                "reuse_forwards": list(self.reuse_forwards), "delta_dtype": self.delta_dtype, "notes": self.notes}

    @classmethod
    def from_dict(cls, data: dict) -> BlockCachePolicy:
        if data.get("schema") != POLICY_SCHEMA:
            raise ValueError(f"Unsupported block cache policy schema {data.get('schema')!r}.")
        return cls(spans=tuple(tuple(s) for s in data["spans"]), reuse_forwards=tuple(data["reuse_forwards"]),
                   delta_dtype=data.get("delta_dtype", "float32"), name=data.get("name"),
                   notes=dict(data.get("notes") or {}))


class BlockStepCache:
    """Applies a `BlockCachePolicy` to `blocks` of `model` (use `apply_block_cache`)."""

    def __init__(self, model, blocks, policy: BlockCachePolicy):
        self.model = model
        self.blocks = list(blocks)
        self.policy = policy
        policy.validate(len(self.blocks))
        self.forward_index = -1
        self._reuse = set(policy.reuse_forwards)
        self._handles = []
        self._saved_forwards: dict[int, tuple[bool, object]] = {}
        self._delta: dict[tuple[int, int], object] = {}
        self._span_input: dict[tuple[int, int], object] = {}
        self._skipping: set[tuple[int, int]] = set()
        self.forwards: list[dict] = []

    # -- attachment ----------------------------------------------------------------------------------------------
    def attach(self) -> BlockStepCache:
        if self._handles:
            raise RuntimeError("The block cache is already attached.")
        self._handles.append(self.model.register_forward_pre_hook(self._begin_forward))
        for first, last in self.policy.spans:
            for index in range(first, last + 1):
                block = self.blocks[index]
                had_instance_forward = "forward" in block.__dict__
                self._saved_forwards[index] = (had_instance_forward, block.__dict__.get("forward"))
                block.forward = self._wrap(index, (first, last), block.forward)
        return self

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for index, (had_instance_forward, previous) in self._saved_forwards.items():
            block = self.blocks[index]
            if had_instance_forward:
                block.forward = previous
            else:
                del block.forward
        self._saved_forwards.clear()
        self._delta.clear()
        self._span_input.clear()
        self._skipping.clear()

    # -- execution -----------------------------------------------------------------------------------------------
    def _begin_forward(self, module, args):
        if self._span_input:
            raise RuntimeError(f"A cached span did not finish in forward {self.forward_index}: "
                               f"{sorted(self._span_input)}.")
        self.forward_index += 1
        self._skipping.clear()
        self.forwards.append({"forward": self.forward_index, "reused_spans": [], "missing_delta_spans": []})
        if self.forward_index not in self._reuse:
            # A computed forward: the stored updates are stale. A fresh one is kept only when the next forward reuses
            # it, so nothing is held outside the reuse windows.
            self._delta.clear()

    def _wrap(self, index, span, original):
        first, last = span

        def forward(*args, **kwargs):
            import torch

            hidden = args[0] if args else kwargs["hidden_states"]
            record = self.forwards[-1] if self.forwards else None
            if record is None:
                raise RuntimeError("Block cache blocks ran outside a forward of the attached model.")
            if index == first:
                delta = self._delta.get(span)
                if self.forward_index in self._reuse:
                    if delta is not None and delta.shape == hidden.shape and delta.device == hidden.device:
                        record["reused_spans"].append(list(span))
                        self._skipping.add(span)
                        with torch.no_grad():
                            if self.policy.delta_dtype == "same":
                                return hidden + delta
                            return (hidden.to(delta.dtype) + delta).to(hidden.dtype)
                    record["missing_delta_spans"].append(list(span))
                if self.forward_index + 1 in self._reuse:
                    self._span_input[span] = (hidden, hidden._version)
            elif span in self._skipping:
                return hidden
            output = original(*args, **kwargs)
            if index == last and span in self._span_input:
                span_input, version = self._span_input.pop(span)
                if span_input._version != version:
                    raise RuntimeError(f"Block span {span} modified its input in place; it cannot be cached.")
                if not isinstance(output, torch.Tensor) or output.shape != span_input.shape:
                    raise TypeError(f"Block {index} must return one tensor shaped like its hidden states.")
                with torch.no_grad():
                    if self.policy.delta_dtype == "same":
                        self._delta[span] = output - span_input
                    else:
                        dtype = getattr(torch, self.policy.delta_dtype)
                        self._delta[span] = output.to(dtype) - span_input.to(dtype)
            return output

        return forward

    # -- report --------------------------------------------------------------------------------------------------
    def report(self) -> dict:
        skipped = sum(last - first + 1 for record in self.forwards for first, last in record["reused_spans"])
        return {"schema": REPORT_SCHEMA, "policy": self.policy.to_dict(), "forwards_seen": len(self.forwards),
                "skipped_block_calls": skipped,
                "reuse_forwards_applied": [r["forward"] for r in self.forwards if r["reused_spans"]],
                "missing_delta": [r for r in self.forwards if r["missing_delta_spans"]]}


def apply_block_cache(model, blocks, policy: BlockCachePolicy, protected_blocks=()) -> BlockStepCache:
    """Attach `policy` to `blocks` (the model's ordered block list); returns the attached cache controller."""
    policy.validate(len(list(blocks)), protected_blocks)
    return BlockStepCache(model, blocks, policy).attach()
