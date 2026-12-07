"""Read-only per-block influence probe for the LTX-2.3 video transformer (diagnostics only).

An LTX-2.3 block takes and returns two residual streams, video (`hidden_states`) and audio (`audio_hidden_states`);
the text only enters through cross-attention. For every forward and every transformer block the probe records, for
each stream (first batch item):

* `relative_update`: ||h_out - h_in|| / ||h_in||, how much the block changes the stream;
* `token_cosine`: the mean over rows of cos(h_in, h_out), how little it turns it (1 = unchanged direction);
* `step_relative_change`: ||u_t - u_{t-1}|| / ||u_{t-1}|| for the block's update u = h_out - h_in against the previous
  forward, on a fixed row sample (512 seeded video rows by default, every audio row), how much the block's
  contribution changes between denoising steps.

Low `relative_update` across steps and prompts marks a candidate for depth pruning; low `step_relative_change`
marks a candidate for reusing the previous step's update (step caching). Both are approximations whose output must
be validated on the media; measuring them is exact. The hooks only read tensors and never replace an output, so the
generated video is unchanged. A block that changed its inputs in place (`--inplace-residuals`) would make the input
equal the output; that is refused, from the block's `inplace_residuals` flag and from an output sharing its input's
storage (the denoise runs in inference mode, where tensors carry no version counter). Norms are accumulated in float32
over row chunks; results stay on the device and are synchronized once per forward.
"""

from __future__ import annotations

import torch

STREAMS = (("video", "hidden_states"), ("audio", "audio_hidden_states"))


class LTXBlockInfluenceProbe:
    def __init__(self, video_sample_rows: int = 512, chunk_rows: int = 2048, seed: int = 0):
        self.video_sample_rows = video_sample_rows
        self.chunk_rows = chunk_rows
        self.seed = seed
        self.forwards: list[dict] = []
        self._handles = []
        self._sample: dict[str, torch.Tensor] | None = None
        self._pending: list[list[torch.Tensor]] = []
        self._previous_update: dict[int, dict[str, torch.Tensor]] = {}
        self._rows: dict[str, int] = {}

    # -- attachment -------------------------------------------------------------------------------------------------
    def attach(self, transformer) -> "LTXBlockInfluenceProbe":
        self._handles.append(transformer.register_forward_hook(self._after_forward))
        for index, block in enumerate(transformer.transformer_blocks):
            if getattr(block, "inplace_residuals", False):
                raise RuntimeError("The blocks update their streams in place; run the probe without "
                                   "--inplace-residuals.")
            self._handles.append(block.register_forward_hook(self._block_hook(index), with_kwargs=True))
        return self

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._previous_update.clear()

    # -- hooks ------------------------------------------------------------------------------------------------------
    @staticmethod
    def _inputs(args, kwargs):
        if args:
            raise ValueError("The probe expects the LTX block to be called with keyword streams.")
        return [kwargs[keyword] for _, keyword in STREAMS]

    def _block_hook(self, index):
        @torch.no_grad()
        def hook(module, args, kwargs, output):
            inputs = self._inputs(args, kwargs)
            if any(hidden_out.data_ptr() == hidden_in.data_ptr() for hidden_in, hidden_out in zip(inputs, output)):
                raise RuntimeError("A block changed its input streams in place; run the probe without "
                                   "--inplace-residuals.")
            if self._sample is None:
                generator = torch.Generator().manual_seed(self.seed)
                video_rows = inputs[0].shape[1]
                pick = torch.randperm(video_rows, generator=generator)[: self.video_sample_rows].sort().values
                self._sample = {"video": pick.to(inputs[0].device),
                                "audio": torch.arange(inputs[1].shape[1], device=inputs[1].device)}
                self._rows = {"video": video_rows, "audio": inputs[1].shape[1]}
            per_stream = []
            for (name, _), hidden_in, hidden_out in zip(STREAMS, inputs, output):
                hidden_in, hidden_out = hidden_in[0], hidden_out[0]  # first batch item
                per_stream.extend(self._update_statistics(hidden_in, hidden_out))
                sample = self._sample[name]
                update = hidden_out.index_select(0, sample) - hidden_in.index_select(0, sample)
                previous = self._previous_update.get(index, {}).get(name)
                if previous is None:
                    per_stream.append(torch.full((), float("nan"), device=update.device))
                else:
                    previous_float = previous.float()
                    per_stream.append(torch.linalg.vector_norm(update.float() - previous_float)
                                      / torch.linalg.vector_norm(previous_float).clamp_min(1e-12))
                self._previous_update.setdefault(index, {})[name] = update
            self._pending.append(per_stream)
            return None  # never replaces the output

        return hook

    def _update_statistics(self, hidden_in, hidden_out):
        """Relative update norm and mean row cosine, accumulated in float32 over row chunks."""
        diff_squared = hidden_in.new_zeros((), dtype=torch.float32)
        in_squared = hidden_in.new_zeros((), dtype=torch.float32)
        cosine_sum = hidden_in.new_zeros((), dtype=torch.float32)
        rows = hidden_in.shape[0]
        for start in range(0, rows, self.chunk_rows):
            a = hidden_in[start:start + self.chunk_rows].float()
            b = hidden_out[start:start + self.chunk_rows].float()
            diff_squared += (b - a).square().sum()
            in_squared += a.square().sum()
            cosine_sum += torch.nn.functional.cosine_similarity(a, b, dim=-1).sum()
        return [diff_squared.sqrt() / in_squared.sqrt().clamp_min(1e-12), cosine_sum / max(rows, 1)]

    def _after_forward(self, module, args, output):
        # One synchronization per forward: [blocks, streams * 3] -> CPU.
        values = torch.stack([torch.stack(per_block) for per_block in self._pending]).cpu().tolist()
        record = {}
        for offset, (name, _) in enumerate(STREAMS):
            record[name] = {
                "relative_update": [row[offset * 3] for row in values],
                "token_cosine": [row[offset * 3 + 1] for row in values],
                "step_relative_change": [None if row[offset * 3 + 2] != row[offset * 3 + 2] else row[offset * 3 + 2]
                                         for row in values],
            }
        self.forwards.append(record)
        self._pending = []
        return None

    # -- report -----------------------------------------------------------------------------------------------------
    def report(self) -> dict:
        blocks = len(self.forwards[0]["video"]["relative_update"]) if self.forwards else 0

        def mean(values):
            values = [value for value in values if value is not None]
            return sum(values) / len(values) if values else None

        summary = {}
        for name, _ in STREAMS:
            update = [mean([forward[name]["relative_update"][b] for forward in self.forwards]) for b in range(blocks)]
            change = [mean([forward[name]["step_relative_change"][b] for forward in self.forwards])
                      for b in range(blocks)]
            summary[name] = {
                "mean_relative_update": update,
                "mean_step_relative_change": change,
                "lowest_update_blocks": sorted(range(blocks), key=lambda b: update[b])[:8],
                "lowest_step_change_blocks": sorted((b for b in range(blocks) if change[b] is not None),
                                                    key=lambda b: change[b])[:8],
            }
        return {
            "schema": "ltx2_video_block_influence_v1",
            "forwards": self.forwards,
            "summary": summary,
            "rows": self._rows,
            "video_sample_rows": self.video_sample_rows,
        }
