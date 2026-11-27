"""Read-only per-block influence probe for the MiniMax-H3 transformer (diagnostics only).

For every forward and every transformer block it records, separately for the video, audio and text rows of the
packed sequence:

* `relative_update`: ||h_out - h_in|| / ||h_in||, how much the block changes the residual stream;
* `token_cosine`: the mean over rows of cos(h_in, h_out), how little it turns it (1 = unchanged direction);
* `step_relative_change`: ||u_t - u_{t-1}|| / ||u_{t-1}|| for the block's update u = h_out - h_in against the previous
  forward, on a fixed row sample (512 seeded video rows by default, every audio and text row), how much the
  block's contribution changes between denoising steps. The previous updates stay on the device, about 0.7 GiB
  for 50 blocks.

Low `relative_update` across steps and prompts marks a candidate for depth pruning; low `step_relative_change`
marks a candidate for reusing the previous step's update (step caching). Both are approximations whose output must
be validated visually; measuring them is exact. The hooks only read tensors and never replace an output, so the
generated video is unchanged. Norms are accumulated in float32 over row chunks, so no full float32 copy of the
sequence is made; results are kept on the device and synchronized once per forward.
"""

from __future__ import annotations

import torch

# Blocks the H3-Tiny depth search removed from both MiniMax-H3 partitions (huggingface.co/H3-Tiny, 17B Pruned).
H3_TINY_REMOVED_BLOCKS = (6, 7, 8, 9, 10, 11, 13, 15)
MODALITIES = ("video", "audio", "text")


class BlockInfluenceProbe:
    def __init__(self, video_sample_rows: int = 512, chunk_rows: int = 2048, seed: int = 0):
        self.video_sample_rows = video_sample_rows
        self.chunk_rows = chunk_rows
        self.seed = seed
        self.forwards: list[dict] = []
        self._handles = []
        self._rows: dict[str, torch.Tensor] | None = None
        self._sample: dict[str, torch.Tensor] | None = None
        self._pending: list[list[torch.Tensor]] = []
        self._previous_update: dict[int, dict[str, torch.Tensor]] = {}

    # -- attachment -------------------------------------------------------------------------------------------------
    def attach(self, transformer) -> "BlockInfluenceProbe":
        self._handles.append(transformer.register_forward_pre_hook(self._before_forward, with_kwargs=True))
        self._handles.append(transformer.register_forward_hook(self._after_forward, with_kwargs=True))
        for index, block in enumerate(transformer.transformer_blocks):
            self._handles.append(block.register_forward_hook(self._block_hook(index), with_kwargs=True))
        return self

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._previous_update.clear()

    # -- hooks ------------------------------------------------------------------------------------------------------
    def _before_forward(self, module, args, kwargs):
        rows = {name: kwargs.get(f"{name}_indices") for name in MODALITIES}
        if any(value is None for value in rows.values()):
            raise ValueError("The probe needs video_indices, audio_indices and text_indices as forward keywords.")
        self._rows = rows
        if self._sample is None:
            # A fixed row sample per modality for the step-to-step comparison (all audio and text rows, a seeded
            # subset of the video rows), kept for every forward so the same rows are compared.
            generator = torch.Generator().manual_seed(self.seed)
            video = rows["video"].cpu()
            pick = torch.randperm(video.numel(), generator=generator)[: self.video_sample_rows].sort().values
            self._sample = {"video": video[pick].to(rows["video"].device), "audio": rows["audio"],
                            "text": rows["text"]}
        self._pending = []
        return None

    def _block_hook(self, index):
        @torch.no_grad()
        def hook(module, args, kwargs, output):
            hidden_in = args[0] if args else kwargs["hidden_states"]
            per_modality = []
            for name in MODALITIES:
                rows = self._rows[name]
                per_modality.extend(self._update_statistics(hidden_in[0], output[0], rows))
                sample = self._sample[name]
                # Kept in the stream dtype between forwards (about 15 MB per block for 512 video rows plus all audio
                # and text rows, about 0.7 GiB for 50 blocks); compared in float32.
                update = output[0].index_select(0, sample) - hidden_in[0].index_select(0, sample)
                previous = self._previous_update.get(index, {}).get(name)
                if previous is None:
                    per_modality.append(torch.full((), float("nan"), device=update.device))
                else:
                    previous_float = previous.float()
                    per_modality.append(torch.linalg.vector_norm(update.float() - previous_float)
                                        / torch.linalg.vector_norm(previous_float).clamp_min(1e-12))
                self._previous_update.setdefault(index, {})[name] = update
            self._pending.append(per_modality)
            return None  # never replaces the output

        return hook

    def _update_statistics(self, hidden_in, hidden_out, rows):
        """Relative update norm and mean row cosine over `rows`, accumulated in float32 over row chunks."""
        diff_squared = hidden_in.new_zeros((), dtype=torch.float32)
        in_squared = hidden_in.new_zeros((), dtype=torch.float32)
        cosine_sum = hidden_in.new_zeros((), dtype=torch.float32)
        for start in range(0, rows.numel(), self.chunk_rows):
            chunk = rows[start:start + self.chunk_rows]
            a = hidden_in.index_select(0, chunk).float()
            b = hidden_out.index_select(0, chunk).float()
            diff_squared += (b - a).square().sum()
            in_squared += a.square().sum()
            cosine_sum += torch.nn.functional.cosine_similarity(a, b, dim=-1).sum()
        return [diff_squared.sqrt() / in_squared.sqrt().clamp_min(1e-12), cosine_sum / max(rows.numel(), 1)]

    def _after_forward(self, module, args, kwargs, output):
        # One synchronization per forward: [blocks, modalities * 3] -> CPU.
        values = torch.stack([torch.stack(per_block) for per_block in self._pending]).cpu().tolist()
        record = {}
        for offset, name in enumerate(MODALITIES):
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
        for name in MODALITIES:
            update = [mean([forward[name]["relative_update"][b] for forward in self.forwards]) for b in range(blocks)]
            change = [mean([forward[name]["step_relative_change"][b] for forward in self.forwards])
                      for b in range(blocks)]
            ranked = sorted(range(blocks), key=lambda b: update[b])
            summary[name] = {"mean_relative_update": update, "mean_step_relative_change": change,
                             "lowest_update_blocks": ranked[:8]}
        lowest = summary["video"]["lowest_update_blocks"] if summary else []
        return {
            "schema": "minimax_h3_block_influence_v1",
            "forwards": self.forwards,
            "summary": summary,
            "video_sample_rows": self.video_sample_rows,
            "h3_tiny_removed_blocks": list(H3_TINY_REMOVED_BLOCKS),
            "h3_tiny_overlap_with_lowest_video_update": sorted(set(lowest) & set(H3_TINY_REMOVED_BLOCKS)),
        }
