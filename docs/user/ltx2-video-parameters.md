# LTX video parameters

The four public entries use canonical names only. Use the selected runner's
`--help` for its supported subset and [shared controls](runner-controls.md)
for lifecycle and reporting semantics.

## Interface scope by runner

| Controls | Minimal | Linear | Native VMM | SDNQ |
| --- | --- | --- | --- | --- |
| Generation, conditioning, custom blocks, LoRA, purge and reports | Yes | Yes | Yes | Yes |
| `--ddo-backend` | `vmm` | `linear` | `vmm` | `linear` |
| `--ddo-preset` | `auto` | Linear/compatibility presets | `auto` or `nvme_baseline` | Linear or leaf compatibility presets |
| Separate transformer `--model-path` | No | Yes | Yes | Yes |
| `--max-sequence-length`, `--reuse-rotary-embeddings` | No | Yes | Yes | Yes |
| Native capacities and execution backing reclaim | Yes | No | Yes | No |
| Chunking, phase modulation, compact timesteps and inplace residuals | No | Yes | Yes | No |
| Native text encoder (`--[no-]text-encoder-native-vmm`, encoder budget) | Yes | No | Yes | No |
| Other native encoder/VAE controls | No | No | Yes | No |
| `--bits` | No | No | No | Yes |
| `--metrics-level` | No | No | Yes | No |
| `--ddo-profile NAME`, `--build-ddo-profile` | No | Yes (linear capacity profile) | Yes (VMM residency profile, `NAME` or `auto`) | Yes (SDNQ capacity profile) |
| `--validate-ddo-profile` | No | No | No | Yes; validates a pending SDNQ profile with two steps and stops before decode. Requires `--ddo-profile`; excludes `--build-ddo-profile`. |

Unsupported options are rejected, including abbreviated names. Backend and
preset selection do not change the input audio or decode device automatically.

## Sources and generation

| Control | Purpose |
| --- | --- |
| `--distilled-model` | Defaults to `OzzyGT/LTX-2.3-Distilled-1.1`; BF16 pipeline/auxiliary source. Also supplies the BF16 transformer unless overridden; SDNQ selects its quantized transformer separately. |
| `--model-path` | Optional transformer-only override; auxiliary components still use `--distilled-model`. |
| `--custom-blocks` | Defaults to `elismasilva/ltx2.3_video_custom_blocks`; trusted model code, or a local development directory. |
| `--custom-blocks-revision` | Optional Hub branch, tag or commit; omission uses `main`. Does not switch a local clone. With `--local-files-only`, only the cached snapshot is available. |
| `--local-files-only` | False; require cached model/code files when enabled. Input-media URLs are separate. |
| `--prompt` | Defaults to `the man plays the guitar and sings on an old western town`. |
| `--image` | Defaults to the guitar image URL from the OzzyGT Diffusers examples dataset; accepts a path or URL. |
| `--audio`, `--use-audio-condition` | No default audio; conditioning is off. Enabling requires an explicit audio file. Accepts `--no-use-audio-condition`. |
| `--width`, `--height` | 1280 × 704; positive multiples of 32. |
| `--seconds`, `--frame-rate` | 5 seconds, 24 fps; finite positive values. |
| `--steps`, `--seed` | 8 steps, seed 43; distilled entries accept 1–8 steps. |
| `--max-sequence-length` | 256; positive text token limit in linear, VMM and SDNQ. |
| `--bits` | 8 in SDNQ; choose 4 or 8 for the corresponding saved transformer. Auxiliary components remain BF16. |
| `--lora`, `--lora-weight-name`, `--lora-revision`, `--lora-scale` | Optional transformer adapters; see [LoRA usage](ltx2-video.md#optional-lora) for repeated adapters and defaults. |

Input-audio conditioning and generated output audio are different. The default
image does not supply an audio file. Custom blocks execute trusted Python code.

## Native capacity and components

The VMM entry exposes the same DDO route/capacity and reclaim controls as the image entries.
Capacities use GiB; they are independent limits, not total GPU usage.

| Control | Default and meaning |
| --- | --- |
| `--ddo-backend`, `--ddo-preset` | `vmm`, `auto`; experimental native fast. `nvme_baseline` selects the protected NVMe route. |
| `--ddo-vmm-resident-weight-budget-gb` | Omitted: the saved VMM residency profile selected by `--ddo-profile`, otherwise DDO's structural floor (two execution slots plus 64 MiB). An explicit value is authoritative. Active transformer weight capacity (execution slots plus arena). |
| `--ddo-profile NAME\|auto` | Off. VMM residency profile for `vmm/auto`. `auto` names it `ltx23-video-<W>x<H>-<frames>f-<digest>` from resolution, frames and activation-relevant options (chunking, attention, phase/residual/timestep options, audio condition, sequence length). DDO adds model, machine RAM/VRAM and native library identity. |
| `--build-ddo-profile` | Off. With `--ddo-profile`: measure the denoise and stop before decode. Run it twice with `--steps 3`: build 1 measures the structural floor, build 2 the hardware ceiling; DDO keeps the ceiling only when the measured speedup reaches 2 % of the step per extra GiB and exceeds the builds' own step-to-step spread, otherwise the floor. Later runs with the same profile and no explicit budget use the result (the floor between the two builds). An explicit budget is refused during a build. |
| `--ddo-vmm-total-staging-gb` | Omitted: native fast uses 0.625 GiB total host staging; NVMe uses two 0.625 GiB slots. Explicit values specify total staging for either route. |
| `--ddo-vmm-source-cache-gb` | 0; native retained-source cache disabled. |
| `--ddo-vmm-source-registered-gb` | 0; native registered-source ceiling inherits the source-storage ceiling. |
| `--ddo-vmm-execution-backing-reclaim` | False; opt into reclaim of eligible idle execution backing under pressure. Requires `vmm/auto`; the environment variable does not enable it in public VMM entries. See [behavior and tradeoffs](runner-controls.md#execution-backing-reclaim). |
| `--text-encoder-native-vmm` | On for `vmm/auto` (Minimal and Native VMM entries), off otherwise: the Gemma text encoder is loaded through DDO's weight-aware loader with native component ownership. `--no-text-encoder-native-vmm` restores Diffusers leaf group offload. Requesting it on another route is rejected. |
| `--text-encoder-vmm-resident-weight-budget-gb` | 4 GiB with the native text encoder; encoder-only capacity, separate from the transformer ceiling. Two execution slots of the largest encoder component must fit (0.625 GiB is refused at attachment). Rejected when the native text encoder is off. |
| `--transformer-fp8-weight-only` | Off; load saved TorchAO FP8 weights. Requires native fast; defaults to `elismasilva/ltx2.3_video_fp8_distilled_transformer`. Override with `--model-path PATH_OR_ID`; does not convert BF16 weights. |
| `--int8-transformer [ROOT_OR_HUB_ID]` | Off; experimental. Load the transformer from `ROOT/transformer` of a local folder or Hub repository; without a value, `elismasilva/ltx2.3_int8_convrot256_g128`. Convert your own with `scripts/ltx2_video/convert_int8_transformer.py --output ROOT`. The attention and feed-forward linears of every block compute in INT8 (group-256 Hadamard rotation, one scale per 128 input columns) on the [INT8 Triton kernels](kernels.md#int8-linears-for-minimax-h3-and-ltx-video); needs the `kernels` extra. Requires native fast; runs at its structural floor without a VMM profile; rejects FP8, `--model-path`, LoRA and regional compilation. Changes the output; see the [INT8 guide](ltx2-video.md#int8-transformer-experimental). |
| `--release-pytorch-host-cache-before-transformer` | Off; request PyTorch host-cache release at the phase boundary. Separate from Windows standby purge and native source-cache capacity. |

VMM residency profile example (two builds, then reuse):

```powershell
python scripts/ltx2_video/run_dynamic_modular_vmm_distilled.py --ddo-backend vmm --ddo-profile auto --build-ddo-profile --steps 3 <workload arguments>
python scripts/ltx2_video/run_dynamic_modular_vmm_distilled.py --ddo-backend vmm --ddo-profile auto --build-ddo-profile --steps 3 <workload arguments>
python scripts/ltx2_video/run_dynamic_modular_vmm_distilled.py --ddo-backend vmm --ddo-profile auto <same workload arguments>
```

The build and use runs must share the workload arguments that `auto` digests;
DDO also reports a first-forward shape mismatch. The recorded benchmark recipes
keep their explicit 0.625 GiB budget until the profile is validated on GPU.

The native text encoder default comes from one Windows LTX 2.3 video 8 s
1280x704 pair with a cold standby cache in both runs: encoder phase 11.2 s
native versus 20.8 s leaf, total 321.3 s versus 329.7 s, identical output; the
native encoder raised that phase's absolute GPU peak from about 3.0 to 5.0 GB,
below the run's decode peak. It is a recipe default, not general acceptance.

Native API and transport selection are automatic. Source-cache settings apply
to native fast, not the protected NVMe runtime. Benchmark capacities are explicit
overrides rather than these defaults.

## Model computation

| Control | Default and meaning |
| --- | --- |
| `--reuse-rotary-embeddings` | True in linear, VMM and SDNQ; prepare generation-local RoPE once. Accepts `--no-reuse-rotary-embeddings`. |
| `--feed-forward-chunk-size` | 1024 in linear, 0 in VMM. Nonnegative token chunk size; 0 disables chunking. |
| `--normalization-chunk-size` | 1024 in linear, 0 in VMM. Nonnegative token chunk size; 0 disables chunking. |
| `--phase-modulation` | On in linear, off in VMM; use phase-local modulation buffers. Linear accepts `--no-phase-modulation`. |
| `--compact-timesteps` | On in linear, off in VMM; project spatially uniform video timesteps without the dense repeated representation. Unsupported layouts remain dense. Linear accepts `--no-compact-timesteps`. |
| `--inplace-residuals` | On in linear, off in VMM; reuse model-owned residual states in inference mode. Linear accepts `--no-inplace-residuals`. |
| `--frame-modulation` | Off; VMM and diagnostics entries. With `--compact-timesteps`, consume the per-frame modulation parameters by broadcasting over each frame's tokens instead of expanding them per token (three token-sized tensors per phase, 1.40 GiB at 1920x1056 with 241 frames). Same elementwise operations and dtype; bit-exact in CPU block tests. Requires custom blocks providing `enable_frame_modulation`; part of the `auto` profile name only when enabled. Not yet validated on the GPU. |

These are custom-block computation options, not generic DDO presets. Preserve
the exact choices when comparing measurements. Compilation and experimental
fused RMS/rotary kernels belong in the [diagnostics entry](../developer/diagnostics.md).

## Decode and output

| Control | Default and meaning |
| --- | --- |
| `--decode-device` | `cpu`; choose `cuda:0` explicitly for GPU decoding. |
| `--stream-video-decode` | Off; temporal window decoding requires `--decode-device cuda:0`. |
| `--video-decoder` | With `--stream-video-decode`, LTX Video runners default to `exact-streaming`. It processes the whole sequence in temporal order without window seams or overlap recomputation. It requires custom blocks that export `LTX2VideoExactStreamingDecoderStep` and a VAE without decoder timestep conditioning. Use `--video-decoder streaming-tiles` when VRAM is tight. It decodes overlapping temporal windows and blends them. |
| `--vae-leaf-offload` | Off, VMM only; requires GPU streaming. Audio VAE and vocoder routes stay separate. |
| `--output-type` | `video`, VMM only; `latent` skips output decoding and cannot be combined with streaming. |
| `--output-dir` | `outputs/ddo_modular_video`, or `outputs/ddo_modular_sdnq_video` for SDNQ. |

## Lifecycle and reports

All four entries expose `--purge-before-run`, `--purge-after-text-encoder`,
`--purge-before-transformer` and `--purge-after-run`, with negative forms.
Omission inherits DDO environment/preset policy; it does not force purge off.
See [Windows standby purge](runner-controls.md#windows-standby-purge).

| Control | Default and meaning |
| --- | --- |
| `--memory-monitor` | `rss`; `full` additionally collects USS and can add overhead. |
| `--release-pytorch-host-cache-before-vae` | Linear runner only: on by default for DDO linear presets on native Linux; off on Windows, WSL and compatibility/off routes. Releases unused PyTorch pinned host blocks after transformer retirement and before loading the VAE. Use `--no-release-pytorch-host-cache-before-vae` to disable, or the positive flag to enable explicitly. The dedicated official Leaf runner is unchanged. |
| `--metrics-level` | 2 in VMM; accepts 0/1/2. Level 2 records public DDO component snapshots. |
| `--show-profile` | Off; display the component profile. |
| `--show-metrics`, `--save-metrics` | Both on; display observations and save JSON. |
| `--dry-run` | Off; print a phase plan without weights, network or CUDA. |
| `--help` | List the selected entry's arguments without generating video. |

Display/save switches accept their `--no-...` forms. Phase observations do not
prove GPU completion or local VRAM placement. CPU parser checks do not establish
GPU or performance acceptance.

Host-cache release uses DDO's public cleanup helper and completes pending device
transfers before releasing unused host blocks. It preserves live tensors and
native source storage. It is separate from Windows standby purge. Reports contain
the release status, elapsed time, host-allocator counters and process RSS before
and after the call where available. Its time is included in the tracked total
and recorded as a separate event before decode. Profile calibration ends before
this boundary. The native Linux default has CPU contract coverage and completed
one 8-second One Shot Fast measurement with output identical to the Leaf control.
Other presets and hardware require separate validation.
## Video self-attention backend

`--trace-attention-operators` (off by default) profiles the PyTorch attention
operators observed during denoising and records them in the metrics; it is a
diagnostic and adds profiler finalization time.

All LTX video runners accept `--video-self-attention` with `default`,
`flash-attn2`, `sol-attn`, or `cudnn`. The default preserves the model's
configured attention. `flash-attn2` uses the optional external FlashAttention 2
package. `sol-attn` uses Triton Sol-Attn (`diag`, `tau=1.0`) and uses
FlashAttention 2 for the first transformer block. `cudnn` keeps PyTorch scaled
dot-product attention but sets the backend priority to flash, cuDNN,
memory-efficient, math; it needs no extra package. PyTorch builds without
flash attention, such as the Windows wheels, then use cuDNN attention for
eligible inputs instead of the memory-efficient kernel, and fall back to the
remaining backends when cuDNN is not eligible. These choices apply only to
eligible video self-attention. Audio, cross-attention, and masked or perturbed calls retain
their original routes. Saved metrics include per-layer dispatch counts.

Install the optional FlashAttention 2 wheel as described in [Setup](setup.md).
For Sol-Attn, the examples include the reviewed source in `kernels/sol_attn`.
All LTX video entries use the same lazy loader on Windows, native Linux and WSL;
no separate Sana checkout, `.pth` or `PYTHONPATH` is needed. Install the optional
dependencies using [Sol-Attn setup](setup.md#optional-sol-attn-for-ltx-video).
The bundled Sana revision is
[`781e834`](https://github.com/NVlabs/Sana/commit/781e8341fb3b29d3aea5d50265772e9619340b66).
The selected GPU validation used the VMM Distilled runner on an RTX 3060 Ti.
Sol-Attn accepts dynamic token counts and requires CUDA BF16 video attention
with head dimension 128 and the upstream Triton backend. The current
[Windows and Linux benchmark](../benchmarks/ltx23-video.md) includes the
1280×704, 8-second workload. Shared loading across runners does not establish
GPU acceptance for every runtime, shape or GPU architecture. The vendored-copy
integration is checked in CPU tests separately from the recorded upstream-source
GPU measurements.
