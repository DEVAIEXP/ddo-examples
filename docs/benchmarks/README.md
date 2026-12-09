# Benchmark overview

Compare measured runtime, latency and memory for LTX 2.3 image, LTX 2.3
video/audio, Qwen Image 2.1 and MiniMax-H3 video/audio. Results are grouped by platform and workload;
no universal ranking is implied. Start with the Windows summaries below, then
open a model's results for native Linux, WSL, attention and precision comparisons.

| Model | Main comparison | Phase measurements | Measurement details |
| --- | --- | --- | --- |
| LTX 2.3 image | [Results and recommendations](ltx23-image.md) | [Phase measurements](ltx23-image-phases.md) | [Scenario details](ltx23-image-details.md) |
| LTX 2.3 video | [Results and recommendations](ltx23-video.md) | [Phase measurements](ltx23-video-phases.md) | [Scenario details](ltx23-video-details.md) |
| Qwen Image 2.1 | [Results and recommendations](qwen-image-21.md) | [Phase measurements](qwen-image-21-phases.md) | [Scenario details](qwen-image-21-details.md) |
| MiniMax-H3 video | [Results and recommendations](minimax-h3.md) | [Phase measurements](minimax-h3-phases.md) | [Scenario details](minimax-h3-details.md) |
| Stable Diffusion XL | [Results and recommendations](sdxl.md) | [Phase measurements](sdxl-phases.md) | [Scenario details](sdxl-details.md) |

See the [benchmark gallery](gallery.md) for one validated output per model.

**Before reading the tables:** see the [labels and memory glossary](glossary.md)
for runtime labels, denoise/decode scope, tracked totals and GPU/RAM peaks.

For Windows and native Linux measurements that add one model optimization per
case, see [cumulative model features](model-features.md). This family does not
replace the runtime comparisons below; each series names its own control. Qwen Linux VAE
features reduced decode peak from 7.66 GiB to 2.77 GiB with bands 256 and no
direct padding, preserving the exact PNG. The Windows nine-case series is also
complete: the same branch reduced decode peak from 8.00 GiB to 3.20 GiB.
These are decoder-phase peaks, not full-run peaks. Output checks and
recommendations remain with each platform's feature results.

## Windows BF16 comparison

Selected RC5 observations on an **RTX 3060 Ti 8 GiB / 64 GiB RAM**, using
NVIDIA driver **617.42** and default PyTorch SDPA. Rows are selected individual
runs. Preset names identify the
transformer preset: `one_shot_fast` and `low_ram_safe` use `linear_runtime`,
`vmm_fast` uses `vmm_fast_runtime`, and `nvme_baseline` uses `vmm_runtime`.
The dedicated official Leaf control uses Diffusers hooks; its equivalent DDO
compatibility route is `diffusers_leaf_offload_compat`. See scenario details
for the actual component routes and profile or budget.

🟢 ↓ marks a lower value than the first row of the same table; 🔴 ↑ marks a
higher value. Equal displayed values have no arrow. Lower memory and shorter
latency are separate priorities, not a single ranking.

Times are seconds. GPU peaks are sampled **absolute driver usage**, RAM peaks
are process **RSS**, both in **GiB**, over the tracked run. Tracked total excludes
calibration, command startup and downloads. Denoise and other phase intervals can be nested;
do not sum them to reconstruct total. See [metric definitions](glossary.md).

**VAE decode** reports the recorded decoder interval, excluding VAE loading,
cleanup and file saving. For video it also excludes audio decoding. Conversion
or postprocessing inside the recorded call remains included. Modular Qwen
denoise includes CPU latent readback. See each model's measurements for exact
phase boundaries.

**Full run** includes all tracked phases, including loading, encoding,
denoising, decoding, cleanup, conversion and saving. The memory columns below
are full-run peaks, not denoising or decoder peaks. Open the model's tables for
separate phase peaks. Do not add phase peaks or nested timings.

### LTX video — 1280×704, 8 seconds, 193 frames, 8 steps

This series uses guitar image and audio conditioning, seed 43 and CUDA
exact-streaming decode. Official Leaf and VMM Fast use a resident video VAE;
the linear presets use Leaf VAE. DDO cases purge standby memory only before
the transformer; the Leaf control uses no purge. Chunking, fused/reused RoPE,
phase modulation, compact timesteps, in-place residuals and compilation are
disabled. See the [8-second measurements and route details](ltx23-video.md#windows-bf16-8-second-pressure-workload).

| Preset | Denoise (s) | Average (s/step) | Video VAE decode (s) | Full run latency (s) | Full run peak GPU (absolute, GiB) | Full run peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 364.72 | 45.59 | 18.95 | 419.42 | 8.00 | 41.31 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 337.33&nbsp;🟢&nbsp;↓ | 42.17&nbsp;🟢&nbsp;↓ | 19.10&nbsp;🔴&nbsp;↑ | 404.31&nbsp;🟢&nbsp;↓ | 8.00 | 50.27&nbsp;🔴&nbsp;↑ |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 401.50&nbsp;🔴&nbsp;↑ | 50.19&nbsp;🔴&nbsp;↑ | 18.83&nbsp;🟢&nbsp;↓ | 460.31&nbsp;🔴&nbsp;↑ | 8.00 | 42.32&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 327.42&nbsp;🟢&nbsp;↓ | 40.93&nbsp;🟢&nbsp;↓ | 18.43&nbsp;🟢&nbsp;↓ | 388.46&nbsp;🟢&nbsp;↓ | 7.76&nbsp;🟢&nbsp;↓ | 33.01&nbsp;🟢&nbsp;↓ |

All four rows use DDO and allocator 0.1.0rc6; `vmm_fast` also applies the WDDM
local budget ceiling, and all four MP4s are byte-identical. On VMM Fast, cuDNN
SDPA, FlashAttention 2 and Sol-Attn took 281.34 s, 276.55 s and 220.34 s to
denoise versus 327.42 s for their SDPA control, with user-accepted Sol visual
quality. The cumulative model features, through frame modulation, lowered
denoising to 297.98 s with the same output. The experimental INT8
transformer lowered the tracked total to 326.75 s with SDPA and 219.38 s with
Sol. See the [Windows video attention results](ltx23-video.md#windows-video-attention)
and [INT8 results](ltx23-video.md#windows-int8).

### LTX image — 1280×704, 8 steps

Distilled BF16, seed 43, CFG 1/rescale 0.7 and PAG disabled. VMM Fast uses
native VMM for the encoder and VAE; the other rows use Leaf for both.
VMM Fast and NVMe use standby purges at startup and before the transformer;
the other rows use no purge.

The separate [process reuse measurement](ltx23-image.md#windows-warm-process)
took 69.36 s for two preparations, two generations and one final decode/save.
It is not a single-image latency; the second attachment took 3.21 s versus
10.77 s for the first.

The separate [saved SDNQ INT4 pair](ltx23-image.md#windows-sdnq-int4)
completed in 52.13 s with Leaf and 26.31 s with DDO, producing identical
PNGs within the pair. These sequential observations include different prompt
warm states; they are not a matched warm-state speed guarantee.

| Preset | Denoise (s) | Average (s/step) | VAE decode (s) | Full run latency (s) | Full run peak GPU (absolute, GiB) | Full run peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Official Leaf](ltx23-image-details.md#windows-leaf) | 47.47 | 5.93 | 1.09 | 76.40 | 7.12 | 28.76 |
| [`one_shot_fast`](ltx23-image-details.md#windows-linear) | 13.64&nbsp;🟢&nbsp;↓ | 1.70&nbsp;🟢&nbsp;↓ | 1.17&nbsp;🔴&nbsp;↑ | 48.55&nbsp;🟢&nbsp;↓ | 7.41&nbsp;🔴&nbsp;↑ | 27.20&nbsp;🟢&nbsp;↓ |
| [`low_ram_safe`](ltx23-image-details.md#windows-low-ram) | 39.38&nbsp;🟢&nbsp;↓ | 4.92&nbsp;🟢&nbsp;↓ | 0.96&nbsp;🟢&nbsp;↓ | 82.56&nbsp;🔴&nbsp;↑ | 7.08&nbsp;🟢&nbsp;↓ | 47.50&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](ltx23-image-details.md#windows-native) | 12.30&nbsp;🟢&nbsp;↓ | 1.54&nbsp;🟢&nbsp;↓ | 0.68&nbsp;🟢&nbsp;↓ | 37.02&nbsp;🟢&nbsp;↓ | 7.69&nbsp;🔴&nbsp;↑ | 27.38&nbsp;🟢&nbsp;↓ |
| [`nvme_baseline`](ltx23-image-details.md#windows-nvme) | 33.91&nbsp;🟢&nbsp;↓ | 4.24&nbsp;🟢&nbsp;↓ | 1.02&nbsp;🟢&nbsp;↓ | 69.54&nbsp;🟢&nbsp;↓ | 7.10&nbsp;🟢&nbsp;↓ | 25.90&nbsp;🟢&nbsp;↓ |

VMM Fast had the shortest tracked total, and its denoise was 1.33 s shorter than
One Shot Fast. In the matched VMM Fast attention comparison, denoise times
differed by at most 0.06 s. FlashAttention 2 had the shortest tracked total
at 36.80 s, against 37.02 s for SDPA and 37.11 s for cuDNN. These single
observations do not establish a repeatable speedup; alternate outputs differed.
See [image results](ltx23-image.md#windows-bf16) and
[phase measurements](ltx23-image-phases.md#windows-bf16).
The VAE phases have different boundaries across routes; compare their
recorded load, decode and cleanup scope rather than treating them as identical
isolated decoder measurements.
### Qwen Image 2.1 — 1024×1024, 20 steps

| Preset | Denoise (s) | Average (s/step) | VAE decode (s) | Full run latency (s) | Full run peak GPU (absolute, GiB) | Full run peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Official Diffusers Leaf](qwen-image-21-details.md#windows-1024-leaf-control) | 87.81 | 4.39 | 2.16 | 104.66 | 8.00 | 18.97 |
| [`one_shot_fast`](qwen-image-21-details.md#windows-1024-one-shot-fast) | 53.82&nbsp;🟢&nbsp;↓ | 2.69&nbsp;🟢&nbsp;↓ | 2.61&nbsp;🔴&nbsp;↑ | 66.08&nbsp;🟢&nbsp;↓ | 8.00 | 21.85&nbsp;🔴&nbsp;↑ |
| [`low_ram_safe`](qwen-image-21-details.md#windows-1024-low-ram-safe) | 65.53&nbsp;🟢&nbsp;↓ | 3.28&nbsp;🟢&nbsp;↓ | 5.46&nbsp;🔴&nbsp;↑ | 85.58&nbsp;🟢&nbsp;↓ | 8.00 | 27.03&nbsp;🔴&nbsp;↑ |
| [`nvme_baseline`](qwen-image-21-details.md#windows-1024-nvme-baseline) | 64.86&nbsp;🟢&nbsp;↓ | 3.24&nbsp;🟢&nbsp;↓ | 5.31&nbsp;🔴&nbsp;↑ | 76.77&nbsp;🟢&nbsp;↓ | 8.00 | 18.97 |
| [`vmm_fast`](qwen-image-21-details.md#windows-1024-vmm-fast-native-vae) | 49.66&nbsp;🟢&nbsp;↓ | 2.48&nbsp;🟢&nbsp;↓ | 1.52&nbsp;🟢&nbsp;↓ | 60.05&nbsp;🟢&nbsp;↓ | 8.00 | 18.17&nbsp;🟢&nbsp;↓ |

Base BF16, seed 42 and guidance 1, without model-specific optimizations,
including single-frame VAE decode, and no standby purge. The Leaf control runs
the same staged custom-block phases as the DDO rows. VMM Fast uses a native
encoder and BF16 native VAE; the other rows use Leaf for both. See the
[Qwen runtime results](qwen-image-21.md#windows-10241024-bf16-runtime-control)
and [phase measurements](qwen-image-21-phases.md#windows-10241024-bf16-runtime-control).

In the separate VMM Fast attention comparison, cuDNN SDPA took 57.56 s
versus 60.05 s with default SDPA, a 4.1% reduction in one run per case.
The PNG pixels differed. See the [Qwen attention results](qwen-image-21.md#transformer-joint-attention-on-vmm-fast).

These configured pipeline results do not isolate the effect of VMM, establish
an advantage over a matched `torch.compile` setup, or certify other models.
Native Linux, WSL, lower-RAM, VAE-route and quantization comparisons remain in
their separate groups. [Hardware and environment limits](hardware.md).

The [Linux Qwen 1024-square Leaf control](qwen-image-21.md#linux-10241024-bf16-runtime-control)
took 70.23 s with PyTorch expandable segments enabled, reaching 7.36 GiB
absolute GPU usage and 19.08 GiB process RSS.
With the same allocator configuration, Linux Qwen `one_shot_fast` took
67.51 s and reached 21.51 GiB peak RSS. Low RAM Safe took 71.60 s and
reached 22.41 GiB peak RSS. All three PNGs were byte-identical.
Linux Qwen VMM Fast with native encoder and VAE took 53.98 s, with
18.27 GiB peak RSS and the same PNG as those three controls.
Its cuDNN SDPA variant took 55.06 s, compared with 53.98 s for default
SDPA, and produced different RGB pixels.

### MiniMax-H3 video and audio — 1280×704, 124 frames, 20 grid points

Speech close-up prompt, seed 2236370900, Diffusers 0.43.0 and DDO/allocator
`0.1.0rc6`. The 33 B transformer and the 33 B text
encoder are streamed in every row. The first two rows use unmodified custom
blocks and write the same MP4 file; the later rows add model options on DDO.

| Case | Denoise (s) | Average (s/forward) | VAE decode (s) | Full run latency (s) | Full run peak GPU (absolute, GiB) | Full run peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Official Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) (reference) | 4528.90 | 238.36 | 410.66 | 5004.75 | 8.00 | 57.01 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 2229.77&nbsp;🟢&nbsp;↓ | 117.36&nbsp;🟢&nbsp;↓ | 382.76&nbsp;🟢&nbsp;↓ | 2658.55&nbsp;🟢&nbsp;↓ | 7.76&nbsp;🟢&nbsp;↓ | 26.87&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`, exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 2114.09&nbsp;🟢&nbsp;↓ | 111.27&nbsp;🟢&nbsp;↓ | 81.56&nbsp;🟢&nbsp;↓ | 2231.94&nbsp;🟢&nbsp;↓ | 6.93&nbsp;🟢&nbsp;↓ | 26.91&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`, fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) (approximate) | 1429.82&nbsp;🟢&nbsp;↓ | 75.25&nbsp;🟢&nbsp;↓ | 81.57&nbsp;🟢&nbsp;↓ | 1550.76&nbsp;🟢&nbsp;↓ | 6.93&nbsp;🟢&nbsp;↓ | 26.92&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`, fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) (approximate, experimental) | 1131.42&nbsp;🟢&nbsp;↓ | 59.55&nbsp;🟢&nbsp;↓ | 81.90&nbsp;🟢&nbsp;↓ | 1249.68&nbsp;🟢&nbsp;↓ | 7.08&nbsp;🟢&nbsp;↓ | 26.86&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`, fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) (approximate, experimental) | 860.00&nbsp;🟢&nbsp;↓ | 45.26&nbsp;🟢&nbsp;↓ | 81.24&nbsp;🟢&nbsp;↓ | 979.11&nbsp;🟢&nbsp;↓ | 7.47&nbsp;🟢&nbsp;↓ | 26.86&nbsp;🟢&nbsp;↓ |

Without model options both runtimes filled the 8 GiB GPU and forwards became
irregular. The exact recipe adds exact custom-block options, including
feed-forward and normalization chunking that keep the activations inside the
card; at this size its video differs from Leaf by BF16 rounding in the last
feed-forward chunk. The fast recipe adds FlashAttention 2 and a block step
cache; the INT8 transformer computes the block linears in INT8. Both change the
video at content level. Replacing FlashAttention 2 with SageAttention shortened
the fast recipe by a further 17.0-21.7% and kept the scene; Sol-Attn was faster
but generated a different scene. The reference-guided `ref2va` workflow, with one image
reference, took about twice the `t2va` time per forward (213.81 s with BF16,
189.90 s with the INT8 transformer), because the image enters the sequence
twice. See the [MiniMax-H3 results](minimax-h3.md), including the frames, the
`ref2va` rows and the earlier 864×480 workload.

## Choose a route or optimization

Use the model's recommendations rather than choosing a preset by name alone.
Transformer speed, encoder memory and decoder capacity can favor different
component strategies. A shorter denoise does not necessarily mean a shorter
pipeline. Do not combine the fastest phases from different runs into an
unmeasured pipeline result.

Runtime tables keep default SDPA and disable model-specific optimizations.
Attention comparisons vary the transformer attention on VMM Fast; model
features and saved precision formats remain separate comparisons. Operator
tracing runs separately from timed measurements. Each model's measurement
details describe its workload, component routes and comparison limits.

### What the measurements support

| Model / priority | What the selected measurements support | Tables |
| --- | --- | --- |
| LTX image / one-shot speed | VMM Fast had the shortest tracked total on Windows and Linux. On Linux RC5, `vmm_fast` took 31.44 s, `one_shot_fast` 38.77 s, official Leaf 47.55 s and `low_ram_safe` 56.34 s. The separate cuDNN and FlashAttention 2 comparisons took 30.15 s and 29.99 s overall. Their displayed denoise intervals were 0.73 s and 0.70 s longer than default SDPA; the lower totals came from other phases. | [LTX image](ltx23-image.md) |
| LTX video / one-shot speed | VMM Fast had the shortest tracked total in the Windows, native Linux and WSL 8-second runtime sets. On Linux, VMM Fast took 320.17 s, Leaf 329.11 s, One Shot Fast 350.74 s and Low RAM Safe 346.48 s. VMM Fast also had the lowest peak RSS at 33.02 GiB. All four Linux MP4s were byte-identical. | [LTX video](ltx23-video.md) |
| Qwen / runtime choice | On the Windows 1024-square recipe, `vmm_fast` with a native encoder and native VAE had the shortest tracked total and lowest peak process RSS. | [Qwen](qwen-image-21.md) |
| MiniMax-H3 / 33 B video on 8 GiB | On Windows at 1280×704, `vmm_fast` with unmodified blocks took 2658.55 s versus 5004.75 s for official Leaf with the same MP4, staying inside the card through the local budget ceiling. With the exact custom-block optimizations it took 2231.94 s; the denoise is compute-bound at about 111 s per forward. The approximate fast recipe took 1550.76 s, and 979.11 s with the experimental INT8 transformer and SageAttention. On native Linux, where the unmodified blocks fit the card, `vmm_fast` took 2140.30 s versus 2488.02 s for Leaf with the same MP4, the exact recipe 1748.64 s and the fast recipe with INT8 and SageAttention 932.62 s. | [MiniMax-H3](minimax-h3.md) |
| Lower process RAM for Windows video | `vmm_fast` has the lowest peak process RSS in the BF16 8-second runtime comparison at 33.01 GiB; the INT8 transformer lowers it to 27.14 GiB. | [Video Windows](ltx23-video.md#windows-bf16-8-second-pressure-workload) |
| Decoder capacity | Prefer the measured component route for the workload. A resident VAE can avoid weight transfers when it fits; Leaf offload and supported tiling are alternatives under memory pressure. Weight offloading does not eliminate activation memory. Video defaults to exact-streaming decode; tiling is an explicit fallback. | [Image phases](ltx23-image-phases.md), [Video decoder controls](../user/ltx2-video-parameters.md), [Qwen routes](qwen-image-21.md) |
| LTX video / INT8 transformer | On Windows, the experimental INT8 transformer cut the tracked total by 15.9%, 18.4% and 22.1% versus BF16 with default SDPA, FlashAttention 2 and Sol-Attn on the same build, and peak RSS by 5.86 GiB. With Sol it took 219.38 s versus 388.46 s for BF16 with SDPA. INT8 output differs from BF16 (PSNR Y 33.44 to 36.16 dB against BF16 with the same attention). On Linux it cut the tracked total by 20.2%, 19.7% and 24.9%, and peak RSS by 5.92 GiB; with Sol it took 194.42 s versus 320.17 s for BF16 with SDPA (PSNR Y 34.31 to 35.37 dB against BF16 with the same attention). | [Windows INT8](ltx23-video.md#windows-int8), [Linux INT8](ltx23-video.md#linux-int8) |
| WSL | LTX Image VMM Fast and `wsl_compat` took 286.57 s and 330.23 s versus 464.88 s for official Leaf, with identical PNGs and more peak GPU memory. LTX Image cuDNN and FlashAttention 2 denoised in 76.45 s and 79.86 s versus 83.87 s for SDPA; sequential WSL variation limits this comparison. The current LTX Video VMM Fast SDPA control took 700.53 s versus 883.64 s for Leaf and 1960.70 s for `wsl_compat`, across separate configurations/sessions. In the matched VMM Fast attention pair, Sol took 600.55 s overall and 359.22 s to denoise versus 700.53 s and 461.95 s for SDPA, with user-accepted visual quality. Qwen VMM Fast and `wsl_compat` took 220.29 s and 226.38 s versus 407.83 s for Leaf, with the same absolute GPU peak. Qwen cuDNN SDPA took 8.34 s longer than its SDPA control. | [LTX Image WSL](ltx23-image.md#wsl-bf16), [video WSL](ltx23-video.md#wsl-bf16), [Qwen WSL](qwen-image-21.md#wsl-10241024-bf16-runtime-control) |

These are single workload observations, not causal allocator-only or low-RAM
hardware guarantees. Text encoding can dominate global RAM even when denoise RAM
falls. Compare phase peaks and total separately; scenario links inside each table
provide the relevant limitations.

For Linux video attention on VMM Fast, the separate Sol-Attn measurement took
204.05 s to denoise and 258.72 s overall, versus 266.20 s and 320.17 s for
default SDPA. FlashAttention 2 took 312.48 s overall and cuDNN SDPA 320.21 s.
Sol is approximate attention; its output differs from SDPA (PSNR Y 23.89 dB).
See the [Linux attention comparison](ltx23-video.md#linux-video-attention).
The WSL Sol pair is also complete, with user-accepted visual quality; its
new SDPA control is distinct from the earlier dense-attention comparison.

See [metric definitions](glossary.md), [presets](../user/presets.md) and
[reproduction](reproduction.md).

`low_ram_safe` did not have the lowest global RSS in the Windows tables.
Its name does not certify operation on low-RAM hardware. The separate LTX Image
[pre-VAE purge pair](ltx23-image.md#low_ram_safe-pre-vae-purge) did not improve
decode or total latency, and peak RSS was nearly unchanged. Keep purge disabled
for this recipe.
Purge benefits are workload-dependent and should not be generalized to every
runtime. Windows standby purge is not used on native Linux or WSL.

`nvme_baseline` remains an experimental alternative with manual recipes.
It did not beat VMM Fast in these Windows image measurements and is not part
of the primary video runtime series. Further hardware-specific evaluation
is needed before recommending it over the primary runtimes. This does not
remove the protected route.

Reclaim is not enabled in these reference recipes; the selected segmented-backing
measurements do not establish a repeatable benefit. Heavier workloads require
separate evaluation.

## Reproduce and interpret the results

Use the [benchmark controller](reproduction.md) to preview commands, calibrate
missing compatible profiles and run the selected model/family. Completed,
verified cases can be resumed from a session manifest; calibration time is
separate from inference time. Platform environments and budgets are distinct.
See [hardware and platform limits](hardware.md) before copying a recipe.

The eight-second video workload deliberately creates pressure on this 8 GiB
GPU. Weight residency and transfer behavior matter more under pressure; the
same duration on a larger GPU need not show the same differences. These
comparisons measure configured pipelines, not an isolated allocator effect,
and do not establish an advantage over a matched `torch.compile` setup.

- [Runtimes and presets](../user/presets.md)
- [Metric definitions](glossary.md)
- [Reproduction guide](reproduction.md)
