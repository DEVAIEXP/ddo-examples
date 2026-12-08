# MiniMax-H3 — measurement details

[Back to comparison tables](minimax-h3.md).
Scenario links in those tables open the sections below; no local report download
is required to read the results.

**Labels and units:** read the [labels and memory glossary](glossary.md) before
comparing runtime names, phase timings, tracked totals or memory peaks.

## Workload and measurement scope

MiniMax-H3 `t2va` (text to video with audio), checkpoint `MiniMaxAI/MiniMax-H3`
snapshot `12253298adb81e36757eabebb81d2ba1c0cc70cc`, BF16. Only the components of
this workflow are used: `transformer`, `text_encoder`, `vae`, `audio_vae`, the
tokenizer, the processor and the two schedulers. Every component, including the
text encoder, loads from that checkpoint. The only modified weights are those of
the INT8 rows, converted locally from the same transformer.

The main workload is 1280×704, 124 frames (37 latent frames, 207 audio latents),
20 sigma grid points (19 transformer forwards), seed 2236370900, with the speech
close-up prompt:

```text
integrated_multimodal_description: Static medium close-up of a woman sitting at a kitchen table in soft morning window light, looking at the camera and speaking calmly in English about her plans for the day. Her face, hands and a steaming mug stay in frame; the background is a softly blurred kitchen. Only her voice and a faint room tone are heard.
```

The video is saved as H.264 at 24 fps with 32 kHz stereo AAC audio. The 864×480
history uses the same frame count, grid and seed with the default prompt of the
runners (the "dominoes" prompt):

```text
integrated_multimodal_description: Live-action overhead shot looking straight down at a polished dark wooden table under bright even studio light. Many white dominoes stand on end in tightly packed lines, and those lines are laid out so that together they form large block capital letters spelling "DIFFUSERS". At the start the camera is close in over the very first domino at the left end of the word, so only that domino and a few of its neighbours fill the frame. The dominoes spelling "DIFFUSERS" are the only text in the shot. [0s-0.8s] Everything is completely still and a single index finger rests lightly against the first standing domino. [0.8s-1.2s] The finger tips the first domino over and then lifts away out of the frame. [1.2s-4.0s] The dominoes topple one after another in one continuous chain that runs away along the lines, and at the same time the camera pulls straight back overhead at a steady slow speed, so that more and more of the layout comes into view as the falling chain travels through it. [4.0s-5.1s] All action is over. Every domino is lying flat, the camera has stopped moving, and the fallen white dominoes clearly spell "DIFFUSERS" across the dark table. Nothing moves and nothing else happens for the rest of the shot.

overall_soundscape: A quiet room tone for the first beat. A single soft tap as the finger tips the first domino over, then immediately a rapid cascade of sharp wooden clicks as each domino strikes the next, running away from the microphone in a steady quick rhythm. The cascade finishes as the last domino lands, leaving only the quiet room tone for the rest of the shot.

non_diegetic_music: No music during the first beat. A light playful pizzicato string figure enters as the chain starts falling and keeps pace with the cascade. Over the last second it resolves onto one clean final chord that lands on the last frame.
```

Environment for every row: Windows 10, RTX 3060 Ti 8 GiB, 64 GiB RAM, NVIDIA
driver 617.42, Python 3.12, Torch 2.12.1+cu132, Diffusers 0.43.0, Transformers
5.15.1, `PYTORCH_ALLOC_CONF=expandable_segments:True`, no standby purge. The
checkpoint was read from an NVMe drive. Each row is one run, executed with the
public runners in `scripts/minimax_h3/` and the MiniMax-H3 custom blocks; the
custom-block revision of each row is listed below. DDO and the allocator were
`0.1.0rc6`, measured on successive builds of that version as the rows were added.
The allocator changes between those builds are transport changes: the exact
recipe produced the same MP4 on the builds it ran on.

Denoise intervals use the runner's phase timer; the per-forward values come
from the denoise callback intervals. GPU memory is sampled every 0.1 s as
absolute `cudaMemGetInfo` usage; RAM is process RSS.

The 1280×704 runtime and feature rows were measured as one series with DDO and
allocator `0.1.0rc6` and custom blocks `3d177c7`, PCIe 4.0
x16 reported at the start of every run and an idle desktop. The INT8 rows used
`triton-windows` 3.7.1.post27. No VMM profile matched these shapes, so the BF16
transformer ran at its structural floor; the INT8 transformer always runs at its
own floor, without a profile.

## Windows 1280×704

<a id="hires-1280-official-leaf"></a>

### Official Diffusers Leaf, unmodified blocks

`scripts/minimax_h3/run_diffusers_leaf.py --width 1280 --height 704` with the
speech close-up prompt and no optimization option: streamed official leaf
offload for the text encoder and transformer, non-streamed Leaf video VAE.
Forwards took 192.62-351.28 s (first 286.01 s), irregular because the
whole-sequence feed-forward filled the 8 GiB GPU. The text encoding call took
43.34 s and the decode 410.66 s. The RSS peak of 57.01 GiB comes from the
memory-mapped transformer files.

A first run of the same command started with the GPU link at PCIe x8 and took
5798.41 s, with forwards of 229.59-357.26 s; it is not used. Its MP4 is
identical to the x16 run.

<a id="hires-1280-vmm-fast-unmodified"></a>

### `vmm_fast`, unmodified blocks

`scripts/minimax_h3/run_dynamic_modular_vmm.py --ddo-profile auto
--ddo-vmm-source-cache-gb 24.625 --ddo-vmm-source-registered-gb 24.625 --width
1280 --height 704` with the speech close-up prompt and no model option: native
VMM for the 64-layer text encoder (4 GiB resident ceiling) and the transformer,
native transport with a 24.625 GiB retained source cache, non-streamed Leaf
video VAE like the control. The MP4 is identical byte for byte to the Leaf
control.

This row was measured with the
[local budget ceiling](../user/runner-controls.md#local-budget-ceiling), on by
default on Windows with a 256 MiB reserve. Forwards took 117.01-117.99 s and the
GPU peaked at 7.76 GiB. The transformer report records 9433 refusals of pool
growth above the WDDM budget, 589 arena pages released under pressure, a
constant weight residency of 1.05 GB, and no fault failure or execution-plan
mismatch.

The other Windows 1280×704 `vmm_fast` rows were measured before the ceiling
existed. The ceiling acts only when the process would exceed the WDDM budget,
and none of them did: their highest process usage was 7.09 GB, with
SageAttention, against a budget of about 7.5 GB. The exact recipe, measured
again with the ceiling, wrote the same MP4 in 2213.58 s instead of 2231.94 s,
with no refusal. The official Leaf control and the saved SDNQ transformer do
not run on the native VMM pool, so the ceiling does not apply to them.

<a id="hires-1280-exact-recipe"></a>

### Exact recipe

The exact recipe of the [MiniMax-H3 guide](../user/minimax-h3.md#exact-recipe)
with `--width 1280 --height 704 --feed-forward-chunk-size 4096
--normalization-chunk-size 4096`. Forwards 110.83-112.14 s; denoise peak
6.43 GiB, full-run peak 6.93 GiB during decode. The MP4 is identical to an
earlier measurement of the same command on an earlier allocator build.

It differs from the Leaf control (PSNR Y 20.93 dB, SSIM Y 0.856). A kernel check
with random BF16 operands reproduced the cause: over 33,440 rows, the
feed-forward output linear (14,336 → 5,376) computed in 4,096-row chunks is
identical to the whole-sequence product for the eight full chunks and differs in
the 672-row last chunk by at most one BF16 rounding step (0.0625 at that
magnitude). The first feed-forward linear was identical in every chunk, and at
15,828 rows (864×480) both linears were identical.

<a id="hires-1280-int8"></a>

### Exact recipe + INT8 transformer

Exact recipe plus `--int8-transformer ROOT`, where `ROOT` holds a transformer
converted locally with `scripts/minimax_h3/convert_int8_transformer.py`. The
six linears of every block (query, key, value, output and
both feed-forward linears) use INT8 weights and INT8 activations after a
group-256 Hadamard rotation, with one float32 scale per output channel and 128
input columns on the weights and per row and 128 columns on the activations.
They run on Triton kernels of this repository; the first forward also selects
the matrix-multiplication tiling per weight shape and caches it on disk.

Forwards 92.09-94.69 s (first 94.13 s); denoise RSS 22.53 GiB. An earlier
version of the kernels took 94.4 s per forward with a 123.7 s first forward.

<a id="hires-1280-fast-recipe"></a>

### Fast recipe

Exact recipe plus `--transformer-attention flash-attn2 --block-cache-spans 3-16
--block-cache-reuse-forwards 7-14 --block-cache-delta-dtype same`. Computed
forwards 84.89-86.34 s, reuse forwards 61.35-61.40 s. The MP4 is identical to the
earlier measurement of the same command.

<a id="hires-1280-int8-fast"></a>

### Fast recipe + INT8 transformer

Fast recipe plus `--int8-transformer ROOT`. Computed forwards 66.32-68.37 s,
reuse forwards 47.56-49.50 s; GPU peak 7.08 GiB during denoise.

<a id="hires-1280-fast-sage"></a>

### Fast recipe, SageAttention

Fast recipe with `--transformer-attention sage` instead of `flash-attn2`. The
Diffusers backend `_sage_qk_int8_pv_fp16_cuda` came from the SageAttention
2.2.0 Windows wheel (`sageattention-2.2.0+cu130torch2.10.0andhigher.post6`, a
community build of the Apache-2.0
[thu-ml/SageAttention](https://github.com/thu-ml/SageAttention) source). Computed
forwards 68.94-70.61 s, reuse forwards 50.09-50.26 s; denoise and full-run GPU
peak 7.54 GiB. 112 block calls were skipped, as in the FlashAttention 2 run.

Before the run, a kernel check timed one attention call of the workload shape
(1 × 33,440 rows × 56 heads × 128 channels, BF16, median of 10 calls) and
compared 128 query rows against a float32 reference:

| Kernel | Latency (ms) | Relative L2 error |
| --- | ---: | ---: |
| PyTorch SDPA, memory-efficient | 1420.98 | 0.23% |
| FlashAttention 2 | 900.58 | 0.24% |
| SageAttention, INT8 query-key | 591.29 | 1.14% |

The same check with a constant offset added to some key channels, the case
SageAttention's key smoothing addresses, gave the same errors.

<a id="hires-1280-fast-sol-attn"></a>

### Fast recipe, Sol-Attn

Fast recipe with `--transformer-attention sol-attn` instead of `flash-attn2`:
the bundled Sol-Attn source (Triton backend, `tau=1.0`, `diag` threshold) in
blocks 1 to 49, FlashAttention 2 in block 0, 819 sparse attention calls. First
forward 72.50 s, other computed forwards 55.00-56.42 s, reuse forwards
40.56-40.69 s; GPU peak 6.95 GiB.

<a id="hires-1280-int8-fast-sage"></a>

### Fast recipe + INT8 transformer, SageAttention

Fast recipe + INT8 transformer with `--transformer-attention sage`. Computed
forwards 50.53-52.03 s except the third, 42.80 s; reuse forwards
36.25-37.61 s; GPU peak 7.47 GiB during denoise. DDO reported no fault failure
and no plan mismatch.

<a id="hires-1280-int8-fast-sol-attn"></a>

### Fast recipe + INT8 transformer, Sol-Attn

Fast recipe + INT8 transformer with `--transformer-attention sol-attn`. First
forward 50.43 s, third 31.85 s, other computed forwards 37.27-38.06 s; reuse
forwards 27.65-27.83 s; GPU peak 7.14 GiB during denoise. DDO reported no fault
failure and no plan mismatch, with 1,622 GPU prefetch hits.

<a id="hires-1280-sdnq-int8"></a>

### Saved SDNQ INT8 transformer, exact options

`scripts/minimax_h3/run_dynamic_modular_sdnq.py` with the options of the exact
recipe (the same saved AdaLN table, chunk sizes, RoPE option and resident VAE
decoder) and the transformer of `OzzyGT/MiniMax_H3_sdnq_dynamic_8bit` at
revision `6a7e67d658879eb0df9a093a42689e75e1891521`, SDNQ 0.2.7 (checkpoint
saved with 0.2.2). The checkpoint stores INT8 weights with one BF16 scale per
1,344 input columns after a group-256 Hadamard rotation, disables quantized
matrix multiplication (W8A16) and also quantizes the AdaLN projections and the
token refiner; the AdaLN-free class never loads those projections. Its
`norm_out.linear.bias` and `time_embedder.linear_2.bias` equal the original
tensors, so the saved AdaLN table of the exact recipe matched and was loaded.

The transformer runs on DDO's `sdnq_runtime` (backend `linear`, preset
`one_shot_fast`). Two calibration stages of two forwards each built and
validated the profile `minimax-h3-1280-sdnq-int8-exact`, which keeps 0 GiB
resident: without a profile, a short 864×480 run kept 5.0 GiB resident with
14.02 GiB of pinned host weights and took about 221 s per forward, because the
activations no longer fit. The text encoder used official Leaf offload, as in
the other SDNQ runners: encoding took 84.65 s and the RSS peak of 51.78 GiB
comes from its memory-mapped weights.

Forwards took 118.46-120.72 s. The denoise reached 8.00 GiB, the full card,
while the calibration stages peaked at 7.22 GiB during denoising; the forward
times stayed steady. Decode peaked at 7.61 GiB. The cause of the higher peak
was not investigated.

<a id="hires-1280-ref2va-exact"></a>

### `ref2va`, exact recipe (BF16)

`scripts/minimax_h3/run_dynamic_modular_vmm.py --workflow ref2va
--reference-image IMAGE --reference-audio AUDIO --prompt PROMPT` with the
exact recipe options and `--feed-forward-chunk-size 4096
--normalization-chunk-size 4096`, on the `transformer_ref` partition. One image
reference, normalized to 3680×2048 (2048-pixel short edge), and one music
reference truncated to the generated duration; the prompt follows the model's
six-section reference format. The media and the prompt are private.

The AdaLN table of the `transformer_ref` partition was loaded (1.11 s); an
earlier run with the same request had computed and saved it. Text encoding took
27.88 s (GPU peak 7.44 GiB); reference encoding 21.95 s. Forwards took
213.22-215.15 s (median 213.81 s). DDO reported no fault failure and no plan
mismatch, with 1,854 GPU prefetch hits. Video decode 80.58 s, GPU peak 7.30 GiB.

Two short runs of three grid points with the same request and 2048 or 1024-row
chunks took 214.79-216.57 s per forward.

<a id="hires-1280-ref2va-int8"></a>

### `ref2va`, exact recipe + INT8 transformer

The BF16 row plus `--int8-transformer ROOT`, where `ROOT/transformer_ref` holds
the `transformer_ref` partition converted with
`scripts/minimax_h3/convert_int8_transformer.py --subfolder transformer_ref` (300 quantized linears), and `--feed-forward-chunk-size 2048
--normalization-chunk-size 2048`. With 4096-row chunks the first two forwards
took 631.84 s and 476.83 s with the card full, and the run was stopped; a short
run with 2048-row chunks took 190.15 s and 177.76 s.

Text encoding took 27.64 s (GPU peak 7.46 GiB);
reference encoding 22.13 s. The AdaLN table was loaded. Forwards took
177.41-230.38 s (median 189.90 s); the last three took 215.6, 208.4 and
230.4 s. DDO reported no fault failure and no plan mismatch, with 1,854 GPU
prefetch hits. Video decode 83.17 s, GPU peak 7.73 GiB.

<a id="windows-864480-history"></a>

## Windows 864×480 history

Measured before the 1280×704 series, with the DDO and allocator candidates
listed above for each row.

### Exact optimizations

Each row adds one change to the row above it. The first seven rows use official
Diffusers leaf offload for the encoder and transformer; the last five use DDO
`vmm_fast` with native VMM for both. Row "`vmm_fast`, unmodified blocks" is the DDO
runtime alone, without any model optimization. All twelve MP4 files are
identical byte for byte, so every row in this section is an exact optimization.
🟢 ↓ and 🔴 ↑ compare each value with the first row of the table.

#### Full run

| Case | Transformer runtime | Text encoder route | VAE route | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](#row-1-official-leaf) | official leaf hooks | Leaf | Leaf | 1918.01 | 6.53 | 56.28 |
| [+ exact AdaLN precompute](#row-2a-adaln-precompute) | official leaf hooks | Leaf | Leaf | 1300.10&nbsp;🟢&nbsp;↓ | 6.00&nbsp;🟢&nbsp;↓ | 56.97&nbsp;🔴&nbsp;↑ |
| [+ read layers only, saved AdaLN table, streamed VAE](#row-2b-read-layers-saved-table) | official leaf hooks | Leaf | Leaf (streamed) | 1106.49&nbsp;🟢&nbsp;↓ | 6.00&nbsp;🟢&nbsp;↓ | 55.13&nbsp;🟢&nbsp;↓ |
| [+ AdaLN table loaded](#row-2e-table-loaded) | official leaf hooks | Leaf | Leaf (streamed) | 994.05&nbsp;🟢&nbsp;↓ | 6.01&nbsp;🟢&nbsp;↓ | 51.72&nbsp;🟢&nbsp;↓ |
| [+ decoded chunks in host memory](#row-2f-decoded-chunks) | official leaf hooks | Leaf | Leaf (streamed) | 982.67&nbsp;🟢&nbsp;↓ | 6.01&nbsp;🟢&nbsp;↓ | 51.72&nbsp;🟢&nbsp;↓ |
| [+ resident VAE decoder](#row-2g-resident-decoder) | official leaf hooks | Leaf | resident decoder | 958.23&nbsp;🟢&nbsp;↓ | 7.89&nbsp;🔴&nbsp;↑ | 51.73&nbsp;🟢&nbsp;↓ |
| [+ AdaLN-free transformer from the original checkpoint](#row-2i-adaln-free) | official leaf hooks | Leaf | resident decoder | 921.44&nbsp;🟢&nbsp;↓ | 7.86&nbsp;🔴&nbsp;↑ | 51.69&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`, unmodified blocks](#row-3-vmm-fast-unmodified) | vmm_fast_runtime | Native VMM | Leaf (streamed) | 852.94&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🔴&nbsp;↑ | 18.50&nbsp;🟢&nbsp;↓ |
| [`vmm_fast` + all optimizations above](#row-4a-vmm-fast-optimized) | vmm_fast_runtime | Native VMM | resident decoder | 780.13&nbsp;🟢&nbsp;↓ | 7.17&nbsp;🔴&nbsp;↑ | 17.13&nbsp;🟢&nbsp;↓ |
| [+ native transport and source cache](#row-4b-native-source-cache) | vmm_fast_runtime | Native VMM | resident decoder | 764.46&nbsp;🟢&nbsp;↓ | 7.16&nbsp;🔴&nbsp;↑ | 26.89&nbsp;🟢&nbsp;↓ |
| [+ frame-batched denormalization](#row-4c-denormalize-frames) | vmm_fast_runtime | Native VMM | resident decoder | 764.55&nbsp;🟢&nbsp;↓ | 6.05&nbsp;🟢&nbsp;↓ | 26.88&nbsp;🟢&nbsp;↓ |
| [+ RoPE without concatenation (exact recipe)](#row-4d-exact-recipe) | vmm_fast_runtime | Native VMM | resident decoder | 759.36&nbsp;🟢&nbsp;↓ | 6.05&nbsp;🟢&nbsp;↓ | 26.88&nbsp;🟢&nbsp;↓ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](#row-1-official-leaf) | 1549.06 | 81.53 | 6.53 | 55.89 |
| [+ exact AdaLN precompute](#row-2a-adaln-precompute) | 932.73&nbsp;🟢&nbsp;↓ | 49.09&nbsp;🟢&nbsp;↓ | 6.00&nbsp;🟢&nbsp;↓ | 55.32&nbsp;🟢&nbsp;↓ |
| [+ read layers only, saved AdaLN table, streamed VAE](#row-2b-read-layers-saved-table) | 881.12&nbsp;🟢&nbsp;↓ | 46.37&nbsp;🟢&nbsp;↓ | 6.00&nbsp;🟢&nbsp;↓ | 55.13&nbsp;🟢&nbsp;↓ |
| [+ AdaLN table loaded](#row-2e-table-loaded) | 789.54&nbsp;🟢&nbsp;↓ | 41.55&nbsp;🟢&nbsp;↓ | 6.01&nbsp;🟢&nbsp;↓ | 42.00&nbsp;🟢&nbsp;↓ |
| [+ decoded chunks in host memory](#row-2f-decoded-chunks) | 781.12&nbsp;🟢&nbsp;↓ | 41.11&nbsp;🟢&nbsp;↓ | 6.01&nbsp;🟢&nbsp;↓ | 42.00&nbsp;🟢&nbsp;↓ |
| [+ resident VAE decoder](#row-2g-resident-decoder) | 802.35&nbsp;🟢&nbsp;↓ | 42.23&nbsp;🟢&nbsp;↓ | 6.01&nbsp;🟢&nbsp;↓ | 42.00&nbsp;🟢&nbsp;↓ |
| [+ AdaLN-free transformer from the original checkpoint](#row-2i-adaln-free) | 779.94&nbsp;🟢&nbsp;↓ | 41.05&nbsp;🟢&nbsp;↓ | 6.01&nbsp;🟢&nbsp;↓ | 41.97&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`, unmodified blocks](#row-3-vmm-fast-unmodified) | 685.34&nbsp;🟢&nbsp;↓ | 36.07&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🔴&nbsp;↑ | 3.59&nbsp;🟢&nbsp;↓ |
| [`vmm_fast` + all optimizations above](#row-4a-vmm-fast-optimized) | 689.91&nbsp;🟢&nbsp;↓ | 36.31&nbsp;🟢&nbsp;↓ | 5.55&nbsp;🟢&nbsp;↓ | 3.62&nbsp;🟢&nbsp;↓ |
| [+ native transport and source cache](#row-4b-native-source-cache) | 682.27&nbsp;🟢&nbsp;↓ | 35.91&nbsp;🟢&nbsp;↓ | 5.55&nbsp;🟢&nbsp;↓ | 26.88&nbsp;🟢&nbsp;↓ |
| [+ frame-batched denormalization](#row-4c-denormalize-frames) | 681.60&nbsp;🟢&nbsp;↓ | 35.87&nbsp;🟢&nbsp;↓ | 5.55&nbsp;🟢&nbsp;↓ | 26.88&nbsp;🟢&nbsp;↓ |
| [+ RoPE without concatenation (exact recipe)](#row-4d-exact-recipe) | 676.26&nbsp;🟢&nbsp;↓ | 35.59&nbsp;🟢&nbsp;↓ | 5.76&nbsp;🟢&nbsp;↓ | 26.88&nbsp;🟢&nbsp;↓ |

#### VAE decode

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](#row-1-official-leaf) | 220.91 | 3.34 | 15.04 |
| [+ exact AdaLN precompute](#row-2a-adaln-precompute) | 221.47&nbsp;🔴&nbsp;↑ | 3.34 | 14.85&nbsp;🟢&nbsp;↓ |
| [+ read layers only, saved AdaLN table, streamed VAE](#row-2b-read-layers-saved-table) | 104.91&nbsp;🟢&nbsp;↓ | 3.54&nbsp;🔴&nbsp;↑ | 15.76&nbsp;🔴&nbsp;↑ |
| [+ AdaLN table loaded](#row-2e-table-loaded) | 105.53&nbsp;🟢&nbsp;↓ | 3.54&nbsp;🔴&nbsp;↑ | 19.48&nbsp;🔴&nbsp;↑ |
| [+ decoded chunks in host memory](#row-2f-decoded-chunks) | 104.86&nbsp;🟢&nbsp;↓ | 3.15&nbsp;🟢&nbsp;↓ | 19.87&nbsp;🔴&nbsp;↑ |
| [+ resident VAE decoder](#row-2g-resident-decoder) | 45.06&nbsp;🟢&nbsp;↓ | 7.89&nbsp;🔴&nbsp;↑ | 10.70&nbsp;🟢&nbsp;↓ |
| [+ AdaLN-free transformer from the original checkpoint](#row-2i-adaln-free) | 43.00&nbsp;🟢&nbsp;↓ | 7.86&nbsp;🔴&nbsp;↑ | 10.28&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`, unmodified blocks](#row-3-vmm-fast-unmodified) | 104.36&nbsp;🟢&nbsp;↓ | 4.30&nbsp;🔴&nbsp;↑ | 18.50&nbsp;🔴&nbsp;↑ |
| [`vmm_fast` + all optimizations above](#row-4a-vmm-fast-optimized) | 44.19&nbsp;🟢&nbsp;↓ | 7.16&nbsp;🔴&nbsp;↑ | 9.49&nbsp;🟢&nbsp;↓ |
| [+ native transport and source cache](#row-4b-native-source-cache) | 43.62&nbsp;🟢&nbsp;↓ | 7.16&nbsp;🔴&nbsp;↑ | 7.77&nbsp;🟢&nbsp;↓ |
| [+ frame-batched denormalization](#row-4c-denormalize-frames) | 43.51&nbsp;🟢&nbsp;↓ | 6.05&nbsp;🔴&nbsp;↑ | 7.87&nbsp;🟢&nbsp;↓ |
| [+ RoPE without concatenation (exact recipe)](#row-4d-exact-recipe) | 43.71&nbsp;🟢&nbsp;↓ | 6.05&nbsp;🔴&nbsp;↑ | 7.37&nbsp;🟢&nbsp;↓ |

These are differences between consecutive single runs, not isolated causal
effects. The exact AdaLN precompute replaced about 13 billion projection
parameters with a table of about 0.36 GB and cut the denoise from 1549.06 s to
932.73 s. Reading only the 51 text-encoder layers the pipeline uses shortened
encoding from 107.50 s to 83.84 s. The resident VAE decoder shortened decoding
from 104.86 s to 45.06 s. DDO `vmm_fast` alone took 852.94 s against 1918.01 s
for Leaf (-55.5%), with encoding 110.04 s → 28.05 s. The native transport with
a 24.625 GiB retained source cache shortened encoding from 21.74 s to 11.59 s.
Frame-batched denormalization lowered the decode GPU peak from 7.16 GiB to
6.05 GiB, and RoPE without concatenation saved about 0.3 s per forward.

<a id="row-1-official-leaf"></a>

### Row 1 — official Diffusers Leaf, unmodified blocks

`scripts/minimax_h3/run_diffusers_leaf.py` with no optimization flag; custom
blocks `569ea62`, which carry no numerical change from the Diffusers 0.43.0
modular pipeline. Text encoder and transformer use streamed official Diffusers
leaf offload, the video VAE non-streamed Leaf. Each component is loaded,
attached, run and released in its own phase, like the DDO runners.

The transformer reads its 61.7 GiB of weights through memory-mapped files, so
RSS grows with operating-system page-cache use (56.28 GiB peak). The first
forward took 169.3 s and the later forwards about 68 s, with three slower
forwards of 104-161 s; decode took 220.91 s.

<a id="row-2a-adaln-precompute"></a>

### Row 2a — exact AdaLN precompute

Adds `--precompute-adaln` (custom blocks `744bd5d`). Before the Leaf hooks are
attached, the AdaLN modulation of every block is computed once per timestep from
the original weights, and the 13.01 billion projection parameters are released.
Precompute took 19.69 s; later forwards fell from about 68 s to about 40 s and
became steady.

<a id="row-2b-read-layers-saved-table"></a>

### Row 2b — read layers only, saved AdaLN table, streamed VAE

Adds `--text-encoder-read-layers-only`, `--adaln-table PATH` (computed and saved
on first use) and `--vae-stream` (custom blocks `419d0b3`). The text encoder
keeps 51 of 64 layers, the layers up to the hidden state the pipeline reads, and
skips 6.34 billion parameters. Encoding took 83.84 s instead of 107.50 s.
The first forward fell from 183.4 s to 114.5 s because the shorter encoder read
less data and left more transformer pages cached; the later forwards were
unchanged.

<a id="row-2e-table-loaded"></a>

### Row 2e — AdaLN table loaded

The same command run again, so the table is loaded from the saved file
(0.37 s) instead of computed. The computation no longer pulls 24 GiB of
projection pages through the page cache, so the first forward fell from
114.5 s to 58.1 s and the denoise RSS peak from 55.13 GiB to 42.00 GiB.

<a id="row-2f-decoded-chunks"></a>

### Row 2f — decoded chunks in host memory

Adds `--vae-offload-decoded-chunks` (custom blocks `024d4ba`, Diffusers issue
#15119). Decoded frame chunks move to host memory as they are produced; the
decode GPU peak fell from 3.54 GiB to 3.15 GiB. The total change is within
run-to-run variation.

<a id="row-2g-resident-decoder"></a>

### Row 2g — resident VAE decoder

Replaces `--vae-stream` with `--vae-resident-decoder`: the video decoder and its
post-quantization convolution stay on the GPU without hooks. Decode took 45.06 s
instead of 104.86 s, with a 7.89 GiB absolute GPU peak during decode.

<a id="row-2i-adaln-free"></a>

### Row 2i — AdaLN-free transformer from the original checkpoint

Adds `--adaln-free-transformer` (custom blocks `db72945`). Inference loads the
unchanged original checkpoint with `MiniMaxH3SplitAdaLNTransformer3DModel`, which
skips the AdaLN projection tensors; the saved table is used instead. An earlier
measurement of this step read a cut text-encoder copy from another drive and was
slower in encoding for disk and cache reasons; it was replaced by this run, which
reads everything from the original snapshot.

<a id="row-3-vmm-fast-unmodified"></a>

### Row 3 — `vmm_fast`, unmodified blocks

`scripts/minimax_h3/run_dynamic_modular_vmm.py --ddo-preset auto` with no model
optimization (custom blocks `db72945`, whose default path equals the unmodified
blocks), streamed Leaf video VAE. The 64-layer text encoder uses native VMM under
a 4 GiB resident ceiling; the transformer uses `vmm_fast_runtime` with file-slice
transport and a calibrated 3.45 GiB resident profile. Encoding took 28.05 s
instead of 110.04 s, and the forwards about 36 s instead of about 68 s. DDO and
allocator `0.1.0rc6`.

<a id="row-4a-vmm-fast-optimized"></a>

### Row 4a — `vmm_fast` with all optimizations above

The DDO runner with `--text-encoder-read-layers-only --adaln-free-transformer
--adaln-table PATH --vae-resident-decoder --vae-offload-decoded-chunks` and
`--ddo-profile auto`. The calibrated profile chose the structural floor
(0.93 GiB resident): a 3.27 GiB ceiling measured the same forward time within
noise once the AdaLN projections were gone. DDO `0.1.0rc6`, file-slice
transport.

<a id="row-4b-native-source-cache"></a>

### Row 4b — native transport and retained source cache

Adds `--ddo-vmm-source-cache-gb 24.625 --ddo-vmm-source-registered-gb 24.625`,
which select the native transport with a retained host source cache for both DDO
components, with the default 0.625 GiB staging. Encoding fell from 21.74 s to
11.59 s; the forward time stayed within run-to-run variation. The process RSS
peak rose to 26.89 GiB because the cache holds weight pages in the process.

<a id="row-4c-denormalize-frames"></a>

### Row 4c — frame-batched denormalization

Adds `--vae-denormalize-frames 8` (custom blocks `a7e3574`, Diffusers issue
#15119): pixel denormalization runs on eight frames at a time instead of the whole
decoded video in float32. Decode GPU peak 7.16 → 6.05 GiB; decode time unchanged.

<a id="row-4d-exact-recipe"></a>

### Row 4d — RoPE without concatenation (exact recipe)

Adds `--rotary-without-concat` (custom blocks `9734c1e`, Diffusers issue #15401):
the rotary embedding is applied to the query and key in place during inference
instead of building concatenated temporaries. The forward fell by about 0.3 s.
The denoise GPU peak rose from 5.55 GiB to 5.76 GiB because the smaller
temporaries fragment the pool once more; the full-run peak (decode) is unchanged.
This is the exact recipe used by the later rows. The
command is in the [MiniMax-H3 guide](../user/minimax-h3.md#exact-recipe).

### Exact memory options outside the recipe

Both options below produced the same MP4 as the exact recipe and are kept as
opt-in controls. They were measured on the recipe before the RoPE change.

| Option | Denoise (s) | Average (s/forward) | Peak GPU in denoise (absolute, GiB) |
| --- | ---: | ---: | ---: |
| Recipe before RoPE change | 681.60 | 35.87 | 5.55 |
| `--feed-forward-chunk-size 4096` | 690.99 | 36.37 | 4.67 |
| `--feed-forward-chunk-size 4096 --inplace-residuals` | 689.55 | 36.29 | 4.46 |

Feed-forward chunking needs allocator `0.1.0rc6`. An earlier build uploaded the
feed-forward weights again for each chunk, and a forward took 37.41 s. In-place
residuals overwrite block inputs and cannot be combined with the block step cache.
`--normalization-chunk-size 4096` lowered the denoise peak by only 0.04 GiB at
this size. The high-resolution rows use both chunk sizes.

## Windows 864×480 — approximate options

These options change the output. Each row is compared with the exact recipe; quality
is judged visually on frames 0, 30, 60, 90 and 123 and with PSNR/SSIM of the
luma channel against the exact MP4. All four runs keep the composition, the
domino pips, the edges, the fall timing and the final word.

#### Full run

| Case | Attention | Step cache | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| [Exact recipe (default attention)](#row-4d-exact-recipe) | default | none | 759.36 | 6.05 | 26.88 |
| [FlashAttention 2](#approx-flash-attn2) | FlashAttention 2 | none | 643.13&nbsp;🟢&nbsp;↓ | 6.05 | 26.89&nbsp;🔴&nbsp;↑ |
| [Block step cache](#approx-block-cache) | default | blocks 3-16 @ forwards 7-14 | 681.44&nbsp;🟢&nbsp;↓ | 6.05 | 26.89&nbsp;🔴&nbsp;↑ |
| [Fast recipe (FlashAttention 2 + block step cache)](#approx-fast-recipe) | FlashAttention 2 | blocks 3-16 @ forwards 7-14 | 578.99&nbsp;🟢&nbsp;↓ | 6.05 | 26.90&nbsp;🔴&nbsp;↑ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Exact recipe (default attention)](#row-4d-exact-recipe) | 676.26 | 35.59 | 5.76 | 26.88 |
| [FlashAttention 2](#approx-flash-attn2) | 559.73&nbsp;🟢&nbsp;↓ | 29.46&nbsp;🟢&nbsp;↓ | 5.76 | 26.89&nbsp;🔴&nbsp;↑ |
| [Block step cache](#approx-block-cache) | 597.46&nbsp;🟢&nbsp;↓ | 31.45&nbsp;🟢&nbsp;↓ | 5.99&nbsp;🔴&nbsp;↑ | 26.88 |
| [Fast recipe (FlashAttention 2 + block step cache)](#approx-fast-recipe) | 496.02&nbsp;🟢&nbsp;↓ | 26.11&nbsp;🟢&nbsp;↓ | 5.99&nbsp;🔴&nbsp;↑ | 26.89&nbsp;🔴&nbsp;↑ |

VAE decode is unchanged by these options (43.55-44.04 s, 6.05 GiB GPU peak).

| Case | PSNR Y (dB) vs exact | SSIM Y vs exact |
| --- | ---: | ---: |
| FlashAttention 2 | 20.29 | 0.876 |
| Block step cache | 21.44 | 0.884 |
| Fast recipe | 19.13 | 0.842 |

FlashAttention 2 is exact math with a different summation order, so the sampled
trajectory diverges at domino level; PSNR here measures that divergence rather
than a visible loss. The fast recipe took 578.99 s, 23.8% less than the exact
recipe.

![Frames 0, 30, 60, 90 and 123; rows: exact recipe, block step cache, FlashAttention 2, fast recipe](../assets/minimax-h3/864x480-exact-cache-flash.jpg)

Rows from top to bottom: exact recipe, block step cache, FlashAttention 2, fast recipe.

<a id="approx-flash-attn2"></a>

### FlashAttention 2

Exact recipe plus `--transformer-attention flash-attn2` (FlashAttention 2.9.1
through the Diffusers attention backend; see [optional kernels](../user/kernels.md)).
An operator trace in a separate run counted only FlashAttention calls in the
transformer. A non-default kernel uses its own profile name; none was built, so
the transformer ran at the structural floor, the same 0.93 GiB resident budget as
the exact recipe. The forward fell from about 35.6 s to about 29.5 s.
Repeated runs produce the same MP4; it differs from the exact recipe because the
summation order changes. On the earlier recipe without frame-batched
denormalization and RoPE change, the median forward took 30.77 s with cuDNN
SDPA and 30.00 s with FlashAttention 2, against 35.91 s with default attention.

<a id="approx-block-cache"></a>

### Block step cache

Exact recipe plus `--block-cache-spans 3-16 --block-cache-reuse-forwards 7-14`
(the provisional `block_cache` module of this repository). In forwards 7 to 14,
blocks 3 to 16 are skipped and the update they produced in the previous computed
forward is added to the hidden state instead. A block-influence measurement on
four prompts found that the mid blocks change least between forwards in the
middle of the trajectory; the first, last and outlier blocks are never skipped.
Allocator `0.1.0rc6` resumes its execution plan after the skipped blocks.
A reuse forward took about 25.6 s instead of about 35.6 s. The first computed
forward after the window is about 0.6 s slower, for a reason not yet identified.
The float32 update adds about 0.23 GiB to the denoise peak.

<a id="approx-fast-recipe"></a>

### Fast recipe

FlashAttention 2 and the block step cache together. Computed forwards took about
29.2 s and reuse forwards about 21.3 s. The command is in the
[MiniMax-H3 guide](../user/minimax-h3.md#fast-recipe).

### Rejected and experimental options

- **Fewer Euler grid points** (15, 12 and 10): time scales with the number of
  forwards, but fallen dominoes lose their pips and surfaces flatten.
- **Second-order multistep sampler** (`sigma_2m`, removed): over-sharpened,
  "wet" surfaces and broken domino edges at 12 and 15 grid points.
- **Wider cache window** (forwards 6-15): 660.46 s, but some domino faces lose
  pips; kept as a candidate for a multi-prompt check.
- **Sol-Attn** (experimental): -22% per forward against FlashAttention 2 on a
  motion prompt, but it generated different content, not a faithful approximation.
  The 1280×704 [attention comparison](minimax-h3.md#attention-kernels) confirmed
  this on the speech prompt.
- **Whole-block `torch.compile`**: 1.03× on one resident block and not
  bitwise identical; not used.

## Windows other prompts and 1344×768

All rows use the exact recipe or the fast recipe with
`--feed-forward-chunk-size 4096 --normalization-chunk-size 4096`, custom blocks
`3d177c7`, DDO and allocator `0.1.0rc6`. The fast rows store the
cached update in BF16 (`--block-cache-delta-dtype same`); at 1344×768 a float32
update would add about 0.82 GB. The AdaLN table saved for the 864×480 workload is
reused: it depends on the timestep grid, not on the frame size. No profile was
built; the transformer ran at the structural floor. Allocator plan mismatches
were zero in every run, and computed-forward times varied by at most 2.8%
within a run.

<a id="hires-1344-dominoes"></a>

### 1344×768 dominoes

38,139 packed sequence rows per forward (2.41× the 864×480 workload). Exact:
forwards 139.43-141.00 s. Fast: computed forwards 105.69-106.73 s, reuse
forwards 76.36-76.61 s. The fast denoise peak of 7.56 GiB includes the cached
update and the kept span input (about 0.76 GiB in BF16).

<a id="hires-1280-dominoes"></a>

### 1280×704 dominoes

About 33,400 packed rows per forward. Exact: forwards 112.32-113.49 s. Fast:
computed forwards 85.81-87.84 s, reuse forwards 62.09-62.14 s. The final frames
of the exact and fast videos are almost identical, including the irregular
letters this size produced for this seed.

<a id="hires-1280-speech"></a>

### 1280×704 speech close-up

```text
integrated_multimodal_description: Static medium close-up of a woman sitting at a kitchen table in soft morning window light, looking at the camera and speaking calmly in English about her plans for the day. Her face, hands and a steaming mug stay in frame; the background is a softly blurred kitchen. Only her voice and a faint room tone are heard.
```

Exact forwards 111.10-113.53 s; fast computed 84.96-87.33 s, reuse 61.25-61.32 s.
Face, eyes, teeth and necklace are clean in the fast video at full resolution.
These are earlier measurements of the [exact recipe](#hires-1280-exact-recipe)
and [fast recipe](#hires-1280-fast-recipe) rows of the main workload, with the
same MP4 files.

<a id="hires-1280-motion"></a>

### 1280×704 handheld motion

```text
integrated_multimodal_description: Handheld tracking shot running beside a mountain biker racing down a steep dusty forest trail at high speed, jumping over roots and skidding through tight turns while dust and leaves fly. The camera shakes and pans quickly to follow him. Loud tire noise, gravel crunching and wind rushing past the microphone.
```

Exact forwards 110.30-112.17 s; fast computed 84.94-86.74 s, reuse 61.44-62.71 s.
Rider, bicycle and wheels stay coherent with natural motion blur; the jersey
design differs between the two videos.

<a id="hires-1280-ambient"></a>

### 1280×704 static ambient

```text
integrated_multimodal_description: Wide locked-off shot of a calm tropical beach at sunset, gentle waves rolling onto the sand, palm leaves swaying slightly in the breeze and a few birds gliding across an orange sky. No people. Soft continuous sound of waves and distant seagulls.
```

Exact forwards 110.97-112.28 s; fast computed 84.75-86.16 s, reuse 61.32-61.40 s.
Palm fronds, sun, horizon, waves and sky match; only bird positions and small
frond shapes differ.

<a id="linux-1280x704"></a>

## Linux 1280×704

The main workload and options of the Windows 1280×704 rows, measured on native
Linux with the benchmark controller (`benchmarks/run_benchmark.py --platform
linux --recipe minimax-h3-1280`) on the same machine: Ubuntu 26.04.1, RTX 3060
Ti 8 GiB, 64 GiB RAM, NVIDIA driver 615.71.09, Python 3.12, Torch 2.12.1+cu132,
Diffusers 0.43.0, Transformers 5.15.1, flash-attn 2.8.3, Triton 3.7.1,
`PYTORCH_ALLOC_CONF=expandable_segments:True`, custom blocks `97cf8ab`. The
controller confirmed PCIe 4.0 x16 at the start of every run, and DDO reported
no fault failure, plan mismatch or transport failure in any accepted row.

All rows used DDO and allocator `0.1.0rc6` (the Leaf control does not use
DDO). The families were measured on successive builds of that version; the
changes between them are the Linux build of the checked Torch bridge, recovery
reporting, and two memory-recovery fixes found on Linux, described below; the BF16 `ref2va` forward kept the same time across
them (162.25 s and 162.54 s per forward). No VMM profile matched these shapes,
so the BF16 transformer ran at its structural floor and the INT8 transformer at
its own floor.

<a id="linux-1280-official-leaf"></a>

### Linux: official Diffusers Leaf, unmodified blocks

The command of the [Windows row](#hires-1280-official-leaf). Forwards took
98.96-103.18 s (median 101.57 s); the denoise peaked at 7.68 GiB. Text encoding
took 16.32 s and the decode 535.48 s with a 3.83 GiB GPU peak. The RSS peak of
57.90 GiB comes from the memory-mapped transformer files.

<a id="linux-1280-vmm-fast-unmodified"></a>

### Linux: `vmm_fast`, unmodified blocks

The command of the [Windows row](#hires-1280-vmm-fast-unmodified). Forwards
took 87.14-90.69 s (median 87.33 s); the denoise peaked at 7.69 GiB. The MP4 is
identical byte for byte to the Linux Leaf control. Decode took 443.58 s with the
same Leaf video VAE as the control.

A first run with an earlier allocator build stopped with an out-of-memory error in the
second forward. Linux does not let a process exceed the device memory, and the
allocator's recovery released only the missing amount of its cached memory, so
the retried allocation still failed; on Windows the same run had continued past
the device budget. Allocator `0.1.0rc6` releases a 64 MiB margin above the missing
amount before retrying, and the row above was measured with it.

<a id="linux-1280-exact-recipe"></a>

### Linux: exact recipe

The command of the [Windows row](#hires-1280-exact-recipe). Forwards
85.64-86.72 s (median 86.50 s); denoise peak 5.95 GiB, full-run peak 6.36 GiB
during decode. A run of the same command in an earlier session produced the
same MP4.

<a id="linux-1280-int8"></a>

### Linux: exact recipe + INT8 transformer

The command of the [Windows row](#hires-1280-int8), with the same converted
checkpoint. Forwards 62.37-77.94 s: the first took 77.94 s, the third 62.37 s
and the others 67.58-67.91 s. Denoise RSS 22.64 GiB.

<a id="linux-1280-fast-recipe"></a>

### Linux: fast recipe

The command of the [Windows row](#hires-1280-fast-recipe). Computed forwards
84.38-84.85 s, reuse forwards 61.03-61.11 s.

<a id="linux-1280-int8-fast"></a>

### Linux: fast recipe + INT8 transformer

Computed forwards 60.75-66.79 s (third 60.75 s, others 66.06-66.79 s), reuse
forwards 47.62-47.69 s; GPU peak 6.55 GiB during denoise.

<a id="linux-1280-fast-sage"></a>

### Linux: fast recipe, SageAttention

Fast recipe with `--transformer-attention sage`. SageAttention 2.2.0 was built
from the official [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)
source for this machine; Windows used a community wheel. Computed forwards
67.89-68.32 s, reuse forwards 49.12-49.20 s; GPU peak 6.99 GiB.

<a id="linux-1280-fast-sol-attn"></a>

### Linux: fast recipe, Sol-Attn

Fast recipe with `--transformer-attention sol-attn`. First forward 70.25 s,
other computed forwards 54.94-55.93 s, reuse forwards 40.50-40.57 s; GPU peak
6.37 GiB.

<a id="linux-1280-int8-fast-sage"></a>

### Linux: fast recipe + INT8 transformer, SageAttention

Computed forwards 45.52-49.99 s (third 45.52 s), reuse forwards 35.62-35.85 s;
GPU peak 6.92 GiB.

<a id="linux-1280-int8-fast-sol-attn"></a>

### Linux: fast recipe + INT8 transformer, Sol-Attn

First forward 49.07 s, third 33.99 s, other computed forwards 36.01-36.84 s;
reuse forwards 26.75-26.87 s; GPU peak 6.54 GiB.

<a id="linux-1280-sdnq-int8"></a>

### Linux: saved SDNQ INT8 transformer, exact options

The command of the [Windows row](#hires-1280-sdnq-int8), same checkpoint
revision and SDNQ 0.2.7. The case first built and validated its own profile in
one calibration stage of 243.88 s, not included in the totals. Forwards
90.96-94.09 s (median 92.70 s); denoise peak 6.94 GiB. Text encoding with
official Leaf offload took 13.21 s.

<a id="linux-1280-sdnq-int8-fast"></a>

### Linux: saved SDNQ INT8 transformer, fast options

The SDNQ runner with the options of the fast recipe (FlashAttention 2 and the
block step cache). Its calibration stage took 234.59 s. Computed forwards
89.39-92.23 s, reuse forwards 65.66-65.79 s; denoise peak 7.29 GiB.

<a id="linux-1280-ref2va-exact"></a>

### Linux: `ref2va`, exact recipe (BF16)

The command of the [Windows row](#hires-1280-ref2va-exact) with the same
private media and prompt. The saved `transformer_ref` AdaLN table was loaded.
Text encoding took 21.65 s, reference encoding 16.06 s. Forwards
162.19-163.70 s (median 162.34 s); denoise peak 7.70 GiB. Video decode 77.90 s.

An earlier run with an earlier allocator build completed in 3222.24 s at 162.25 s per
forward but was rejected: one weight upload of the transformer could not get a
page of DDO's model arena and used a temporary copy, which counts as a fault
failure. The allocator kept memory released by PyTorch tensors in its cache
without giving it to the arena. Allocator `0.1.0rc6` releases that cached memory
for the arena, and both `ref2va` rows were measured with it.

<a id="linux-1280-ref2va-int8"></a>

### Linux: `ref2va`, exact recipe + INT8 transformer

The BF16 row plus the INT8 `transformer_ref` partition and 2048-row chunks, as
on Windows. Text encoding took 21.47 s, reference encoding 15.98 s. Forwards
133.35-136.33 s (median 135.69 s); denoise peak 7.69 GiB.

The first attempt in the same session stopped in its second forward with an
out-of-memory error: an INT8 matrix multiplication needed 502.7 MiB and the
allocator could free only enough for all but about 57 MiB. Other applications
held 0.53 GiB of GPU memory when that run started; the accepted run started at
0.34 GiB, after closing them. The failed attempt is kept with the session and
is not used.
