# MiniMax-H3 benchmarks

[Test hardware and platform limits](hardware.md).
Watch the generated videos on the [samples page](minimax-h3-samples.md).

MiniMax-H3 generates video with synchronized audio, from text (`t2va`) or guided
by reference media ([`ref2va`](#ref2va)). Its transformer and
its Qwen3-VL text encoder each have about 33 billion BF16 parameters, so on the
tested 8 GiB GPU both are streamed from host memory during every run. These are
Windows and native Linux measurements on the same machine; WSL was not measured.

Times are seconds. GPU peaks are sampled absolute driver usage, and RAM peaks
are process RSS, both in GiB. See the [measurement glossary](glossary.md).
🟢 ↓ marks a lower value and 🔴 ↑ marks a higher value than the first row of
the same table; in the tables of other prompts each fast row is compared with
the exact row above it. Equal displayed values have no arrow.

**Full run** includes all tracked phases: component loading and setup, text
encoding, AdaLN table preparation, denoising, video and audio decoding, cleanup
and MP4 saving. It excludes command startup and downloads. Peaks cover the full
tracked run.

**Denoising** reports the recorded sampling interval, including weight transfers
and scheduler work. MiniMax-H3 counts `--steps` as sigma grid points: 20 grid
points run 19 transformer forwards, so the average divides the denoise
interval by 19 forwards.

**VAE decode** reports the video decoder interval only. It excludes VAE loading,
attachment, cleanup, audio decoding and MP4 saving. Detailed setup and output
phases are available in the [phase measurements](minimax-h3-phases.md); nested
intervals must not be added to their aggregates.

## Workload

The benchmark workload is 1280×704, 124 frames (about 5.2 s at 24 fps), 20 grid
points, seed 2236370900, with a speech close-up prompt listed in the
[measurement details](minimax-h3-details.md#workload-and-measurement-scope).
1280×704 is a 16:9 size close to the 1344×768 canvas the model was trained
around; width and height must be multiples of 32. The pipeline default is 50
steps; 20 grid points is the measured recipe. Earlier measurements at 864×480
are kept as [history](#windows-864480-history).

## Windows 1280×704 — runtime comparison

Both rows run the unmodified custom blocks, without any model option: the
official Diffusers Leaf control, and DDO `vmm_fast` with native VMM for the text
encoder and transformer. Both write the same MP4 file, byte for byte.

#### Full run

| Case | Transformer runtime | Text encoder route | VAE route | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | official leaf hooks | Leaf | Leaf | 5004.75 | 8.00 | 57.01 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | vmm_fast_runtime | Native VMM | Leaf | 2658.55&nbsp;🟢&nbsp;↓ | 7.76&nbsp;🟢&nbsp;↓ | 26.87&nbsp;🟢&nbsp;↓ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | 4528.90 | 238.36 | 8.00 | 55.00 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 2229.77&nbsp;🟢&nbsp;↓ | 117.36&nbsp;🟢&nbsp;↓ | 7.76&nbsp;🟢&nbsp;↓ | 26.86&nbsp;🟢&nbsp;↓ |

#### VAE decode

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | 410.66 | 5.79 | 15.10 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 382.76&nbsp;🟢&nbsp;↓ | 5.30&nbsp;🟢&nbsp;↓ | 15.63&nbsp;🔴&nbsp;↑ |

Without model options, each transformer block computes its feed-forward over
all of the about 33,400 sequence rows at once. With Leaf the GPU filled up to
8.00 GiB, above the device budget Windows grants the process (about 7.5 GB), and
forwards were irregular at 192.62-351.28 s. `vmm_fast` keeps its new GPU memory
below that budget with the
[local budget ceiling](../user/runner-controls.md#local-budget-ceiling), on by
default on Windows: it peaked at 7.76 GiB and its forwards stayed at
117.01-117.99 s. DDO took 46.9% less time and less than half the process RSS:
Leaf reads the transformer through memory-mapped files, so the operating-system
page cache counts in its RSS. Text encoding took 10.70 s instead of 43.34 s.

The Leaf time on Windows reflects this 8 GiB card, not the Leaf offload
itself. Above the budget, the NVIDIA driver's default system-memory fallback
moves GPU memory to system RAM, and the forwards slow down. With that fallback
disabled, the same Leaf run reached 139.31 s in its second forward, then ran out
of memory in the third. On native Linux, where no per-process budget applies and
less GPU memory was already in use (0.47 GiB instead of 1.03 GiB), the same Leaf
run fit the card and took about 101 s per forward. On Windows, default attention
adds about 26 s per forward (see
[Windows and Linux per forward](#windows-and-linux-per-forward)). PyTorch's
default allocator is not aware of the WDDM budget; DDO's VMM allocator keeps
the process inside it, which is why `vmm_fast` completes on Windows without
paging.

### Runtimes without a MiniMax-H3 row

There is no MiniMax-H3 runner for DDO's linear runtime, so `one_shot_fast`,
`low_ram_safe` and the `nvme_baseline` → `vmm_runtime` route have no row for
this model. They were left out on purpose, not measured and rejected:

- **`one_shot_fast`** keeps whole modules resident and pins host copies of
  the rest. The denoise of this model is compute-bound: at 1280×704 a forward
  computes for about 111 s, while streaming the roughly 40 GB of BF16
  transformer weights takes about 2 s and overlaps with the computation. More
  resident weight therefore cannot save much time, and it takes the device
  memory the activations need. The saved SDNQ transformer, which runs on the
  same linear runtime, shows the effect: without a profile it kept 5.0 GiB
  resident and a forward at 864×480 took about 221 s; its calibrated profile
  kept 0 GiB resident.
- **`low_ram_safe`** targets process memory rather than speed. `vmm_fast`
  already reduces it: with `--ddo-vmm-source-cache-gb 0
  --ddo-vmm-source-registered-gb 0`, the 864×480 exact recipe peaked at
  15.13 GiB RSS instead of 26.88 GiB, in 768.91 s instead of 759.36 s, with the
  same MP4 (DDO and allocator `0.1.0rc6`).

## Windows 1280×704 — model features on DDO

The first row is the `vmm_fast` run above. Each following row names what it
runs on top of it:

- **Exact recipe:** the exact custom-block options of the
  [MiniMax-H3 guide](../user/minimax-h3.md#exact-recipe) plus
  `--feed-forward-chunk-size 4096 --normalization-chunk-size 4096`, which keep
  the activations inside the card.
- **INT8 transformer** (experimental): the six linears of every transformer
  block compute in INT8 with a locally converted checkpoint; see
  [INT8 transformer](../user/minimax-h3.md#int8-transformer-experimental).
- **Fast recipe:** FlashAttention 2 and the block step cache, which skips
  blocks 3 to 16 in forwards 7 to 14.

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 2658.55 | 7.76 | 26.87 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 2231.94&nbsp;🟢&nbsp;↓ | 6.93&nbsp;🟢&nbsp;↓ | 26.91&nbsp;🔴&nbsp;↑ |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 1889.37&nbsp;🟢&nbsp;↓ | 6.95&nbsp;🟢&nbsp;↓ | 26.86&nbsp;🟢&nbsp;↓ |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 1550.76&nbsp;🟢&nbsp;↓ | 6.93&nbsp;🟢&nbsp;↓ | 26.92&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 1249.68&nbsp;🟢&nbsp;↓ | 7.08&nbsp;🟢&nbsp;↓ | 26.86&nbsp;🟢&nbsp;↓ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 2229.77 | 117.36 | 7.76 | 26.86 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 2114.09&nbsp;🟢&nbsp;↓ | 111.27&nbsp;🟢&nbsp;↓ | 6.43&nbsp;🟢&nbsp;↓ | 26.89&nbsp;🔴&nbsp;↑ |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 1770.78&nbsp;🟢&nbsp;↓ | 93.20&nbsp;🟢&nbsp;↓ | 6.58&nbsp;🟢&nbsp;↓ | 22.53&nbsp;🟢&nbsp;↓ |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 1429.82&nbsp;🟢&nbsp;↓ | 75.25&nbsp;🟢&nbsp;↓ | 6.86&nbsp;🟢&nbsp;↓ | 26.91&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 1131.42&nbsp;🟢&nbsp;↓ | 59.55&nbsp;🟢&nbsp;↓ | 7.08&nbsp;🟢&nbsp;↓ | 22.54&nbsp;🟢&nbsp;↓ |

#### VAE decode

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 382.76 | 5.30 | 15.63 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 81.56&nbsp;🟢&nbsp;↓ | 6.93&nbsp;🔴&nbsp;↑ | 9.16&nbsp;🟢&nbsp;↓ |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 82.59&nbsp;🟢&nbsp;↓ | 6.94&nbsp;🔴&nbsp;↑ | 9.61&nbsp;🟢&nbsp;↓ |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 81.57&nbsp;🟢&nbsp;↓ | 6.93&nbsp;🔴&nbsp;↑ | 9.20&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 81.90&nbsp;🟢&nbsp;↓ | 6.93&nbsp;🔴&nbsp;↑ | 9.20&nbsp;🟢&nbsp;↓ |

The average of the fast rows mixes computed forwards and forwards that reuse the
cached blocks. Computed forwards took 84.89-86.34 s with BF16 and 66.32-68.37 s
with INT8; reuse forwards 61.35-61.40 s and 47.56-49.50 s. The per-forward
values are host callback intervals: in both INT8 runs one early interval was
shorter (78.06 s and 56.42 s) without a matching change in the denoise total.

### Output against the Leaf control

| Case | PSNR Y (dB) vs Leaf | SSIM Y vs Leaf |
| --- | ---: | ---: |
| `vmm_fast`, unmodified blocks | identical | identical |
| Exact recipe | 20.93 | 0.856 |
| Exact recipe + INT8 transformer | 24.76 | 0.882 |
| Fast recipe | 23.28 | 0.873 |
| Fast recipe + INT8 transformer | 24.79 | 0.871 |

At this size the exact recipe is not byte-identical to the Leaf control, although
every option in it is exact. The feed-forward chunking splits the about 33,400
rows into eight chunks of 4,096 rows and a last chunk of 672 rows. For that small
last chunk, cuBLAS selects a different BF16 matrix-multiplication kernel for the
second feed-forward linear, so some values of those rows differ by one BF16
rounding step. Like any change of summation order, this small difference grows
along the sampling trajectory. At 864×480 the last chunk keeps the same kernel,
and the exact recipe was byte-identical to Leaf.

PSNR and SSIM therefore measure how far each sampled video drifted from the
reference, not a visible loss: a single seed does not rank these options. In all
five videos the face, expression, eyes, teeth and kitchen are preserved; the
differences are in pose and gesture timing.

The hands are the exception. While they are clasped (around frames 85-105), the
fast recipe with the INT8 transformer renders the inner hand as a lumpy, glossy
mass, like wet skin, with merged fingers. The BF16 fast recipe shows a milder
mottled texture in the same frames; the exact recipe and the exact recipe with
the INT8 transformer keep separate fingers and dry skin. An earlier fast run with
the INT8 transformer and an earlier version of its kernels did not show the
effect this strongly, so this single seed does not establish how often it
happens; it shows that skipping cached blocks on top of INT8 errors can damage
fine detail that the exact routes keep.

![Speech close-up, hands at frames 85, 95 and 105; rows: exact recipe, exact recipe + INT8, fast recipe, fast recipe + INT8](../assets/minimax-h3/1280x704-speech-hands.jpg)

Rows from top to bottom: exact recipe, exact recipe + INT8 transformer, fast
recipe, fast recipe + INT8 transformer.

![Speech close-up, frames 0, 30, 60, 90 and 123; rows: Leaf control, exact recipe, exact recipe + INT8, fast recipe, fast recipe + INT8](../assets/minimax-h3/1280x704-speech-recipes.jpg)

![Speech close-up, full-resolution face crops of frames 0, 60 and 123; rows: Leaf control, exact recipe, exact recipe + INT8, fast recipe, fast recipe + INT8](../assets/minimax-h3/1280x704-speech-recipes-face-crops.jpg)

In both images the rows from top to bottom are: Leaf control (identical to
`vmm_fast` with unmodified blocks), exact recipe, exact recipe + INT8
transformer, fast recipe, fast recipe + INT8 transformer.

### What each feature contributed

- **Exact recipe:** 2231.94 s against 2658.55 s for `vmm_fast` alone (-16.0%)
  and 5004.75 s for Leaf (-55.4%). The chunked feed-forward keeps the denoise
  at 6.43 GiB, with forwards of 110.83-112.14 s instead of 117.01-117.99 s; the
  resident VAE decoder shortens decoding from 382.76 s to 81.56 s.
- **INT8 transformer:** 93.20 s per forward instead of 111.27 s (-16.2%); the
  full run took 15.3% less time than the exact recipe. RSS is lower during
  denoising (22.53 GiB) because the INT8 weights are half the size.
- **Fast recipe:** 30.5% less time than the exact recipe.
- **Fast recipe + INT8 transformer:** 1249.68 s, 44.0% less than the exact
  recipe and 75.0% less than Leaf, with a 7.08 GiB GPU peak, but with the
  damaged clasped hands described above.

### Comparison with a saved SDNQ INT8 transformer

The third-party checkpoint
[`OzzyGT/MiniMax_H3_sdnq_dynamic_8bit`](https://huggingface.co/OzzyGT/MiniMax_H3_sdnq_dynamic_8bit)
stores the transformer linears as INT8 weights with BF16 scales and
dequantizes them to BF16 for every matrix multiplication (W8A16; the
checkpoint disables SDNQ's quantized matrix multiplication). It runs on DDO's
`sdnq_runtime` with a calibrated SDNQ profile and the same exact options as the
exact recipe. Like the other SDNQ runners, its text encoder uses official Leaf
offload, so compare the denoising rows; the full run includes 84.65 s of
encoding instead of 9.38 s. It is shown only as a comparison for the INT8
transformer above.

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (BF16)](minimax-h3-details.md#hires-1280-exact-recipe) | 2231.94 | 6.93 | 26.91 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 1889.37&nbsp;🟢&nbsp;↓ | 6.95&nbsp;🔴&nbsp;↑ | 26.86&nbsp;🟢&nbsp;↓ |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 2456.02&nbsp;🔴&nbsp;↑ | 8.00&nbsp;🔴&nbsp;↑ | 51.78&nbsp;🔴&nbsp;↑ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Exact recipe (BF16)](minimax-h3-details.md#hires-1280-exact-recipe) | 2114.09 | 111.27 | 6.43 | 26.89 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 1770.78&nbsp;🟢&nbsp;↓ | 93.20&nbsp;🟢&nbsp;↓ | 6.58&nbsp;🔴&nbsp;↑ | 22.53&nbsp;🟢&nbsp;↓ |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 2263.61&nbsp;🔴&nbsp;↑ | 119.14&nbsp;🔴&nbsp;↑ | 8.00&nbsp;🔴&nbsp;↑ | 47.67&nbsp;🔴&nbsp;↑ |

| Case | PSNR Y (dB) / SSIM Y vs Leaf | PSNR Y (dB) / SSIM Y vs exact recipe | PSNR Y (dB) / SSIM Y vs INT8 transformer |
| --- | --- | --- | --- |
| Exact recipe + INT8 transformer | 24.76 / 0.882 | 20.76 / 0.837 | reference |
| Saved SDNQ INT8 transformer | 20.54 / 0.829 | 18.80 / 0.827 | 21.75 / 0.865 |

A forward of the SDNQ transformer took 7.2% longer than the BF16 exact recipe:
the INT8 storage halves the weights to transfer and keep in memory, but the
matrix multiplications still run in BF16, after an extra dequantization. The
INT8 transformer of this repository quantizes the activations as well and
multiplies on the INT8 tensor cores (W8A8), which is why it is faster. On this
workload the SDNQ checkpoint is therefore not an advantage over BF16 on
`vmm_fast`: about the same time, with quantized weights instead of exact ones.
Its benefit is the smaller download, disk and host memory footprint of the
weights. In the face crops below all four videos keep the same person,
expression, eyes and teeth, without visible artifacts; as above, PSNR measures
trajectory drift with a single seed, not a quality ranking.

During its denoising the SDNQ run reached the full 8.00 GiB of the card,
although its calibration stages peaked at 7.22 GiB; its forwards stayed steady
at 118.46-120.72 s. The cause was not investigated.

![Speech close-up, full-resolution face crops of frames 0, 60 and 123; rows: Leaf control, exact recipe, exact recipe + INT8 transformer, saved SDNQ INT8 transformer](../assets/minimax-h3/1280x704-speech-sdnq-face-crops.jpg)

Rows from top to bottom: Leaf control, exact recipe (BF16), exact recipe + INT8
transformer, saved SDNQ INT8 transformer with the exact options.

<a id="attention-kernels"></a>

### Attention kernels on the fast recipe

The fast recipe uses FlashAttention 2. These rows replace only the attention
kernel, with `--transformer-attention`, in the BF16 and INT8 fast recipes:

- **SageAttention:** dense attention that computes the query-key product in
  INT8 and the probability-value product in FP16 (SageAttention 2.2.0, Diffusers
  backend `_sage_qk_int8_pv_fp16_cuda`); see
  [attention kernels](../user/minimax-h3.md#attention-kernels).
- **Sol-Attn:** the bundled sparse attention (Triton, `tau=1.0`, `diag`
  threshold) in blocks 1 to 49; block 0 runs FlashAttention 2. It is shown for
  comparison only: it generates a different video, see below.

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Fast recipe (FlashAttention 2)](minimax-h3-details.md#hires-1280-fast-recipe) | 1550.76 | 6.93 | 26.92 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 1287.31&nbsp;🟢&nbsp;↓ | 7.54&nbsp;🔴&nbsp;↑ | 26.96&nbsp;🔴&nbsp;↑ |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 1077.05&nbsp;🟢&nbsp;↓ | 6.95&nbsp;🔴&nbsp;↑ | 26.97&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer (FlashAttention 2)](minimax-h3-details.md#hires-1280-int8-fast) | 1249.68&nbsp;🟢&nbsp;↓ | 7.08&nbsp;🔴&nbsp;↑ | 26.86&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 979.11&nbsp;🟢&nbsp;↓ | 7.47&nbsp;🔴&nbsp;↑ | 26.86&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 768.18&nbsp;🟢&nbsp;↓ | 7.14&nbsp;🔴&nbsp;↑ | 26.86&nbsp;🟢&nbsp;↓ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Fast recipe (FlashAttention 2)](minimax-h3-details.md#hires-1280-fast-recipe) | 1429.82 | 75.25 | 6.86 | 26.91 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 1165.26&nbsp;🟢&nbsp;↓ | 61.33&nbsp;🟢&nbsp;↓ | 7.54&nbsp;🔴&nbsp;↑ | 26.96&nbsp;🔴&nbsp;↑ |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 954.60&nbsp;🟢&nbsp;↓ | 50.24&nbsp;🟢&nbsp;↓ | 6.89&nbsp;🔴&nbsp;↑ | 26.96&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer (FlashAttention 2)](minimax-h3-details.md#hires-1280-int8-fast) | 1131.42&nbsp;🟢&nbsp;↓ | 59.55&nbsp;🟢&nbsp;↓ | 7.08&nbsp;🔴&nbsp;↑ | 22.54&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 860.00&nbsp;🟢&nbsp;↓ | 45.26&nbsp;🟢&nbsp;↓ | 7.47&nbsp;🔴&nbsp;↑ | 22.56&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 649.46&nbsp;🟢&nbsp;↓ | 34.18&nbsp;🟢&nbsp;↓ | 7.14&nbsp;🔴&nbsp;↑ | 22.55&nbsp;🟢&nbsp;↓ |

Video decode took 80.97-81.90 s in all six runs. Against FlashAttention 2 with
the same precision:

- **SageAttention** took 17.0% less time with BF16 and 21.7% less with INT8.
  Computed forwards took 68.94-70.61 s instead of 84.89-86.34 s with BF16, and
  50.53-52.03 s instead of 66.32-68.37 s with INT8. The denoise used about
  0.4-0.6 GiB more GPU memory. The INT8 run took 979.11 s, 80.4% less than the
  Leaf control.
- **Sol-Attn** took 30.5% less time with BF16 and 38.5% less with INT8
  (768.18 s, 84.7% less than Leaf). Computed forwards took 55.00-56.42 s with
  BF16 and 37.27-38.06 s with INT8; the first forward was slower (72.50 s and
  50.43 s).

As in the fast recipe rows above, the third interval of every INT8 run was
shorter (56.42 s, 42.80 s and 31.85 s) without a matching change in the denoise
total.

| Case | PSNR Y (dB) / SSIM Y vs Leaf | PSNR Y (dB) / SSIM Y vs FlashAttention 2, same precision |
| --- | --- | --- |
| Fast recipe (FlashAttention 2) | 23.28 / 0.873 | reference |
| Fast recipe, SageAttention | 21.58 / 0.856 | 23.30 / 0.874 |
| Fast recipe, Sol-Attn | 16.72 / 0.690 | 16.33 / 0.687 |
| Fast recipe + INT8 transformer (FlashAttention 2) | 24.79 / 0.871 | reference |
| Fast recipe + INT8 transformer, SageAttention | 22.18 / 0.849 | 22.76 / 0.869 |
| Fast recipe + INT8 transformer, Sol-Attn | 16.77 / 0.696 | 16.63 / 0.695 |

SageAttention keeps the scene: the same person, pose, kitchen and framing, with
gesture timing differences like those of the other approximate options. A
single attention call with the shape of this workload (33,440 rows, 56 heads of
128 channels) took 591.29 ms with SageAttention against 900.58 ms with
FlashAttention 2, with a relative error of 1.14% instead of 0.24% against a
float32 reference.

Sol-Attn generates a different video: another woman, a closer framing and
another kitchen, clean and without visible artifacts. Its PSNR against every
other row is about 16 dB, against 21-25 dB between the rows that keep the scene.
Its BF16 and INT8 videos show the same scene (PSNR Y 28.80 dB, SSIM Y 0.924
between them). Use it only when matching the default attention does not matter.

The INT8 rows keep the softened clasped hands of the INT8 fast recipe described
above; SageAttention did not add visible damage. With Sol-Attn and INT8, the far
hand is blurred at frame 95 and the fingers are simplified at frame 105. The
BF16 SageAttention hands are close to those of the BF16 fast recipe.

![Speech close-up, frames 0, 60, 95 and 123; rows: Leaf control, fast recipe, fast recipe with SageAttention, fast recipe with Sol-Attn, fast recipe + INT8 with SageAttention, fast recipe + INT8 with Sol-Attn](../assets/minimax-h3/1280x704-speech-attention.jpg)

![Speech close-up, full-resolution face crops of frames 0, 60 and 123; same rows](../assets/minimax-h3/1280x704-speech-attention-face-crops.jpg)

![Speech close-up, hands at frames 85, 95 and 105; same rows](../assets/minimax-h3/1280x704-speech-attention-hands.jpg)

In the three images the rows from top to bottom are: Leaf control, fast recipe
(FlashAttention 2), fast recipe with SageAttention, fast recipe with Sol-Attn,
fast recipe + INT8 transformer with SageAttention, fast recipe + INT8
transformer with Sol-Attn. The Sol-Attn rows show another person and kitchen
because Sol-Attn generated a different scene.

<a id="ref2va"></a>

## Windows 1280×704 — reference-guided generation (`ref2va`)

The `ref2va` workflow generates from reference media on the `transformer_ref`
partition of the checkpoint. The measured request used one image reference and
one music reference with a prompt in the model's six-section reference format;
the media and the prompt are private and not published. Size, frames, grid
points and seed are those of the [workload](#workload). Both rows run DDO
`vmm_fast` with the exact recipe options; the INT8 row uses 2048-row chunks,
because with 4096 its denoise filled the card and forwards took 477-632 s.

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [`ref2va`, exact recipe (BF16)](minimax-h3-details.md#hires-1280-ref2va-exact) | 4222.88 | 8.00 | 27.49 |
| [`ref2va`, exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-ref2va-int8) | 3849.86&nbsp;🟢&nbsp;↓ | 8.00 | 27.40&nbsp;🟢&nbsp;↓ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [`ref2va`, exact recipe (BF16)](minimax-h3-details.md#hires-1280-ref2va-exact) | 4062.16 | 213.80 | 8.00 | 27.49 |
| [`ref2va`, exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-ref2va-int8) | 3687.91&nbsp;🟢&nbsp;↓ | 194.10&nbsp;🟢&nbsp;↓ | 8.00 | 23.49&nbsp;🟢&nbsp;↓ |

The INT8 transformer cut the full run by 8.8% and the denoise by 9.2%; the
median forward was 213.81 s with BF16 and 189.90 s with INT8 (11.2% less). The
INT8 video differs from the BF16 video by PSNR Y 21.81 dB and SSIM Y 0.753.

A `ref2va` forward costs about twice a `t2va` forward at the same size (214 s
against 111 s with BF16), because the sequence is longer. The reference image is
normalized to a 2048-pixel short edge (3680×2048 here) and enters the sequence
twice: as 7,360 latent rows of the video VAE, and as 7,360 vision tokens inside
the 8,280-row text-encoder presentation, which the transformer attends to like
the text of a `t2va` prompt. With the video and both audio tracks the sequence
has 48,614 rows instead of 33,440: 1.45 times the rows for the linear layers and
2.11 times the cost for attention. The forward time did not depend on the chunk
size (4096, 2048 and 1024 rows gave 213-217 s with BF16), and the denoise reached
the full 8.00 GiB of the card in both runs without slowing down over the run.
The last three INT8 forwards took 208-230 s instead of about 190 s; the cause was
not investigated.

## Windows other prompts and 1344×768

The exact and fast recipes on three more prompts and on 1344×768, measured
earlier with DDO and allocator `0.1.0rc6`. Each fast row is
compared with the exact row above it. 1280×704 and 1344×768 produce different
videos for the same seed, because the latent shape changes the initial noise.

#### Full run

| Prompt | Size | Recipe | Latency (s) | Change vs exact | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) | PSNR Y (dB) / SSIM Y vs exact |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| [Dominoes](minimax-h3-details.md#hires-1344-dominoes) | 1344×768 | exact | 2783.35 | — | 7.06 | 26.89 | reference |
| [Dominoes](minimax-h3-details.md#hires-1344-dominoes) | 1344×768 | fast | 1900.65&nbsp;🟢&nbsp;↓ | -31.71% | 7.56&nbsp;🔴&nbsp;↑ | 26.91&nbsp;🔴&nbsp;↑ | 22.07 / 0.872 |
| [Dominoes](minimax-h3-details.md#hires-1280-dominoes) | 1280×704 | exact | 2264.11 | — | 6.94 | 26.89 | reference |
| [Dominoes](minimax-h3-details.md#hires-1280-dominoes) | 1280×704 | fast | 1569.35&nbsp;🟢&nbsp;↓ | -30.69% | 6.95&nbsp;🔴&nbsp;↑ | 26.90&nbsp;🔴&nbsp;↑ | 21.74 / 0.877 |
| [Handheld motion](minimax-h3-details.md#hires-1280-motion) | 1280×704 | exact | 2227.17 | — | 6.93 | 26.90 | reference |
| [Handheld motion](minimax-h3-details.md#hires-1280-motion) | 1280×704 | fast | 1556.74&nbsp;🟢&nbsp;↓ | -30.10% | 6.93 | 26.92&nbsp;🔴&nbsp;↑ | 21.79 / 0.699 |
| [Static ambient](minimax-h3-details.md#hires-1280-ambient) | 1280×704 | exact | 2236.87 | — | 6.93 | 26.90 | reference |
| [Static ambient](minimax-h3-details.md#hires-1280-ambient) | 1280×704 | fast | 1551.15&nbsp;🟢&nbsp;↓ | -30.66% | 6.93 | 26.92&nbsp;🔴&nbsp;↑ | 24.29 / 0.886 |

#### Denoising

| Prompt | Size | Recipe | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Dominoes](minimax-h3-details.md#hires-1344-dominoes) | 1344×768 | exact | 2661.16 | 140.06 | 7.05 | 26.88 |
| [Dominoes](minimax-h3-details.md#hires-1344-dominoes) | 1344×768 | fast | 1778.36&nbsp;🟢&nbsp;↓ | 93.60&nbsp;🟢&nbsp;↓ | 7.56&nbsp;🔴&nbsp;↑ | 26.89&nbsp;🔴&nbsp;↑ |
| [Dominoes](minimax-h3-details.md#hires-1280-dominoes) | 1280×704 | exact | 2140.84 | 112.68 | 6.52 | 26.88 |
| [Dominoes](minimax-h3-details.md#hires-1280-dominoes) | 1280×704 | fast | 1447.34&nbsp;🟢&nbsp;↓ | 76.18&nbsp;🟢&nbsp;↓ | 6.92&nbsp;🔴&nbsp;↑ | 26.89&nbsp;🔴&nbsp;↑ |
| [Handheld motion](minimax-h3-details.md#hires-1280-motion) | 1280×704 | exact | 2103.65 | 110.72 | 6.41 | 26.89 |
| [Handheld motion](minimax-h3-details.md#hires-1280-motion) | 1280×704 | fast | 1434.20&nbsp;🟢&nbsp;↓ | 75.48&nbsp;🟢&nbsp;↓ | 6.87&nbsp;🔴&nbsp;↑ | 26.91&nbsp;🔴&nbsp;↑ |
| [Static ambient](minimax-h3-details.md#hires-1280-ambient) | 1280×704 | exact | 2115.13 | 111.32 | 6.52 | 26.89 |
| [Static ambient](minimax-h3-details.md#hires-1280-ambient) | 1280×704 | fast | 1429.05&nbsp;🟢&nbsp;↓ | 75.21&nbsp;🟢&nbsp;↓ | 6.85&nbsp;🔴&nbsp;↑ | 26.91&nbsp;🔴&nbsp;↑ |

Video decode took 81.21-81.88 s in every run, with spatial tiling and a
6.93-7.06 GiB GPU peak. The fast 1344×768 run reached 7.56 GiB during denoise,
about 0.44 GiB below the card's capacity; 1280×704 keeps about 1.1 GiB free.

In every pair the fast video kept the subject, framing, camera path and audio
timing of the exact video, without visible artifacts. The differences are at
content level: clothing colors, hand poses, background objects and individual
dominoes. The handheld motion prompt has the lowest SSIM because small spatial
shifts dominate a fast camera move; the static ambient prompt has the highest.

![Dominoes, frames 0, 30, 60, 90 and 123; rows: 1344×768 exact, 1344×768 fast, 1280×704 exact, 1280×704 fast](../assets/minimax-h3/1344x768-vs-1280x704-dominoes.jpg)

Rows from top to bottom: 1344×768 exact, 1344×768 fast, 1280×704 exact, 1280×704 fast.
At 1280×704 the camera looks straight down, as the prompt asks, and standing
dominoes show sharp pips; at 1344×768 the shot is an angled close-up and the
final word is straighter. With one seed per size this is not a general ranking
of the two sizes.

![Handheld motion, frames 0, 30, 60, 90 and 123; rows: exact, fast](../assets/minimax-h3/1280x704-motion-exact-fast.jpg)

![Static ambient, frames 0, 30, 60, 90 and 123; rows: exact, fast](../assets/minimax-h3/1280x704-ambient-exact-fast.jpg)

In each image above the exact recipe is the top row and the fast recipe the bottom row.

## Windows 864×480 history

The first calibration workload of this integration was 864×480 with the
dominoes prompt, chosen to keep each run short. At that size every exact option
kept the MP4 identical to the official Leaf control: the exact recipe took
759.36 s against 1918.01 s for Leaf, and the fast recipe 578.99 s. The step by
step tables, the approximate options and the rejected options are in the
[864×480 measurement details](minimax-h3-details.md#windows-864480-history).

## Linux 1280×704 — runtime comparison

The same workload, cases and options as the Windows rows, measured on native
Linux on the same machine with the benchmark controller; see the
[measurement details](minimax-h3-details.md#linux-1280x704) for versions.

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 2488.02 | 7.68 | 57.90 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 2140.30&nbsp;🟢&nbsp;↓ | 7.69&nbsp;🔴&nbsp;↑ | 26.97&nbsp;🟢&nbsp;↓ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 1924.84 | 101.31 | 7.68 | 56.45 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 1663.54&nbsp;🟢&nbsp;↓ | 87.55&nbsp;🟢&nbsp;↓ | 7.69&nbsp;🔴&nbsp;↑ | 26.96&nbsp;🟢&nbsp;↓ |

#### VAE decode

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 535.48 | 3.83 | 15.90 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 443.58&nbsp;🟢&nbsp;↓ | 4.74&nbsp;🔴&nbsp;↑ | 16.39&nbsp;🔴&nbsp;↑ |

On Linux both runtimes fit this workload without model options: the GPU peaked
at 7.68-7.69 GiB, below the card's 8 GiB, and forwards stayed steady at
98.96-103.18 s with Leaf and 87.14-90.69 s with `vmm_fast`. `vmm_fast` took
14.0% less time than Leaf with less than half its process RSS, and both wrote
the same MP4, byte for byte. Text encoding took 14.01 s instead of 16.32 s.

Both rows decode with the same non-streamed Leaf video VAE, yet the decode took
535.48 s under Leaf and 443.58 s under `vmm_fast`. The cause was not
investigated; the resident decoder of the recipes below decodes in about 78 s.

## Linux 1280×704 — model features on DDO

The same rows as the [Windows model features](#windows-1280704-model-features-on-ddo).

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 2140.30 | 7.69 | 26.97 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 1748.64&nbsp;🟢&nbsp;↓ | 6.36&nbsp;🟢&nbsp;↓ | 26.97 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 1401.84&nbsp;🟢&nbsp;↓ | 6.37&nbsp;🟢&nbsp;↓ | 26.97 |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 1525.47&nbsp;🟢&nbsp;↓ | 6.34&nbsp;🟢&nbsp;↓ | 26.98&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 1211.17&nbsp;🟢&nbsp;↓ | 6.55&nbsp;🟢&nbsp;↓ | 26.98&nbsp;🔴&nbsp;↑ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 1663.54 | 87.55 | 7.69 | 26.96 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 1643.10&nbsp;🟢&nbsp;↓ | 86.48&nbsp;🟢&nbsp;↓ | 5.95&nbsp;🟢&nbsp;↓ | 26.94&nbsp;🟢&nbsp;↓ |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 1296.93&nbsp;🟢&nbsp;↓ | 68.26&nbsp;🟢&nbsp;↓ | 6.10&nbsp;🟢&nbsp;↓ | 22.64&nbsp;🟢&nbsp;↓ |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 1420.79&nbsp;🟢&nbsp;↓ | 74.78&nbsp;🟢&nbsp;↓ | 6.32&nbsp;🟢&nbsp;↓ | 26.95&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 1109.07&nbsp;🟢&nbsp;↓ | 58.37&nbsp;🟢&nbsp;↓ | 6.55&nbsp;🟢&nbsp;↓ | 22.59&nbsp;🟢&nbsp;↓ |

#### VAE decode

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 443.58 | 4.74 | 16.39 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 78.43&nbsp;🟢&nbsp;↓ | 6.36&nbsp;🔴&nbsp;↑ | 10.37&nbsp;🟢&nbsp;↓ |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 78.93&nbsp;🟢&nbsp;↓ | 6.37&nbsp;🔴&nbsp;↑ | 8.92&nbsp;🟢&nbsp;↓ |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 78.20&nbsp;🟢&nbsp;↓ | 6.34&nbsp;🔴&nbsp;↑ | 9.72&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 78.20&nbsp;🟢&nbsp;↓ | 6.36&nbsp;🔴&nbsp;↑ | 10.69&nbsp;🟢&nbsp;↓ |

The average of the fast rows mixes computed and reuse forwards. Computed
forwards took 84.38-84.85 s with BF16 and 60.75-66.79 s with INT8; reuse
forwards 61.03-61.11 s and 47.62-47.69 s. In every INT8 run the first forward
was the longest and the third interval the shortest, as on Windows.

| Case | PSNR Y (dB) vs Leaf | SSIM Y vs Leaf |
| --- | ---: | ---: |
| `vmm_fast`, unmodified blocks | identical | identical |
| Exact recipe | 20.00 | 0.853 |
| Exact recipe + INT8 transformer | 23.85 | 0.887 |
| Fast recipe | 20.60 | 0.836 |
| Fast recipe + INT8 transformer | 24.45 | 0.877 |

The Linux videos are not byte-identical to the Windows videos of the same
command: the Linux Leaf video differs from the Windows Leaf video by PSNR Y
21.40 dB and SSIM Y 0.852, a drift of the same size as that between the exact
options. Every Linux video keeps the woman, the kitchen and the framing of the
Leaf control; the frame-by-frame inspection of hands done on Windows was not
repeated.

What each feature contributed on Linux:

- **Exact recipe:** 1748.64 s, 18.3% less than `vmm_fast` alone and 29.7% less
  than Leaf. Unlike on Windows, the forward barely changed (86.48 s instead of
  87.55 s), because the unmodified blocks already fit the card; the gain comes
  from the resident VAE decoder (78.43 s instead of 443.58 s).
- **INT8 transformer:** 68.26 s per forward instead of 86.48 s (-21.1%); the
  full run took 19.8% less time than the exact recipe.
- **Fast recipe:** 12.8% less time than the exact recipe. FlashAttention 2
  computed forwards took about as long as the exact recipe's forwards, so the
  gain comes from the block step cache.
- **Fast recipe + INT8 transformer:** 1211.17 s, 30.7% less than the exact
  recipe and 51.3% less than Leaf.

### Linux comparison with a saved SDNQ INT8 transformer

The same SDNQ checkpoint and `sdnq_runtime` as the
[Windows comparison](#comparison-with-a-saved-sdnq-int8-transformer), with the
exact options and, on Linux, also with the fast options. Each case built and
validated its own profile first; the text encoder used official Leaf offload.

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (BF16)](minimax-h3-details.md#linux-1280-exact-recipe) | 1748.64 | 6.36 | 26.97 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 1401.84&nbsp;🟢&nbsp;↓ | 6.37&nbsp;🔴&nbsp;↑ | 26.97 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 1885.97&nbsp;🔴&nbsp;↑ | 6.94&nbsp;🔴&nbsp;↑ | 51.89&nbsp;🔴&nbsp;↑ |
| [Fast recipe (BF16)](minimax-h3-details.md#linux-1280-fast-recipe) | 1525.47&nbsp;🟢&nbsp;↓ | 6.34&nbsp;🟢&nbsp;↓ | 26.98&nbsp;🔴&nbsp;↑ |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 1651.30&nbsp;🟢&nbsp;↓ | 7.29&nbsp;🔴&nbsp;↑ | 51.89&nbsp;🔴&nbsp;↑ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Exact recipe (BF16)](minimax-h3-details.md#linux-1280-exact-recipe) | 1643.10 | 86.48 | 5.95 | 26.94 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 1296.93&nbsp;🟢&nbsp;↓ | 68.26&nbsp;🟢&nbsp;↓ | 6.10&nbsp;🔴&nbsp;↑ | 22.64&nbsp;🟢&nbsp;↓ |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 1762.78&nbsp;🔴&nbsp;↑ | 92.78&nbsp;🔴&nbsp;↑ | 6.94&nbsp;🔴&nbsp;↑ | 46.94&nbsp;🔴&nbsp;↑ |
| [Fast recipe (BF16)](minimax-h3-details.md#linux-1280-fast-recipe) | 1420.79&nbsp;🟢&nbsp;↓ | 74.78&nbsp;🟢&nbsp;↓ | 6.32&nbsp;🔴&nbsp;↑ | 26.95&nbsp;🔴&nbsp;↑ |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 1529.26&nbsp;🟢&nbsp;↓ | 80.49&nbsp;🟢&nbsp;↓ | 7.29&nbsp;🔴&nbsp;↑ | 46.93&nbsp;🔴&nbsp;↑ |

#### VAE decode

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (BF16)](minimax-h3-details.md#linux-1280-exact-recipe) | 78.43 | 6.36 | 10.37 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 78.93&nbsp;🔴&nbsp;↑ | 6.37&nbsp;🔴&nbsp;↑ | 8.92&nbsp;🟢&nbsp;↓ |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 83.46&nbsp;🔴&nbsp;↑ | 6.39&nbsp;🔴&nbsp;↑ | 37.12&nbsp;🔴&nbsp;↑ |
| [Fast recipe (BF16)](minimax-h3-details.md#linux-1280-fast-recipe) | 78.20&nbsp;🟢&nbsp;↓ | 6.34&nbsp;🟢&nbsp;↓ | 9.72&nbsp;🟢&nbsp;↓ |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 82.77&nbsp;🔴&nbsp;↑ | 6.39&nbsp;🔴&nbsp;↑ | 37.16&nbsp;🔴&nbsp;↑ |

| Case | PSNR Y (dB) / SSIM Y vs Leaf | PSNR Y (dB) / SSIM Y vs exact recipe | PSNR Y (dB) / SSIM Y vs INT8 transformer |
| --- | --- | --- | --- |
| Exact recipe + INT8 transformer | 23.85 / 0.887 | 19.65 / 0.841 | reference |
| Saved SDNQ INT8 transformer, exact options | 24.04 / 0.907 | 19.94 / 0.847 | 29.03 / 0.922 |
| Saved SDNQ INT8 transformer, fast options | 23.49 / 0.872 | 21.29 / 0.861 | 23.73 / 0.880 |

As on Windows, an SDNQ forward took longer than BF16 with the same options
(92.78 s against 86.48 s, +7.3%, and +7.6% with the fast options), while the
INT8 transformer of this repository took 68.26 s. Unlike on Windows, the SDNQ
denoise stayed at 6.94 GiB with the exact options and 7.29 GiB with the fast
options; the RSS peak of 51.89 GiB comes from the Leaf text encoder.

<a id="linux-attention-kernels"></a>

### Linux attention kernels on the fast recipe

The same rows as the [Windows attention comparison](#attention-kernels).
SageAttention was the official SageAttention 2.2.0 source build; Sol-Attn the
bundled source.

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Fast recipe (FlashAttention 2)](minimax-h3-details.md#linux-1280-fast-recipe) | 1525.47 | 6.34 | 26.98 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 1248.21&nbsp;🟢&nbsp;↓ | 6.99&nbsp;🔴&nbsp;↑ | 27.02&nbsp;🔴&nbsp;↑ |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 1053.82&nbsp;🟢&nbsp;↓ | 6.37&nbsp;🔴&nbsp;↑ | 27.02&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer (FlashAttention 2)](minimax-h3-details.md#linux-1280-int8-fast) | 1211.17&nbsp;🟢&nbsp;↓ | 6.55&nbsp;🔴&nbsp;↑ | 26.98 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 932.62&nbsp;🟢&nbsp;↓ | 6.92&nbsp;🔴&nbsp;↑ | 26.98 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 731.53&nbsp;🟢&nbsp;↓ | 6.54&nbsp;🔴&nbsp;↑ | 26.98 |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Fast recipe (FlashAttention 2)](minimax-h3-details.md#linux-1280-fast-recipe) | 1420.79 | 74.78 | 6.32 | 26.95 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 1144.10&nbsp;🟢&nbsp;↓ | 60.22&nbsp;🟢&nbsp;↓ | 6.99&nbsp;🔴&nbsp;↑ | 27.00&nbsp;🔴&nbsp;↑ |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 949.51&nbsp;🟢&nbsp;↓ | 49.97&nbsp;🟢&nbsp;↓ | 6.37&nbsp;🔴&nbsp;↑ | 27.01&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer (FlashAttention 2)](minimax-h3-details.md#linux-1280-int8-fast) | 1109.07&nbsp;🟢&nbsp;↓ | 58.37&nbsp;🟢&nbsp;↓ | 6.55&nbsp;🔴&nbsp;↑ | 22.59&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 830.14&nbsp;🟢&nbsp;↓ | 43.69&nbsp;🟢&nbsp;↓ | 6.92&nbsp;🔴&nbsp;↑ | 22.60&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 628.93&nbsp;🟢&nbsp;↓ | 33.10&nbsp;🟢&nbsp;↓ | 6.54&nbsp;🔴&nbsp;↑ | 22.59&nbsp;🟢&nbsp;↓ |

#### VAE decode

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Fast recipe (FlashAttention 2)](minimax-h3-details.md#linux-1280-fast-recipe) | 78.20 | 6.34 | 9.72 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 78.25&nbsp;🔴&nbsp;↑ | 6.34 | 10.21&nbsp;🔴&nbsp;↑ |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 78.71&nbsp;🔴&nbsp;↑ | 6.36&nbsp;🔴&nbsp;↑ | 8.89&nbsp;🟢&nbsp;↓ |
| [Fast recipe + INT8 transformer (FlashAttention 2)](minimax-h3-details.md#linux-1280-int8-fast) | 78.20 | 6.36&nbsp;🔴&nbsp;↑ | 10.69&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 78.38&nbsp;🔴&nbsp;↑ | 6.36&nbsp;🔴&nbsp;↑ | 10.13&nbsp;🔴&nbsp;↑ |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 78.28&nbsp;🔴&nbsp;↑ | 6.34 | 9.74&nbsp;🔴&nbsp;↑ |

Video decode took 78.20-78.71 s in all six runs. Against FlashAttention 2 with
the same precision:

- **SageAttention** took 18.2% less time with BF16 and 23.0% less with INT8.
  Computed forwards took 67.89-68.32 s with BF16 and 45.52-49.99 s with INT8.
  The fast recipe with INT8 and SageAttention took 932.62 s, 62.5% less than
  Leaf.
- **Sol-Attn** took 30.9% less time with BF16 and 39.6% less with INT8
  (731.53 s, 70.6% less than Leaf). It again generated a different woman and
  kitchen for the same seed.

| Case | PSNR Y (dB) / SSIM Y vs Leaf | PSNR Y (dB) / SSIM Y vs FlashAttention 2, same precision |
| --- | --- | --- |
| Fast recipe (FlashAttention 2) | 20.60 / 0.836 | reference |
| Fast recipe, SageAttention | 19.74 / 0.841 | 21.45 / 0.860 |
| Fast recipe, Sol-Attn | 15.99 / 0.680 | 16.84 / 0.695 |
| Fast recipe + INT8 transformer (FlashAttention 2) | 24.45 / 0.877 | reference |
| Fast recipe + INT8 transformer, SageAttention | 23.48 / 0.867 | 21.94 / 0.861 |
| Fast recipe + INT8 transformer, Sol-Attn | 16.17 / 0.685 | 15.47 / 0.675 |

<a id="linux-ref2va"></a>

## Linux 1280×704 — reference-guided generation (`ref2va`)

The same private request, options and chunk sizes as the
[Windows `ref2va` rows](#ref2va).

#### Full run

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [`ref2va`, exact recipe (BF16)](minimax-h3-details.md#linux-1280-ref2va-exact) | 3220.94 | 7.70 | 27.70 |
| [`ref2va`, exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-ref2va-int8) | 2710.16&nbsp;🟢&nbsp;↓ | 7.69&nbsp;🟢&nbsp;↓ | 27.61&nbsp;🟢&nbsp;↓ |

#### Denoising

| Case | Latency (s) | Average (s/forward) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [`ref2va`, exact recipe (BF16)](minimax-h3-details.md#linux-1280-ref2va-exact) | 3088.26 | 162.54 | 7.70 | 27.70 |
| [`ref2va`, exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-ref2va-int8) | 2579.17&nbsp;🟢&nbsp;↓ | 135.75&nbsp;🟢&nbsp;↓ | 7.69&nbsp;🟢&nbsp;↓ | 23.34&nbsp;🟢&nbsp;↓ |

#### VAE decode

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [`ref2va`, exact recipe (BF16)](minimax-h3-details.md#linux-1280-ref2va-exact) | 77.90 | 6.82 | 10.14 |
| [`ref2va`, exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-ref2va-int8) | 77.99&nbsp;🔴&nbsp;↑ | 6.69&nbsp;🟢&nbsp;↓ | 10.18&nbsp;🔴&nbsp;↑ |

The INT8 transformer cut the full run by 15.9% and the median forward by 16.4%
(135.69 s against 162.34 s). The INT8 video differs from the BF16 video by
PSNR Y 20.63 dB and SSIM Y 0.727. A `ref2va` forward cost 1.88 times a `t2va`
forward with BF16 and 1.99 times with INT8. Unlike on Windows, the denoise
stayed below the full card (7.69-7.70 GiB) and the forwards stayed steady:
162.19-163.70 s with BF16 and 133.35-136.33 s with INT8.

The INT8 `ref2va` run has the least free GPU memory of the series. A first
INT8 attempt stopped with an out-of-memory error in its second forward, 57 MiB
short, when other applications held 0.53 GiB of GPU memory at the start instead
of 0.34 GiB; close other GPU applications before running it on an 8 GiB card.

## Windows and Linux per forward

Average seconds per transformer forward (denoise interval divided by 19) on the
same machine. The two platforms used different NVIDIA drivers and
builds of DDO `0.1.0rc6`; see the [measurement details](minimax-h3-details.md#linux-1280x704).

| Case | Windows (s/forward) | Linux (s/forward) | Linux vs Windows |
| --- | ---: | ---: | ---: |
| Official Diffusers Leaf, unmodified blocks | 238.36 | 101.31 | -57.5% |
| `vmm_fast`, unmodified blocks | 117.36 | 87.55 | -25.4% |
| Exact recipe | 111.27 | 86.48 | -22.3% |
| Exact recipe + INT8 transformer | 93.20 | 68.26 | -26.8% |
| Fast recipe | 75.25 | 74.78 | -0.6% |
| Fast recipe + INT8 transformer | 59.55 | 58.37 | -2.0% |
| Fast recipe, SageAttention | 61.33 | 60.22 | -1.8% |
| Fast recipe, Sol-Attn | 50.24 | 49.97 | -0.5% |
| Fast recipe + INT8 transformer, SageAttention | 45.26 | 43.69 | -3.5% |
| Fast recipe + INT8 transformer, Sol-Attn | 34.18 | 33.10 | -3.2% |
| Saved SDNQ INT8 transformer, exact options | 119.14 | 92.78 | -22.1% |
| `ref2va`, exact recipe (BF16) | 213.80 | 162.54 | -24.0% |
| `ref2va`, exact recipe + INT8 transformer | 194.10 | 135.75 | -30.1% |

Two groups differ:

- **Official Leaf.** On Windows this run exceeded the GPU memory budget
  Windows grants the process (about 7.5 GB); the driver's system-memory
  fallback kept it running, at the cost of slow and irregular forwards. On
  Linux the same run fit the card and forwards stayed steady: Linux has no
  per-process budget and started with less GPU memory in use. Without paging, a
  Windows Leaf forward would take about 127-140 s.
  `vmm_fast` with unmodified blocks stays below that budget on Windows through
  the local budget ceiling, so it falls in the next group.
- **Rows with the default PyTorch attention** (`vmm_fast` with unmodified
  blocks, exact recipe, SDNQ with exact options, `ref2va`) took 22-30% less
  time per forward on Linux, while every
  row with FlashAttention 2, SageAttention or Sol-Attn stayed within 0.5-3.5%.
  On Linux the default attention ran about as fast as FlashAttention 2. The
  Linux PyTorch build provides the flash SDPA kernel, while the Windows build
  used here does not, so default attention falls back to the
  memory-efficient kernel there. In a separate kernel timing at this
  workload's attention shape, that kernel took about 1.42 s per call versus
  0.90 s for FlashAttention 2, roughly 26 s per forward over the 50 joint
  layers, which is consistent with the measured difference.

## Recommendations

On the tested Windows host with an 8 GiB GPU and 64 GiB RAM:

- Use `vmm_fast` with native VMM for the text encoder and transformer, the
  exact custom-block options and the resident VAE decoder: this
  [exact recipe](../user/minimax-h3.md#exact-recipe) took 44.6% of the Leaf
  control's time at 1280×704 with less than half its process RSS.
- At 1280×704 and above, keep `--feed-forward-chunk-size 4096
  --normalization-chunk-size 4096`. Without them Leaf filled the GPU and its
  forwards became slow and irregular, and `vmm_fast` needed the local budget
  ceiling to stay inside the card, at a 7.76 GiB peak and about 117 s per
  forward instead of 111 s.
- When an approximate result is acceptable, the
  [fast recipe](../user/minimax-h3.md#fast-recipe) saved 30.1-31.7% at high
  resolution, with content-level differences only, in the five prompt and size
  pairs measured.
- The [INT8 transformer](../user/minimax-h3.md#int8-transformer-experimental) is
  experimental: it saved 15.3% with the exact recipe and 19.4% with the fast
  recipe at 1280×704 on one prompt. It needs a local checkpoint conversion and
  the Triton kernels. Combined with the fast recipe it damaged fine detail
  (clasped hands) in the measured video; prefer it with the exact recipe when
  hands or other fine detail matter.
- [SageAttention](../user/minimax-h3.md#attention-kernels) shortened the fast
  recipe by 17.0% with BF16 and 21.7% with the INT8 transformer, keeping the
  scene; it needs about 0.5 GiB more GPU memory. The fast recipe with INT8 and
  SageAttention took 979.11 s, 80.4% less than the Leaf control. Sol-Attn was
  faster still (38.5% less with INT8) but generated a different scene; it is
  listed for comparison, not recommended for this model.
- The saved SDNQ INT8 checkpoint took about the time of the BF16 exact recipe
  per forward on this workload; it is not an advantage over BF16 on `vmm_fast`
  except for its smaller weights.
- For `ref2va`, expect about twice the `t2va` time per forward with one image
  reference, because the image enters the sequence twice. The INT8 transformer
  saved 11.7% per forward and needs `--feed-forward-chunk-size 2048
  --normalization-chunk-size 2048` to fit the card.
- For high resolution, 1280×704 took about 18% less time than 1344×768 and left
  more GPU memory free. Choose 1344×768, the trained canvas, when composition
  matters more than time.
- The denoise is compute-bound: more resident weight did not shorten a forward,
  and the transformer runs at the structural floor (0.93 GiB resident). Profile
  calibration is optional for this model.

On native Linux on the same machine:

- `vmm_fast` with unmodified blocks already fit the card and took 14.0% less
  time than Leaf with the same MP4; the exact recipe took 29.7% less than Leaf,
  mostly through the resident VAE decoder. Keep the 4096-row chunks anyway: they
  lower the denoise peak from 7.69 GiB to 5.95 GiB.
- The per-forward gains of the INT8 transformer (21.1%), SageAttention (18.2%
  with BF16, 23.0% with INT8) and the fast recipe match the Windows rows. The
  fast recipe with INT8 and SageAttention took 932.62 s, 62.5% less than Leaf.
- Rows with the default PyTorch attention ran 22-30% faster per forward than on
  Windows; rows with FlashAttention 2, SageAttention or Sol-Attn ran about as
  fast on both platforms.
- The INT8 `ref2va` run leaves the least free GPU memory: close other GPU
  applications before running it on an 8 GiB card.

These are single observations per case on one machine, not a speed guarantee.
See [presets](../user/presets.md) and the [MiniMax-H3 guide](../user/minimax-h3.md).
To run the same cases with the benchmark controller, see the
[MiniMax-H3 series](reproduction.md#minimax-h3-series).
