# MiniMax-H3 video and audio

The MiniMax-H3 runners generate a video with synchronized audio from a text prompt
(the `t2va` workflow) or guided by reference images and audio
([`ref2va`](#reference-guided-generation-ref2va)). They run the 33-billion-parameter transformer and the
33-billion-parameter text encoder on an 8 GiB GPU by streaming their weights
from host memory with DDO.

> **Experimental.** MiniMax-H3 support is a pre-release integration measured on
> one machine, under Windows and native Linux; WSL was not measured. The
> measurements used DDO and allocator `0.1.0rc6`, the first packages that support this model. The
> runners require Diffusers 0.43.0 or later.

## Model, license and requirements

The weights come from [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
under the **MiniMax H3 Community License Agreement**, not under this repository's
license. Read it before downloading. Among other terms, it grants rights only
within its "Applicable Territory", which excludes the European Union, the United
Kingdom, the Republic of Korea and the United States, and it restricts how the
model and its outputs may be used. These runners load the original checkpoint;
no modified or redistributed weights are used.

The runners use the
[MiniMax-H3 custom blocks](https://huggingface.co/elismasilva/minimax_h3_video_custom_blocks)
with official Diffusers. The custom blocks hold the model code and the
optimizations measured in the [benchmarks](../benchmarks/minimax-h3.md). Complete
[installation](setup.md) first. The runners load the custom blocks from that Hub
repository by default (its `main` branch, through the Hugging Face cache); pass
`--custom-blocks-revision <commit-sha>` to pin a revision, or `--custom-blocks`
with a local checkout. The benchmark controller uses a local clone at its
pinned revision; prepare it with:

```powershell
python -B scripts/setup_custom_blocks.py --model minimax_h3
```

Custom blocks execute Python: review their source before trusting them.

Requirements of the measured setup:

- **GPU:** 8 GiB of VRAM with BF16 support (an RTX 3060 Ti was measured). The
  exact recipe peaked at 6.05 GiB absolute at 864×480 and 6.93-7.06 GiB at high
  resolution under Windows (6.36 GiB at 1280×704 under Linux); the fast recipe
with the INT8 transformer at 7.08 GiB at 1280×704. Close other GPU
applications for `ref2va` with the INT8 transformer: under Linux it peaked at
7.69 GiB.
- **RAM:** 64 GiB. The recommended recipes keep a 24.625 GiB host source cache;
  their process RSS peaked at about 27 GiB.
- **Disk:** about 134 GiB for the `t2va` components of the checkpoint, on a fast
  drive (NVMe was measured).
- **Optional:** FlashAttention 2 for the fast recipe; see
  [optional kernels](kernels.md). Triton and about 20 GiB more disk for the
  experimental [INT8 transformer](#int8-transformer-experimental).

The default checkpoint is `MiniMaxAI/MiniMax-H3`. Only the `t2va` components are
read: `transformer`, `text_encoder`, `vae`, `audio_vae`, `tokenizer`,
`processor` and the two schedulers. Missing files download to the standard
Hugging Face cache. The `ref2va` workflow reads `transformer_ref`, a second
transformer of the same size, instead of `transformer`. Pass `--model-path /path/to/model` to read an existing local
folder, and `--local-files-only` for offline runs with all files cached.

## Available runners

| Script in `scripts/minimax_h3/` | Purpose |
| --- | --- |
| `run_dynamic_modular_vmm.py` | DDO `vmm_fast` runner with the model optimizations; the recommended entry |
| `run_diffusers_leaf.py` | Staged control with official Diffusers leaf offload |
| `convert_int8_transformer.py` | Optional local conversion for the experimental [INT8 transformer](#int8-transformer-experimental); the converted weights are also published |
| `run_dynamic_modular_sdnq.py` | Comparison runner for a saved SDNQ transformer on DDO's `sdnq_runtime` (see the [benchmarks](../benchmarks/minimax-h3.md#comparison-with-a-saved-sdnq-int8-transformer)) |
| `run_block_influence_diagnostics.py` | Diagnostic: per-block update size across forwards (used to choose cache spans) |
| `run_block_kernel_profile.py` | Diagnostic: kernel time split of one resident transformer block |

Inspect available options:

```powershell
python -B scripts/minimax_h3/run_dynamic_modular_vmm.py --help
```

## Run the model

The commands below use 864×480, 124 frames, 20 grid points and seed
2236370900, with the dominoes prompt built into the runners. The benchmark
workload adds the [high-resolution](#high-resolution) options and the speech
close-up prompt of the
[measurement details](../benchmarks/minimax-h3-details.md#workload-and-measurement-scope).
Run them from an activated, installed environment and from the repository root.

`--steps` counts sigma grid points: 20 grid points run 19 transformer forwards.
The pipeline default of the model is 50 steps; 20 is the measured recipe.

### Exact recipe

Every optimization in this command is exact: at 864×480 the MP4 is identical
byte for byte to the official Leaf control with unmodified blocks, in 39.6% of
its time on the measured machine. At 1280×704, with the chunking options of
[high resolution](#high-resolution), it took 44.6% of the Leaf control's time
under Windows and 70.3% under Linux, where the Leaf control did not fill the
GPU.

```powershell
python -B scripts/minimax_h3/run_dynamic_modular_vmm.py `
  --memory-monitor rss `
  --save-metrics `
  --show-denoise-steps `
  --ddo-profile auto `
  --ddo-vmm-source-cache-gb 24.625 `
  --ddo-vmm-source-registered-gb 24.625 `
  --text-encoder-read-layers-only `
  --adaln-free-transformer `
  --adaln-table outputs/minimax_h3/adaln_tables/t2va_124f_20grid.safetensors `
  --vae-resident-decoder `
  --vae-offload-decoded-chunks `
  --vae-denormalize-frames 8 `
  --rotary-without-concat `
  --output-dir outputs/minimax_h3/exact
```

What each option does:

| Option | Effect |
| --- | --- |
| `--ddo-vmm-source-cache-gb 24.625 --ddo-vmm-source-registered-gb 24.625` | Native weight transport with a retained host source cache for the text encoder and transformer. Shorter text encoding; more process RSS. With less RAM, set both to `0`: at 864×480 the exact recipe then peaked at 15.13 GiB RSS instead of 26.88 GiB, with about 1% more time and the same MP4. |
| `--text-encoder-read-layers-only` | Loads only the 51 text-encoder layers the pipeline reads. |
| `--adaln-free-transformer` | Loads the original checkpoint without the AdaLN projection weights (about 13 billion parameters). |
| `--adaln-table PATH` | Loads the precomputed AdaLN modulation table, or computes it (about 20 s) and saves it at `PATH` when it is missing or does not match. Keep one file per grid; it can be reused across frame sizes. |
| `--vae-resident-decoder` | Keeps the video decoder on the GPU instead of offloading it. |
| `--vae-offload-decoded-chunks` | Moves decoded frame chunks to host memory as they are produced. |
| `--vae-denormalize-frames 8` | Reverts the pixel normalization eight frames at a time; lowers the decode peak by about 1.1 GiB. |
| `--rotary-without-concat` | Applies RoPE without concatenated temporaries; about 0.3 s per forward. |

`--ddo-profile auto` needs no calibration run for this model: when no saved
profile matches, the transformer runs at its structural floor (0.93 GiB
resident). On the measured machine, calibration chose that floor anyway,
because the denoise is compute-bound.

### Fast recipe

Add these options to the exact recipe for a shorter run whose output differs at
content level (details of clothing, objects or individual dominoes), without
visible artifacts in the measured prompts:

```powershell
  --transformer-attention flash-attn2 `
  --block-cache-spans 3-16 `
  --block-cache-reuse-forwards 7-14 `
```

FlashAttention 2 must be installed. The block step cache skips transformer
blocks 3 to 16 in forwards 7 to 14 and reuses the update those blocks produced
in the previous computed forward. Use a separate output directory. The fast
recipe took 23.8% less time than the exact recipe at 864×480 and 30.1-31.7% less
at high resolution. Both options are approximate: review the output before you
rely on it.

### High resolution

The model was trained around a 1344×768 canvas. Width and height must be
multiples of 32, so use 1344×768 or 1280×704 rather than 1280×720. Add these
options to either recipe:

```powershell
  --width 1280 `
  --height 704 `
  --feed-forward-chunk-size 4096 `
  --normalization-chunk-size 4096 `
```

With the fast recipe, also add `--block-cache-delta-dtype same`, which stores
the cached update in BF16 instead of float32. On the measured machine under
Windows a 1280×704 video took about 37.2 minutes with the exact recipe and about
25.8 minutes with the fast recipe (29.1 and 25.4 minutes under Linux); 1344×768
took 46.4 and 31.7 minutes under Windows, and the fast 1344×768 run used
7.56 GiB of the 8 GiB GPU during denoising.

Keep both chunk sizes at these sizes. Without them, each block computes its
feed-forward over the whole sequence; at 1280×704 under Windows the GPU filled
up and a forward took up to 388 s instead of about 111 s. Under Linux the
unchunked run still fit, at a 7.69 GiB GPU peak instead of 5.95 GiB. The chunks change rounding in
the last feed-forward chunk, so the high-resolution video is not byte-identical
to an unchunked run; the difference is not visible.

### INT8 transformer (experimental)

The six linears of every transformer block (query, key, value, attention output
and the two feed-forward linears) can compute in INT8 instead of BF16. At
1280×704 this took 15.3% less time with the exact recipe and 19.4% less with the
fast recipe under Windows (19.8% and 20.6% under Linux), in one measured
prompt. The output changes at content level, like
the fast recipe; review it before you rely on it. Combined with the fast recipe,
the measured video rendered clasped hands as a lumpy, wet-looking mass; with the
exact recipe the hands stayed clean. The text encoder, the
transformer's other layers and the VAEs stay in BF16.

The INT8 kernels are Triton kernels of this repository: install the `kernels`
extra (see [installation](setup.md#choose-optional-features)). They were
validated only on an RTX 3060 Ti; GPUs without BF16 support, such as the RTX 20
series, are not supported. The first forward of a new weight shape also selects
the matrix-multiplication tiling and caches it on disk.

The converted weights are published in
[`elismasilva/minimax_h3_int8_convrot256_g128`](https://huggingface.co/elismasilva/minimax_h3_int8_convrot256_g128).
Add this option to the exact or fast recipe, with the high-resolution options:

```powershell
  --int8-transformer `
```

Without a value, `--int8-transformer` uses that repository through the Hugging
Face cache and downloads only the partition of the selected workflow, about
20 GiB: `transformer` for `t2va`, `transformer_ref` for
[`ref2va`](#reference-guided-generation-ref2va). With `--local-files-only`, the
partition must already be in the cache. The weights are derived from
`MiniMaxAI/MiniMax-H3` and remain under its license; the repository includes a
`NOTICE` and a copy of the license (`LICENSE-MiniMax-H3`).

To convert the transformer yourself instead, run the converter once. It reads
the original checkpoint, quantizes the block linears with a group-256 Hadamard
rotation and one scale per 128 input columns, writes about 20 GiB and the same
`NOTICE` and license copy, and its output folder is passed as the value of
`--int8-transformer`. Add `--subfolder transformer_ref` to convert the `ref2va`
partition into the same folder:

```powershell
python -B scripts/minimax_h3/convert_int8_transformer.py `
  --output D:/models/MiniMax-H3-int8-g128
```

The INT8 transformer needs `--adaln-free-transformer` and `--adaln-table`,
which both recipes already include. It runs at its own structural floor; a
`--ddo-profile` is not applied to it.

<a id="attention-kernels"></a>

### Attention kernels

`--transformer-attention` selects the transformer attention kernel. The fast
recipe uses `flash-attn2`; the other values are:

| Value | Kernel | Output |
| --- | --- | --- |
| `default` | PyTorch SDPA | Reference, used by the exact recipe |
| `cudnn` | cuDNN SDPA | Approximate (summation order) |
| `flash-attn2` | FlashAttention 2 | Approximate (summation order) |
| `sage` | SageAttention 2.2: INT8 query-key and FP16 probability-value products | Approximate; keeps the scene |
| `sol-attn` | Bundled Sol-Attn sparse attention in blocks 1-49, FlashAttention 2 in block 0 | Different content |

At 1280×704 on Windows, replacing `flash-attn2` with `sage` in the fast recipe
took 17.0% less time with BF16 and 21.7% less with the INT8 transformer (18.2%
and 23.0% on Linux), kept the same scene and used about 0.5 GiB more GPU
memory; see the
[attention comparison](../benchmarks/minimax-h3.md#attention-kernels).
`sol-attn` was faster still, but generated a different person and kitchen for
the same seed: use it only when matching the default output does not matter.

`sage` needs the `sage` extra (see
[installation](setup.md#choose-optional-features)), which installs a community
Windows build of [SageAttention](https://github.com/thu-ml/SageAttention)
(Apache-2.0) for CUDA 13 and Torch 2.10 or newer. On Linux, install a
SageAttention 2.2 build for your CUDA and Torch yourself; the Linux rows used
SageAttention 2.2.0 built from the official source. Both were measured with an
RTX 3060 Ti. `sol-attn` needs the `flash-attn` and `kernels`
extras; see [optional kernels](kernels.md).

### Prompt and length

Pass your own text with `--prompt`. The built-in prompt (printed by the
[measurement details](../benchmarks/minimax-h3-details.md#workload-and-measurement-scope))
uses a structured form: an `integrated_multimodal_description:` section with
timed beats, followed by `overall_soundscape:` and `non_diegetic_music:`
sections for the audio. A single `integrated_multimodal_description:` section
also works, as in the other prompts of the benchmark. `--num-frames` counts
frames at 24 fps; the custom blocks round it up to `17 * n + 5` frames and limit
the length to 5-15 seconds. Longer videos need more memory and more time per
forward.

<a id="reference-guided-generation-ref2va"></a>

### Reference-guided generation (`ref2va`)

`--workflow ref2va` generates from reference media on the `transformer_ref`
partition. Pass each image with `--reference-image` and each audio track (voice
or music) with `--reference-audio`; repeat the option for several. Images are
labelled `<Picture 1>`, `<Picture 2>`, ... and audio tracks `<Audio 1>`, ... in
the given order, and an audio reference is truncated to the generated duration.
At least one image reference is needed.

The prompt is required and encoded verbatim. Write it in the model's reference
format, with the six sections `subject_definitions`, `summary`,
`retention_analysis`, `detailed_description`, `overall_soundscape` and
`non_diegetic_music`, citing the references by their labels; see the
[reference prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)
of the model. Add the options to either recipe; use a separate AdaLN table file,
because `transformer_ref` has its own table:

```powershell
  --workflow ref2va `
  --reference-image path/to/image.png `
  --reference-audio path/to/audio.wav `
  --prompt (Get-Content -Raw path/to/prompt.txt) `
  --adaln-table outputs/minimax_h3/adaln_tables/ref2va_124f_20grid.safetensors `
```

Each image reference is scaled to a 2048-pixel short edge, keeping its aspect
ratio, and enters the transformer twice: as latent rows of the video VAE and as
vision tokens of the text encoding. With one image at 1280×704 the sequence
grows from about 33,400 to 48,600 rows, and a forward took about twice as long
as with `t2va` (about 214 s with BF16 under Windows, 163 s under Linux). With the INT8 transformer, use
`--feed-forward-chunk-size 2048 --normalization-chunk-size 2048`: with 4096 its
denoise filled the 8 GiB card and forwards took 477-632 s instead of about
190 s. See the [benchmarks](../benchmarks/minimax-h3.md#ref2va).

### Official Diffusers Leaf control

The control used as the reference of the benchmark, with unmodified blocks:

```powershell
python -B scripts/minimax_h3/run_diffusers_leaf.py `
  --memory-monitor rss `
  --save-metrics `
  --show-denoise-steps `
  --output-dir outputs/minimax_h3/official-leaf
```

It took 1918.01 s at 864×480 and 5004.75 s at 1280×704 under Windows on the
measured machine (2488.02 s at 1280×704 under Linux),
and reached about 56-57 GiB of process RSS through memory-mapped weight pages. The Leaf runner accepts the same
model-optimization options as the DDO runner, except the step cache and the
attention selection.

## Optional memory options

These exact options lower the denoise GPU peak at a small time cost. They are
not needed at 864×480; the two chunk sizes are needed at
[high resolution](#high-resolution):

- `--feed-forward-chunk-size ROWS`: runs each block's feed-forward over `ROWS`
  sequence rows at a time (4096 saved 0.88 GiB at 864×480 for about 1% more time).
- `--normalization-chunk-size ROWS`: the same for the normalization and
  modulation.
- `--inplace-residuals`: adds residuals into the block input (0.14 GiB less);
  it cannot be combined with the block step cache.

## Metrics

Use `--show-metrics --save-metrics` to print and save the phase report; the
runner prints the paths of the report and the MP4 under `--output-dir`.
`--show-denoise-steps` prints each forward's time. Select `--memory-monitor rss`
to match the benchmark tables.

See the [benchmark results](../benchmarks/minimax-h3.md) and the
[shared controls](runner-controls.md).
