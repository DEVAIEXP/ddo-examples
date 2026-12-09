# Reproduction

The benchmark controller runs the same public runners used in the
[model guides](../user/README.md). It adds a queue, profile checks, output
validation and resumable sessions. You can use the controller for a series or
run an individual recipe directly.

## Prepare the environment

Follow the [installation guide](../user/setup.md) for your platform.
Run the controller from the repository root with that environment's Python.
Windows, native Linux and WSL use separate environments and native libraries.

Prepare the reviewed custom blocks before measuring. Each recipe uses a pinned
checkpoint revision from the standard Hugging Face cache (`HF_HUB_CACHE`, or
`HF_HOME/hub`, or the user default). `--preflight` and `--execute` download that
revision when it is missing; the measured run itself stays offline. To use a
checkpoint stored elsewhere, pass its folder with `--checkpoint`.
Video recipes also need FFmpeg, FFprobe and the conditioning files distributed
under `benchmarks/inputs/`, in a folder named after the recipe. The LTX Video
recipe uses `benchmarks/inputs/ltx23-video-8s/man_guitar.png` and
`benchmarks/inputs/ltx23-video-8s/diff_vocal_song.mp3`.
See the [hardware notes](hardware.md) and
[runtimes and presets](../user/presets.md) for the scope of the published results.

| Recipe | Workload |
| --- | --- |
| `ltx23-image` | LTX 2.3 image, BF16, 1280×704, eight steps, seed 43 |
| `qwen-image21` | Qwen Image 2.1 Base, BF16, 1024×1024, 20 steps, seed 42 |
| `sdxl` | Stable Diffusion XL, BF16, 1024×1024, 30 steps, CFG 7.5, seed 42 |
| `ltx23-video-8s` | LTX 2.3 video, BF16, 1280×704, eight seconds, 193 frames at 24 fps, eight steps, seed 43, image and audio conditioning |
| `minimax-h3-1280` | MiniMax-H3 video with audio, BF16, 1280×704, 124 frames, 20 grid points, seed 2236370900 |

These are the current measured workloads. The controller's nominal VRAM setting
is not a limit on total GPU memory, and a published result does not guarantee
that a recipe fits another machine.

## Choose a series and preview its commands

`--recipe` selects the workload and `--family` the comparison. Running the
controller without a valid `--recipe` prints the available recipes. The
families and cases of each recipe are:

| Recipe | Family | Cases |
| --- | --- | --- |
| `ltx23-image` | `runtime` | `official-leaf`, `one-shot-fast`, `low-ram-safe`, `low-ram-safe-pre-vae-purge`, `nvme-baseline`, `vmm-fast` |
| | `attention` | `official-leaf`, `cudnn-sdpa`, `flash-attn2` |
| | `precision` | `sdnq-int4-leaf`, `sdnq-int4-ddo` |
| | `components` | `vmm-fast`, `nvme-baseline` |
| | `reuse` | `warm-process` |
| `qwen-image21` | `runtime` | `official-leaf`, `one-shot-fast`, `low-ram-safe`, `nvme-baseline`, `vmm-fast` |
| | `attention` | `official-leaf`, `cudnn-sdpa` |
| | `precision` | `sdnq-int4-leaf`, `sdnq-int4-ddo` |
| | `components` | `vmm-fast`, `nvme-baseline` |
| | `model-features` | `vmm-fast-control`, `single-frame`, `residual-alias`, `direct-padding`, `bands-256`, `bands-128`, `bands-256-no-direct-padding`, `bands-128-no-direct-padding`, `tiling-only` |
| `sdxl` | `runtime` | `official-resident`, `official-leaf`, `official-leaf-record-stream`, `one-shot-fast`, `vmm-fast` |
| `ltx23-video-8s` | `runtime` | `official-leaf`, `one-shot-fast`, `low-ram-safe`, `vmm-fast` |
| | `attention` | `cudnn-sdpa`, `flash-attn2`, `sol-attn` |
| | `precision` | `int8-g128`, `int8-g128-flash-attn2`, `int8-g128-sol-attn`, `fp8-weight-only`, `sdnq-int4-leaf`, `sdnq-int4-ddo` |
| | `model-features` | `rope-reuse`, `compact-timesteps`, `inplace-residuals`, `fused-rms-modulation`, `fused-rotary-pair`, `phase-modulation`, `frame-modulation`, `feed-forward-1024`, `normalization-1024` |
| `minimax-h3-1280` | `runtime` | `official-leaf`, `vmm-fast` |
| | `model-features` | `exact-recipe`, `exact-recipe-int8`, `fast-recipe`, `fast-recipe-int8` |
| | `attention` | `fast-recipe-sage`, `fast-recipe-sol-attn`, `fast-recipe-int8-sage`, `fast-recipe-int8-sol-attn` |
| | `precision` | `sdnq-int8-exact`, `sdnq-int8-fast` |
| | `reference` | `ref2va-exact`, `ref2va-exact-int8` (needs your reference media) |

This is the Windows list; some cases depend on the platform. `--list-cases`
prints the cases of one recipe and family for the selected platform, with what
each one runs:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-image --family runtime --list-cases
```

Each line shows a case name and what it runs:

```text
official-leaf               Diffusers Leaf reference (not a DDO preset), VAE diffusers_leaf
one-shot-fast               linear / one_shot_fast, transformer linear_runtime, VAE diffusers_leaf
low-ram-safe                linear / low_ram_safe, transformer linear_runtime, VAE diffusers_leaf
low-ram-safe-pre-vae-purge  linear / low_ram_safe, transformer linear_runtime, VAE diffusers_leaf, purge before VAE
nvme-baseline               vmm / nvme_baseline, transformer vmm_runtime, VAE diffusers_leaf
vmm-fast                    vmm / auto, transformer vmm_fast_runtime, VAE native_vmm
```

In the `runtime` family, cases are DDO backend/preset pairs, except
`official-leaf`, which is the official Diffusers Leaf reference. Other families
vary the attention method, component route, weight format or model feature;
their lines name that variation.

Omit `--execute` to preview the planned commands, with every runner argument,
without starting a model:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-image --family runtime
```

Add `--case one-shot-fast`, for example, to preview or run a single case.
Case names use hyphens; the DDO preset passed to the runner is
`one_shot_fast`.

| Family | Purpose |
| --- | --- |
| `runtime` | Compare the selected DDO presets with official Diffusers Leaf |
| `attention` | Compare transformer attention methods on VMM Fast |
| `precision` | Run the available saved SDNQ INT4, INT8 or FP8 comparisons |
| `components` | Compare supported encoder or VAE routes |
| `reuse` | Measure two LTX Image generations in one process |
| `model-features` | Measure the model's cumulative feature series |

Availability depends on the model and platform. Use `--list-cases` or
`--help` for the selected family rather than assuming every combination exists.
The primary video runtime series excludes the experimental NVMe baseline.

## Validate and execute

Preflight checks the environment, selected library, checkpoint and custom-block
identities before a model starts. It does not initialize CUDA. When explicitly
selecting a standalone VAE or FP8 repository, preparation can download its files
to the Hugging Face cache.

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-image --family runtime --preflight
```

After reviewing the preview and a successful preflight, execute the same series:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-image --family runtime --session-action restart --execute
```

For Linux or WSL, select `--platform linux` or `--platform wsl` and run from
the corresponding environment. Video commands accept `--ffmpeg-bin` with the
directory containing FFmpeg and FFprobe.

The controller checks that the installed native library matches the hash
recorded in its own allocator wheel and stores that hash in the session
identity, so a session cannot continue with a different library. To require a
specific build, also pass its SHA256 with `--expected-dll-sha256` on Windows or
`--expected-library-sha256` on Linux and WSL.

The controller follows the selected recipe's purge policy. Purge is not a
universal prerequisite. Windows recipes that request standby purge need the
required Windows permissions; native Linux and WSL do not use Windows standby purge.

## What happens during a run

1. The controller records the execution identity and checks compatibility.
2. It reuses a compatible final profile or runs the required calibration stages.
   VMM Fast can need two three-step calibrations; the second is skipped if the
   first produces a final profile. Official Leaf needs no DDO profile.
3. It applies the final profile and runs the measured recipe. Calibration time
   is kept separate from inference time.
4. It validates the metrics, effective configuration and generated image or
   video before marking a case complete.

Profiles are specific to their workload and execution route. A different input
shape, precision or feature configuration can require another profile.
Accepted profiles are also exported to the normal DDO profile store for later
runner use; conflicting profiles are preserved rather than silently replaced.

Progress shows completed and total cases, the current case and stage, and the
output directory. A calibration that is unnecessary is reported as skipped.

## Results and continuation

By default, sessions are written under:

```text
outputs/benchmarks/<platform>/<recipe>/sessions/<session-id>/
```

Use `--output-root` to choose another base directory. A session contains its
manifest, individual attempts, console logs, metrics, profiles and generated
media. Keep the manifest together with the referenced files.

At the first failure, the controller preserves the attempt, reports how many
cases remain and stops. Correct the cause before continuing; it does not
automatically retry the model.

To resume a compatible session, repeat the selection arguments, and any
optional path or hash arguments you used, with `--session-action continue`:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-image --family runtime --session-action continue --execute
```

Completed, verified work is skipped. The first incomplete stage gets a new
attempt. `--session-action restart` creates another session and preserves the
previous one. An interactive invocation can offer this choice; non-interactive
execution must make it explicit. Locks and active-child checks prevent
simultaneous continuation. An incompatible session cannot be resumed by changing
only its manifest.

## Attention and model features

Attention comparisons use VMM Fast with SDPA as the control. For example:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-image --family attention --attention-runtime vmm-fast
```

The controller looks for a compatible verified SDPA control, or prepares one
before the requested attention cases. `--reference-manifest` selects a
particular control explicitly; an incompatible explicit reference is rejected.
Operator confirmation runs separately from the timed measurement.
Install the selected method's dependencies as described in the
[installation guide](../user/setup.md).

The `model-features` family measures the feature sequence documented in
[cumulative model features](model-features.md). It preserves the control's
resident budget. Video cases use profiles matching their feature shapes;
Qwen shares the control profile for its VAE feature cases. Output comparisons
include the control and the parent of each branch.

## Optional series

### Windows LTX Image process reuse

The `reuse` family measures two generations in one process, with a dedicated
`warm_process` profile:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-image --family reuse --case warm-process
```

The reported combined total covers both generations. The random generator
advances, so the final PNG is not expected to equal a single seed-43 generation.

<a id="windows-ltx-video-runtime-series"></a>

### LTX Video runtime series

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-video-8s --family runtime --ffmpeg-bin "C:/ffmpeg/bin"
```

The preview shows the selected platform's encoder, transformer and VAE routes,
purge policy and exact-streaming decode settings. See the
[video results](ltx23-video.md) and [manual video recipes](../user/ltx2-video.md).

<a id="minimax-h3-series"></a>

### MiniMax-H3 1280×704 series

The `runtime` family runs the official Leaf control and DDO `vmm_fast` with
unmodified custom blocks; the `vmm-fast` summary records whether its MP4 equals
the Leaf MP4. The `model-features` family runs the exact recipe, the fast
recipe and both with the experimental INT8 transformer:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe minimax-h3-1280 --family runtime --ffmpeg-bin "C:/ffmpeg/bin"
python -B benchmarks/run_benchmark.py --platform windows --recipe minimax-h3-1280 --family model-features --ffmpeg-bin "C:/ffmpeg/bin"
```

The `precision` family runs the saved third-party SDNQ INT8 transformer
`OzzyGT/MiniMax_H3_sdnq_dynamic_8bit` on DDO's `sdnq_runtime`, with the same
exact and fast options (`sdnq-int8-exact`, `sdnq-int8-fast`). Like the other
SDNQ comparisons, each case first builds and validates its own SDNQ profile
with two forwards, and the text encoder uses official Leaf offload. Only the
transformer of the pinned revision is fetched; pass `--sdnq-model-path` for a
snapshot stored elsewhere:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe minimax-h3-1280 --family precision --ffmpeg-bin "C:/ffmpeg/bin"
```

The `attention` family runs the fast recipe, in BF16 and with the INT8
transformer, with SageAttention (`fast-recipe-sage`, `fast-recipe-int8-sage`) or
Sol-Attn (`fast-recipe-sol-attn`, `fast-recipe-int8-sol-attn`) instead of
FlashAttention 2. Each command equals its fast-recipe case except
`--transformer-attention`, and a stage is refused unless the report shows that
kernel applied. SageAttention needs the `sage` extra; Sol-Attn needs the
`flash-attn` and `kernels` extras. The Sol-Attn cases generate a different
scene and are kept for comparison only:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe minimax-h3-1280 --family attention --ffmpeg-bin "C:/ffmpeg/bin"
```

The `reference` family runs the `ref2va` workflow on the `transformer_ref`
partition with the exact recipe options, in BF16 (`ref2va-exact`) and with the
INT8 transformer (`ref2va-exact-int8`). The recipe ships no media: pass your own
image reference, audio reference and a UTF-8 prompt file in the model's
reference format that cites `<Picture 1>` and `<Audio 1>`. Results therefore
depend on your media. The INT8 case reads the `transformer_ref` partition of
the INT8 checkpoint:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe minimax-h3-1280 --family reference --reference-image IMAGE --reference-audio AUDIO --reference-prompt-file PROMPT.txt --ffmpeg-bin "C:/ffmpeg/bin"
```

The BF16 case keeps the 4096-row chunks of the `t2va` rows; the INT8 case uses
2048-row chunks, because with 4096 its `ref2va` denoise filled the card. The
BF16 forward time did not change with the chunk size, but the output is only
reproducible bit for bit with the chunk it was measured with. The
`transformer_ref` partition has its own AdaLN table, computed by a first
864×480 stage when missing. Every `vmm_fast` case of the series, `t2va` or
`ref2va`, is refused when the report shows another workflow or partition than
planned.

Unlike the `vmm-fast` cases of the other models, the MiniMax-H3 `vmm_fast`
cases run without a residency calibration, at the transformer's structural
floor (about 0.93 GiB resident). The denoise of this model is compute-bound:
at 1280×704 a forward computes for about 111 s, while streaming the roughly
40 GB of BF16 transformer weights it reads takes about 2 s over PCIe 4.0 x16,
and DDO's prefetch overlaps that transfer with the computation. Keeping more
weights resident therefore saves almost no time and takes device memory the
high-resolution activations need. When the model was calibrated at 864×480,
the higher-residency candidate was not faster than the floor (35.89 s against
35.76 s per forward), so the calibration kept the floor, and probing that
candidate raised the GPU peak to 7.81 GiB. The published MiniMax-H3 rows were
measured the same way. The SDNQ cases still build and validate their own
profile: without one, the packed runtime kept 5.0 GiB of weights resident and
the activations no longer fit (about 221 s per forward at 864×480); its
calibrated profile kept 0 GiB resident.

Use `--platform linux` on Linux; the measured Linux rows were run this way. The
`--case` selection is part of the session identity: to continue an
interrupted session with `--session-action continue`, repeat the original
selection, and the controller skips the cases already completed. On an 8 GiB
card, close other GPU applications before the `ref2va` INT8 case. The INT8 cases use the published converted
transformer `elismasilva/minimax_h3_int8_convrot256_g128` from the Hugging Face
cache, downloading only the partition the family needs when missing;
`--int8-checkpoint` selects another Hub ID or a folder converted as described
in the [MiniMax-H3 guide](../user/minimax-h3.md#int8-transformer-experimental).
Select a BF16 `--case` to run without it. The feature, attention and SDNQ cases load a saved
AdaLN table; when it does not exist yet, the first case adds a short 864×480
stage that computes it. A stage is refused when the GPU link was below its full PCIe
width, when DDO reports a fault, plan mismatch or transport failure, or when the
MP4 does not have 124 frames at the planned size with an audio stream. Each run
takes about 12 to 85 minutes on the measured machine (`ref2va` about 45 to 75
minutes with one image reference); see the
[MiniMax-H3 results](minimax-h3.md).

<a id="windows-ltx-image-sdnq-int4"></a>
<a id="qwen-saved-sdnq-int4-pair"></a>
<a id="ltx-video-saved-sdnq-int4-pair"></a>

### Saved SDNQ INT4 comparisons

For a supported Windows model, select `--family precision`. The saved INT4
snapshot also uses a pinned revision from the Hugging Face cache and is
downloaded by `--preflight` or `--execute` when missing; for the image models
only its packed transformer is fetched. Use `--sdnq-model-path` for a snapshot
stored elsewhere:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe qwen-image21 --family precision
```

The pair uses official Leaf and DDO's `sdnq_runtime` with the same saved
quantized transformer and auxiliary weights. DDO uses its own SDNQ profile:
a two-step baseline and an optional two-step validation, without decode.
A dense BF16 or VMM residency profile cannot substitute for it.

Equivalent model-specific commands are in the optional weight-format sections
of the [LTX Image](../user/ltx2-image.md),
[Qwen](../user/qwen-image-21.md) and [LTX Video](../user/ltx2-video.md) guides.
The video INT4 investigation remains unresolved; its availability is not a
performance recommendation.

<a id="ltx-video-int8"></a>

The LTX video INT8 cases `int8-g128`, `int8-g128-flash-attn2` and
`int8-g128-sol-attn` use the published converted transformer
`elismasilva/ltx2.3_int8_convrot256_g128`, downloaded to the Hugging Face cache
when missing. `--int8-checkpoint` selects another local root or Hub ID:

```shell
python -B benchmarks/run_benchmark.py --platform windows --recipe ltx23-video-8s --family precision --case int8-g128-sol-attn
```

Each case runs one measurement at the structural VMM floor, without a capacity
profile, and hashes the converted shards and kernel sources before timing.
See the [video guide](../user/ltx2-video.md#int8-transformer-experimental) for the converter.
Compare each case with the BF16 runtime or attention session of the same build.

Saved video FP8 remains available as the `fp8-weight-only` case, selected
with `--fp8-model-path`. It uses a separate profile and does not convert weights
during the measured run.

These examples are previews. Add `--preflight`, then the explicit session
action and `--execute` as above when ready to run.

## Run a recipe manually

The controller is optional. Each model guide contains direct commands with
arguments passed to the public runner:

| Model | Manual recipes |
| --- | --- |
| LTX 2.3 Image | [LTX Image runners and presets](../user/ltx2-image.md) |
| Qwen Image 2.1 | [Qwen runners and presets](../user/qwen-image-21.md) |
| LTX 2.3 Video | [LTX Video runners and presets](../user/ltx2-video.md) |

Choose the same preset, component routes, attention method, inputs, precision,
seed, steps, purge policy and profile used by the benchmark line.
The controller's preview is the exact command reference when reproducing a
particular case. Run any required profile-build commands first, then the
measurement with that final profile.

The Qwen official Leaf recipe on WSL explicitly uses
`PYTORCH_ALLOC_CONF=expandable_segments:False`. Apply this assignment to that
manual recipe only; it does not change other recipes or the shared runner default.

## Publish benchmark tables

Keep the original metrics, manifest and output identity with every accepted
measurement. Compare matching workloads and report the driver, environment,
effective routes, attention method and profile. Verify the generated media
before accepting a result.

Use the current model pages' Full run, Denoising and VAE decode tables.
Full run includes all tracked phases; denoising and VAE decode use their own
measured intervals and peaks. Saving time is excluded from isolated VAE decode.
Never fill a missing phase peak with a global peak, treat missing values as zero,
or combine phases from different runs. See the [measurement glossary](glossary.md).
