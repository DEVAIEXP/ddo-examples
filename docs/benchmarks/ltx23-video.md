# LTX 2.3 video benchmarks

[Test hardware and platform limits](hardware.md).
Watch the generated videos on the [samples page](ltx23-video-samples.md).

**Leaf control:** Windows and native Linux use Diffusers leaf offloading with
`use_stream=True`. WSL uses `use_stream=False` because streamed leaf offloading
was incompatible with the tested WSL environment; this is not a limitation
established for every WSL setup. This setting concerns weight offloading, not
video VAE decode streaming.

Presets resolve to the executed [transformer runtimes](../user/presets.md#transformer-runtimes); the VAE route
is independent. Scenario names link directly to [measurement details](ltx23-video-details.md).
Times are seconds; GPU is sampled **absolute driver usage**, RAM is process **RSS**,
and memory units are **GiB**. Average is denoise wall divided by steps, including
warmup, not completed warm GPU timing. Tracked total excludes command startup and
downloads. **Before reading the tables, see the [labels and memory glossary](glossary.md).**

In comparable overview tables, 🟢 ↓ marks a lower value and 🔴 ↑ marks a higher
value than the control for that table. Equal displayed values
have no arrow. Arrows describe measurements, not an overall preset ranking;
higher memory can accompany faster execution. The comparison tables below use
the same markers in each measurement scope; detailed phase tables have no arrows.
Session differences are noted with each comparison.

**Full run** includes all tracked phases: loading, text encoding, conditioning,
denoising, video/audio decoding, output conversion, encoding and saving. GPU
and RSS peaks cover that same tracked interval. Profile calibration, process
startup and downloads are excluded; this is not end-to-end command latency.

**Denoising** reports the sampling loop, including transformer prediction,
weight transfers and scheduler/latent updates, rather than an isolated forward
kernel timer. Legacy linear/Leaf measurements also include transformer retirement
inside that phase; newer instrumentation records retirement separately. Historical
values are preserved and are not relabelled as the narrower interval.
**Video VAE decode**
uses only the recorded `decode_video` interval, excluding VAE loading/cleanup,
audio decoding and file saving. Output conversion performed inside that interval
remains included: these records are phase latency, not a pure VAE-kernel timer.
Each phase's memory columns cover its own interval; global peaks and combined
decode-and-save timings are never substituted for a phase measurement.

## Windows — BF16, 8-second pressure workload

For the separate cumulative optimization series on VMM Fast BF16/default SDPA,
see [model-feature observations](model-features.md#windows-observations).
That series reuses the `vmm_fast` row below as its no-feature control and does
not replace this runtime comparison.

LTX 2.3 Distilled BF16, 1280×704, 193 frames at 24 fps, 8 denoising steps,
seed 43, and guitar image and audio conditioning. The RTX 3060 Ti 8 GiB runs
used NVIDIA driver 617.42 and default PyTorch SDPA. The operator trace was off.
Chunking, RoPE reuse and fused RoPE, phase modulation, compact timesteps,
in-place residuals and compilation were disabled. All four runs used
`exact-streaming` video decode on CUDA.

All four rows were measured with DDO 0.1.0rc6, allocator 0.1.0rc6, Torch
2.12.1+cu132 and Diffusers 0.43.0. On `vmm_fast`, DDO keeps new native GPU
memory below the Windows
[local budget ceiling](../user/runner-controls.md#local-budget-ceiling) by
default; the Leaf and linear runtimes have no such ceiling.

#### Full run

| Preset | Transformer runtime | Text encoder route | Video VAE route | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | Official Leaf hooks | Leaf | Resident | 419.42 | 8.00 | 41.31 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | `linear_runtime` | Leaf | Leaf | 404.31&nbsp;🟢&nbsp;↓ | 8.00 | 50.27&nbsp;🔴&nbsp;↑ |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | `linear_runtime` | Leaf | Leaf | 460.31&nbsp;🔴&nbsp;↑ | 8.00 | 42.32&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | `vmm_fast_runtime` | Native VMM | Resident | 388.46&nbsp;🟢&nbsp;↓ | 7.76&nbsp;🟢&nbsp;↓ | 33.01&nbsp;🟢&nbsp;↓ |

#### Denoising

| Preset | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 364.72 | 45.59 | 8.00 | 41.31 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 337.33&nbsp;🟢&nbsp;↓ | 42.17&nbsp;🟢&nbsp;↓ | 8.00 | 50.27&nbsp;🔴&nbsp;↑ |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 401.50&nbsp;🔴&nbsp;↑ | 50.19&nbsp;🔴&nbsp;↑ | 8.00 | 42.32&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 327.42&nbsp;🟢&nbsp;↓ | 40.93&nbsp;🟢&nbsp;↓ | 7.76&nbsp;🟢&nbsp;↓ | 33.01&nbsp;🟢&nbsp;↓ |

#### Video VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 18.95 | 6.53 | 15.22 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 19.10&nbsp;🔴&nbsp;↑ | 6.53 | 42.67&nbsp;🔴&nbsp;↑ |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 18.83&nbsp;🟢&nbsp;↓ | 6.53 | 15.87&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 18.43&nbsp;🟢&nbsp;↓ | 6.78&nbsp;🔴&nbsp;↑ | 15.58&nbsp;🔴&nbsp;↑ |

Leaf, One Shot Fast and Low RAM Safe exclude transformer cleanup from
denoise (0.19 s, 0.20 s and 0.19 s respectively). All four rows record video
decode separately from loading, cleanup, audio decode and saving.

Official Leaf ran without a standby purge. The DDO runs used a purge before the
transformer. Each row is a separate controller session on the same build and
driver; One Shot Fast and Low RAM Safe calibrated their profiles first, outside
the timed run. All four MP4s are byte-identical. The `vmm_fast` row is also the
default SDPA control for the Windows VMM Fast attention, INT8 and model-feature
comparisons.

See [phase measurements](ltx23-video-phases.md#windows-bf16) for this workload.

<a id="windows-video-attention"></a>

### Transformer self-attention on VMM Fast

All four runs use the same 8-second workload, build and saved transformer
profile. Default SDPA is the VMM Fast row from the runtime table; the cuDNN,
FlashAttention 2 and Sol sessions reuse it as their verified reference.
Separate diagnostics verified backend dispatch outside the timed measurements.

#### Full run

| Self-attention method | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 388.46 | 7.76 | 33.01 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 342.67&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🟢&nbsp;↓ | 33.01 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 337.25&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🟢&nbsp;↓ | 33.01 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 281.74&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🟢&nbsp;↓ | 33.02&nbsp;🔴&nbsp;↑ |

#### Denoising

| Self-attention method | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 327.42 | 40.93 | 7.76 | 33.01 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 281.34&nbsp;🟢&nbsp;↓ | 35.17&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🟢&nbsp;↓ | 33.01 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 276.55&nbsp;🟢&nbsp;↓ | 34.57&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🟢&nbsp;↓ | 33.01 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 220.34&nbsp;🟢&nbsp;↓ | 27.54&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🟢&nbsp;↓ | 33.02&nbsp;🔴&nbsp;↑ |

#### Video VAE decode

| Self-attention method | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 18.43 | 6.78 | 15.58 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 18.48&nbsp;🔴&nbsp;↑ | 6.74&nbsp;🟢&nbsp;↓ | 15.54&nbsp;🟢&nbsp;↓ |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 18.50&nbsp;🔴&nbsp;↑ | 6.74&nbsp;🟢&nbsp;↓ | 15.43&nbsp;🟢&nbsp;↓ |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 18.44&nbsp;🔴&nbsp;↑ | 6.74&nbsp;🟢&nbsp;↓ | 15.62&nbsp;🔴&nbsp;↑ |

In one timed run per case, cuDNN SDPA reduced denoise time by 14.1% and
tracked total by 11.8%, FlashAttention 2 by 15.5% and 13.2%, and Sol by 32.7%
and 27.5%. cuDNN and FlashAttention 2 are exact attention with different MP4
hashes from SDPA. Sol is approximate,
and its MP4 differs from SDPA; the user accepted its visual quality. See the
[attention phase measurements](ltx23-video-phases.md#windows-sol-attention).

<a id="linux-bf16"></a>

## Linux — BF16, 8-second pressure workload

For the separate cumulative optimization series on VMM Fast BF16/default SDPA,
see [model-feature observations](model-features.md#linux-observations).
That series reuses the `vmm_fast` row below as its no-feature control and does
not replace this runtime comparison.

LTX 2.3 Distilled BF16, 1280×704, 193 frames at 24 fps, 8 denoising steps,
seed 43, and guitar image and audio conditioning. The RTX 3060 Ti 8 GiB runs
used NVIDIA driver 615.71.09 and default PyTorch SDPA. The operator trace was
off. Chunking, RoPE reuse and fused RoPE, phase modulation, compact timesteps,
in-place residuals, compilation and standby purge were disabled. All four runs
used `exact-streaming` video decode on CUDA.

All four rows were measured with DDO 0.1.0rc6, allocator 0.1.0rc6, Torch
2.12.1+cu132 and Diffusers 0.43.0. The local budget ceiling is a Windows
control and does not apply on Linux.

#### Full run

| Preset | Transformer runtime | Text encoder route | Video VAE route | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | Official Leaf hooks | Leaf | Resident | 329.11 | 7.41 | 39.29 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | `linear_runtime` | Leaf | Leaf | 350.74&nbsp;🔴&nbsp;↑ | 7.29&nbsp;🟢&nbsp;↓ | 35.20&nbsp;🟢&nbsp;↓ |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | `linear_runtime` | Leaf | Leaf | 346.48&nbsp;🔴&nbsp;↑ | 7.48&nbsp;🔴&nbsp;↑ | 39.70&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | `vmm_fast_runtime` | Native VMM | Resident | 320.17&nbsp;🟢&nbsp;↓ | 7.69&nbsp;🔴&nbsp;↑ | 33.02&nbsp;🟢&nbsp;↓ |

#### Denoising

| Preset | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 283.65 | 35.46 | 7.41 | 39.28 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 272.50&nbsp;🟢&nbsp;↓ | 34.06&nbsp;🟢&nbsp;↓ | 7.29&nbsp;🟢&nbsp;↓ | 11.79&nbsp;🟢&nbsp;↓ |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 297.85&nbsp;🔴&nbsp;↑ | 37.23&nbsp;🔴&nbsp;↑ | 7.48&nbsp;🔴&nbsp;↑ | 39.69&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 266.20&nbsp;🟢&nbsp;↓ | 33.27&nbsp;🟢&nbsp;↓ | 7.69&nbsp;🔴&nbsp;↑ | 32.96&nbsp;🟢&nbsp;↓ |

#### Video VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 21.40 | 4.74 | 9.08 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 18.96&nbsp;🟢&nbsp;↓ | 4.75&nbsp;🔴&nbsp;↑ | 8.49&nbsp;🟢&nbsp;↓ |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 20.83&nbsp;🟢&nbsp;↓ | 4.74 | 9.30&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 19.00&nbsp;🟢&nbsp;↓ | 7.17&nbsp;🔴&nbsp;↑ | 13.91&nbsp;🔴&nbsp;↑ |

All four MP4s are byte-identical. They differ from the Windows MP4s of the same
recipe: matching settings do not produce identical files across platforms.
VMM Fast had the shortest tracked total and the lowest peak RSS, taking 8.94 s
less overall than Leaf (2.7%), with a higher absolute GPU peak.

One Shot Fast had a 11.15 s shorter denoise and a 2.44 s shorter video decode
than Leaf, but its full run took 21.63 s longer. Transformer attachment, which
pins the full CPU weights, took 28.14 s, and releasing 39.68 GiB of unused
PyTorch pinned host cache before VAE loading took 6.23 s; both are included in
its tracked total. Low RAM Safe released 4.65 GiB of host cache in 0.84 s.
Both linear cases applied their verified 0 GiB profiles, and all four rows
record `PYTORCH_ALLOC_CONF=expandable_segments:True`.

See [phase measurements](ltx23-video-phases.md#linux-bf16) for this workload.

<a id="linux-video-attention"></a>

### Transformer self-attention on VMM Fast

All four runs use the same 8-second workload, build and saved transformer
profile. Default SDPA is the VMM Fast row from the runtime table; the cuDNN,
FlashAttention 2 and Sol sessions reuse it as their verified reference.
Separate diagnostics verified backend dispatch outside the timed measurements.

#### Full run

| Self-attention method | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 320.17 | 7.69 | 33.02 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 320.21&nbsp;🔴&nbsp;↑ | 7.69 | 33.03&nbsp;🔴&nbsp;↑ |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 312.48&nbsp;🟢&nbsp;↓ | 7.69 | 33.02 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 258.72&nbsp;🟢&nbsp;↓ | 7.70&nbsp;🔴&nbsp;↑ | 33.03&nbsp;🔴&nbsp;↑ |

#### Denoising

| Self-attention method | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 266.20 | 33.27 | 7.69 | 32.96 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 266.74&nbsp;🔴&nbsp;↑ | 33.34&nbsp;🔴&nbsp;↑ | 7.69 | 32.97&nbsp;🔴&nbsp;↑ |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 258.64&nbsp;🟢&nbsp;↓ | 32.33&nbsp;🟢&nbsp;↓ | 7.69 | 32.97&nbsp;🔴&nbsp;↑ |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 204.05&nbsp;🟢&nbsp;↓ | 25.51&nbsp;🟢&nbsp;↓ | 7.70&nbsp;🔴&nbsp;↑ | 32.98&nbsp;🔴&nbsp;↑ |

#### Video VAE decode

| Self-attention method | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 19.00 | 7.17 | 13.91 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 18.91&nbsp;🟢&nbsp;↓ | 6.21&nbsp;🟢&nbsp;↓ | 13.64&nbsp;🟢&nbsp;↓ |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 19.06&nbsp;🔴&nbsp;↑ | 7.01&nbsp;🟢&nbsp;↓ | 14.19&nbsp;🔴&nbsp;↑ |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 19.66&nbsp;🔴&nbsp;↑ | 6.38&nbsp;🟢&nbsp;↓ | 14.49&nbsp;🔴&nbsp;↑ |

In one timed run per case, cuDNN SDPA showed no speed gain: its denoise was
0.54 s longer and its tracked total 0.04 s longer than SDPA. FlashAttention 2
reduced denoise time by 2.8% and tracked total by 2.4%, and Sol by 23.3% and
19.2%. cuDNN and FlashAttention 2 are exact attention with different MP4 hashes
from SDPA (PSNR Y 38.51 dB and 41.23 dB, SSIM Y 0.971 and 0.978). Sol is
approximate, and its MP4 differs from SDPA (PSNR Y 23.89 dB, SSIM Y 0.733).
See the [attention phase measurements](ltx23-video-phases.md#linux-sol-attention).

The smaller Linux gain from cuDNN and FlashAttention 2 than on Windows is
consistent with the default SDPA baselines: Linux PyTorch provides the flash
SDPA kernel, while the Windows build used here does not.

<a id="wsl-bf16"></a>

## WSL — BF16, 8-second pressure workload

LTX 2.3 Distilled BF16, 1280×704, 193 frames at 24 fps, 8 denoising steps,
seed 43, and guitar image and audio conditioning. The RTX 3060 Ti 8 GiB ran
with NVIDIA driver 617.42. The runtime series used default PyTorch SDPA and
CUDA `exact-streaming` decode. See the [WSL measurement settings](ltx23-video-details.md#wsl-8-second-workload).

#### Full run

| Preset | Transformer runtime | Text encoder route | Video VAE route | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | Official Leaf hooks | Leaf | Resident | 883.64 | 7.75 | 38.42 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | `linear_runtime` | Leaf | Leaf (no stream) | 1960.70&nbsp;🔴&nbsp;↑ | 8.00&nbsp;🔴&nbsp;↑ | 38.39&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | `vmm_fast_runtime` | Leaf | Resident | 700.53&nbsp;🟢&nbsp;↓ | 8.00&nbsp;🔴&nbsp;↑ | 38.27&nbsp;🟢&nbsp;↓ |

#### Denoising

| Preset | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 641.02 | 80.13 | 7.75 | 38.42 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 1725.82&nbsp;🔴&nbsp;↑ | 215.73&nbsp;🔴&nbsp;↑ | 8.00&nbsp;🔴&nbsp;↑ | 38.38&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 461.95&nbsp;🟢&nbsp;↓ | 57.74&nbsp;🟢&nbsp;↓ | 8.00&nbsp;🔴&nbsp;↑ | 30.92&nbsp;🟢&nbsp;↓ |

#### Video VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 19.52 | 5.31 | 21.15 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 19.49&nbsp;🟢&nbsp;↓ | 5.31 | 13.17&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 20.95&nbsp;🔴&nbsp;↑ | 7.77&nbsp;🔴&nbsp;↑ | 13.44&nbsp;🟢&nbsp;↓ |

The runtime cases ran in separate sessions. VMM Fast finished 20.7% sooner
than Leaf in these observations. Leaf and WSL Compat produced byte-identical
MP4s, each validated at 1280×704 with 193 frames and stereo 48 kHz audio.
The VMM Fast output differs. WSL shares host resources with Windows; host
state and code/dependency identities differ between sessions, so these
measurements compare recorded configurations rather than isolate a runtime
effect. Single observations do not establish repeatability.

### Transformer self-attention on VMM Fast

The SDPA reference is the VMM Fast row in the runtime table above. SDPA
and Sol use the same final 0.6289 GiB transformer profile,
non-native text encoder, resident CUDA exact-streaming VAE, 0.375 GiB staging,
24.625 GiB source cache and 0.5 GiB source registration. Driver 617.42 and
the recorded package, source, native-library and fixture identities match
within this pair. No purge or other model optimization is enabled.
cuDNN and FlashAttention 2 retain measurements from an earlier session with
its own profile and source/dependency identities. Their arrows compare
recorded values against the current SDPA reference; those differences do
not isolate the attention backend from session and configuration effects.

#### Full run

| Self-attention method | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 700.53 | 8.00 | 38.27 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 639.05&nbsp;🟢&nbsp;↓ | 8.00 | 38.30&nbsp;🔴&nbsp;↑ |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 634.33&nbsp;🟢&nbsp;↓ | 8.00 | 38.25&nbsp;🟢&nbsp;↓ |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 600.55&nbsp;🟢&nbsp;↓ | 8.00 | 37.53&nbsp;🟢&nbsp;↓ |

#### Denoising

| Self-attention method | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 461.95 | 57.74 | 8.00 | 30.92 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 405.87&nbsp;🟢&nbsp;↓ | 50.73&nbsp;🟢&nbsp;↓ | 8.00 | 30.95&nbsp;🔴&nbsp;↑ |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 400.50&nbsp;🟢&nbsp;↓ | 50.06&nbsp;🟢&nbsp;↓ | 8.00 | 30.94&nbsp;🔴&nbsp;↑ |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 359.22&nbsp;🟢&nbsp;↓ | 44.90&nbsp;🟢&nbsp;↓ | 8.00 | 31.01&nbsp;🔴&nbsp;↑ |

#### Video VAE decode

| Self-attention method | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 20.95 | 7.77 | 13.44 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 19.81&nbsp;🟢&nbsp;↓ | 7.70&nbsp;🟢&nbsp;↓ | 13.66&nbsp;🔴&nbsp;↑ |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 20.23&nbsp;🟢&nbsp;↓ | 7.65&nbsp;🟢&nbsp;↓ | 13.44 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 20.22&nbsp;🟢&nbsp;↓ | 7.64&nbsp;🟢&nbsp;↓ | 13.62&nbsp;🔴&nbsp;↑ |

Sol-Attn reduced denoise time by 22.2% and tracked total by 14.3% in this
single measured pair. The separate operator diagnostic confirmed eight
external FlashAttention 2 calls in video block 0 and 376 Sol annotations
in blocks 1–47, with zero video fallback calls. Both outputs contain 193
frames and finite audio; their MP4 hashes differ. The user accepted Sol's
visual quality.

The session profile was saved and applied successfully. Export to the global
profile directory was refused because a different profile already existed;
that file was preserved. This did not prevent the verified session profile
from being used by either measurement.

Separate diagnostics confirmed the cuDNN and external FlashAttention 2
operators and are excluded from timing. Both dense variants produced
different MP4 hashes from their original SDPA control. Their visual quality
and timing repeatability remain unassessed.

See [phase measurements](ltx23-video-phases.md#wsl-bf16) for this workload.

<a id="windows-int8"></a>

## Windows — INT8 transformer, 8-second workload

Same eight-second recipe, component routes and build as the Windows VMM Fast
BF16 rows above. Only the transformer changes: its 1344 attention and
feed-forward linears use the experimental
[INT8 W8A8 kernels](../user/kernels.md#int8-linears-for-minimax-h3-and-ltx-video)
(group-256 Hadamard rotation, one scale per 128 input columns), loaded from a
checkpoint converted once before the run. Gates, modulation and the input and
output projections stay BF16, as do the auxiliary components. The INT8
transformer runs at the structural VMM floor without a capacity profile.

Each INT8 row compares with the BF16 row of the same self-attention method,
directly above it; arrows follow that pairing. All six runs used the WDDM local
budget ceiling. See the [INT8 measurement details](ltx23-video-details.md#int8-windows).

#### Full run

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 388.46 | 7.76 | 33.01 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 326.75&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🟢&nbsp;↓ | 27.14&nbsp;🟢&nbsp;↓ |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) (reference) | 337.25 | 7.75 | 33.01 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 275.04&nbsp;🟢&nbsp;↓ | 7.76&nbsp;🔴&nbsp;↑ | 27.16&nbsp;🟢&nbsp;↓ |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) (reference) | 281.74 | 7.75 | 33.02 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 219.38&nbsp;🟢&nbsp;↓ | 7.75 | 27.16&nbsp;🟢&nbsp;↓ |

#### Denoising

| Transformer / self-attention | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 327.42 | 40.93 | 7.76 | 33.01 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 267.49&nbsp;🟢&nbsp;↓ | 33.44&nbsp;🟢&nbsp;↓ | 7.75&nbsp;🟢&nbsp;↓ | 27.14&nbsp;🟢&nbsp;↓ |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) (reference) | 276.55 | 34.57 | 7.75 | 33.01 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 216.57&nbsp;🟢&nbsp;↓ | 27.07&nbsp;🟢&nbsp;↓ | 7.76&nbsp;🔴&nbsp;↑ | 27.16&nbsp;🟢&nbsp;↓ |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) (reference) | 220.34 | 27.54 | 7.75 | 33.02 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 160.14&nbsp;🟢&nbsp;↓ | 20.02&nbsp;🟢&nbsp;↓ | 7.75 | 27.16&nbsp;🟢&nbsp;↓ |

#### Video VAE decode

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 18.43 | 6.78 | 15.58 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 18.43 | 6.96&nbsp;🔴&nbsp;↑ | 16.20&nbsp;🔴&nbsp;↑ |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) (reference) | 18.50 | 6.74 | 15.43 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 18.55&nbsp;🔴&nbsp;↑ | 6.82&nbsp;🔴&nbsp;↑ | 15.73&nbsp;🔴&nbsp;↑ |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) (reference) | 18.44 | 6.74 | 15.62 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 18.66&nbsp;🔴&nbsp;↑ | 6.98&nbsp;🔴&nbsp;↑ | 15.53&nbsp;🟢&nbsp;↓ |

INT8 reduced denoise time by 18.3%, 21.7% and 27.3%, and tracked total by
15.9%, 18.4% and 22.1%, with default SDPA, FlashAttention 2 and Sol
respectively. Peak process RSS fell by 5.86 GiB (17.8%) in every pair; the
absolute GPU peak was unchanged within 0.01 GiB. INT8 with Sol had the
shortest tracked total of all Windows rows: 219.38 s, 43.5% less than BF16
with default SDPA. Each figure is one timed run.

#### Output quality

INT8 output is not bit-identical to BF16. The table compares the luma (Y) of
all 193 frames: PSNR in dB and SSIM, higher is closer (see the
[glossary](glossary.md#output-similarity)). The first column pairs each case
with BF16 using the same self-attention method, isolating the INT8 effect; the
second uses BF16 with default SDPA.

| Case | PSNR Y (dB) / SSIM Y vs BF16, same attention | PSNR Y (dB) / SSIM Y vs BF16 default SDPA |
| --- | ---: | ---: |
| BF16 / FlashAttention 2 | N/A | 36.69 / 0.964 |
| BF16 / Sol-Attn (sparse) | N/A | 23.73 / 0.727 |
| INT8 / default SDPA | 33.44 / 0.940 | 33.44 / 0.940 |
| INT8 / FlashAttention 2 | 34.94 / 0.954 | 33.02 / 0.937 |
| INT8 / Sol-Attn (sparse) | 36.16 / 0.963 | 23.88 / 0.732 |

Sampled frames from every INT8 video show the same scene as BF16 without
visible artifacts. Sol itself changes the content relative to dense attention,
so the Sol rows stay close to BF16 Sol rather than to SDPA. See the
[INT8 phase measurements](ltx23-video-phases.md#windows-int8).

<a id="linux-int8"></a>

## Linux — INT8 transformer, 8-second workload

Same eight-second recipe, component routes and build as the Linux VMM Fast
BF16 rows above. Only the transformer changes: its 1344 attention and
feed-forward linears use the experimental
[INT8 W8A8 kernels](../user/kernels.md#int8-linears-for-minimax-h3-and-ltx-video),
loaded from the same converted checkpoint as the Windows rows. The INT8
transformer runs at the structural VMM floor without a capacity profile.
Each INT8 row compares with the BF16 row of the same self-attention method,
directly above it; arrows follow that pairing. See the
[INT8 measurement details](ltx23-video-details.md#int8-linux).

#### Full run

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) (reference) | 320.17 | 7.69 | 33.02 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 255.43&nbsp;🟢&nbsp;↓ | 7.52&nbsp;🟢&nbsp;↓ | 27.10&nbsp;🟢&nbsp;↓ |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) (reference) | 312.48 | 7.69 | 33.02 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 251.07&nbsp;🟢&nbsp;↓ | 7.52&nbsp;🟢&nbsp;↓ | 27.10&nbsp;🟢&nbsp;↓ |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) (reference) | 258.72 | 7.70 | 33.03 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 194.42&nbsp;🟢&nbsp;↓ | 7.52&nbsp;🟢&nbsp;↓ | 27.12&nbsp;🟢&nbsp;↓ |

#### Denoising

| Transformer / self-attention | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) (reference) | 266.20 | 33.27 | 7.69 | 32.96 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 206.56&nbsp;🟢&nbsp;↓ | 25.82&nbsp;🟢&nbsp;↓ | 7.52&nbsp;🟢&nbsp;↓ | 27.10&nbsp;🟢&nbsp;↓ |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) (reference) | 258.64 | 32.33 | 7.69 | 32.97 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 203.07&nbsp;🟢&nbsp;↓ | 25.38&nbsp;🟢&nbsp;↓ | 7.52&nbsp;🟢&nbsp;↓ | 27.10&nbsp;🟢&nbsp;↓ |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) (reference) | 204.05 | 25.51 | 7.70 | 32.98 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 146.16&nbsp;🟢&nbsp;↓ | 18.27&nbsp;🟢&nbsp;↓ | 7.52&nbsp;🟢&nbsp;↓ | 27.12&nbsp;🟢&nbsp;↓ |

#### Video VAE decode

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) (reference) | 19.00 | 7.17 | 13.91 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 18.99&nbsp;🟢&nbsp;↓ | 6.83&nbsp;🟢&nbsp;↓ | 14.69&nbsp;🔴&nbsp;↑ |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) (reference) | 19.06 | 7.01 | 14.19 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 18.92&nbsp;🟢&nbsp;↓ | 6.83&nbsp;🟢&nbsp;↓ | 14.59&nbsp;🔴&nbsp;↑ |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) (reference) | 19.66 | 6.38 | 14.49 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 18.92&nbsp;🟢&nbsp;↓ | 6.83&nbsp;🔴&nbsp;↑ | 14.55&nbsp;🔴&nbsp;↑ |

INT8 reduced denoise time by 22.4%, 21.5% and 28.4%, and tracked total by
20.2%, 19.7% and 24.9%, with default SDPA, FlashAttention 2 and Sol
respectively. Peak process RSS fell by 5.91 GiB to 5.92 GiB (17.9%) in every
pair, and the absolute GPU peak by 0.17 GiB to 0.18 GiB. INT8 with Sol had the
shortest tracked total of all Linux rows: 194.42 s, 39.3% less than BF16 with
default SDPA. Each figure is one timed run.

<a id="linux-int8-output-quality"></a>

#### Output quality

INT8 output is not bit-identical to BF16. The table compares the luma (Y) of
all 193 frames, as in the [Windows table](#output-quality).

| Case | PSNR Y (dB) / SSIM Y vs BF16, same attention | PSNR Y (dB) / SSIM Y vs BF16 default SDPA |
| --- | ---: | ---: |
| BF16 / FlashAttention 2 | N/A | 41.23 / 0.978 |
| BF16 / Sol-Attn (sparse) | N/A | 23.89 / 0.733 |
| INT8 / default SDPA | 34.31 / 0.947 | 34.31 / 0.947 |
| INT8 / FlashAttention 2 | 34.54 / 0.948 | 33.88 / 0.942 |
| INT8 / Sol-Attn (sparse) | 35.37 / 0.957 | 24.04 / 0.738 |

The Linux INT8 videos have not been visually reviewed. See the
[INT8 phase measurements](ltx23-video-phases.md#linux-int8).

## Recommendations

| Hardware / priority | Recommendation from these measurements |
| --- | --- |
| 8 GiB GPU, ample system RAM, speed | `vmm_fast` has the shortest tracked total in the completed Windows, native Linux and WSL 8-second runtime sets. In the Windows 8-second workload, with the local budget ceiling, its absolute GPU peak was 7.76 GiB versus 8.00 GiB for Official Leaf. |
| Fastest Windows generation | `vmm_fast` with the [INT8 transformer](#windows-int8) and Sol-Attn took 219.38 s, versus 388.46 s for BF16 with default SDPA. Both are approximate: check the output quality table for your use. For exact attention, INT8 with FlashAttention 2 took 275.04 s. |
| Lower process RAM on Windows | `vmm_fast` has the lowest peak process RSS in the BF16 8-second runtime comparison at 33.01 GiB; the INT8 transformer lowers it to 27.14 GiB. |
| Lower decoder GPU pressure | Leaf VAE with temporal streaming reduces decode GPU peak, at extra time and RAM. Prefer resident temporal decode when it fits. |
| Neither RAM nor GPU headroom is sufficient for decode | Consider supported VAE tiling; validate quality and account for assembled output memory. |
| WSL | Prefer profiled `vmm_fast` with bounded source registration for this 8-second workload. `wsl_compat` completed but took longer than official Leaf. |

`low_ram_safe` peaked at 42.42 GiB RSS in the Windows 8-second workload.
Capacity and performance depend on the workload and available memory.

Single observations, not statistical or arbitrary-model guarantees. Phase peaks
must not be summed.
See [presets](../user/presets.md), [reproduction](reproduction.md) and
[measurement details](ltx23-video-details.md) before comparing different recipes.
