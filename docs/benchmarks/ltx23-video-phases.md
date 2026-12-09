# LTX 2.3 video phase measurements

[Results and recommendations](ltx23-video.md) · [Scenario details](ltx23-video-details.md) · [Measurement glossary](glossary.md)

Each table compares cases within one recorded phase. Cases are always rows;
columns are latency, sampled absolute GPU peak and process RSS peak, in GiB.
There are no comparison arrows in phase tables. Runtime, transformer attention,
precision and cumulative features are separate comparisons. All values refer
to the same selected observations as the results page; diagnostics and profile
calibration are excluded. Phase peaks must not be summed.

Denoising is sampling-loop latency, including prediction, weight transfers and
scheduler/latent updates. Legacy linear/Leaf records also include transformer
retirement; their published observations retain that scope. New instrumentation
records retirement separately. These values are not isolated transformer-forward
kernel timings. Windows Leaf/linear phase peaks come from the same selected
runtime reports as their published totals. The current Windows Leaf, One Shot Fast and Low RAM Safe observations
record decode and transformer retirement separately.

Video VAE decode covers only `decode_video`, excluding VAE loading/cleanup,
audio decoding and saving. Conversion performed inside that phase remains
included. N/A means that interval or metric was not recorded. Combined
decode-and-save values are retained only
under the explicitly labelled legacy aggregate. Other setup, decoder and output
phases are expandable below each comparison.

<a id="windows-bf16"></a>

## Windows — BF16, 8-second pressure workload

Each preset is a separate controller session on the same build and driver. Purge differences are documented on the results page.

### Runtime comparison

#### Text encoder

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 18.33 | 3.28 | 25.75 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 17.25 | 3.28 | 25.76 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 17.22 | 3.28 | 25.89 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 10.93 | 4.96 | 26.11 |

#### Denoising

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 364.72 | 8.00 | 41.31 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 337.33 | 8.00 | 50.27 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 401.50 | 8.00 | 42.32 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 327.42 | 7.76 | 33.01 |

#### Video VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 18.95 | 6.53 | 15.22 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 19.10 | 6.53 | 42.67 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 18.83 | 6.53 | 15.87 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 18.43 | 6.78 | 15.58 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 6.47 | 2.73 | 11.40 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 7.33 | 2.73 | 25.99 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 6.93 | 2.73 | 25.99 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 6.58 | 2.70 | 11.41 |

**Image conditioning encoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 1.64 | 1.44 | 5.90 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 2.24 | 1.44 | 13.97 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 2.02 | 1.44 | 13.97 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 1.93 | 2.70 | 8.10 |

**Audio conditioning preparation**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.58 | 1.22 | 5.42 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.48 | 1.22 | 8.18 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.46 | 1.22 | 8.18 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.40 | 2.71 | 6.86 |

**Transformer load and preparation**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 1.34 | 1.18 | 5.40 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 1.27 | 1.18 | 6.85 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 1.05 | 1.18 | 6.85 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 1.41 | 2.71 | 6.84 |

**Transformer attachment**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.11 | 1.11 | 5.40 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 11.19 | 1.13 | 41.49 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.54 | 1.52 | 7.23 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 11.07 | 2.73 | 32.96 |

**Transformer cleanup**

Leaf, One Shot Fast and Low RAM Safe record retirement separately from denoise.

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) | 0.19 | 8.00 | 41.31 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.20 | 8.00 | 50.27 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.19 | 8.00 | 42.32 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.85 | 2.50 | 7.27 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 1.16 | 2.49 | 34.73 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 1.18 | 2.43 | 8.13 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 1.11 | 6.77 | 8.11 |

**Cleanup video VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.33 | 6.53 | 8.15 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.27 | 6.53 | 37.54 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.28 | 6.53 | 9.04 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.36 | 6.47 | 11.03 |

**Load audio VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.15 | 1.17 | 8.21 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.19 | 1.15 | 37.58 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.14 | 1.17 | 9.09 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.14 | 5.09 | 11.10 |

**Audio VAE decode**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.03 | 1.21 | 8.15 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.03 | 1.21 | 37.54 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.03 | 1.21 | 9.03 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.03 | 5.09 | 11.03 |

**Cleanup audio VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.21 | 1.40 | 8.15 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.22 | 1.40 | 37.55 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.23 | 1.40 | 9.04 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.25 | 5.09 | 11.03 |

**Load vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.60 | 1.34 | 8.15 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.73 | 1.33 | 37.55 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.55 | 1.35 | 9.04 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.64 | 5.09 | 11.03 |

**Vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.55 | 1.58 | 6.32 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.55 | 1.58 | 33.77 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.54 | 1.58 | 7.20 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.61 | 5.09 | 7.25 |

**Cleanup vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 0.23 | 1.58 | 6.32 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 0.22 | 1.58 | 33.77 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 0.23 | 1.58 | 7.20 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.26 | 5.09 | 7.25 |

**Save video**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#windows-8-second-leaf) (reference) | 1.94 | 1.11 | 7.50 |
| [`one_shot_fast`](ltx23-video-details.md#windows-8-second-one-shot-fast) | 2.03 | 1.11 | 34.95 |
| [`low_ram_safe`](ltx23-video-details.md#windows-8-second-low-ram-safe) | 2.02 | 1.11 | 8.39 |
| [`vmm_fast`](ltx23-video-details.md#windows-8-second-vmm-fast) | 1.95 | 5.09 | 8.43 |

</details>

<a id="windows-sol-attention"></a>

Attention changes only the eligible transformer path; the same decoder scope is reported for all four mechanisms. All four runs share the build, profile and local budget ceiling of the VMM Fast control. Operator diagnostics are outside these measurements.

### Transformer self-attention on VMM Fast

#### Text encoder

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 10.93 | 4.96 | 26.11 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 11.51 | 4.96 | 26.11 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 11.35 | 5.03 | 26.11 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 11.60 | 4.96 | 26.11 |

#### Denoising

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 327.42 | 7.76 | 33.01 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 281.34 | 7.75 | 33.01 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 276.55 | 7.75 | 33.01 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 220.34 | 7.75 | 33.02 |

#### Video VAE decode

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 18.43 | 6.78 | 15.58 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 18.48 | 6.74 | 15.54 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 18.50 | 6.74 | 15.43 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 18.44 | 6.74 | 15.62 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 6.58 | 2.70 | 11.41 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 6.54 | 2.70 | 11.41 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 6.54 | 2.70 | 11.39 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 6.46 | 2.70 | 11.43 |

**Image conditioning encoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 1.93 | 2.70 | 8.10 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 1.13 | 2.70 | 8.10 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 1.14 | 2.70 | 8.10 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 1.15 | 2.70 | 8.10 |

**Audio conditioning preparation**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 0.40 | 2.71 | 6.86 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 0.35 | 2.71 | 6.85 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.37 | 2.71 | 6.85 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.35 | 2.71 | 6.86 |

**Transformer load and preparation**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 1.41 | 2.71 | 6.84 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 1.25 | 2.71 | 6.84 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 1.32 | 2.71 | 6.84 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 1.26 | 2.71 | 6.84 |

**Transformer attachment**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 11.07 | 2.73 | 32.96 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 11.02 | 2.73 | 32.96 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 10.88 | 2.73 | 32.97 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 11.40 | 2.73 | 32.98 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 1.11 | 6.77 | 8.11 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 1.25 | 6.74 | 8.13 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 1.17 | 6.60 | 8.18 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 1.25 | 6.64 | 8.13 |

**Cleanup video VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 0.36 | 6.47 | 11.03 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 0.37 | 6.43 | 9.09 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.41 | 6.43 | 9.09 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.32 | 6.43 | 9.10 |

**Load audio VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 0.14 | 5.09 | 11.10 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 0.14 | 5.09 | 9.15 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.15 | 5.09 | 9.16 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.14 | 5.09 | 9.16 |

**Audio VAE decode**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 0.03 | 5.09 | 11.03 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 0.05 | 5.09 | 9.09 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.04 | 5.09 | 9.09 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.05 | 5.09 | 9.10 |

**Cleanup audio VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 0.25 | 5.09 | 11.03 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 0.24 | 5.09 | 9.09 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.26 | 5.09 | 9.09 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.23 | 5.09 | 9.10 |

**Load vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 0.64 | 5.09 | 11.03 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 0.59 | 5.09 | 9.09 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.62 | 5.09 | 9.09 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.58 | 5.09 | 9.10 |

**Vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 0.61 | 5.09 | 7.25 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 0.59 | 5.09 | 7.25 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.60 | 5.09 | 7.26 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.59 | 5.09 | 7.26 |

**Cleanup vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 0.26 | 5.09 | 7.25 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 0.26 | 5.09 | 7.25 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.25 | 5.09 | 7.26 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.26 | 5.09 | 7.26 |

**Save video**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) (reference) | 1.95 | 5.09 | 8.43 |
| [cuDNN SDPA](ltx23-video-details.md#windows-native-attention) | 1.94 | 5.09 | 8.43 |
| [FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 1.93 | 5.09 | 8.44 |
| [Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 1.99 | 5.09 | 8.44 |

</details>

<a id="linux-bf16"></a>

## Linux — BF16, 8-second pressure workload

Each preset is a separate controller session on the same build and driver. Host-cache release events of the linear presets are included in Full run, outside these phases. The `systemd-oomd` state of each session is documented on the [details page](ltx23-video-details.md#linux-bf16-scenario).

### Runtime comparison

#### Text encoder

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 10.38 | 2.72 | 26.04 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 9.93 | 2.71 | 26.04 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 9.96 | 2.69 | 26.03 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 11.09 | 4.51 | 26.32 |

#### Denoising

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 283.65 | 7.41 | 39.28 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 272.50 | 7.29 | 11.79 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 297.85 | 7.48 | 39.69 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 266.20 | 7.69 | 32.96 |

#### Video VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 21.40 | 4.74 | 9.08 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 18.96 | 4.75 | 8.49 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 20.83 | 4.74 | 9.30 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 19.00 | 7.17 | 13.91 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 4.66 | 2.18 | 11.44 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 4.54 | 2.17 | 26.24 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 7.13 | 2.17 | 26.24 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 4.68 | 2.14 | 11.41 |

**Image conditioning encoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 1.21 | 0.71 | 5.80 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 1.98 | 0.70 | 13.85 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 2.14 | 0.70 | 11.41 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 1.61 | 2.15 | 8.00 |

**Audio conditioning preparation**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.33 | 0.65 | 5.35 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.42 | 0.65 | 8.04 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.50 | 0.65 | 5.58 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.29 | 2.16 | 6.79 |

**Transformer load and preparation**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.62 | 0.62 | 5.46 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.86 | 0.61 | 6.86 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.93 | 0.61 | 4.43 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.80 | 2.16 | 6.89 |

**Transformer attachment**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.09 | 0.55 | 5.46 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 28.14 | 0.63 | 35.20 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.38 | 0.97 | 4.82 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 9.25 | 2.23 | 33.02 |

**Transformer cleanup**

Leaf, One Shot Fast and Low RAM Safe record retirement separately from denoise.

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) | 0.33 | 7.41 | 39.29 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 1.86 | 7.26 | 12.01 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.34 | 7.47 | 39.70 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.83 | 1.89 | 5.15 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.84 | 1.89 | 1.96 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.25 | 1.87 | 2.99 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.29 | 6.69 | 7.94 |

**Cleanup video VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.35 | 4.74 | 1.93 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.36 | 4.75 | 1.39 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.35 | 4.74 | 2.29 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.24 | 6.05 | 7.47 |

**Load audio VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.11 | 0.64 | 2.02 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.12 | 0.61 | 1.46 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.07 | 0.54 | 2.29 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.04 | 6.05 | 7.47 |

**Audio VAE decode**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.08 | 0.64 | 1.93 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.06 | 0.65 | 1.39 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.04 | 0.64 | 2.29 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.04 | 6.05 | 7.47 |

**Cleanup audio VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.23 | 0.78 | 1.94 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.23 | 0.79 | 1.40 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.23 | 0.78 | 2.30 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.24 | 6.05 | 7.47 |

**Load vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.31 | 0.64 | 2.05 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.31 | 0.80 | 1.50 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.30 | 0.64 | 2.41 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.21 | 6.05 | 7.48 |

**Vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.56 | 0.99 | 2.05 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.54 | 1.00 | 1.51 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.52 | 0.99 | 2.41 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.56 | 6.05 | 7.58 |

**Cleanup vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.23 | 0.99 | 2.05 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.24 | 1.00 | 1.51 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.23 | 0.99 | 2.41 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.27 | 6.05 | 7.58 |

**Save video**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 1.82 | 0.54 | 3.24 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 1.82 | 0.55 | 2.70 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 1.75 | 0.54 | 3.59 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 1.71 | 6.05 | 8.76 |

</details>

<a id="linux-cudnn-attention"></a>
<a id="linux-flash-attention"></a>
<a id="linux-sol-attention"></a>

Attention changes only the eligible transformer path; the same decoder scope is reported for all four mechanisms. All four runs share the build and profile of the VMM Fast control. Operator diagnostics are outside these measurements.

### Transformer self-attention on VMM Fast

#### Text encoder

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 11.09 | 4.51 | 26.32 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 11.19 | 4.55 | 26.32 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 11.09 | 4.47 | 26.32 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 11.27 | 4.48 | 26.33 |

#### Denoising

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 266.20 | 7.69 | 32.96 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 266.74 | 7.69 | 32.97 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 258.64 | 7.69 | 32.97 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 204.05 | 7.70 | 32.98 |

#### Video VAE decode

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 19.00 | 7.17 | 13.91 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 18.91 | 6.21 | 13.64 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 19.06 | 7.01 | 14.19 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 19.66 | 6.38 | 14.49 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 4.68 | 2.14 | 11.41 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 4.63 | 2.18 | 11.37 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 4.64 | 2.10 | 11.42 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 4.65 | 2.11 | 11.37 |

**Image conditioning encoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 1.61 | 2.15 | 8.00 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 1.60 | 2.19 | 8.00 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 1.60 | 2.11 | 7.99 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 1.60 | 2.12 | 8.01 |

**Audio conditioning preparation**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.29 | 2.16 | 6.79 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.29 | 2.19 | 6.79 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.29 | 2.12 | 6.78 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.29 | 2.13 | 6.80 |

**Transformer load and preparation**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.80 | 2.16 | 6.89 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.80 | 2.19 | 6.90 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.79 | 2.12 | 6.89 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.80 | 2.13 | 6.91 |

**Transformer attachment**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 9.25 | 2.23 | 33.02 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 9.03 | 2.27 | 33.03 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 9.20 | 2.19 | 33.02 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 9.26 | 2.20 | 33.03 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.29 | 6.69 | 7.94 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.26 | 6.07 | 8.11 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.26 | 6.06 | 8.09 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.23 | 6.38 | 7.49 |

**Cleanup video VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.24 | 6.05 | 7.47 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.25 | 6.21 | 7.49 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.24 | 6.01 | 7.48 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.31 | 6.01 | 7.49 |

**Load audio VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.04 | 6.05 | 7.47 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.03 | 5.99 | 7.49 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.03 | 6.01 | 7.48 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.04 | 6.01 | 7.49 |

**Audio VAE decode**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.04 | 6.05 | 7.47 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.03 | 5.99 | 7.49 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.03 | 6.01 | 7.48 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.04 | 6.01 | 7.49 |

**Cleanup audio VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.24 | 6.05 | 7.47 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.24 | 6.00 | 7.49 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.24 | 6.01 | 7.48 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.32 | 6.01 | 7.49 |

**Load vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.21 | 6.05 | 7.48 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.20 | 6.00 | 7.50 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.19 | 6.01 | 7.49 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.26 | 6.01 | 7.71 |

**Vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.56 | 6.05 | 7.58 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.57 | 6.00 | 7.59 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.54 | 6.01 | 7.58 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.58 | 6.01 | 7.60 |

**Cleanup vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 0.27 | 6.05 | 7.58 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.27 | 6.00 | 7.59 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.27 | 6.01 | 7.58 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.34 | 6.01 | 7.60 |

**Save video**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) (reference) | 1.71 | 6.05 | 8.76 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 1.72 | 6.00 | 8.77 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 1.70 | 6.01 | 8.76 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 1.73 | 6.01 | 8.78 |

</details>

<a id="wsl-bf16"></a>

## WSL — BF16, 8-second pressure workload

Each runtime row uses one complete execution, including its independently
measured decoder phases. VMM Fast SDPA and Sol share a matched pair; the
other attention measurements have separate session identities.

### Runtime comparison

#### Text encoder

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 150.04 | 2.98 | 38.16 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 143.87 | 2.98 | 38.39 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 137.94 | 2.96 | 38.27 |

#### Denoising

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 641.02 | 7.75 | 38.42 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 1725.82 | 8.00 | 38.38 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 461.95 | 8.00 | 30.92 |

#### Video VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 19.52 | 5.31 | 21.15 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 19.49 | 5.31 | 13.17 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 20.95 | 7.77 | 13.44 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 42.04 | 2.73 | 14.66 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 39.39 | 2.73 | 38.20 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 42.19 | 2.96 | 38.14 |

**Image conditioning encoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 6.49 | 1.26 | 6.38 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 6.99 | 1.26 | 16.67 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 5.68 | 2.96 | 6.41 |

**Audio conditioning preparation**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 0.92 | 1.19 | 5.90 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 1.07 | 1.19 | 6.66 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 0.84 | 2.97 | 5.92 |

**Transformer load and preparation**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 2.58 | 1.19 | 5.98 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 2.46 | 1.19 | 6.02 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 2.47 | 2.97 | 5.99 |

**Transformer attachment**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 0.07 | 1.11 | 5.97 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 2.51 | 1.53 | 6.36 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 10.96 | 2.98 | 8.70 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 7.10 | 2.45 | 14.84 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 7.63 | 2.45 | 6.84 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 7.68 | 5.90 | 7.23 |

**Cleanup video VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 0.40 | 5.31 | 13.51 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 0.32 | 5.31 | 5.51 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 0.42 | 6.49 | 5.89 |

**Load audio VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 0.62 | 1.21 | 13.61 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 0.63 | 1.21 | 5.60 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 0.71 | 5.19 | 5.98 |

**Audio VAE decode**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 0.20 | 1.29 | 13.51 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 0.24 | 1.35 | 5.52 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 0.32 | 5.21 | 5.89 |

**Cleanup audio VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 0.36 | 1.35 | 13.52 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 0.29 | 1.35 | 5.52 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 0.31 | 5.21 | 5.89 |

**Load vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 1.64 | 1.36 | 13.76 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 1.61 | 1.33 | 5.75 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 1.58 | 5.20 | 6.13 |

**Vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 0.82 | 1.55 | 13.54 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 0.79 | 1.55 | 5.54 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 0.82 | 5.21 | 5.90 |

**Cleanup vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 0.24 | 1.55 | 13.54 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 0.25 | 1.55 | 5.54 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 0.27 | 5.21 | 5.90 |

**Save video**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf (no stream)](ltx23-video-details.md#wsl-leaf) (reference) | 2.54 | 1.11 | 13.57 |
| [`wsl_compat`](ltx23-video-details.md#wsl-linear) | 2.65 | 1.11 | 6.05 |
| [`vmm_fast`](ltx23-video-details.md#wsl-native) | 2.52 | 5.08 | 6.41 |

</details>


Attention changes only the eligible transformer path; the same decoder scope is reported for all four mechanisms. Refer to the results page for matched versus contextual session comparisons. Operator diagnostics are outside these measurements.


### Transformer self-attention on VMM Fast

#### Text encoder

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 137.94 | 2.96 | 38.27 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 139.34 | 2.96 | 38.30 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 137.31 | 2.96 | 38.25 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 141.57 | 2.96 | 37.53 |

#### Denoising

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 461.95 | 8.00 | 30.92 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 405.87 | 8.00 | 30.95 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 400.50 | 8.00 | 30.94 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 359.22 | 8.00 | 31.01 |

#### Video VAE decode

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 20.95 | 7.77 | 13.44 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 19.81 | 7.70 | 13.66 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 20.23 | 7.65 | 13.44 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 20.22 | 7.64 | 13.62 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 42.19 | 2.96 | 38.14 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 39.23 | 2.96 | 38.14 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 39.56 | 2.96 | 38.05 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 42.13 | 2.96 | 37.39 |

**Image conditioning encoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 5.68 | 2.96 | 6.41 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 5.04 | 2.96 | 6.43 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 5.36 | 2.96 | 6.43 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 4.82 | 2.96 | 6.50 |

**Audio conditioning preparation**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 0.84 | 2.97 | 5.92 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 0.85 | 2.97 | 5.94 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 0.79 | 2.97 | 5.94 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 1.00 | 2.97 | 6.01 |

**Transformer load and preparation**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 2.47 | 2.97 | 5.99 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 2.27 | 2.97 | 6.00 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 2.29 | 2.97 | 6.01 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 2.26 | 2.97 | 6.08 |

**Transformer attachment**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 10.96 | 2.98 | 8.70 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 10.58 | 2.98 | 8.77 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 10.93 | 2.98 | 8.69 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 12.09 | 2.98 | 10.00 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 7.68 | 5.90 | 7.23 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 6.88 | 5.90 | 7.27 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 7.88 | 5.90 | 7.25 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 7.52 | 5.90 | 7.34 |

**Cleanup video VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 0.42 | 6.49 | 5.89 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 0.38 | 6.52 | 5.92 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 0.39 | 6.47 | 5.91 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 0.44 | 6.45 | 5.99 |

**Load audio VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 0.71 | 5.19 | 5.98 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 0.60 | 5.19 | 6.01 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 0.63 | 5.20 | 6.01 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 0.61 | 5.20 | 6.07 |

**Audio VAE decode**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 0.32 | 5.21 | 5.89 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 0.21 | 5.23 | 5.92 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 0.21 | 5.21 | 5.91 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 0.25 | 5.24 | 5.99 |

**Cleanup audio VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 0.31 | 5.21 | 5.89 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 0.23 | 5.18 | 5.92 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 0.23 | 5.18 | 5.91 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 0.33 | 5.18 | 5.99 |

**Load vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 1.58 | 5.20 | 6.13 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 1.43 | 5.10 | 6.16 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 1.55 | 5.09 | 6.15 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 1.62 | 5.10 | 6.22 |

**Vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 0.82 | 5.21 | 5.90 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 0.75 | 5.28 | 5.93 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 0.78 | 5.28 | 5.92 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 0.86 | 5.28 | 6.00 |

**Cleanup vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 0.27 | 5.21 | 5.90 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 0.27 | 5.28 | 5.93 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 0.32 | 5.28 | 5.92 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 0.27 | 5.28 | 6.00 |

**Save video**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#wsl-native) (reference) | 2.52 | 5.08 | 6.41 |
| [cuDNN SDPA](ltx23-video-details.md#wsl-native-attention) | 2.56 | 5.10 | 6.44 |
| [FlashAttention 2](ltx23-video-details.md#wsl-native-attention) | 2.47 | 5.10 | 6.43 |
| [Sol-Attn (sparse)](ltx23-video-details.md#wsl-sol-attention) | 2.49 | 5.10 | 6.50 |

</details>

<a id="windows-int8"></a>

## Windows — INT8 transformer, 8-second workload

Each INT8 row follows the BF16 row with the same self-attention method. All six runs share the build and local budget ceiling; BF16 applies its saved profile and INT8 runs at the structural floor.

### Precision comparison

#### Text encoder

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 10.93 | 4.96 | 26.11 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 11.47 | 4.96 | 26.11 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 11.35 | 5.03 | 26.11 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 11.04 | 4.96 | 26.11 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 11.60 | 4.96 | 26.11 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 11.08 | 4.96 | 26.11 |

#### Denoising

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 327.42 | 7.76 | 33.01 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 267.49 | 7.75 | 27.14 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 276.55 | 7.75 | 33.01 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 216.57 | 7.76 | 27.16 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 220.34 | 7.75 | 33.02 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 160.14 | 7.75 | 27.16 |

#### Video VAE decode

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 18.43 | 6.78 | 15.58 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 18.43 | 6.96 | 16.20 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 18.50 | 6.74 | 15.43 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 18.55 | 6.82 | 15.73 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 18.44 | 6.74 | 15.62 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 18.66 | 6.98 | 15.53 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 6.58 | 2.70 | 11.41 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 6.67 | 2.70 | 11.32 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 6.54 | 2.70 | 11.39 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 6.58 | 2.70 | 11.39 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 6.46 | 2.70 | 11.43 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 6.75 | 2.70 | 11.32 |

**Image conditioning encoder**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 1.93 | 2.70 | 8.10 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 1.97 | 2.70 | 8.10 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 1.14 | 2.70 | 8.10 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 1.92 | 2.70 | 8.10 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 1.15 | 2.70 | 8.10 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 2.00 | 2.70 | 8.10 |

**Audio conditioning preparation**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.40 | 2.71 | 6.86 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 0.64 | 2.71 | 6.85 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.37 | 2.71 | 6.85 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 0.58 | 2.71 | 6.86 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.35 | 2.71 | 6.86 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 0.63 | 2.71 | 6.85 |

**Transformer load and preparation**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 1.41 | 2.71 | 6.84 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 1.54 | 2.71 | 6.85 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 1.32 | 2.71 | 6.84 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 1.52 | 2.71 | 6.85 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 1.26 | 2.71 | 6.84 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 1.77 | 2.71 | 6.85 |

**Transformer attachment**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 11.07 | 2.73 | 32.96 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 5.21 | 2.73 | 9.40 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 10.88 | 2.73 | 32.97 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 4.75 | 2.73 | 9.36 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 11.40 | 2.73 | 32.98 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 4.97 | 2.73 | 9.20 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 1.11 | 6.77 | 8.11 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 1.10 | 6.06 | 8.10 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 1.17 | 6.60 | 8.18 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 1.08 | 6.06 | 8.13 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 1.25 | 6.64 | 8.13 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 1.26 | 6.96 | 8.12 |

**Cleanup video VAE**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.36 | 6.47 | 11.03 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 0.40 | 6.50 | 9.09 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.41 | 6.43 | 9.09 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 0.38 | 6.48 | 9.11 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.32 | 6.43 | 9.10 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 0.38 | 6.51 | 9.11 |

**Load audio VAE**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.14 | 5.09 | 11.10 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 0.14 | 5.06 | 9.17 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.15 | 5.09 | 9.16 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 0.14 | 5.14 | 9.17 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.14 | 5.09 | 9.16 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 0.14 | 5.07 | 9.17 |

**Audio VAE decode**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.03 | 5.09 | 11.03 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 0.03 | 5.06 | 9.09 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.04 | 5.09 | 9.09 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 0.05 | 5.18 | 9.11 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.05 | 5.09 | 9.10 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 0.05 | 5.07 | 9.11 |

**Cleanup audio VAE**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.25 | 5.09 | 11.03 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 0.23 | 5.07 | 9.09 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.26 | 5.09 | 9.09 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 0.23 | 5.18 | 9.11 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.23 | 5.09 | 9.10 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 0.24 | 5.07 | 9.11 |

**Load vocoder**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.64 | 5.09 | 11.03 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 0.61 | 5.07 | 9.09 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.62 | 5.09 | 9.09 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 0.58 | 5.09 | 9.11 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.58 | 5.09 | 9.10 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 0.58 | 5.07 | 9.11 |

**Vocoder**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.61 | 5.09 | 7.25 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 0.60 | 5.07 | 7.25 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.60 | 5.09 | 7.26 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 0.60 | 5.24 | 7.27 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.59 | 5.09 | 7.26 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 0.59 | 5.07 | 7.27 |

**Cleanup vocoder**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 0.26 | 5.09 | 7.25 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 0.24 | 5.07 | 7.25 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 0.25 | 5.09 | 7.26 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 0.26 | 5.24 | 7.27 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 0.26 | 5.09 | 7.26 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 0.25 | 5.07 | 7.27 |

**Save video**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#windows-8-second-vmm-fast) | 1.95 | 5.09 | 8.43 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-windows) | 1.94 | 5.07 | 8.43 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#windows-native-attention) | 1.93 | 5.09 | 8.44 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-windows) | 1.93 | 5.08 | 8.45 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#windows-sol-attention) | 1.99 | 5.09 | 8.44 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-windows) | 1.97 | 5.07 | 8.45 |

</details>

<a id="linux-int8"></a>

## Linux — INT8 transformer, 8-second workload

Each INT8 row follows the BF16 row with the same self-attention method. All six runs share the build; BF16 applies its saved profile and INT8 runs at the structural floor.

### Precision comparison

#### Text encoder

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 11.09 | 4.51 | 26.32 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 11.69 | 4.48 | 26.33 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 11.09 | 4.47 | 26.32 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 11.48 | 4.48 | 26.33 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 11.27 | 4.48 | 26.33 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 11.38 | 4.48 | 26.33 |

#### Denoising

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 266.20 | 7.69 | 32.96 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 206.56 | 7.52 | 27.10 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 258.64 | 7.69 | 32.97 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 203.07 | 7.52 | 27.10 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 204.05 | 7.70 | 32.98 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 146.16 | 7.52 | 27.12 |

#### Video VAE decode

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 19.00 | 7.17 | 13.91 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 18.99 | 6.83 | 14.69 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 19.06 | 7.01 | 14.19 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 18.92 | 6.83 | 14.59 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 19.66 | 6.38 | 14.49 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 18.92 | 6.83 | 14.55 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 4.68 | 2.14 | 11.41 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 4.78 | 2.12 | 11.32 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 4.64 | 2.10 | 11.42 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 4.64 | 2.12 | 11.42 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 4.65 | 2.11 | 11.37 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 4.64 | 2.12 | 11.42 |

**Image conditioning encoder**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 1.61 | 2.15 | 8.00 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 1.66 | 2.12 | 8.00 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 1.60 | 2.11 | 7.99 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 1.61 | 2.12 | 8.00 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 1.60 | 2.12 | 8.01 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 1.60 | 2.12 | 8.01 |

**Audio conditioning preparation**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.29 | 2.16 | 6.79 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.30 | 2.13 | 6.79 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.29 | 2.12 | 6.78 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.29 | 2.13 | 6.79 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.29 | 2.13 | 6.80 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.29 | 2.13 | 6.79 |

**Transformer load and preparation**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.80 | 2.16 | 6.89 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 1.02 | 2.13 | 6.99 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.79 | 2.12 | 6.89 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.95 | 2.13 | 6.99 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.80 | 2.13 | 6.91 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.91 | 2.13 | 6.99 |

**Transformer attachment**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 9.25 | 2.23 | 33.02 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 4.03 | 2.16 | 15.83 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 9.20 | 2.19 | 33.02 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 3.86 | 2.16 | 14.96 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 9.26 | 2.20 | 33.03 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 3.95 | 2.16 | 16.23 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.29 | 6.69 | 7.94 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.22 | 5.99 | 7.48 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.26 | 6.06 | 8.09 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.22 | 5.99 | 7.48 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.23 | 6.38 | 7.49 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.22 | 5.99 | 7.49 |

**Cleanup video VAE**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.24 | 6.05 | 7.47 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.30 | 5.86 | 7.48 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.24 | 6.01 | 7.48 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.30 | 5.86 | 7.49 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.31 | 6.01 | 7.49 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.31 | 5.86 | 7.50 |

**Load audio VAE**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.04 | 6.05 | 7.47 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.03 | 4.49 | 7.48 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.03 | 6.01 | 7.48 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.03 | 4.49 | 7.49 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.04 | 6.01 | 7.49 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.03 | 4.49 | 7.50 |

**Audio VAE decode**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.04 | 6.05 | 7.47 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.03 | 4.49 | 7.48 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.03 | 6.01 | 7.48 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.03 | 4.49 | 7.49 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.04 | 6.01 | 7.49 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.03 | 4.49 | 7.50 |

**Cleanup audio VAE**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.24 | 6.05 | 7.47 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.23 | 4.49 | 7.48 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.24 | 6.01 | 7.48 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.23 | 4.49 | 7.49 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.32 | 6.01 | 7.49 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.23 | 4.49 | 7.50 |

**Load vocoder**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.21 | 6.05 | 7.48 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.18 | 4.49 | 7.50 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.19 | 6.01 | 7.49 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.18 | 4.49 | 7.50 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.26 | 6.01 | 7.71 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.19 | 4.49 | 7.51 |

**Vocoder**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.56 | 6.05 | 7.58 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.55 | 4.49 | 7.59 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.54 | 6.01 | 7.58 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.54 | 4.49 | 7.59 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.58 | 6.01 | 7.60 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.55 | 4.49 | 7.60 |

**Cleanup vocoder**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 0.27 | 6.05 | 7.58 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 0.26 | 4.49 | 7.59 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.27 | 6.01 | 7.58 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 0.26 | 4.49 | 7.59 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.34 | 6.01 | 7.60 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 0.27 | 4.49 | 7.60 |

**Save video**

| Transformer / self-attention | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [BF16 / default SDPA](ltx23-video-details.md#linux-native) | 1.71 | 6.05 | 8.76 |
| [INT8 / default SDPA](ltx23-video-details.md#int8-linux) | 1.70 | 4.49 | 8.77 |
| [BF16 / FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 1.70 | 6.01 | 8.76 |
| [INT8 / FlashAttention 2](ltx23-video-details.md#int8-linux) | 1.69 | 4.49 | 8.78 |
| [BF16 / Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 1.73 | 6.01 | 8.78 |
| [INT8 / Sol-Attn (sparse)](ltx23-video-details.md#int8-linux) | 1.73 | 4.49 | 8.78 |

</details>

<a id="windows-cumulative-model-features"></a>

## Windows — cumulative model features

Each case adds one feature to its predecessor. The control is the reused VMM Fast runtime session, and every case shares its build, resident budget and local budget ceiling. These observations do not replace runtime or attention results. The output-quality caveat is documented in the [feature results and recommendations](model-features.md#windows-observations).

### Cumulative feature comparison

#### Text encoder

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 10.93 | 4.96 | 26.11 |
| `rope-reuse` | 11.42 | 4.96 | 26.11 |
| `compact-timesteps` | 11.70 | 4.96 | 26.11 |
| `inplace-residuals` | 11.49 | 4.96 | 26.11 |
| `fused-rms-modulation` | 11.73 | 5.03 | 26.11 |
| `fused-rotary-pair` | 11.87 | 5.03 | 26.11 |
| `phase-modulation` | 11.59 | 5.03 | 26.11 |
| `frame-modulation` | 11.58 | 4.96 | 26.11 |
| `feed-forward-1024` | 11.41 | 4.96 | 26.11 |
| `normalization-1024` | 11.61 | 5.03 | 26.11 |

#### Denoising

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 327.42 | 7.76 | 33.01 |
| `rope-reuse` | 323.56 | 7.75 | 33.18 |
| `compact-timesteps` | 307.98 | 6.51 | 33.17 |
| `inplace-residuals` | 307.20 | 5.64 | 33.17 |
| `fused-rms-modulation` | 305.88 | 5.64 | 33.17 |
| `fused-rotary-pair` | 300.23 | 5.64 | 33.18 |
| `phase-modulation` | 300.90 | 4.62 | 33.17 |
| `frame-modulation` | 297.98 | 4.12 | 33.17 |
| `feed-forward-1024` | 299.55 | 3.61 | 33.17 |
| `normalization-1024` | 299.93 | 3.61 | 33.17 |

#### Video VAE decode

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 18.43 | 6.78 | 15.58 |
| `rope-reuse` | 18.47 | 5.92 | 15.99 |
| `compact-timesteps` | 18.60 | 5.82 | 16.20 |
| `inplace-residuals` | 18.59 | 5.24 | 16.21 |
| `fused-rms-modulation` | 18.60 | 5.24 | 16.10 |
| `fused-rotary-pair` | 18.61 | 5.24 | 16.12 |
| `phase-modulation` | 18.64 | 5.24 | 15.58 |
| `frame-modulation` | 18.66 | 5.24 | 15.88 |
| `feed-forward-1024` | 18.73 | 5.24 | 15.57 |
| `normalization-1024` | 18.67 | 5.24 | 15.80 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 6.58 | 2.70 | 11.41 |
| `rope-reuse` | 6.59 | 2.70 | 11.43 |
| `compact-timesteps` | 6.74 | 2.70 | 11.37 |
| `inplace-residuals` | 6.54 | 2.70 | 11.36 |
| `fused-rms-modulation` | 6.72 | 2.70 | 11.33 |
| `fused-rotary-pair` | 6.77 | 2.70 | 11.35 |
| `phase-modulation` | 6.82 | 2.70 | 11.33 |
| `frame-modulation` | 6.56 | 2.70 | 11.39 |
| `feed-forward-1024` | 6.58 | 2.70 | 11.41 |
| `normalization-1024` | 6.79 | 2.70 | 11.39 |

**Image conditioning encoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 1.93 | 2.70 | 8.10 |
| `rope-reuse` | 1.98 | 2.70 | 8.08 |
| `compact-timesteps` | 2.05 | 2.70 | 8.10 |
| `inplace-residuals` | 1.89 | 2.70 | 8.10 |
| `fused-rms-modulation` | 1.95 | 2.70 | 8.10 |
| `fused-rotary-pair` | 1.93 | 2.70 | 8.10 |
| `phase-modulation` | 1.92 | 2.70 | 8.10 |
| `frame-modulation` | 1.88 | 2.70 | 8.10 |
| `feed-forward-1024` | 1.87 | 2.70 | 8.10 |
| `normalization-1024` | 1.93 | 2.70 | 8.10 |

**Audio conditioning preparation**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.40 | 2.71 | 6.86 |
| `rope-reuse` | 0.43 | 2.71 | 6.85 |
| `compact-timesteps` | 0.43 | 2.71 | 6.85 |
| `inplace-residuals` | 0.39 | 2.71 | 6.86 |
| `fused-rms-modulation` | 0.41 | 2.71 | 6.85 |
| `fused-rotary-pair` | 0.41 | 2.71 | 6.86 |
| `phase-modulation` | 0.40 | 2.71 | 6.85 |
| `frame-modulation` | 0.39 | 2.71 | 6.86 |
| `feed-forward-1024` | 0.40 | 2.71 | 6.86 |
| `normalization-1024` | 0.40 | 2.71 | 6.86 |

**Transformer load and preparation**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 1.41 | 2.71 | 6.84 |
| `rope-reuse` | 1.70 | 2.71 | 7.01 |
| `compact-timesteps` | 1.61 | 2.71 | 7.01 |
| `inplace-residuals` | 1.42 | 2.71 | 7.02 |
| `fused-rms-modulation` | 1.57 | 2.71 | 7.01 |
| `fused-rotary-pair` | 1.57 | 2.71 | 7.02 |
| `phase-modulation` | 1.60 | 2.71 | 7.01 |
| `frame-modulation` | 1.43 | 2.71 | 7.02 |
| `feed-forward-1024` | 1.43 | 2.71 | 7.02 |
| `normalization-1024` | 1.56 | 2.71 | 7.02 |

**Transformer attachment**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 11.07 | 2.73 | 32.96 |
| `rope-reuse` | 11.58 | 2.73 | 33.15 |
| `compact-timesteps` | 11.29 | 2.73 | 33.14 |
| `inplace-residuals` | 11.04 | 2.73 | 33.15 |
| `fused-rms-modulation` | 11.11 | 2.73 | 33.13 |
| `fused-rotary-pair` | 11.29 | 2.73 | 33.15 |
| `phase-modulation` | 11.23 | 2.73 | 33.15 |
| `frame-modulation` | 11.15 | 2.73 | 33.14 |
| `feed-forward-1024` | 11.31 | 2.73 | 33.15 |
| `normalization-1024` | 11.22 | 2.73 | 33.14 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 1.11 | 6.77 | 8.11 |
| `rope-reuse` | 1.21 | 5.92 | 8.32 |
| `compact-timesteps` | 1.17 | 5.07 | 8.36 |
| `inplace-residuals` | 1.14 | 5.02 | 8.35 |
| `fused-rms-modulation` | 1.15 | 5.02 | 8.33 |
| `fused-rotary-pair` | 1.12 | 5.02 | 8.37 |
| `phase-modulation` | 1.14 | 4.00 | 8.24 |
| `frame-modulation` | 1.14 | 3.50 | 8.37 |
| `feed-forward-1024` | 1.11 | 2.99 | 8.26 |
| `normalization-1024` | 1.14 | 2.99 | 8.35 |

**Cleanup video VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.36 | 6.47 | 11.03 |
| `rope-reuse` | 0.26 | 5.92 | 9.09 |
| `compact-timesteps` | 0.32 | 5.82 | 9.08 |
| `inplace-residuals` | 0.26 | 5.24 | 9.08 |
| `fused-rms-modulation` | 0.26 | 5.24 | 9.08 |
| `fused-rotary-pair` | 0.27 | 5.24 | 9.08 |
| `phase-modulation` | 0.28 | 5.24 | 9.08 |
| `frame-modulation` | 0.27 | 5.24 | 9.08 |
| `feed-forward-1024` | 0.26 | 5.24 | 9.08 |
| `normalization-1024` | 0.26 | 5.24 | 9.08 |

**Load audio VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.14 | 5.09 | 11.10 |
| `rope-reuse` | 0.17 | 5.14 | 9.14 |
| `compact-timesteps` | 0.15 | 5.07 | 9.14 |
| `inplace-residuals` | 0.14 | 5.14 | 9.14 |
| `fused-rms-modulation` | 0.16 | 5.15 | 9.14 |
| `fused-rotary-pair` | 0.15 | 5.16 | 9.16 |
| `phase-modulation` | 0.14 | 5.14 | 9.14 |
| `frame-modulation` | 0.14 | 5.14 | 9.14 |
| `feed-forward-1024` | 0.16 | 5.14 | 9.14 |
| `normalization-1024` | 0.16 | 5.15 | 9.14 |

**Audio VAE decode**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.03 | 5.09 | 11.03 |
| `rope-reuse` | 0.05 | 5.18 | 9.09 |
| `compact-timesteps` | 0.03 | 5.07 | 9.08 |
| `inplace-residuals` | 0.05 | 5.18 | 9.08 |
| `fused-rms-modulation` | 0.05 | 5.18 | 9.08 |
| `fused-rotary-pair` | 0.06 | 5.18 | 9.08 |
| `phase-modulation` | 0.05 | 5.18 | 9.08 |
| `frame-modulation` | 0.06 | 5.18 | 9.08 |
| `feed-forward-1024` | 0.06 | 5.18 | 9.08 |
| `normalization-1024` | 0.06 | 5.18 | 9.08 |

**Cleanup audio VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.25 | 5.09 | 11.03 |
| `rope-reuse` | 0.23 | 5.17 | 9.09 |
| `compact-timesteps` | 0.22 | 5.07 | 9.08 |
| `inplace-residuals` | 0.23 | 5.19 | 9.08 |
| `fused-rms-modulation` | 0.23 | 5.19 | 9.08 |
| `fused-rotary-pair` | 0.23 | 5.19 | 9.08 |
| `phase-modulation` | 0.25 | 5.19 | 9.08 |
| `frame-modulation` | 0.26 | 5.19 | 9.08 |
| `feed-forward-1024` | 0.23 | 5.19 | 9.08 |
| `normalization-1024` | 0.22 | 5.19 | 9.08 |

**Load vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.64 | 5.09 | 11.03 |
| `rope-reuse` | 0.59 | 5.07 | 9.09 |
| `compact-timesteps` | 0.57 | 5.07 | 9.08 |
| `inplace-residuals` | 0.61 | 5.09 | 9.08 |
| `fused-rms-modulation` | 0.59 | 5.10 | 9.08 |
| `fused-rotary-pair` | 0.59 | 5.10 | 9.08 |
| `phase-modulation` | 0.58 | 5.10 | 9.08 |
| `frame-modulation` | 0.60 | 5.10 | 9.08 |
| `feed-forward-1024` | 0.60 | 5.10 | 9.08 |
| `normalization-1024` | 0.60 | 5.10 | 9.08 |

**Vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.61 | 5.09 | 7.25 |
| `rope-reuse` | 0.60 | 5.26 | 7.24 |
| `compact-timesteps` | 0.58 | 5.07 | 7.24 |
| `inplace-residuals` | 0.59 | 5.24 | 7.24 |
| `fused-rms-modulation` | 0.60 | 5.24 | 7.24 |
| `fused-rotary-pair` | 0.59 | 5.24 | 7.24 |
| `phase-modulation` | 0.59 | 5.24 | 7.24 |
| `frame-modulation` | 0.60 | 5.24 | 7.24 |
| `feed-forward-1024` | 0.60 | 5.24 | 7.24 |
| `normalization-1024` | 0.60 | 5.24 | 7.24 |

**Cleanup vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.26 | 5.09 | 7.25 |
| `rope-reuse` | 0.28 | 5.26 | 7.25 |
| `compact-timesteps` | 0.23 | 5.07 | 7.24 |
| `inplace-residuals` | 0.25 | 5.24 | 7.24 |
| `fused-rms-modulation` | 0.24 | 5.24 | 7.24 |
| `fused-rotary-pair` | 0.25 | 5.24 | 7.24 |
| `phase-modulation` | 0.25 | 5.24 | 7.24 |
| `frame-modulation` | 0.25 | 5.24 | 7.24 |
| `feed-forward-1024` | 0.25 | 5.24 | 7.24 |
| `normalization-1024` | 0.25 | 5.24 | 7.24 |

**Save video**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 1.95 | 5.09 | 8.43 |
| `rope-reuse` | 1.92 | 5.07 | 8.42 |
| `compact-timesteps` | 2.00 | 5.07 | 8.42 |
| `inplace-residuals` | 2.02 | 5.08 | 8.42 |
| `fused-rms-modulation` | 2.02 | 5.08 | 8.42 |
| `fused-rotary-pair` | 2.02 | 5.08 | 8.42 |
| `phase-modulation` | 2.02 | 5.08 | 8.42 |
| `frame-modulation` | 2.04 | 5.08 | 8.42 |
| `feed-forward-1024` | 2.05 | 5.08 | 8.42 |
| `normalization-1024` | 2.03 | 5.08 | 8.42 |

</details>

<a id="linux-cumulative-model-features"></a>

## Linux — cumulative model features

Each case adds one feature to its predecessor. The control is the reused VMM Fast runtime session, and every case shares its build and resident budget. These observations do not replace runtime or attention results. The output checks are documented in the [feature results and recommendations](model-features.md#linux-observations).

### Cumulative feature comparison

#### Text encoder

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 11.09 | 4.51 | 26.32 |
| `rope-reuse` | 11.00 | 4.48 | 26.33 |
| `compact-timesteps` | 10.99 | 4.47 | 26.31 |
| `inplace-residuals` | 11.02 | 4.45 | 26.31 |
| `fused-rms-modulation` | 11.04 | 4.48 | 26.31 |
| `fused-rotary-pair` | 11.54 | 4.47 | 26.31 |
| `phase-modulation` | 10.98 | 4.45 | 26.31 |
| `frame-modulation` | 11.05 | 4.45 | 26.31 |
| `feed-forward-1024` | 11.05 | 4.45 | 26.31 |
| `normalization-1024` | 11.22 | 4.45 | 26.31 |

#### Denoising

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 266.20 | 7.69 | 32.96 |
| `rope-reuse` | 261.75 | 7.63 | 33.47 |
| `compact-timesteps` | 258.72 | 5.94 | 33.45 |
| `inplace-residuals` | 258.66 | 5.07 | 33.45 |
| `fused-rms-modulation` | 257.19 | 5.15 | 33.45 |
| `fused-rotary-pair` | 251.17 | 5.10 | 33.45 |
| `phase-modulation` | 250.58 | 4.06 | 33.45 |
| `frame-modulation` | 247.73 | 3.55 | 33.44 |
| `feed-forward-1024` | 248.96 | 3.05 | 33.45 |
| `normalization-1024` | 249.39 | 3.05 | 33.44 |

#### Video VAE decode

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 19.00 | 7.17 | 13.91 |
| `rope-reuse` | 18.97 | 6.84 | 14.03 |
| `compact-timesteps` | 18.88 | 5.21 | 13.83 |
| `inplace-residuals` | 18.87 | 4.62 | 13.91 |
| `fused-rms-modulation` | 18.80 | 4.65 | 14.37 |
| `fused-rotary-pair` | 19.00 | 4.62 | 14.24 |
| `phase-modulation` | 18.95 | 4.62 | 14.24 |
| `frame-modulation` | 18.86 | 4.62 | 14.13 |
| `feed-forward-1024` | 19.44 | 4.62 | 14.43 |
| `normalization-1024` | 19.60 | 4.62 | 14.37 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 4.68 | 2.14 | 11.41 |
| `rope-reuse` | 4.66 | 2.12 | 11.37 |
| `compact-timesteps` | 4.62 | 2.10 | 11.35 |
| `inplace-residuals` | 4.63 | 2.08 | 11.41 |
| `fused-rms-modulation` | 4.62 | 2.11 | 11.36 |
| `fused-rotary-pair` | 4.63 | 2.10 | 11.39 |
| `phase-modulation` | 4.64 | 2.08 | 11.39 |
| `frame-modulation` | 4.64 | 2.08 | 11.39 |
| `feed-forward-1024` | 4.63 | 2.08 | 11.39 |
| `normalization-1024` | 4.64 | 2.08 | 11.41 |

**Image conditioning encoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 1.61 | 2.15 | 8.00 |
| `rope-reuse` | 1.72 | 2.12 | 8.00 |
| `compact-timesteps` | 1.60 | 2.11 | 7.99 |
| `inplace-residuals` | 1.70 | 2.09 | 7.99 |
| `fused-rms-modulation` | 1.59 | 2.12 | 7.99 |
| `fused-rotary-pair` | 1.68 | 2.11 | 7.99 |
| `phase-modulation` | 1.73 | 2.09 | 7.99 |
| `frame-modulation` | 1.60 | 2.09 | 7.99 |
| `feed-forward-1024` | 1.71 | 2.09 | 7.99 |
| `normalization-1024` | 1.61 | 2.09 | 7.99 |

**Audio conditioning preparation**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.29 | 2.16 | 6.79 |
| `rope-reuse` | 0.36 | 2.13 | 6.79 |
| `compact-timesteps` | 0.28 | 2.12 | 6.77 |
| `inplace-residuals` | 0.36 | 2.10 | 6.78 |
| `fused-rms-modulation` | 0.29 | 2.13 | 6.78 |
| `fused-rotary-pair` | 0.36 | 2.12 | 6.78 |
| `phase-modulation` | 0.36 | 2.10 | 6.78 |
| `frame-modulation` | 0.29 | 2.10 | 6.77 |
| `feed-forward-1024` | 0.37 | 2.10 | 6.78 |
| `normalization-1024` | 0.29 | 2.10 | 6.77 |

**Transformer load and preparation**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.80 | 2.16 | 6.89 |
| `rope-reuse` | 1.50 | 2.13 | 7.42 |
| `compact-timesteps` | 1.16 | 2.12 | 7.40 |
| `inplace-residuals` | 1.52 | 2.10 | 7.40 |
| `fused-rms-modulation` | 1.33 | 2.13 | 7.40 |
| `fused-rotary-pair` | 1.47 | 2.12 | 7.40 |
| `phase-modulation` | 1.49 | 2.10 | 7.40 |
| `frame-modulation` | 1.16 | 2.10 | 7.40 |
| `feed-forward-1024` | 1.50 | 2.10 | 7.40 |
| `normalization-1024` | 1.16 | 2.10 | 7.39 |

**Transformer attachment**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 9.25 | 2.23 | 33.02 |
| `rope-reuse` | 8.84 | 2.20 | 33.54 |
| `compact-timesteps` | 8.87 | 2.19 | 33.52 |
| `inplace-residuals` | 9.26 | 2.17 | 33.52 |
| `fused-rms-modulation` | 8.65 | 2.20 | 33.52 |
| `fused-rotary-pair` | 9.22 | 2.19 | 33.52 |
| `phase-modulation` | 8.66 | 2.17 | 33.52 |
| `frame-modulation` | 8.49 | 2.17 | 33.52 |
| `feed-forward-1024` | 8.83 | 2.17 | 33.52 |
| `normalization-1024` | 9.13 | 2.17 | 33.52 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.29 | 6.69 | 7.94 |
| `rope-reuse` | 0.29 | 6.70 | 7.93 |
| `compact-timesteps` | 0.28 | 5.13 | 7.94 |
| `inplace-residuals` | 0.26 | 4.40 | 8.07 |
| `fused-rms-modulation` | 0.27 | 4.42 | 8.04 |
| `fused-rotary-pair` | 0.22 | 4.40 | 7.47 |
| `phase-modulation` | 0.22 | 3.38 | 7.48 |
| `frame-modulation` | 0.27 | 2.88 | 8.05 |
| `feed-forward-1024` | 0.22 | 2.37 | 7.47 |
| `normalization-1024` | 0.22 | 2.37 | 7.46 |

**Cleanup video VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.24 | 6.05 | 7.47 |
| `rope-reuse` | 0.29 | 5.84 | 7.48 |
| `compact-timesteps` | 0.27 | 5.21 | 7.46 |
| `inplace-residuals` | 0.24 | 4.62 | 7.46 |
| `fused-rms-modulation` | 0.24 | 4.65 | 7.46 |
| `fused-rotary-pair` | 0.24 | 4.62 | 7.46 |
| `phase-modulation` | 0.24 | 4.62 | 7.46 |
| `frame-modulation` | 0.25 | 4.62 | 7.45 |
| `feed-forward-1024` | 0.31 | 4.62 | 7.45 |
| `normalization-1024` | 0.32 | 4.62 | 7.45 |

**Load audio VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.04 | 6.05 | 7.47 |
| `rope-reuse` | 0.03 | 4.49 | 7.48 |
| `compact-timesteps` | 0.03 | 4.46 | 7.46 |
| `inplace-residuals` | 0.03 | 4.47 | 7.46 |
| `fused-rms-modulation` | 0.03 | 4.49 | 7.46 |
| `fused-rotary-pair` | 0.03 | 4.47 | 7.46 |
| `phase-modulation` | 0.03 | 4.47 | 7.46 |
| `frame-modulation` | 0.03 | 4.47 | 7.45 |
| `feed-forward-1024` | 0.04 | 4.46 | 7.45 |
| `normalization-1024` | 0.04 | 4.46 | 7.45 |

**Audio VAE decode**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.04 | 6.05 | 7.47 |
| `rope-reuse` | 0.03 | 4.49 | 7.48 |
| `compact-timesteps` | 0.03 | 4.46 | 7.46 |
| `inplace-residuals` | 0.04 | 4.56 | 7.46 |
| `fused-rms-modulation` | 0.04 | 4.59 | 7.46 |
| `fused-rotary-pair` | 0.04 | 4.57 | 7.46 |
| `phase-modulation` | 0.04 | 4.57 | 7.46 |
| `frame-modulation` | 0.04 | 4.57 | 7.45 |
| `feed-forward-1024` | 0.04 | 4.56 | 7.45 |
| `normalization-1024` | 0.04 | 4.56 | 7.45 |

**Cleanup audio VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.24 | 6.05 | 7.47 |
| `rope-reuse` | 0.23 | 4.50 | 7.48 |
| `compact-timesteps` | 0.23 | 4.46 | 7.46 |
| `inplace-residuals` | 0.23 | 4.57 | 7.46 |
| `fused-rms-modulation` | 0.24 | 4.60 | 7.46 |
| `fused-rotary-pair` | 0.24 | 4.57 | 7.46 |
| `phase-modulation` | 0.24 | 4.57 | 7.46 |
| `frame-modulation` | 0.24 | 4.57 | 7.45 |
| `feed-forward-1024` | 0.31 | 4.57 | 7.46 |
| `normalization-1024` | 0.31 | 4.57 | 7.45 |

**Load vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.21 | 6.05 | 7.48 |
| `rope-reuse` | 0.18 | 4.50 | 7.51 |
| `compact-timesteps` | 0.18 | 4.46 | 7.47 |
| `inplace-residuals` | 0.18 | 4.48 | 7.47 |
| `fused-rms-modulation` | 0.19 | 4.50 | 7.47 |
| `fused-rotary-pair` | 0.18 | 4.48 | 7.47 |
| `phase-modulation` | 0.18 | 4.48 | 7.47 |
| `frame-modulation` | 0.18 | 4.48 | 7.46 |
| `feed-forward-1024` | 0.24 | 4.48 | 7.69 |
| `normalization-1024` | 0.24 | 4.48 | 7.68 |

**Vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.56 | 6.05 | 7.58 |
| `rope-reuse` | 0.54 | 4.50 | 7.59 |
| `compact-timesteps` | 0.55 | 4.46 | 7.56 |
| `inplace-residuals` | 0.55 | 4.62 | 7.57 |
| `fused-rms-modulation` | 0.55 | 4.65 | 7.57 |
| `fused-rotary-pair` | 0.55 | 4.62 | 7.57 |
| `phase-modulation` | 0.55 | 4.62 | 7.57 |
| `frame-modulation` | 0.54 | 4.62 | 7.57 |
| `feed-forward-1024` | 0.63 | 4.62 | 7.57 |
| `normalization-1024` | 0.62 | 4.62 | 7.56 |

**Cleanup vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 0.27 | 6.05 | 7.58 |
| `rope-reuse` | 0.26 | 4.50 | 7.59 |
| `compact-timesteps` | 0.26 | 4.46 | 7.56 |
| `inplace-residuals` | 0.26 | 4.62 | 7.57 |
| `fused-rms-modulation` | 0.26 | 4.65 | 7.57 |
| `fused-rotary-pair` | 0.27 | 4.62 | 7.57 |
| `phase-modulation` | 0.26 | 4.62 | 7.57 |
| `frame-modulation` | 0.26 | 4.62 | 7.57 |
| `feed-forward-1024` | 0.34 | 4.62 | 7.57 |
| `normalization-1024` | 0.28 | 4.62 | 7.56 |

**Save video**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| VMM Fast control (runtime session) | 1.71 | 6.05 | 8.76 |
| `rope-reuse` | 1.70 | 4.50 | 8.77 |
| `compact-timesteps` | 1.70 | 4.46 | 8.74 |
| `inplace-residuals` | 1.69 | 4.47 | 8.75 |
| `fused-rms-modulation` | 1.69 | 4.49 | 8.75 |
| `fused-rotary-pair` | 1.69 | 4.47 | 8.75 |
| `phase-modulation` | 1.67 | 4.47 | 8.75 |
| `frame-modulation` | 1.68 | 4.47 | 8.75 |
| `feed-forward-1024` | 1.67 | 4.47 | 8.75 |
| `normalization-1024` | 1.67 | 4.47 | 8.74 |

</details>
