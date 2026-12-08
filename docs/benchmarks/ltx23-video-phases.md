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

The runtime rows preserve their recorded allocator settings and host-cache release events. Those events are included in Full run, outside pure decode.

### Runtime comparison

#### Text encoder

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 10.86 | 2.87 | 26.03 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 9.81 | 2.86 | 26.03 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 9.91 | 2.86 | 26.08 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 10.55 | 4.63 | 26.26 |

#### Denoising

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 290.26 | 7.62 | 37.90 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 274.65 | 7.41 | 29.28 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 296.78 | 7.63 | 42.03 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 274.26 | 7.69 | 33.07 |

#### Video VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 26.32 | 4.89 | 10.68 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 19.07 | 4.88 | 8.07 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 21.86 | 4.87 | 9.77 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 21.40 | 5.29 | 14.44 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 4.48 | 2.33 | 11.44 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 4.76 | 2.32 | 26.25 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 4.87 | 2.32 | 26.23 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 5.12 | 2.27 | 11.23 |

**Image conditioning encoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 1.20 | 0.86 | 5.80 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 1.97 | 0.85 | 13.86 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 1.72 | 0.85 | 13.85 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 1.76 | 2.28 | 7.99 |

**Audio conditioning preparation**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.38 | 0.81 | 5.35 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.43 | 0.80 | 8.04 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.35 | 0.80 | 7.99 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.39 | 2.29 | 6.77 |

**Transformer load and preparation**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 1.19 | 0.79 | 5.46 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 1.31 | 0.76 | 6.88 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 1.07 | 0.76 | 6.87 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 1.03 | 2.29 | 6.88 |

**Transformer attachment**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.09 | 0.71 | 5.46 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 26.22 | 0.79 | 43.40 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.29 | 1.11 | 7.23 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 2.94 | 2.29 | 14.89 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.58 | 1.99 | 4.07 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.82 | 2.02 | 1.82 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.75 | 2.03 | 3.36 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.85 | 4.76 | 8.04 |

**Cleanup video VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.35 | 4.89 | 3.40 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.35 | 4.88 | 1.21 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.35 | 4.87 | 2.65 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.37 | 5.29 | 7.46 |

**Load audio VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.07 | 0.70 | 3.40 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.11 | 0.76 | 1.30 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.11 | 0.75 | 2.74 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.13 | 4.73 | 7.52 |

**Audio VAE decode**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.07 | 0.80 | 3.40 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.05 | 0.78 | 1.21 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.03 | 0.77 | 2.65 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.05 | 4.77 | 7.46 |

**Cleanup audio VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.23 | 0.94 | 3.41 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.23 | 0.92 | 1.22 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.22 | 0.91 | 2.65 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.30 | 4.76 | 7.46 |

**Load vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.29 | 0.84 | 3.54 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.30 | 0.80 | 1.34 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.30 | 0.79 | 2.78 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.33 | 4.66 | 7.70 |

**Vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.53 | 1.14 | 3.52 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.54 | 1.13 | 1.34 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.50 | 1.11 | 2.77 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.59 | 4.82 | 7.56 |

**Cleanup vocoder**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 0.23 | 1.14 | 3.52 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 0.23 | 1.13 | 1.34 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 0.23 | 1.11 | 2.77 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 0.29 | 4.82 | 7.56 |

**Save video**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Leaf](ltx23-video-details.md#linux-leaf) (reference) | 1.83 | 0.70 | 4.71 |
| [`one_shot_fast`](ltx23-video-details.md#linux-linear) | 1.87 | 0.68 | 2.53 |
| [`low_ram_safe`](ltx23-video-details.md#linux-low-ram-safe) | 1.79 | 0.67 | 3.95 |
| [`vmm_fast`](ltx23-video-details.md#linux-native) | 1.90 | 4.66 | 8.74 |

</details>

<a id="linux-cudnn-attention"></a>
<a id="linux-flash-attention"></a>
<a id="linux-sol-attention"></a>

Attention changes only the eligible transformer path; the same decoder scope is reported for all four mechanisms. Refer to the results page for matched versus contextual session comparisons. Operator diagnostics are outside these measurements.


### Transformer self-attention on VMM Fast

#### Text encoder

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 10.55 | 4.63 | 26.26 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 10.59 | 4.66 | 26.27 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 10.72 | 4.63 | 26.27 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 10.65 | 4.64 | 26.27 |

#### Denoising

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 274.26 | 7.69 | 33.07 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 275.15 | 7.70 | 33.08 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 268.28 | 7.69 | 33.08 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 214.54 | 7.69 | 33.09 |

#### Video VAE decode

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 21.40 | 5.29 | 14.44 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 22.74 | 5.02 | 14.44 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 19.05 | 4.97 | 14.24 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 19.40 | 5.68 | 13.96 |

<details markdown="1">
<summary>Other setup phases</summary>

**Connectors**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 5.12 | 2.27 | 11.23 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 4.67 | 2.32 | 11.32 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 4.60 | 2.25 | 11.45 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 4.63 | 2.28 | 11.42 |

**Image conditioning encoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 1.76 | 2.28 | 7.99 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 1.65 | 2.32 | 7.99 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 1.61 | 2.26 | 7.99 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 1.63 | 2.28 | 8.00 |

**Audio conditioning preparation**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.39 | 2.29 | 6.77 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.29 | 2.32 | 6.78 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.28 | 2.27 | 6.78 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.28 | 2.31 | 6.78 |

**Transformer load and preparation**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 1.03 | 2.29 | 6.88 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.87 | 2.35 | 6.89 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.75 | 2.27 | 6.89 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.81 | 2.31 | 6.90 |

**Transformer attachment**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 2.94 | 2.29 | 14.89 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 3.18 | 2.36 | 15.82 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 2.57 | 2.27 | 13.81 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 2.60 | 2.32 | 14.24 |

</details>

<details markdown="1">
<summary>Other decoder and output phases</summary>

**Load video VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.85 | 4.76 | 8.04 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.26 | 5.02 | 8.18 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.25 | 4.97 | 7.41 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.32 | 4.89 | 7.92 |

**Cleanup video VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.37 | 5.29 | 7.46 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.24 | 5.02 | 7.47 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.24 | 4.97 | 7.47 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.27 | 5.68 | 7.48 |

**Load audio VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.13 | 4.73 | 7.52 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.03 | 4.68 | 7.47 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.03 | 4.63 | 7.47 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.03 | 4.68 | 7.48 |

**Audio VAE decode**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.05 | 4.77 | 7.46 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.03 | 4.68 | 7.47 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.03 | 4.63 | 7.47 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.04 | 4.78 | 7.48 |

**Cleanup audio VAE**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.30 | 4.76 | 7.46 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.22 | 4.68 | 7.47 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.22 | 4.63 | 7.47 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.24 | 4.77 | 7.48 |

**Load vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.33 | 4.66 | 7.70 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.19 | 4.68 | 7.48 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.18 | 4.63 | 7.48 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.18 | 4.68 | 7.49 |

**Vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.59 | 4.82 | 7.56 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.58 | 4.84 | 7.58 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.55 | 4.81 | 7.57 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.56 | 4.83 | 7.59 |

**Cleanup vocoder**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 0.29 | 4.82 | 7.56 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 0.31 | 4.84 | 7.58 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 0.25 | 4.81 | 7.57 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 0.26 | 4.83 | 7.59 |

**Save video**

| Attention backend | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Default SDPA](ltx23-video-details.md#linux-native) | 1.90 | 4.66 | 8.74 |
| [cuDNN SDPA](ltx23-video-details.md#linux-native-attention) | 1.79 | 4.65 | 8.76 |
| [FlashAttention 2](ltx23-video-details.md#linux-flash-attention) | 1.74 | 4.65 | 8.75 |
| [Sol-Attn (sparse)](ltx23-video-details.md#linux-sol-attention) | 1.79 | 4.68 | 8.77 |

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

## Linux cumulative model features

The [Linux feature tables](model-features.md#linux-observations) use one
completed measurement per cumulative case at exactly 0.62890625 GiB configured
transformer residency. The RoPE row uses the completed retry, with the earlier
interruption preserved separately. Memory peaks are scoped to each named phase.

### Text encoder

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 10.86 | 4.66 | 26.25 |
| `rope-reuse` | 11.12 | 4.65 | 26.25 |
| `compact-timesteps` | 11.11 | 4.64 | 26.23 |
| `inplace-residuals` | 10.93 | 4.56 | 26.23 |
| `fused-rms-modulation` | 11.01 | 4.51 | 26.24 |
| `fused-rotary-pair` | 10.85 | 4.51 | 26.25 |
| `phase-modulation` | 10.84 | 4.55 | 26.25 |
| `frame-modulation` | 10.81 | 4.54 | 26.25 |
| `feed-forward-1024` | 10.88 | 4.52 | 26.24 |
| `normalization-1024` | 10.73 | 4.55 | 26.24 |

### Denoising

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 271.79 | 7.67 | 33.04 |
| `rope-reuse` | 295.18 | 7.69 | 33.54 |
| `compact-timesteps` | 282.02 | 6.14 | 33.53 |
| `inplace-residuals` | 266.85 | 5.15 | 33.53 |
| `fused-rms-modulation` | 265.38 | 5.13 | 33.53 |
| `fused-rotary-pair` | 259.77 | 5.13 | 33.54 |
| `phase-modulation` | 265.90 | 4.15 | 33.53 |
| `frame-modulation` | 262.79 | 3.64 | 33.54 |
| `feed-forward-1024` | 263.65 | 3.11 | 33.53 |
| `normalization-1024` | 264.41 | 3.14 | 33.53 |

### Video VAE decode

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 19.75 | 5.47 | 14.55 |
| `rope-reuse` | 20.85 | 5.33 | 14.28 |
| `compact-timesteps` | 19.76 | 5.34 | 14.35 |
| `inplace-residuals` | 19.34 | 4.72 | 14.52 |
| `fused-rms-modulation` | 19.59 | 4.70 | 14.61 |
| `fused-rotary-pair` | 19.07 | 4.70 | 14.17 |
| `phase-modulation` | 19.13 | 4.73 | 13.60 |
| `frame-modulation` | 19.73 | 4.72 | 14.54 |
| `feed-forward-1024` | 19.56 | 4.69 | 14.71 |
| `normalization-1024` | 19.22 | 4.73 | 14.43 |

<details markdown="1">
<summary>Other setup, decoder and output phases</summary>

**Connectors**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 4.81 | 2.30 | 11.40 |
| `rope-reuse` | 5.57 | 2.29 | 11.31 |
| `compact-timesteps` | 4.73 | 2.29 | 11.26 |
| `inplace-residuals` | 4.63 | 2.20 | 11.38 |
| `fused-rms-modulation` | 4.63 | 2.15 | 11.40 |
| `fused-rotary-pair` | 4.63 | 2.15 | 11.43 |
| `phase-modulation` | 4.64 | 2.19 | 11.39 |
| `frame-modulation` | 4.75 | 2.18 | 11.41 |
| `feed-forward-1024` | 4.62 | 2.16 | 11.46 |
| `normalization-1024` | 4.65 | 2.19 | 11.40 |

**Image conditioning encoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 2.02 | 2.31 | 7.97 |
| `rope-reuse` | 1.67 | 2.29 | 7.97 |
| `compact-timesteps` | 1.65 | 2.29 | 7.95 |
| `inplace-residuals` | 1.62 | 2.20 | 7.95 |
| `fused-rms-modulation` | 1.64 | 2.16 | 7.96 |
| `fused-rotary-pair` | 1.61 | 2.16 | 7.97 |
| `phase-modulation` | 1.62 | 2.19 | 7.97 |
| `frame-modulation` | 1.67 | 2.19 | 7.97 |
| `feed-forward-1024` | 1.62 | 2.16 | 7.96 |
| `normalization-1024` | 1.65 | 2.19 | 7.97 |

**Audio conditioning preparation**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.44 | 2.31 | 6.76 |
| `rope-reuse` | 0.35 | 2.30 | 6.76 |
| `compact-timesteps` | 0.30 | 2.30 | 6.74 |
| `inplace-residuals` | 0.28 | 2.21 | 6.74 |
| `fused-rms-modulation` | 0.28 | 2.17 | 6.75 |
| `fused-rotary-pair` | 0.29 | 2.17 | 6.76 |
| `phase-modulation` | 0.28 | 2.20 | 6.75 |
| `frame-modulation` | 0.28 | 2.19 | 6.76 |
| `feed-forward-1024` | 0.28 | 2.17 | 6.75 |
| `normalization-1024` | 0.28 | 2.20 | 6.75 |

**Transformer load and preparation**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 1.06 | 2.31 | 6.86 |
| `rope-reuse` | 1.38 | 2.30 | 7.37 |
| `compact-timesteps` | 1.22 | 2.30 | 7.36 |
| `inplace-residuals` | 1.17 | 2.21 | 7.36 |
| `fused-rms-modulation` | 1.17 | 2.17 | 7.37 |
| `fused-rotary-pair` | 1.16 | 2.17 | 7.37 |
| `phase-modulation` | 1.18 | 2.20 | 7.37 |
| `frame-modulation` | 1.16 | 2.19 | 7.37 |
| `feed-forward-1024` | 1.16 | 2.17 | 7.37 |
| `normalization-1024` | 1.16 | 2.20 | 7.37 |

**Transformer attachment**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 2.82 | 2.32 | 13.73 |
| `rope-reuse` | 3.18 | 2.31 | 15.78 |
| `compact-timesteps` | 2.81 | 2.30 | 15.08 |
| `inplace-residuals` | 2.72 | 2.22 | 14.35 |
| `fused-rms-modulation` | 2.69 | 2.17 | 14.40 |
| `fused-rotary-pair` | 2.71 | 2.17 | 14.79 |
| `phase-modulation` | 2.82 | 2.21 | 15.34 |
| `frame-modulation` | 3.22 | 2.20 | 16.18 |
| `feed-forward-1024` | 2.73 | 2.18 | 14.48 |
| `normalization-1024` | 2.77 | 2.21 | 15.61 |

**Load video VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.25 | 4.77 | 7.39 |
| `rope-reuse` | 0.28 | 5.33 | 8.01 |
| `compact-timesteps` | 0.30 | 4.59 | 7.92 |
| `inplace-residuals` | 0.25 | 4.50 | 7.38 |
| `fused-rms-modulation` | 0.25 | 4.48 | 7.39 |
| `fused-rotary-pair` | 0.25 | 4.48 | 7.39 |
| `phase-modulation` | 0.30 | 3.50 | 7.91 |
| `frame-modulation` | 0.25 | 2.98 | 7.39 |
| `feed-forward-1024` | 0.25 | 2.45 | 7.38 |
| `normalization-1024` | 0.30 | 2.48 | 7.90 |

**Cleanup video VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.26 | 5.47 | 7.44 |
| `rope-reuse` | 0.35 | 5.33 | 7.45 |
| `compact-timesteps` | 0.28 | 5.34 | 7.43 |
| `inplace-residuals` | 0.24 | 4.72 | 7.42 |
| `fused-rms-modulation` | 0.29 | 4.70 | 7.43 |
| `fused-rotary-pair` | 0.24 | 4.70 | 7.44 |
| `phase-modulation` | 0.24 | 4.73 | 7.43 |
| `frame-modulation` | 0.31 | 4.72 | 7.44 |
| `feed-forward-1024` | 0.31 | 4.69 | 7.43 |
| `normalization-1024` | 0.23 | 4.73 | 7.44 |

**Load audio VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.07 | 4.66 | 7.44 |
| `rope-reuse` | 0.09 | 4.64 | 7.45 |
| `compact-timesteps` | 0.03 | 4.59 | 7.43 |
| `inplace-residuals` | 0.03 | 4.56 | 7.42 |
| `fused-rms-modulation` | 0.03 | 4.54 | 7.43 |
| `fused-rotary-pair` | 0.03 | 4.54 | 7.44 |
| `phase-modulation` | 0.03 | 4.57 | 7.43 |
| `frame-modulation` | 0.04 | 4.56 | 7.44 |
| `feed-forward-1024` | 0.04 | 4.54 | 7.43 |
| `normalization-1024` | 0.03 | 4.57 | 7.44 |

**Audio VAE decode**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.04 | 4.76 | 7.44 |
| `rope-reuse` | 0.04 | 4.64 | 7.45 |
| `compact-timesteps` | 0.04 | 4.59 | 7.43 |
| `inplace-residuals` | 0.04 | 4.66 | 7.42 |
| `fused-rms-modulation` | 0.04 | 4.64 | 7.43 |
| `fused-rotary-pair` | 0.04 | 4.64 | 7.44 |
| `phase-modulation` | 0.04 | 4.67 | 7.43 |
| `frame-modulation` | 0.04 | 4.66 | 7.44 |
| `feed-forward-1024` | 0.04 | 4.64 | 7.43 |
| `normalization-1024` | 0.04 | 4.67 | 7.44 |

**Cleanup audio VAE**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.23 | 4.78 | 7.44 |
| `rope-reuse` | 0.31 | 4.65 | 7.45 |
| `compact-timesteps` | 0.24 | 4.59 | 7.43 |
| `inplace-residuals` | 0.23 | 4.67 | 7.43 |
| `fused-rms-modulation` | 0.23 | 4.65 | 7.43 |
| `fused-rotary-pair` | 0.24 | 4.65 | 7.44 |
| `phase-modulation` | 0.23 | 4.68 | 7.44 |
| `frame-modulation` | 0.30 | 4.67 | 7.44 |
| `feed-forward-1024` | 0.29 | 4.65 | 7.43 |
| `normalization-1024` | 0.23 | 4.68 | 7.44 |

**Load vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.33 | 4.68 | 7.68 |
| `rope-reuse` | 0.40 | 4.65 | 7.65 |
| `compact-timesteps` | 0.19 | 4.59 | 7.44 |
| `inplace-residuals` | 0.19 | 4.58 | 7.43 |
| `fused-rms-modulation` | 0.19 | 4.55 | 7.44 |
| `fused-rotary-pair` | 0.18 | 4.56 | 7.45 |
| `phase-modulation` | 0.18 | 4.59 | 7.45 |
| `frame-modulation` | 0.24 | 4.58 | 7.68 |
| `feed-forward-1024` | 0.18 | 4.55 | 7.45 |
| `normalization-1024` | 0.18 | 4.59 | 7.45 |

**Vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.58 | 4.83 | 7.54 |
| `rope-reuse` | 0.66 | 4.65 | 7.55 |
| `compact-timesteps` | 0.57 | 4.59 | 7.53 |
| `inplace-residuals` | 0.55 | 4.72 | 7.53 |
| `fused-rms-modulation` | 0.56 | 4.70 | 7.54 |
| `fused-rotary-pair` | 0.54 | 4.70 | 7.55 |
| `phase-modulation` | 0.55 | 4.73 | 7.54 |
| `frame-modulation` | 0.66 | 4.72 | 7.55 |
| `feed-forward-1024` | 0.55 | 4.70 | 7.54 |
| `normalization-1024` | 0.55 | 4.73 | 7.54 |

**Cleanup vocoder**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 0.25 | 4.83 | 7.54 |
| `rope-reuse` | 0.27 | 4.65 | 7.55 |
| `compact-timesteps` | 0.27 | 4.59 | 7.53 |
| `inplace-residuals` | 0.26 | 4.72 | 7.53 |
| `fused-rms-modulation` | 0.26 | 4.70 | 7.54 |
| `fused-rotary-pair` | 0.26 | 4.70 | 7.55 |
| `phase-modulation` | 0.26 | 4.73 | 7.54 |
| `frame-modulation` | 0.35 | 4.72 | 7.55 |
| `feed-forward-1024` | 0.25 | 4.70 | 7.54 |
| `normalization-1024` | 0.26 | 4.73 | 7.54 |

**Save video**

| Configuration | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| `vmm-fast-control` | 1.80 | 4.67 | 8.72 |
| `rope-reuse` | 1.91 | 4.65 | 8.73 |
| `compact-timesteps` | 1.85 | 4.59 | 8.71 |
| `inplace-residuals` | 1.77 | 4.56 | 8.71 |
| `fused-rms-modulation` | 1.79 | 4.54 | 8.72 |
| `fused-rotary-pair` | 1.77 | 4.54 | 8.72 |
| `phase-modulation` | 1.79 | 4.58 | 8.72 |
| `frame-modulation` | 1.77 | 4.57 | 8.72 |
| `feed-forward-1024` | 1.75 | 4.54 | 8.72 |
| `normalization-1024` | 1.79 | 4.57 | 8.72 |

</details>
