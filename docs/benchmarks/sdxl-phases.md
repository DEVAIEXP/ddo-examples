# Stable Diffusion XL phase measurements

[Results and recommendations](sdxl.md) · [Measurement details](sdxl-details.md) · [Measurement glossary](glossary.md)

Each phase uses presets as rows. Latency is wall time; GPU peaks are sampled absolute driver usage and RAM peaks are process RSS, in GiB. Values come from the same selected runs as the main results. Full-run totals remain on that page.

**Denoising** latency is the sampling loop through the CPU readback of the final
latent, the same interval as the main results, including weight transfers and scheduler work, rather than an isolated
UNet-forward timer. **VAE decode** is the official decode call; it excludes VAE
loading, attachment, cleanup and saving. Each phase uses its own monitored peaks;
no phase is estimated by subtraction and nested intervals must not be added to
their aggregates.

Text encoder aggregates include loading, attachment, encoding and cleanup of both
text encoders. Their latency sums disjoint recorded phases and their memory is the
maximum recorded peak. Other setup/output phases are expandable below. N/A means
unavailable, not zero.

<a id="windows-bf16"></a>

## Windows 1024×1024 — BF16 runtime control

The rows use the same staged runs as the main comparison, with no standby purge.
Collect phases report DDO metrics and do not exist for Leaf. The Leaf `record_stream` row is a benchmark-controller run with the 0.1.0rc6.dev4 development candidates and the `vmm_fast` row one with DDO 0.1.0rc6.dev8 and allocator 0.1.0rc6.dev13, both with a warm file cache; see their [details](sdxl-details.md#windows-1024-vmm-fast).

### Text encoder

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 3.34 | 1.30 | 2.86 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 1.38 | 1.30 | 2.86 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 4.15 | 2.74 | 2.09 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 3.28 | 1.30 | 2.86 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 1.82 | 2.62 | 4.02 |

### Denoising

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 63.51 | 1.49 | 6.48 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 46.39 | 1.54 | 6.48 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 16.77 | 6.78 | 1.45 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 23.87 | 4.24 | 4.30 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 17.41 | 6.07 | 6.93 |

### VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.54 | 5.44 | 1.71 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.53 | 5.44 | 1.70 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.56 | 5.42 | 1.50 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.52 | 5.44 | 4.31 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.52 | 3.94 | 2.31 |

<details markdown="1">

<summary>Other setup and output phases</summary>

**Metadata**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.22 | 1.03 | 0.78 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.00 | 1.03 | 0.78 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.21 | 1.03 | 0.78 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.21 | 1.03 | 0.78 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.00 | 1.03 | 0.78 |

**Purge before UNet**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.00 | 1.10 | 1.34 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.00 | 1.10 | 1.33 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.02 | 1.08 | 1.18 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.01 | 1.10 | 1.34 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.00 | 1.09 | 1.21 |

**Load UNet**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.68 | 1.10 | 1.35 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.17 | 1.10 | 1.35 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.84 | 1.08 | 1.19 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.69 | 1.10 | 1.35 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.23 | 1.09 | 1.22 |

**Attach UNet**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.05 | 1.10 | 1.35 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.05 | 1.10 | 1.35 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 4.76 | 6.11 | 5.96 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 1.68 | 3.97 | 7.52 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 1.31 | 1.13 | 6.29 |

**Prepare latents**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.00 | 1.10 | 1.35 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.00 | 1.10 | 1.35 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.02 | 6.11 | 1.19 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.00 | 3.97 | 4.04 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.00 | 1.13 | 6.66 |

**Collect UNet**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | N/A | N/A | N/A |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | N/A | N/A | N/A |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.00 | 6.78 | 1.45 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.00 | 4.24 | 4.30 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.13 | 6.07 | 6.93 |

**Cleanup UNet**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.35 | 1.49 | 6.48 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.32 | 1.54 | 6.48 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.14 | 6.78 | 1.45 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.15 | 4.24 | 4.30 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.78 | 6.07 | 6.93 |

**Load VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.45 | 1.10 | 1.70 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.03 | 1.10 | 1.70 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.37 | 1.09 | 1.45 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.36 | 1.10 | 4.30 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.05 | 1.29 | 1.49 |

**Attach VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.07 | 1.10 | 1.70 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.06 | 1.10 | 1.70 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.16 | 1.21 | 1.56 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.06 | 1.10 | 4.30 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.19 | 1.29 | 2.12 |

**Collect VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | N/A | N/A | N/A |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | N/A | N/A | N/A |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.00 | 5.42 | 1.49 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.02 | 5.44 | 4.34 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.00 | 3.94 | 2.34 |

**Cleanup VAE**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.17 | 5.44 | 1.74 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.15 | 5.44 | 1.73 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.13 | 5.42 | 1.49 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.13 | 5.44 | 4.34 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.22 | 3.94 | 2.34 |

**Save image**

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.08 | 1.10 | 1.74 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.09 | 1.10 | 1.73 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.09 | 1.09 | 1.49 |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.08 | 1.10 | 4.34 |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.08 | 3.84 | 1.53 |

</details>
