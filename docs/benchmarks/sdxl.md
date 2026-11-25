# Stable Diffusion XL benchmarks

[Test hardware and platform limits](hardware.md) · [Phase measurements](sdxl-phases.md) · [Measurement details](sdxl-details.md).

> **Experimental, development build.** These rows were measured with DDO from
> the development branch that follows `0.1.0rc5` and with Diffusers 0.43.0. The
> SDXL DDO linear runner uses DDO options that the published `0.1.0rc5` package
> does not include. Windows is the only measured platform.

Times are seconds. GPU peaks are sampled absolute driver usage, and RAM
peaks are process RSS, both in GiB. See the [measurement glossary](glossary.md).
In the tables, 🟢 ↓ marks a lower value and 🔴 ↑ marks a higher value than the
official Leaf control. Equal displayed values have no arrow.

**Full run** includes all tracked phases: component loading and setup, text
encoding, preparation, denoising, VAE decoding, cleanup and PNG saving. It excludes
calibration, command startup and downloads. Peaks cover the full tracked run.

**Denoising** reports the sampling loop through the CPU readback of the final
latent, including weight transfers and scheduler work, rather than an isolated
UNet-forward timer. **Average** divides that latency by the 30 recipe steps.
**VAE decode** is the official decode call; it excludes VAE loading, attachment,
cleanup and saving. Each phase uses its own monitored peaks; nested intervals must
not be added to their aggregates.

## Windows 1024×1024 — BF16 runtime control

[`elismasilva/stable-diffusion-xl-bf16`](https://huggingface.co/elismasilva/stable-diffusion-xl-bf16)
(a bfloat16 copy of Stable Diffusion XL base 1.0), 30 steps, CFG 7.5, seed 42,
default negative prompt, every component in bfloat16, resident VAE, NVIDIA driver
617.42 and no standby purge. Every row runs the official SDXL Modular blocks
stage by stage, and every row produced the same PNG byte for byte. Each value
comes from one run.

<div class="ddo-gallery">
  <a href="../../assets/gallery/sdxl/sdxl-bf16-1024-seed42.png"><img src="../../assets/gallery/sdxl/sdxl-bf16-1024-seed42.png" alt="SDXL BF16 reference output, 1024×1024, seed 42"></a>
</div>

#### Full run

| Preset | UNet runtime | Text encoder route | VAE route | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | official leaf hooks | Leaf | Resident | 69.51 | 5.44 | 6.48 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | none (resident) | Resident | Resident | 28.23&nbsp;🟢&nbsp;↓ | 6.78&nbsp;🔴&nbsp;↑ | 5.96&nbsp;🟢&nbsp;↓ |
| [`one_shot_fast` with profile](sdxl-details.md#windows-1024-one-shot-fast) | linear_runtime | Leaf | Resident | 31.10&nbsp;🟢&nbsp;↓ | 5.44 | 7.52&nbsp;🔴&nbsp;↑ |

#### Denoising

| Preset | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 63.51 | 2.12 | 1.49 | 6.48 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 16.77&nbsp;🟢&nbsp;↓ | 0.56&nbsp;🟢&nbsp;↓ | 6.78&nbsp;🔴&nbsp;↑ | 1.45&nbsp;🟢&nbsp;↓ |
| [`one_shot_fast` with profile](sdxl-details.md#windows-1024-one-shot-fast) | 23.87&nbsp;🟢&nbsp;↓ | 0.80&nbsp;🟢&nbsp;↓ | 4.24&nbsp;🔴&nbsp;↑ | 4.30&nbsp;🟢&nbsp;↓ |

#### VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.54 | 5.44 | 1.71 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.56&nbsp;🔴&nbsp;↑ | 5.42&nbsp;🟢&nbsp;↓ | 1.50&nbsp;🟢&nbsp;↓ |
| [`one_shot_fast` with profile](sdxl-details.md#windows-1024-one-shot-fast) | 0.52&nbsp;🟢&nbsp;↓ | 5.44 | 4.31&nbsp;🔴&nbsp;↑ |

## Recommendations

- **When the workload fits, run resident.** In BF16 the SDXL base pipeline at
  1024×1024 peaked at 6.78 GiB on this 8 GiB card, and the `off` preset was the
  fastest route. Offloading is for workloads that do not fit, such as added
  control models, higher resolutions or smaller GPUs.
- **When it does not fit, prefer DDO `one_shot_fast` with a capacity profile over
  official Leaf.** It denoised 2.66× faster than official Leaf and used 2.54 GiB
  less GPU memory than the resident route during denoising, at a higher RSS.
- The capacity profile matters: see [the profile details](sdxl-details.md#windows-1024-one-shot-fast).

These are single selected Windows observations of one workload, not a speed or
memory guarantee for other hardware, resolutions or pipelines.
