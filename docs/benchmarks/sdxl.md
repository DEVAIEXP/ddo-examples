# Stable Diffusion XL benchmarks

[Test hardware and platform limits](hardware.md) · [Phase measurements](sdxl-phases.md) · [Measurement details](sdxl-details.md).

> **Experimental, development build.** These rows were measured with DDO from
> the development branch that follows `0.1.0rc5` and with Diffusers 0.43.0. The
> SDXL DDO linear runner uses DDO options that the published `0.1.0rc5` package
> does not include, and the `vmm_fast` row uses the DDO `0.1.0rc6.dev8` and
> allocator `0.1.0rc6.dev13` development candidates. Windows is the only measured platform.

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
default negative prompt, every component in bfloat16, NVIDIA driver 617.42 and no
standby purge. Every row runs the official SDXL Modular blocks stage by stage, and
every row produced the same PNG byte for byte. Each value comes from one run.
The SDXL VAE holds only about 160 MB of BF16 weights, so it stays resident in
every row except `vmm_fast`, including the official Leaf controls: unlike the
larger VAEs of the other models, offloading it would save little memory and add
decode latency. The `vmm_fast` row runs every component on native VMM, as the
other models' `vmm_fast` rows do.

<div class="ddo-gallery">
  <a href="../../assets/gallery/sdxl/sdxl-bf16-1024-seed42.png"><img src="../../assets/gallery/sdxl/sdxl-bf16-1024-seed42.png" alt="SDXL BF16 reference output, 1024×1024, seed 42"></a>
</div>

#### Full run

| Preset | UNet runtime | Text encoder route | VAE route | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | official leaf hooks | Leaf | Resident | 69.51 | 5.44 | 6.48 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | official leaf hooks | Leaf | Resident | 49.18&nbsp;🟢&nbsp;↓ | 5.44 | 6.48 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | none (resident) | Resident | Resident | 28.23&nbsp;🟢&nbsp;↓ | 6.78&nbsp;🔴&nbsp;↑ | 5.96&nbsp;🟢&nbsp;↓ |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | linear_runtime | Leaf | Resident | 31.10&nbsp;🟢&nbsp;↓ | 5.44 | 7.52&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | vmm_fast_runtime | Native VMM | Native VMM | 22.75&nbsp;🟢&nbsp;↓ | 6.07&nbsp;🔴&nbsp;↑ | 6.93&nbsp;🔴&nbsp;↑ |

#### Denoising

| Preset | Latency (s) | Average (s/step) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 63.51 | 2.12 | 1.49 | 6.48 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 46.39&nbsp;🟢&nbsp;↓ | 1.55&nbsp;🟢&nbsp;↓ | 1.54&nbsp;🔴&nbsp;↑ | 6.48 |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 16.77&nbsp;🟢&nbsp;↓ | 0.56&nbsp;🟢&nbsp;↓ | 6.78&nbsp;🔴&nbsp;↑ | 1.45&nbsp;🟢&nbsp;↓ |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 23.87&nbsp;🟢&nbsp;↓ | 0.80&nbsp;🟢&nbsp;↓ | 4.24&nbsp;🔴&nbsp;↑ | 4.30&nbsp;🟢&nbsp;↓ |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 17.41&nbsp;🟢&nbsp;↓ | 0.58&nbsp;🟢&nbsp;↓ | 6.07&nbsp;🔴&nbsp;↑ | 6.93&nbsp;🔴&nbsp;↑ |

#### VAE decode

| Preset | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf](sdxl-details.md#windows-1024-leaf-control) | 0.54 | 5.44 | 1.71 |
| [Official Diffusers Leaf + `record_stream`](sdxl-details.md#windows-1024-leaf-record-stream) | 0.53&nbsp;🟢&nbsp;↓ | 5.44 | 1.70&nbsp;🟢&nbsp;↓ |
| [`off` (official resident)](sdxl-details.md#windows-1024-official-resident) | 0.56&nbsp;🔴&nbsp;↑ | 5.42&nbsp;🟢&nbsp;↓ | 1.50&nbsp;🟢&nbsp;↓ |
| [`one_shot_fast`](sdxl-details.md#windows-1024-one-shot-fast) | 0.52&nbsp;🟢&nbsp;↓ | 5.44 | 4.31&nbsp;🔴&nbsp;↑ |
| [`vmm_fast`](sdxl-details.md#windows-1024-vmm-fast) | 0.52&nbsp;🟢&nbsp;↓ | 3.94&nbsp;🟢&nbsp;↓ | 2.31&nbsp;🔴&nbsp;↑ |

## Recommendations

- **When the workload fits, run resident.** In BF16 the SDXL base pipeline at
  1024×1024 peaked at 6.78 GiB on this 8 GiB card, and the `off` preset had the
  fastest denoising. Offloading is for workloads that do not fit, such as added
  control models, higher resolutions or smaller GPUs.
- **With the native runtime, `vmm_fast` with a residency profile came close to
  resident.** It denoised within 4% of the `off` preset with 0.71 GiB less GPU
  memory at the denoising peak, at a higher RSS, with the text encoders and VAE
  also on native VMM. Its profile kept the whole UNet resident; see
  [why its UNet streams in small units](sdxl-details.md#windows-1024-vmm-fast).
- **When it does not fit, prefer DDO `one_shot_fast` with a capacity profile over
  official Leaf.** It denoised 2.66× faster than official Leaf (1.94× faster than
  Leaf with `record_stream`) and used 2.54 GiB less GPU memory than the resident
  route during denoising, at a higher RSS.
- **If you keep official Leaf, enable `record_stream`.** With streamed transfers it
  denoised 27% faster than without it, at the same GPU and RAM peaks.
- The capacity profile matters: see [the profile details](sdxl-details.md#windows-1024-one-shot-fast).

These are single selected Windows observations of one workload, not a speed or
memory guarantee for other hardware, resolutions or pipelines.
