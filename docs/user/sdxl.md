# Stable Diffusion XL

> **Status:** experimental. Selected Windows measurements are in the
> [SDXL benchmarks](../benchmarks/sdxl.md). The DDO runners need DDO and allocator
> `0.1.0rc6` or later.

## Model and requirements

The runner uses the official Stable Diffusion XL Modular blocks shipped with
Diffusers (`diffusers.modular_pipelines.stable_diffusion_xl`). It needs no
custom blocks and executes no remote code. Complete [installation](setup.md) first.

The default checkpoint is
[`elismasilva/stable-diffusion-xl-bf16`](https://huggingface.co/elismasilva/stable-diffusion-xl-bf16),
an exact bfloat16 cast of the float32 `stabilityai/stable-diffusion-xl-base-1.0`
release, run with `--dtype bfloat16`. Every component, including the VAE, runs in
bfloat16. To use the original float16 files instead, pass
`--model-path stabilityai/stable-diffusion-xl-base-1.0 --model-variant fp16 --dtype float16`. Missing files download to the standard Hugging Face cache.
Pass `--model-path /path/to/model` to read a local folder, `--model-variant none`
to use the default weight files, and `--local-files-only` for offline runs.

## Available runners

| Script in `scripts/sdxl/` | Purpose |
| --- | --- |
| `run_diffusers_leaf.py` | Staged text-to-image control with official Diffusers leaf offload, or fully on the GPU |
| `run_dynamic_modular.py` | Staged text-to-image with DDO linear offload |
| `run_dynamic_modular_vmm.py` | Staged text-to-image with the native DDO VMM Fast runtime |

## Staged control

The runner does not call one full pipeline. It runs the official blocks one
stage at a time and records every phase:

1. Text encoding: both CLIP text encoders are loaded, attached with leaf
   offload, run, and released. Only the CPU embeddings are kept.
2. Preparation: the official input and text-to-image preparation blocks create
   timesteps, latents and the added time conditioning with the UNet attached.
3. Denoising: the official denoise loop runs with the UNet on leaf offload.
   The latent is read back to the CPU, then the UNet is released.
4. Decoding: the VAE is loaded, resident on the GPU by default, and released
   after decoding.

The text encoders and UNet use streamed leaf offload, like the other lab Leaf
controls, unless `--no-stream-offload` is passed. `--record-stream` opts in to
Diffusers `record_stream` for those transfers; in a selected Windows check it
made the streamed leaf UNet about 27% faster at the same denoise memory.
It can delay freeing transferred weights, so it is not the default. `--no-leaf-offload` instead loads each of them
fully on the GPU during its own stage, to measure resident inference. `--vae-leaf-offload` uses non-streamed leaf
offload for the VAE, and `--vae-tiling` enables spatial tiling. The SDXL VAE tiles only
outputs larger than its configured sample size (1024 px), so the runners refuse
`--vae-tiling` at 1024×1024 and below instead of accepting a no-op.

The default negative prompt is `blurry, low quality, deformed, distorted, artifacts,
watermark, text`; `--negative-prompt none` uses the zeroed empty-prompt
conditioning instead.

With `--dtype float16` the text encoders and UNet run in float16 and the VAE in
float32, as described below. The SDXL VAE
configuration requests float32 decoding (`force_upcast`), so the runner loads
the VAE in float32. The official decode block would otherwise cast it during
the decode call.

The SDXL denoise loop has no step callback. The runner records host intervals
where the loop advances its progress bar, on that block instance only. These
are asynchronous host observations, not CUDA timings. The report field
`denoise_progress_complete` states whether every executed step was observed.

```powershell
python -B scripts/sdxl/run_diffusers_leaf.py --help
python -B scripts/sdxl/run_diffusers_leaf.py --steps 30 --guidance-scale 7.5 --seed 42
```

Reports follow the shared [runner controls](runner-controls.md), including
`--memory-monitor`, `--save-metrics` and the optional Windows standby purge
switches `--purge-before-run`, `--purge-before-transformer` (before the UNet
loads) and `--purge-after-run`.

## DDO linear runner

`run_dynamic_modular.py` runs the same stages and phases, plus `collect_unet`
and `collect_vae` for the DDO component reports. SDXL names its components
`text_encoder_2` and `unet`, so the runner turns on DDO's
[component policy name patterns](https://github.com/DEVAIEXP/diffusers-dynamic-offloader/blob/main/docs/user/component-strategies.md#component-policy-resolution):
both text encoders and the UNet follow the selected preset's text-encoder and
denoiser policies. The UNet is loaded with DDO's
component loader and attached on the linear runtime; the text encoders and VAE
follow the selected `--ddo-preset` policy (`auto` selects leaf without stream
for the VAE). `--vae-tiling`, `--vae-leaf-offload` and `--vae-resident` select
the decode route explicitly.

The linear runtime streams dense linear weights. About 13% of the SDXL UNet
weights are dense convolutions above the small-tensor threshold; the runner
keeps them resident on the GPU through DDO's `resident_unmanaged_parameters`
option. In a selected Windows comparison, streaming them instead saved about
0.6 GiB of GPU memory and cost about 3% more time per step. The report's
`unmanaged_large_tensor_*` fields show how many large tensors were kept
resident this way.

`--ddo-preset off` runs every component resident with no DDO hooks, like
official Diffusers without offload (the `official-resident` route). Linear
presets accept `--ddo-profile NAME` for a saved capacity profile;
`--build-ddo-profile` calibrates it from the denoise workload and stops before
decoding.

```powershell
python -B scripts/sdxl/run_dynamic_modular.py --help
python -B scripts/sdxl/run_dynamic_modular.py --steps 30 --guidance-scale 7.5 --seed 42
```

## Native VMM runner

`run_dynamic_modular_vmm.py` runs the same stages with `--ddo-backend vmm
--ddo-preset auto` only. The UNet is loaded with DDO's weight-aware loader and
attached on the native VMM Fast runtime with whole-component ownership, so the
native arena owns every UNet parameter, dense convolutions included. Native
transport reads the stored checkpoint bytes, so the checkpoint files must be in
the compute dtype: the default BF16 repository qualifies, the float16 variant of
the original release needs `--model-variant fp16 --dtype float16`. Both text
encoders default to native VMM ownership under an encoder-only ceiling
(`--no-text-encoder-native-vmm` selects official leaf offload).
`--vae-vmm-offload` gives the VAE native ownership under its own ceiling;
otherwise the VAE is resident. The allocator bootstrap runs before any
CUDA-owning import.

`--ddo-profile NAME` selects a VMM residency profile for the UNet; `auto` derives
the name from the shape, precision and guidance scale. `--build-ddo-profile`
measures it with a short denoise and stops before decoding. Without a profile or
an explicit `--ddo-vmm-resident-weight-budget-gb`, DDO uses the component's
structural floor.

The measured [`vmm_fast` row](../benchmarks/sdxl-details.md#windows-1024-vmm-fast)
uses these commands: a three-step profile build, then the 30-step run with the
same options.

```powershell
python -B scripts/sdxl/run_dynamic_modular_vmm.py --steps 3 --guidance-scale 7.5 --seed 42 `
  --ddo-vmm-total-staging-gb 0.625 --ddo-vmm-source-cache-gb 6 --ddo-vmm-source-registered-gb 6 `
  --text-encoder-native-vmm --vae-vmm-offload --vae-vmm-resident-weight-budget-gb 0.5 `
  --no-ddo-vmm-execution-backing-reclaim --ddo-profile sdxl-1024x1024-30steps-vmm-fast --build-ddo-profile
python -B scripts/sdxl/run_dynamic_modular_vmm.py --steps 30 --guidance-scale 7.5 --seed 42 `
  --ddo-vmm-total-staging-gb 0.625 --ddo-vmm-source-cache-gb 6 --ddo-vmm-source-registered-gb 6 `
  --text-encoder-native-vmm --vae-vmm-offload --vae-vmm-resident-weight-budget-gb 0.5 `
  --no-ddo-vmm-execution-backing-reclaim --ddo-profile sdxl-1024x1024-30steps-vmm-fast
```

The benchmark controller runs the same stages with
`--recipe sdxl --family runtime --case vmm-fast`; see
[reproduction](../benchmarks/reproduction.md).

**WSL:** WSL limits how much host memory CUDA can register (about 1.1 GiB in
total on the tested machine). The defaults above register more and stop with
`cuMemHostRegister failed: CUDA_ERROR_OUT_OF_MEMORY` while attaching the text
encoder. Use smaller transfer budgets and leaf text encoders, as the WSL video
recipe does:

```bash
python -B scripts/sdxl/run_dynamic_modular_vmm.py --steps 30 --guidance-scale 7.5 --seed 42 \
  --ddo-vmm-total-staging-gb 0.375 --ddo-vmm-source-cache-gb 6 --ddo-vmm-source-registered-gb 0.5 \
  --no-text-encoder-native-vmm
```

These WSL settings completed an eight-step check; WSL has no published SDXL
measurements.
