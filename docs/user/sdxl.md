# Stable Diffusion XL

> **Status:** experimental. The Leaf control has selected Windows observations only.
> There are no published SDXL benchmark rows.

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

The text encoders and UNet use streamed leaf offload unless
`--no-stream-offload` is passed. `--no-leaf-offload` instead loads each of them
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
