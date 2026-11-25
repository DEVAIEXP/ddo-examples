# Stable Diffusion XL — measurement details

[Back to comparison tables](sdxl.md).
Scenario links in those tables open the sections below; no local report download
is required to read the results.

**Labels and units:** read the [labels and memory glossary](glossary.md) before
comparing runtime names, phase timings, tracked totals or memory peaks.

## Workload and measurement scope

Stable Diffusion XL base 1.0 as the bfloat16 copy
[`elismasilva/stable-diffusion-xl-bf16`](https://huggingface.co/elismasilva/stable-diffusion-xl-bf16),
revision `2902f7568dc00e45eb107f3276b142f55b185bc3`. That repository is an exact
bfloat16 cast of the float32 files of `stabilityai/stable-diffusion-xl-base-1.0`
at revision `462165984030d82259a11f4367a4eed129e94a7b`.

1024×1024, 30 steps, CFG 7.5 (classifier-free guidance batch of two), the
checkpoint's Euler scheduler, seed 42. The prompt is "A capybara wearing a wizard
hat, reading by candlelight, oil painting", and the negative prompt is "blurry, low
quality, deformed, distorted, artifacts, watermark, text". Every component runs in
bfloat16, including the VAE, which therefore decodes without the float32 upcast of
the float16 release. The VAE is resident in every scenario.

Measured on Windows with the [reference machine](hardware.md), NVIDIA driver
617.42, PyTorch 2.12.1+cu132, Diffusers 0.43.0 and DDO from the development branch
that follows `0.1.0rc5`, with the RSS memory monitor and no standby purge. The
model was already in the Hugging Face cache; downloads are excluded.

Both runners execute the official Stable Diffusion XL Modular blocks stage by
stage: text encoding, preparation, denoising and decoding, each with its
components loaded, attached, run and released in their own phases. The denoise
loop has no step callback, so step intervals are host observations of its progress
bar. See the [SDXL guide](../user/sdxl.md) for the runners and their options.

## Benchmark controller

The `sdxl` recipe of the [benchmark controller](reproduction.md) plans the same
three cases with the pinned checkpoint revision and the commands below:

```powershell
python -B benchmarks/run_benchmark.py --platform windows --recipe sdxl --family runtime --list-cases
python -B benchmarks/run_benchmark.py --platform windows --recipe sdxl --family runtime --case one-shot-fast
```

Executing a case (`--preflight` or `--execute`) requires installed DDO and
allocator wheels, not editable source installs. The DDO linear runner needs
options that `0.1.0rc5` does not include, so controller execution of these cases
waits for the next prerelease. The rows above were measured with the runner
commands shown in each section.

## Windows 1024×1024 — BF16 runtime control

### Windows 1024 Leaf control

```powershell
python -B scripts/sdxl/run_diffusers_leaf.py --steps 30 --guidance-scale 7.5 --seed 42 --output-dir outputs/sdxl/official-leaf
```

Official Diffusers leaf-level offload on both text encoders and the UNet, with
streamed transfers and without `record_stream`, like the other lab Leaf controls.
The tracked total was 69.51 s, with full-run peaks of 5.44 GiB absolute GPU usage
and 6.48 GiB process RSS. Encoding took 0.74 s. The sampling loop took 63.51 s
(2.12 s/step), peaking at 1.49 GiB GPU and 6.48 GiB RSS. Decode took 0.54 s,
peaking at 5.44 GiB GPU.

### Windows 1024 official resident

```powershell
python -B scripts/sdxl/run_dynamic_modular.py --ddo-preset off --steps 30 --guidance-scale 7.5 --seed 42 --output-dir outputs/sdxl/official-resident
```

The `off` preset installs no DDO runtime, pinning or hooks: each component moves
whole to the GPU for its stage, as with official Diffusers without offload. The
tracked total was 28.23 s, with full-run peaks of 6.78 GiB GPU and 5.96 GiB RSS.
The sampling loop took 16.77 s (0.56 s/step), peaking at 6.78 GiB GPU and
1.45 GiB RSS. Moving the UNet to the GPU took 4.76 s in this run; the file cache
was cold, and an earlier run of the same route took 1.94 s for that phase with
the same denoise time.

### Windows 1024 one-shot-fast

```powershell
python -B scripts/sdxl/run_dynamic_modular.py --ddo-preset one_shot_fast --ddo-profile sdxl-bf16-1024x1024-30steps-one-shot-fast --build-ddo-profile --vae-resident --steps 30 --guidance-scale 7.5 --seed 42 --output-dir outputs/sdxl/profile-build
python -B scripts/sdxl/run_dynamic_modular.py --ddo-preset one_shot_fast --ddo-profile sdxl-bf16-1024x1024-30steps-one-shot-fast --vae-resident --steps 30 --guidance-scale 7.5 --seed 42 --output-dir outputs/sdxl/one-shot-fast
```

The first command calibrates a DDO capacity profile from this denoise workload and
stops before decoding; the second uses it. The UNet runs on DDO's linear runtime,
with its large dense convolutions kept resident, and both text encoders use the
preset's Leaf policy. The profile recommended a 4.95 GiB resident budget; the UNet
offered 2.47 GiB of resident-module candidates, and all of them were selected.
Without a profile, the same preset kept only 0.22 GiB resident and averaged about
1.08 s/step.

The tracked total was 31.10 s, with full-run peaks of 5.44 GiB GPU and 7.52 GiB
RSS. The sampling loop took 23.87 s (0.80 s/step), peaking at 4.24 GiB GPU and
4.30 GiB RSS. Decode took 0.52 s.
