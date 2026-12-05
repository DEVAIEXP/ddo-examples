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
the float16 release. The VAE is resident in every scenario except `vmm_fast`, which runs it on native VMM.

Measured on Windows with the [reference machine](hardware.md), NVIDIA driver
617.42, PyTorch 2.12.1+cu132, Diffusers 0.43.0 and DDO from the development branch
that follows `0.1.0rc5`, with the RSS memory monitor and no standby purge. The
model was already in the Hugging Face cache; downloads are excluded.

All runners execute the official Stable Diffusion XL Modular blocks stage by
stage: text encoding, preparation, denoising and decoding, each with its
components loaded, attached, run and released in their own phases. The denoise
loop has no step callback, so step intervals are host observations of its progress
bar. See the [SDXL guide](../user/sdxl.md) for the runners and their options.

## Benchmark controller

The `sdxl` recipe of the [benchmark controller](reproduction.md) plans the same
five cases with the pinned checkpoint revision and the commands below:

```powershell
python -B benchmarks/run_benchmark.py --platform windows --recipe sdxl --family runtime --list-cases
python -B benchmarks/run_benchmark.py --platform windows --recipe sdxl --family runtime --case one-shot-fast
```

Executing a case (`--preflight` or `--execute`) requires installed DDO and
allocator wheels, not editable source installs. The DDO runners need options
that `0.1.0rc5` does not include. The Leaf `record_stream` row was executed by
the controller with installed `0.1.0rc6.dev4` development candidate wheels, and
the `vmm-fast` row with DDO `0.1.0rc6.dev8` and allocator `0.1.0rc6.dev13`; the
other rows were measured with the runner commands shown in each section.

## Windows 1024×1024 — BF16 runtime control

### Windows 1024 Leaf control

```powershell
python -B scripts/sdxl/run_diffusers_leaf.py --steps 30 --guidance-scale 7.5 --seed 42 --output-dir outputs/sdxl/official-leaf
```

Official Diffusers leaf-level offload on both text encoders and the UNet, with
streamed transfers and without `record_stream`, like the other lab Leaf controls.
The VAE stays resident: it holds only about 160 MB of BF16 weights, so leaf
offload would save little memory and add decode latency, unlike the larger VAEs
the other models' Leaf controls offload.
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

### Windows 1024 vmm-fast

```powershell
python -B benchmarks/run_benchmark.py --platform windows --recipe sdxl --family runtime --case vmm-fast --execute
```

The controller runs two three-step residency-profile builds and then the 30-step
measurement, all with `--ddo-backend vmm --ddo-preset auto` (`vmm_fast_runtime`),
0.625 GiB total staging, 6 GiB source cache and registration, the native source
dispatcher and no execution-backing reclaim. As in the other models' `vmm_fast`
rows, every component runs on native VMM with whole-component ownership: the
DDO loader loads the UNet, both text encoders and the VAE from the checkpoint
files; the text encoders use an encoder-only 4 GiB ceiling and the VAE
(`--vae-vmm-offload`) a 0.5 GiB ceiling, both independent of the UNet. The
builds measured the structural floor and recorded a `whole_model` decision with
a 5.24 GiB resident weight budget, so the measured run uploaded the 5.13 GB UNet
once and kept it resident.

Native execution streams each execution unit through two reserved slots of the
largest unit's size. A UNet nests its transformer blocks inside down and up block
lists, so treating each outermost list item as a unit made the largest unit
2.41 GB. These candidates split such dominating units into their inner list
items: the UNet runs as 79 units with a largest unit of 203 MiB, and its 37.6 MiB
of parent norms and projections stay resident. The VAE decoder nests the same
way and runs as 31 units; both text encoders are flat stacks and keep their
unchanged layout. An earlier measurement with the outermost-item UNet units,
Leaf text encoders and a resident VAE, otherwise the same, averaged 0.86 s/step
at a 7.49 GiB denoising peak.

The tracked total was 22.75 s, with full-run peaks of 6.07 GiB GPU and 6.93 GiB
RSS. Encoding took 0.31 s. The sampling loop took 17.41 s (0.58 s/step), peaking
at 6.07 GiB GPU and 6.93 GiB RSS. Decode took 0.52 s, peaking at 3.94 GiB GPU.
The operating-system file cache was already warm for this run: loading the text
encoders took 0.49 s against about 2.4 s in the runner-measured rows, so compare
the denoising rows rather than the totals. The UNet reported 4,189 GPU prefetch
hits and no fault failure or execution-plan mismatch; the GPU link was PCIe x16.

This row was measured again after DDO's VMM Fast weight ownership was unified
into a single component path. The PNG is identical to the earlier measurement
with the `0.1.0rc6.dev4` candidates, which took 22.45 s in total and 17.82 s in
the sampling loop.

### Windows 1024 Leaf record-stream

```powershell
python -B benchmarks/run_benchmark.py --platform windows --recipe sdxl --family runtime --case official-leaf-record-stream --execute
```

The same official leaf-level offload as the [Leaf control](#windows-1024-leaf-control),
with streamed transfers and Diffusers `record_stream` enabled; the controller
verified `record_stream` in the runner report. It ran with the same
`0.1.0rc6.dev4` candidates and a warm file cache. The tracked total was 49.18 s,
with full-run peaks of 5.44 GiB GPU and 6.48 GiB RSS. The sampling loop took
46.39 s (1.55 s/step), 27% faster than without `record_stream`, peaking at
1.54 GiB GPU and 6.48 GiB RSS. Decode took 0.53 s.
