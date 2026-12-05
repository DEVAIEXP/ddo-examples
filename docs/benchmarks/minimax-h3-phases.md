# MiniMax-H3 phase measurements

[Results and recommendations](minimax-h3.md) · [Measurement details](minimax-h3-details.md) · [Measurement glossary](glossary.md)

Each table lists one phase or phase group for the runs of the main results.
Latency is wall time; GPU peaks are sampled absolute driver usage and RAM peaks
are process RSS, in GiB. Full-run totals, denoising and video decode remain on
the main page.

Grouped rows sum disjoint recorded phases, and their memory is the maximum
recorded peak of those phases:

- **Text encoder**: loading, attachment, the encoding call and cleanup. The
  encoding call is also listed alone.
- **AdaLN table**: computing the modulation table (and saving it on first use)
  or loading the saved file. N/A means the run used the original AdaLN path.
- **Transformer setup and release**: loading, attachment, DDO report collection
  and cleanup; denoising is excluded.
- **Video VAE setup and release**: loading, attachment and cleanup; decoding is
  excluded.
- **Audio decode with setup**: the audio VAE phases, including its decode call.

Peaks are sampled over each phase interval. A cleanup or setup phase can show
the memory still held from the phase before it; do not add phase peaks.
N/A means unavailable, not zero.

<a id="windows-1280x704"></a>

## Windows 1280×704 — runtime and model features

The runtime comparison, the model-feature rows, the SDNQ comparison row and the attention-kernel rows of the main page, in the same order.

### Text encoder

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | 46.83 | 2.63 | 57.01 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 26.42 | 4.52 | 26.86 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 20.69 | 4.46 | 26.86 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 21.47 | 4.47 | 26.86 |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 20.97 | 4.47 | 26.86 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 21.71 | 4.47 | 26.86 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 87.65 | 2.62 | 51.78 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 21.95 | 4.47 | 26.86 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 22.40 | 4.47 | 26.86 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 22.79 | 4.47 | 26.86 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 22.73 | 4.47 | 26.86 |

### Text encoding call

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | 43.34 | 2.63 | 57.01 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 11.18 | 4.50 | 26.86 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 9.38 | 4.46 | 26.85 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 9.76 | 4.47 | 26.86 |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 9.69 | 4.47 | 26.85 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 9.80 | 4.47 | 26.85 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 84.65 | 2.62 | 51.76 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 9.82 | 4.47 | 26.86 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 9.86 | 4.47 | 26.86 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 9.90 | 4.47 | 26.86 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 9.94 | 4.47 | 26.86 |

### AdaLN table

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | N/A | N/A | N/A |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | N/A | N/A | N/A |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 0.71 | 1.43 | 1.88 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 0.70 | 1.44 | 1.89 |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 0.69 | 1.44 | 1.88 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 0.71 | 1.44 | 1.88 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 0.73 | 1.46 | 4.27 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 0.70 | 1.44 | 1.89 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 0.70 | 1.44 | 1.88 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 0.70 | 1.44 | 1.89 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 0.70 | 1.43 | 1.88 |

### Transformer setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | 8.94 | 8.00 | 52.18 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 13.92 | 8.00 | 27.18 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 7.24 | 6.38 | 26.91 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 3.88 | 6.53 | 22.54 |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 7.50 | 6.38 | 26.92 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 4.05 | 6.53 | 22.55 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 13.69 | 8.00 | 47.68 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 8.09 | 6.39 | 26.96 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 8.13 | 6.40 | 26.97 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 4.24 | 7.15 | 22.57 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 3.83 | 6.60 | 22.56 |

### Video VAE setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | 5.95 | 5.79 | 14.56 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 5.71 | 5.07 | 15.36 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 6.82 | 6.93 | 15.16 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 6.74 | 6.95 | 15.16 |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 7.02 | 6.93 | 15.17 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 6.75 | 6.93 | 15.17 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 6.91 | 7.60 | 41.65 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 6.92 | 6.93 | 15.21 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 6.81 | 6.95 | 15.22 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 6.78 | 7.02 | 15.19 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 6.86 | 7.00 | 15.18 |

### Audio decode with setup

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | 1.40 | 2.13 | 6.20 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 1.32 | 5.06 | 6.83 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 1.34 | 5.60 | 3.95 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 1.34 | 5.11 | 3.97 |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 1.37 | 5.60 | 3.97 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 1.33 | 5.06 | 3.98 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 1.31 | 2.13 | 30.47 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 1.43 | 5.88 | 4.01 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 1.39 | 5.60 | 4.01 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 1.39 | 5.60 | 3.99 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 1.57 | 5.06 | 3.96 |

### MP4 saving

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#hires-1280-official-leaf) | 1.28 | 1.12 | 6.63 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#hires-1280-vmm-fast-unmodified) | 1.22 | 5.06 | 7.24 |
| [Exact recipe](minimax-h3-details.md#hires-1280-exact-recipe) | 1.17 | 5.07 | 4.38 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8) | 1.24 | 5.08 | 4.39 |
| [Fast recipe](minimax-h3-details.md#hires-1280-fast-recipe) | 1.20 | 5.07 | 4.39 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#hires-1280-int8-fast) | 1.22 | 5.06 | 4.40 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#hires-1280-sdnq-int8) | 1.25 | 1.12 | 30.89 |
| [Fast recipe, SageAttention](minimax-h3-details.md#hires-1280-fast-sage) | 1.24 | 5.07 | 4.44 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#hires-1280-fast-sol-attn) | 1.33 | 5.07 | 4.45 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#hires-1280-int8-fast-sage) | 1.25 | 5.07 | 4.42 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#hires-1280-int8-fast-sol-attn) | 1.28 | 5.06 | 4.41 |

<a id="windows-1280x704-ref2va"></a>

## Windows 1280×704 — `ref2va`

The two `ref2va` rows of the main page. **Reference encoding** is the encoding
of the reference image and audio by the video and audio VAEs. Both runs loaded
the saved `transformer_ref` AdaLN table.

| Phase | BF16 latency (s) | BF16 peak GPU (absolute, GiB) | BF16 peak RAM (RSS, GiB) | INT8 latency (s) | INT8 peak GPU (absolute, GiB) | INT8 peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text encoder | 39.17 | 7.44 | 27.40 | 39.70 | 7.46 | 27.40 |
| Text encoding call | 27.88 | 7.44 | 27.40 | 27.64 | 7.46 | 27.40 |
| Reference encoding | 21.95 | 7.41 | 16.07 | 22.13 | 7.43 | 15.97 |
| AdaLN table | 1.11 | 5.72 | 2.79 | 1.10 | 5.77 | 2.77 |
| Transformer setup and release | 7.21 | 6.92 | 27.44 | 4.59 | 8.00 | 23.42 |
| Video VAE setup and release | 6.77 | 7.30 | 15.58 | 7.42 | 7.68 | 15.77 |
| Audio decode with setup | 1.25 | 5.08 | 4.39 | 1.23 | 5.61 | 4.40 |
| MP4 saving | 1.53 | 5.08 | 4.67 | 1.59 | 5.08 | 4.68 |

<a id="windows-864x480-exact"></a>

## Windows 864×480 history — exact optimizations

### Text encoder

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#row-1-official-leaf) | 115.18 | 3.09 | 56.28 |
| [+ exact AdaLN precompute](minimax-h3-details.md#row-2a-adaln-precompute) | 112.63 | 3.09 | 56.97 |
| [+ read layers only, saved AdaLN table, streamed VAE](minimax-h3-details.md#row-2b-read-layers-saved-table) | 86.81 | 3.01 | 51.72 |
| [+ AdaLN table loaded](minimax-h3-details.md#row-2e-table-loaded) | 87.53 | 3.01 | 51.72 |
| [+ decoded chunks in host memory](minimax-h3-details.md#row-2f-decoded-chunks) | 84.81 | 3.01 | 51.72 |
| [+ resident VAE decoder](minimax-h3-details.md#row-2g-resident-decoder) | 97.45 | 3.01 | 51.73 |
| [+ AdaLN-free transformer from the original checkpoint](minimax-h3-details.md#row-2i-adaln-free) | 85.58 | 3.01 | 51.69 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#row-3-vmm-fast-unmodified) | 39.28 | 5.52 | 2.22 |
| [`vmm_fast` + all optimizations above](minimax-h3-details.md#row-4a-vmm-fast-optimized) | 30.06 | 5.47 | 2.21 |
| [+ native transport and source cache](minimax-h3-details.md#row-4b-native-source-cache) | 20.73 | 4.47 | 26.83 |
| [+ frame-batched denormalization](minimax-h3-details.md#row-4c-denormalize-frames) | 21.79 | 4.47 | 26.83 |
| [+ RoPE without concatenation (exact recipe)](minimax-h3-details.md#row-4d-exact-recipe) | 21.80 | 4.47 | 26.83 |

### Text encoding call

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#row-1-official-leaf) | 110.04 | 3.09 | 56.28 |
| [+ exact AdaLN precompute](minimax-h3-details.md#row-2a-adaln-precompute) | 107.50 | 3.09 | 56.97 |
| [+ read layers only, saved AdaLN table, streamed VAE](minimax-h3-details.md#row-2b-read-layers-saved-table) | 83.84 | 3.01 | 51.72 |
| [+ AdaLN table loaded](minimax-h3-details.md#row-2e-table-loaded) | 84.54 | 3.01 | 51.72 |
| [+ decoded chunks in host memory](minimax-h3-details.md#row-2f-decoded-chunks) | 81.85 | 3.01 | 51.72 |
| [+ resident VAE decoder](minimax-h3-details.md#row-2g-resident-decoder) | 94.50 | 3.01 | 51.72 |
| [+ AdaLN-free transformer from the original checkpoint](minimax-h3-details.md#row-2i-adaln-free) | 82.78 | 3.01 | 51.69 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#row-3-vmm-fast-unmodified) | 28.05 | 5.52 | 2.21 |
| [`vmm_fast` + all optimizations above](minimax-h3-details.md#row-4a-vmm-fast-optimized) | 21.74 | 5.47 | 2.21 |
| [+ native transport and source cache](minimax-h3-details.md#row-4b-native-source-cache) | 11.59 | 4.47 | 26.82 |
| [+ frame-batched denormalization](minimax-h3-details.md#row-4c-denormalize-frames) | 12.14 | 4.47 | 26.82 |
| [+ RoPE without concatenation (exact recipe)](minimax-h3-details.md#row-4d-exact-recipe) | 11.98 | 4.47 | 26.82 |

### AdaLN table

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#row-1-official-leaf) | N/A | N/A | N/A |
| [+ exact AdaLN precompute](minimax-h3-details.md#row-2a-adaln-precompute) | 19.69 | 2.02 | 24.87 |
| [+ read layers only, saved AdaLN table, streamed VAE](minimax-h3-details.md#row-2b-read-layers-saved-table) | 20.26 | 2.02 | 28.53 |
| [+ AdaLN table loaded](minimax-h3-details.md#row-2e-table-loaded) | 0.37 | 1.46 | 4.18 |
| [+ decoded chunks in host memory](minimax-h3-details.md#row-2f-decoded-chunks) | 0.83 | 1.46 | 4.17 |
| [+ resident VAE decoder](minimax-h3-details.md#row-2g-resident-decoder) | 0.83 | 1.47 | 4.18 |
| [+ AdaLN-free transformer from the original checkpoint](minimax-h3-details.md#row-2i-adaln-free) | 0.85 | 1.45 | 4.13 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#row-3-vmm-fast-unmodified) | N/A | N/A | N/A |
| [`vmm_fast` + all optimizations above](minimax-h3-details.md#row-4a-vmm-fast-optimized) | 0.82 | 1.47 | 1.87 |
| [+ native transport and source cache](minimax-h3-details.md#row-4b-native-source-cache) | 0.89 | 1.47 | 1.89 |
| [+ frame-batched denormalization](minimax-h3-details.md#row-4c-denormalize-frames) | 0.90 | 1.47 | 1.88 |
| [+ RoPE without concatenation (exact recipe)](minimax-h3-details.md#row-4d-exact-recipe) | 0.82 | 1.47 | 1.85 |

### Transformer setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#row-1-official-leaf) | 23.70 | 6.48 | 55.98 |
| [+ exact AdaLN precompute](minimax-h3-details.md#row-2a-adaln-precompute) | 4.43 | 6.00 | 54.91 |
| [+ read layers only, saved AdaLN table, streamed VAE](minimax-h3-details.md#row-2b-read-layers-saved-table) | 3.99 | 6.00 | 52.27 |
| [+ AdaLN table loaded](minimax-h3-details.md#row-2e-table-loaded) | 2.09 | 6.01 | 42.00 |
| [+ decoded chunks in host memory](minimax-h3-details.md#row-2f-decoded-chunks) | 2.07 | 6.01 | 42.00 |
| [+ resident VAE decoder](minimax-h3-details.md#row-2g-resident-decoder) | 2.13 | 6.01 | 41.97 |
| [+ AdaLN-free transformer from the original checkpoint](minimax-h3-details.md#row-2i-adaln-free) | 2.06 | 6.01 | 41.97 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#row-3-vmm-fast-unmodified) | 15.02 | 7.75 | 3.59 |
| [`vmm_fast` + all optimizations above](minimax-h3-details.md#row-4a-vmm-fast-optimized) | 4.87 | 5.55 | 3.63 |
| [+ native transport and source cache](minimax-h3-details.md#row-4b-native-source-cache) | 6.73 | 5.55 | 26.89 |
| [+ frame-batched denormalization](minimax-h3-details.md#row-4c-denormalize-frames) | 6.66 | 5.55 | 26.88 |
| [+ RoPE without concatenation (exact recipe)](minimax-h3-details.md#row-4d-exact-recipe) | 6.67 | 5.76 | 26.88 |

### Video VAE setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#row-1-official-leaf) | 5.74 | 3.34 | 14.56 |
| [+ exact AdaLN precompute](minimax-h3-details.md#row-2a-adaln-precompute) | 5.76 | 3.34 | 14.37 |
| [+ read layers only, saved AdaLN table, streamed VAE](minimax-h3-details.md#row-2b-read-layers-saved-table) | 6.09 | 3.54 | 15.23 |
| [+ AdaLN table loaded](minimax-h3-details.md#row-2e-table-loaded) | 5.92 | 3.54 | 18.87 |
| [+ decoded chunks in host memory](minimax-h3-details.md#row-2f-decoded-chunks) | 5.91 | 3.15 | 19.15 |
| [+ resident VAE decoder](minimax-h3-details.md#row-2g-resident-decoder) | 7.30 | 7.88 | 18.02 |
| [+ AdaLN-free transformer from the original checkpoint](minimax-h3-details.md#row-2i-adaln-free) | 7.00 | 7.86 | 18.02 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#row-3-vmm-fast-unmodified) | 5.88 | 4.30 | 18.04 |
| [`vmm_fast` + all optimizations above](minimax-h3-details.md#row-4a-vmm-fast-optimized) | 7.13 | 7.17 | 17.13 |
| [+ native transport and source cache](minimax-h3-details.md#row-4b-native-source-cache) | 7.05 | 7.16 | 15.13 |
| [+ frame-batched denormalization](minimax-h3-details.md#row-4c-denormalize-frames) | 6.90 | 6.05 | 15.13 |
| [+ RoPE without concatenation (exact recipe)](minimax-h3-details.md#row-4d-exact-recipe) | 6.94 | 6.05 | 15.13 |

### Audio decode with setup

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#row-1-official-leaf) | 1.49 | 2.13 | 5.91 |
| [+ exact AdaLN precompute](minimax-h3-details.md#row-2a-adaln-precompute) | 1.59 | 2.13 | 5.73 |
| [+ read layers only, saved AdaLN table, streamed VAE](minimax-h3-details.md#row-2b-read-layers-saved-table) | 1.62 | 2.13 | 6.06 |
| [+ AdaLN table loaded](minimax-h3-details.md#row-2e-table-loaded) | 1.46 | 2.13 | 9.73 |
| [+ decoded chunks in host memory](minimax-h3-details.md#row-2f-decoded-chunks) | 1.43 | 2.13 | 9.75 |
| [+ resident VAE decoder](minimax-h3-details.md#row-2g-resident-decoder) | 1.41 | 2.13 | 5.60 |
| [+ AdaLN-free transformer from the original checkpoint](minimax-h3-details.md#row-2i-adaln-free) | 1.45 | 2.13 | 5.54 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#row-3-vmm-fast-unmodified) | 1.47 | 4.30 | 8.91 |
| [`vmm_fast` + all optimizations above](minimax-h3-details.md#row-4a-vmm-fast-optimized) | 1.54 | 5.91 | 4.66 |
| [+ native transport and source cache](minimax-h3-details.md#row-4b-native-source-cache) | 1.55 | 5.91 | 2.66 |
| [+ frame-batched denormalization](minimax-h3-details.md#row-4c-denormalize-frames) | 1.55 | 5.90 | 2.66 |
| [+ RoPE without concatenation (exact recipe)](minimax-h3-details.md#row-4d-exact-recipe) | 1.53 | 5.91 | 2.66 |

### MP4 saving

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#row-1-official-leaf) | 1.10 | 1.12 | 5.92 |
| [+ exact AdaLN precompute](minimax-h3-details.md#row-2a-adaln-precompute) | 1.05 | 1.12 | 5.72 |
| [+ read layers only, saved AdaLN table, streamed VAE](minimax-h3-details.md#row-2b-read-layers-saved-table) | 1.03 | 1.12 | 6.10 |
| [+ AdaLN table loaded](minimax-h3-details.md#row-2e-table-loaded) | 1.03 | 1.12 | 9.76 |
| [+ decoded chunks in host memory](minimax-h3-details.md#row-2f-decoded-chunks) | 1.02 | 1.12 | 9.76 |
| [+ resident VAE decoder](minimax-h3-details.md#row-2g-resident-decoder) | 1.09 | 1.12 | 5.29 |
| [+ AdaLN-free transformer from the original checkpoint](minimax-h3-details.md#row-2i-adaln-free) | 1.00 | 1.12 | 5.23 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#row-3-vmm-fast-unmodified) | 1.03 | 4.30 | 8.92 |
| [`vmm_fast` + all optimizations above](minimax-h3-details.md#row-4a-vmm-fast-optimized) | 1.01 | 5.08 | 4.32 |
| [+ native transport and source cache](minimax-h3-details.md#row-4b-native-source-cache) | 1.03 | 5.08 | 2.33 |
| [+ frame-batched denormalization](minimax-h3-details.md#row-4c-denormalize-frames) | 1.03 | 5.07 | 2.32 |
| [+ RoPE without concatenation (exact recipe)](minimax-h3-details.md#row-4d-exact-recipe) | 1.00 | 5.07 | 2.32 |


<a id="windows-864x480-approximate"></a>

## Windows 864×480 history — approximate options

### Text encoder

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (default attention)](minimax-h3-details.md#row-4d-exact-recipe) | 21.80 | 4.47 | 26.83 |
| [FlashAttention 2](minimax-h3-details.md#approx-flash-attn2) | 22.20 | 4.47 | 26.83 |
| [Block step cache](minimax-h3-details.md#approx-block-cache) | 22.26 | 4.41 | 26.83 |
| [Fast recipe](minimax-h3-details.md#approx-fast-recipe) | 21.75 | 4.41 | 26.83 |

### Text encoding call

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (default attention)](minimax-h3-details.md#row-4d-exact-recipe) | 11.98 | 4.47 | 26.82 |
| [FlashAttention 2](minimax-h3-details.md#approx-flash-attn2) | 12.47 | 4.47 | 26.82 |
| [Block step cache](minimax-h3-details.md#approx-block-cache) | 12.26 | 4.41 | 26.82 |
| [Fast recipe](minimax-h3-details.md#approx-fast-recipe) | 12.08 | 4.41 | 26.82 |

### AdaLN table

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (default attention)](minimax-h3-details.md#row-4d-exact-recipe) | 0.82 | 1.47 | 1.85 |
| [FlashAttention 2](minimax-h3-details.md#approx-flash-attn2) | 0.89 | 1.47 | 1.88 |
| [Block step cache](minimax-h3-details.md#approx-block-cache) | 0.68 | 1.47 | 1.84 |
| [Fast recipe](minimax-h3-details.md#approx-fast-recipe) | 0.90 | 1.47 | 1.87 |

### Transformer setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (default attention)](minimax-h3-details.md#row-4d-exact-recipe) | 6.67 | 5.76 | 26.88 |
| [FlashAttention 2](minimax-h3-details.md#approx-flash-attn2) | 6.65 | 5.76 | 26.89 |
| [Block step cache](minimax-h3-details.md#approx-block-cache) | 6.61 | 5.99 | 26.89 |
| [Fast recipe](minimax-h3-details.md#approx-fast-recipe) | 6.60 | 5.99 | 26.90 |

### Video VAE setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (default attention)](minimax-h3-details.md#row-4d-exact-recipe) | 6.94 | 6.05 | 15.13 |
| [FlashAttention 2](minimax-h3-details.md#approx-flash-attn2) | 6.90 | 6.05 | 15.14 |
| [Block step cache](minimax-h3-details.md#approx-block-cache) | 7.27 | 6.05 | 15.14 |
| [Fast recipe](minimax-h3-details.md#approx-fast-recipe) | 7.03 | 6.05 | 15.14 |

### Audio decode with setup

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (default attention)](minimax-h3-details.md#row-4d-exact-recipe) | 1.53 | 5.91 | 2.66 |
| [FlashAttention 2](minimax-h3-details.md#approx-flash-attn2) | 1.56 | 5.90 | 2.67 |
| [Block step cache](minimax-h3-details.md#approx-block-cache) | 1.54 | 5.90 | 2.66 |
| [Fast recipe](minimax-h3-details.md#approx-fast-recipe) | 1.54 | 5.91 | 2.67 |

### MP4 saving

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Exact recipe (default attention)](minimax-h3-details.md#row-4d-exact-recipe) | 1.00 | 5.07 | 2.32 |
| [FlashAttention 2](minimax-h3-details.md#approx-flash-attn2) | 1.01 | 5.07 | 2.33 |
| [Block step cache](minimax-h3-details.md#approx-block-cache) | 0.99 | 5.07 | 2.33 |
| [Fast recipe](minimax-h3-details.md#approx-fast-recipe) | 0.98 | 5.07 | 2.34 |


<a id="windows-high-resolution"></a>

## Windows other prompts and 1344×768

### Text encoder

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Dominoes 1344×768, exact](minimax-h3-details.md#hires-1344-dominoes) | 21.60 | 4.47 | 26.83 |
| [Dominoes 1344×768, fast](minimax-h3-details.md#hires-1344-dominoes) | 21.91 | 4.47 | 26.83 |
| [Dominoes 1280×704, exact](minimax-h3-details.md#hires-1280-dominoes) | 23.03 | 4.47 | 26.83 |
| [Dominoes 1280×704, fast](minimax-h3-details.md#hires-1280-dominoes) | 22.12 | 4.47 | 26.83 |
| [Motion 1280×704, exact](minimax-h3-details.md#hires-1280-motion) | 22.79 | 4.41 | 26.84 |
| [Motion 1280×704, fast](minimax-h3-details.md#hires-1280-motion) | 21.49 | 4.47 | 26.84 |
| [Ambient 1280×704, exact](minimax-h3-details.md#hires-1280-ambient) | 21.95 | 4.47 | 26.84 |
| [Ambient 1280×704, fast](minimax-h3-details.md#hires-1280-ambient) | 21.96 | 4.47 | 26.84 |

### Text encoding call

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Dominoes 1344×768, exact](minimax-h3-details.md#hires-1344-dominoes) | 12.31 | 4.47 | 26.82 |
| [Dominoes 1344×768, fast](minimax-h3-details.md#hires-1344-dominoes) | 12.32 | 4.47 | 26.82 |
| [Dominoes 1280×704, exact](minimax-h3-details.md#hires-1280-dominoes) | 13.16 | 4.47 | 26.82 |
| [Dominoes 1280×704, fast](minimax-h3-details.md#hires-1280-dominoes) | 12.13 | 4.47 | 26.82 |
| [Motion 1280×704, exact](minimax-h3-details.md#hires-1280-motion) | 11.95 | 4.41 | 26.84 |
| [Motion 1280×704, fast](minimax-h3-details.md#hires-1280-motion) | 11.95 | 4.47 | 26.84 |
| [Ambient 1280×704, exact](minimax-h3-details.md#hires-1280-ambient) | 12.11 | 4.47 | 26.84 |
| [Ambient 1280×704, fast](minimax-h3-details.md#hires-1280-ambient) | 12.10 | 4.47 | 26.84 |

### AdaLN table

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Dominoes 1344×768, exact](minimax-h3-details.md#hires-1344-dominoes) | 0.84 | 1.47 | 1.84 |
| [Dominoes 1344×768, fast](minimax-h3-details.md#hires-1344-dominoes) | 0.89 | 1.47 | 1.89 |
| [Dominoes 1280×704, exact](minimax-h3-details.md#hires-1280-dominoes) | 0.92 | 1.47 | 1.88 |
| [Dominoes 1280×704, fast](minimax-h3-details.md#hires-1280-dominoes) | 0.91 | 1.47 | 1.87 |
| [Motion 1280×704, exact](minimax-h3-details.md#hires-1280-motion) | 0.92 | 1.44 | 1.88 |
| [Motion 1280×704, fast](minimax-h3-details.md#hires-1280-motion) | 0.92 | 1.43 | 1.88 |
| [Ambient 1280×704, exact](minimax-h3-details.md#hires-1280-ambient) | 0.90 | 1.45 | 1.89 |
| [Ambient 1280×704, fast](minimax-h3-details.md#hires-1280-ambient) | 0.90 | 1.45 | 1.89 |

### Transformer setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Dominoes 1344×768, exact](minimax-h3-details.md#hires-1344-dominoes) | 6.97 | 6.41 | 26.89 |
| [Dominoes 1344×768, fast](minimax-h3-details.md#hires-1344-dominoes) | 6.80 | 6.39 | 26.91 |
| [Dominoes 1280×704, exact](minimax-h3-details.md#hires-1280-dominoes) | 6.96 | 6.38 | 26.89 |
| [Dominoes 1280×704, fast](minimax-h3-details.md#hires-1280-dominoes) | 6.75 | 6.38 | 26.90 |
| [Motion 1280×704, exact](minimax-h3-details.md#hires-1280-motion) | 7.15 | 6.38 | 26.90 |
| [Motion 1280×704, fast](minimax-h3-details.md#hires-1280-motion) | 6.85 | 6.40 | 26.92 |
| [Ambient 1280×704, exact](minimax-h3-details.md#hires-1280-ambient) | 6.77 | 6.38 | 26.90 |
| [Ambient 1280×704, fast](minimax-h3-details.md#hires-1280-ambient) | 7.04 | 6.40 | 26.92 |

### Video VAE setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Dominoes 1344×768, exact](minimax-h3-details.md#hires-1344-dominoes) | 6.97 | 7.06 | 15.13 |
| [Dominoes 1344×768, fast](minimax-h3-details.md#hires-1344-dominoes) | 7.01 | 7.06 | 15.15 |
| [Dominoes 1280×704, exact](minimax-h3-details.md#hires-1280-dominoes) | 7.13 | 6.94 | 15.13 |
| [Dominoes 1280×704, fast](minimax-h3-details.md#hires-1280-dominoes) | 7.04 | 6.95 | 15.15 |
| [Motion 1280×704, exact](minimax-h3-details.md#hires-1280-motion) | 7.20 | 6.93 | 15.15 |
| [Motion 1280×704, fast](minimax-h3-details.md#hires-1280-motion) | 7.23 | 6.93 | 15.17 |
| [Ambient 1280×704, exact](minimax-h3-details.md#hires-1280-ambient) | 7.10 | 6.93 | 15.15 |
| [Ambient 1280×704, fast](minimax-h3-details.md#hires-1280-ambient) | 7.15 | 6.93 | 15.17 |

### Audio decode with setup

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Dominoes 1344×768, exact](minimax-h3-details.md#hires-1344-dominoes) | 1.59 | 5.64 | 4.26 |
| [Dominoes 1344×768, fast](minimax-h3-details.md#hires-1344-dominoes) | 1.59 | 5.60 | 4.24 |
| [Dominoes 1280×704, exact](minimax-h3-details.md#hires-1280-dominoes) | 1.53 | 5.60 | 3.95 |
| [Dominoes 1280×704, fast](minimax-h3-details.md#hires-1280-dominoes) | 1.53 | 5.60 | 3.95 |
| [Motion 1280×704, exact](minimax-h3-details.md#hires-1280-motion) | 1.52 | 5.60 | 3.95 |
| [Motion 1280×704, fast](minimax-h3-details.md#hires-1280-motion) | 1.51 | 5.60 | 3.98 |
| [Ambient 1280×704, exact](minimax-h3-details.md#hires-1280-ambient) | 1.53 | 5.60 | 3.96 |
| [Ambient 1280×704, fast](minimax-h3-details.md#hires-1280-ambient) | 1.49 | 5.60 | 3.96 |

### MP4 saving

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Dominoes 1344×768, exact](minimax-h3-details.md#hires-1344-dominoes) | 1.72 | 5.06 | 4.77 |
| [Dominoes 1344×768, fast](minimax-h3-details.md#hires-1344-dominoes) | 1.74 | 5.07 | 4.79 |
| [Dominoes 1280×704, exact](minimax-h3-details.md#hires-1280-dominoes) | 1.53 | 5.07 | 4.37 |
| [Dominoes 1280×704, fast](minimax-h3-details.md#hires-1280-dominoes) | 1.48 | 5.07 | 4.38 |
| [Motion 1280×704, exact](minimax-h3-details.md#hires-1280-motion) | 2.13 | 5.07 | 4.39 |
| [Motion 1280×704, fast](minimax-h3-details.md#hires-1280-motion) | 2.21 | 5.07 | 4.40 |
| [Ambient 1280×704, exact](minimax-h3-details.md#hires-1280-ambient) | 1.33 | 5.07 | 4.38 |
| [Ambient 1280×704, fast](minimax-h3-details.md#hires-1280-ambient) | 1.34 | 5.07 | 4.40 |

<a id="linux-1280x704"></a>

## Linux 1280×704 — runtime and model features

The Linux runtime comparison, model-feature, SDNQ and attention-kernel rows of
the main page, in the same order as the Windows tables. The SDNQ rows use
official Leaf offload for the text encoder.

### Linux: Text encoder

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 18.41 | 2.02 | 57.90 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 21.90 | 3.48 | 26.97 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 16.65 | 3.48 | 26.97 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 17.17 | 3.47 | 26.97 |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 17.16 | 3.48 | 26.98 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 16.04 | 3.45 | 26.98 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 15.33 | 2.00 | 51.89 |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 15.36 | 1.97 | 51.89 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 16.55 | 3.48 | 26.98 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 16.19 | 3.45 | 26.98 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 16.30 | 3.47 | 26.98 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 16.54 | 3.47 | 26.98 |

### Linux: Text encoding call

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 16.32 | 2.02 | 57.90 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 14.01 | 3.48 | 26.97 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 9.83 | 3.48 | 26.97 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 10.40 | 3.47 | 26.97 |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 10.24 | 3.48 | 26.98 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 9.40 | 3.45 | 26.98 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 13.21 | 2.00 | 51.89 |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 13.14 | 1.97 | 51.69 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 9.74 | 3.48 | 26.98 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 9.46 | 3.45 | 26.98 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 9.49 | 3.47 | 26.97 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 9.62 | 3.47 | 26.98 |

### Linux: AdaLN table

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | N/A | N/A | N/A |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | N/A | N/A | N/A |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 0.17 | 0.78 | 1.91 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 0.17 | 0.76 | 1.92 |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 0.17 | 0.78 | 1.92 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 0.18 | 0.73 | 1.91 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 0.32 | 0.89 | 4.46 |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 0.32 | 0.85 | 4.43 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 0.17 | 0.78 | 1.92 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 0.17 | 0.74 | 1.92 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 0.18 | 0.75 | 1.91 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 0.18 | 0.75 | 1.91 |

### Linux: Transformer setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 3.59 | 7.61 | 56.11 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 5.60 | 5.59 | 26.97 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 4.90 | 5.85 | 26.95 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 3.51 | 5.99 | 22.65 |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 4.90 | 5.83 | 26.96 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 3.39 | 5.99 | 22.60 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 17.85 | 6.92 | 46.95 |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 17.11 | 7.25 | 46.94 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 4.90 | 5.84 | 27.02 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 4.94 | 5.85 | 27.02 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 3.36 | 6.55 | 22.61 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 3.27 | 5.96 | 22.60 |

### Linux: Video VAE setup and release

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 3.01 | 3.83 | 14.72 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 2.86 | 4.70 | 15.26 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 2.55 | 6.36 | 15.23 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 2.36 | 6.37 | 15.31 |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 1.84 | 6.34 | 15.25 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 1.85 | 6.36 | 15.26 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 3.59 | 6.39 | 41.62 |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 3.74 | 6.39 | 41.59 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 1.82 | 6.34 | 15.30 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 1.81 | 6.36 | 15.31 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 1.84 | 6.36 | 15.27 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 1.85 | 6.34 | 15.26 |

### Linux: Audio decode with setup

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 1.09 | 1.48 | 2.13 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 1.17 | 4.71 | 2.77 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 1.23 | 5.04 | 2.75 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 1.15 | 4.54 | 2.76 |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 0.81 | 5.01 | 2.76 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 0.84 | 4.49 | 2.78 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 1.05 | 1.51 | 29.00 |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 1.17 | 1.51 | 29.11 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 0.85 | 5.28 | 2.82 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 0.84 | 5.03 | 2.81 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 0.83 | 5.03 | 2.78 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 0.85 | 4.46 | 2.78 |

### Linux: MP4 saving

| Case | Latency (s) | Peak GPU (absolute, GiB) | Peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: |
| [Official Diffusers Leaf, unmodified blocks](minimax-h3-details.md#linux-1280-official-leaf) | 1.05 | 0.55 | 2.67 |
| [`vmm_fast`, unmodified blocks](minimax-h3-details.md#linux-1280-vmm-fast-unmodified) | 1.01 | 4.52 | 3.20 |
| [Exact recipe](minimax-h3-details.md#linux-1280-exact-recipe) | 0.97 | 4.50 | 3.16 |
| [Exact recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8) | 0.97 | 4.51 | 3.24 |
| [Fast recipe](minimax-h3-details.md#linux-1280-fast-recipe) | 0.97 | 4.48 | 3.18 |
| [Fast recipe + INT8 transformer](minimax-h3-details.md#linux-1280-int8-fast) | 0.97 | 4.49 | 3.18 |
| [Saved SDNQ INT8 transformer, exact options](minimax-h3-details.md#linux-1280-sdnq-int8) | 1.03 | 0.57 | 29.56 |
| [Saved SDNQ INT8 transformer, fast options](minimax-h3-details.md#linux-1280-sdnq-int8-fast) | 1.04 | 0.57 | 29.52 |
| [Fast recipe, SageAttention](minimax-h3-details.md#linux-1280-fast-sage) | 0.94 | 4.47 | 3.24 |
| [Fast recipe, Sol-Attn](minimax-h3-details.md#linux-1280-fast-sol-attn) | 1.01 | 4.50 | 3.24 |
| [Fast recipe + INT8 transformer, SageAttention](minimax-h3-details.md#linux-1280-int8-fast-sage) | 0.97 | 4.50 | 3.20 |
| [Fast recipe + INT8 transformer, Sol-Attn](minimax-h3-details.md#linux-1280-int8-fast-sol-attn) | 1.02 | 4.46 | 3.18 |

<a id="linux-1280x704-ref2va"></a>

## Linux 1280×704 — `ref2va`

The two Linux `ref2va` rows of the main page; both loaded the saved
`transformer_ref` AdaLN table.

| Phase | BF16 latency (s) | BF16 peak GPU (absolute, GiB) | BF16 peak RAM (RSS, GiB) | INT8 latency (s) | INT8 peak GPU (absolute, GiB) | INT8 peak RAM (RSS, GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text encoder | 28.41 | 7.04 | 27.60 | 28.23 | 6.81 | 27.61 |
| Text encoding call | 21.65 | 7.04 | 27.60 | 21.47 | 6.81 | 27.61 |
| Reference encoding | 16.06 | 6.97 | 15.81 | 15.98 | 6.74 | 15.88 |
| AdaLN table | 0.26 | 5.21 | 3.04 | 0.27 | 4.96 | 3.04 |
| Transformer setup and release | 5.11 | 6.40 | 27.70 | 3.58 | 7.59 | 23.34 |
| Video VAE setup and release | 1.86 | 6.82 | 15.82 | 1.92 | 6.69 | 15.83 |
| Audio decode with setup | 0.80 | 4.60 | 3.25 | 0.78 | 4.92 | 3.27 |
| MP4 saving | 1.35 | 4.60 | 3.55 | 1.31 | 4.39 | 3.56 |
