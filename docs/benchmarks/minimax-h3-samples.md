# MiniMax-H3 samples

[Results and recommendations](minimax-h3.md) · [Measurement details](minimax-h3-details.md) · [Measurement glossary](glossary.md#output-similarity)

One video per distinct output of the 1280×704 `t2va` workload: 124 frames with audio, 20 grid points, seed 2236370900, speech close-up prompt from the [measurement details](minimax-h3-details.md#workload-and-measurement-scope). Rows that wrote the same MP4 byte for byte share one entry. Videos load only when played. PSNR Y and SSIM Y measure how far a video drifted from the unmodified reference with a single seed; they are not a quality ranking. Windows and native Linux outputs differ from each other even with the same options. The `ref2va` outputs are not shown: they reproduce private reference media.

These are AI-generated outputs of a model under the MiniMax H3 Community License Agreement.

<a id="windows"></a>

## Windows

<div class="ddo-gallery">
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-leaf-poster.jpg" aria-label="MiniMax-H3 sample: Unmodified blocks"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-leaf.mp4" type="video/mp4"></video>
    <figcaption><strong>Unmodified blocks</strong> — Shared by official Diffusers Leaf and <code>vmm_fast</code> with unmodified blocks: both write this file byte for byte. Reference for the comparisons below.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-exact-poster.jpg" aria-label="MiniMax-H3 sample: Exact recipe"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-exact.mp4" type="video/mp4"></video>
    <figcaption><strong>Exact recipe</strong> — Exact options; at this size the last feed-forward chunk uses another cuBLAS kernel, so the video drifts by rounding. PSNR Y 20.93 dB, SSIM Y 0.856 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-exact-int8-poster.jpg" aria-label="MiniMax-H3 sample: Exact recipe + INT8 transformer"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-exact-int8.mp4" type="video/mp4"></video>
    <figcaption><strong>Exact recipe + INT8 transformer</strong> — Experimental. PSNR Y 24.76 dB, SSIM Y 0.882 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe</strong> — Approximate. PSNR Y 23.28 dB, SSIM Y 0.873 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-int8-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe + INT8 transformer"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-int8.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe + INT8 transformer</strong> — Approximate, experimental; see the hand detail noted on the results page. PSNR Y 24.79 dB, SSIM Y 0.871 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-sage-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe, SageAttention"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-sage.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe, SageAttention</strong> — Approximate. PSNR Y 21.58 dB, SSIM Y 0.856 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-sol-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe, Sol-Attn"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-sol.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe, Sol-Attn</strong> — Generates a different scene; comparison only. PSNR Y 16.72 dB, SSIM Y 0.690 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-int8-sage-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe + INT8 transformer, SageAttention"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-int8-sage.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe + INT8 transformer, SageAttention</strong> — Approximate, experimental. PSNR Y 22.18 dB, SSIM Y 0.849 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-int8-sol-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe + INT8 transformer, Sol-Attn"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-fast-int8-sol.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe + INT8 transformer, Sol-Attn</strong> — Generates a different scene; comparison only. PSNR Y 16.77 dB, SSIM Y 0.696 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-sdnq-exact-poster.jpg" aria-label="MiniMax-H3 sample: Saved SDNQ INT8 transformer, exact options"><source src="../../assets/samples/minimax-h3/windows/minimax-h3-1280x704-windows-sdnq-exact.mp4" type="video/mp4"></video>
    <figcaption><strong>Saved SDNQ INT8 transformer, exact options</strong> — Third-party checkpoint. PSNR Y 20.54 dB, SSIM Y 0.829 against the reference.</figcaption>
  </figure>
</div>

<a id="linux"></a>

## Native Linux

<div class="ddo-gallery">
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-leaf-poster.jpg" aria-label="MiniMax-H3 sample: Unmodified blocks"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-leaf.mp4" type="video/mp4"></video>
    <figcaption><strong>Unmodified blocks</strong> — Shared by official Diffusers Leaf and <code>vmm_fast</code> with unmodified blocks: both write this file byte for byte. Reference for the comparisons below.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-exact-poster.jpg" aria-label="MiniMax-H3 sample: Exact recipe"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-exact.mp4" type="video/mp4"></video>
    <figcaption><strong>Exact recipe</strong> — Exact options; the last feed-forward chunk drifts by rounding as on Windows. PSNR Y 20.00 dB, SSIM Y 0.853 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-exact-int8-poster.jpg" aria-label="MiniMax-H3 sample: Exact recipe + INT8 transformer"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-exact-int8.mp4" type="video/mp4"></video>
    <figcaption><strong>Exact recipe + INT8 transformer</strong> — Experimental. PSNR Y 23.85 dB, SSIM Y 0.887 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe</strong> — Approximate. PSNR Y 20.60 dB, SSIM Y 0.836 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-int8-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe + INT8 transformer"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-int8.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe + INT8 transformer</strong> — Approximate, experimental. PSNR Y 24.45 dB, SSIM Y 0.877 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-sage-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe, SageAttention"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-sage.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe, SageAttention</strong> — Approximate. PSNR Y 19.74 dB, SSIM Y 0.841 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-sol-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe, Sol-Attn"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-sol.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe, Sol-Attn</strong> — Generates a different scene; comparison only. PSNR Y 15.99 dB, SSIM Y 0.680 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-int8-sage-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe + INT8 transformer, SageAttention"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-int8-sage.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe + INT8 transformer, SageAttention</strong> — Approximate, experimental. PSNR Y 23.48 dB, SSIM Y 0.867 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-int8-sol-poster.jpg" aria-label="MiniMax-H3 sample: Fast recipe + INT8 transformer, Sol-Attn"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-fast-int8-sol.mp4" type="video/mp4"></video>
    <figcaption><strong>Fast recipe + INT8 transformer, Sol-Attn</strong> — Generates a different scene; comparison only. PSNR Y 16.17 dB, SSIM Y 0.685 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-sdnq-exact-poster.jpg" aria-label="MiniMax-H3 sample: Saved SDNQ INT8 transformer, exact options"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-sdnq-exact.mp4" type="video/mp4"></video>
    <figcaption><strong>Saved SDNQ INT8 transformer, exact options</strong> — Third-party checkpoint. PSNR Y 24.04 dB, SSIM Y 0.907 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-sdnq-fast-poster.jpg" aria-label="MiniMax-H3 sample: Saved SDNQ INT8 transformer, fast options"><source src="../../assets/samples/minimax-h3/linux/minimax-h3-1280x704-linux-sdnq-fast.mp4" type="video/mp4"></video>
    <figcaption><strong>Saved SDNQ INT8 transformer, fast options</strong> — Third-party checkpoint, approximate. PSNR Y 23.49 dB, SSIM Y 0.872 against the reference.</figcaption>
  </figure>
</div>
