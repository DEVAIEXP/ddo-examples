# LTX 2.3 video samples

[Results and recommendations](ltx23-video.md) · [Scenario details](ltx23-video-details.md) · [Measurement glossary](glossary.md#output-similarity)

One video per distinct output of the 8-second workload: 1280×704, 193 frames at 24 fps with audio, eight steps, seed 43, guitar image and audio conditioning. Rows that wrote the same MP4 byte for byte share one entry. Videos load only when played. PSNR Y and SSIM Y measure how far a video drifted from its reference with a single seed; they are not a quality ranking. Windows and native Linux outputs differ from each other even with the same options, because the platforms run different kernels.

These are AI-generated outputs of a model under the LTX-2 Community License.

<a id="windows"></a>

## Windows

<div class="ddo-gallery">
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-sdpa-poster.jpg" aria-label="LTX 2.3 video sample: BF16, default SDPA"><source src="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-sdpa.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, default SDPA</strong> — Shared by official Leaf, <code>one_shot_fast</code>, <code>low_ram_safe</code>, <code>vmm_fast</code> and the cumulative model features through frame modulation: all write this file byte for byte. Reference for the comparisons below.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-chunked-poster.jpg" aria-label="LTX 2.3 video sample: BF16, feed-forward and normalization chunks 1024"><source src="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-chunked.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, feed-forward and normalization chunks 1024</strong> — The last two cumulative model-feature cases. PSNR Y 37.50 dB, SSIM Y 0.968 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-cudnn-poster.jpg" aria-label="LTX 2.3 video sample: BF16, cuDNN SDPA"><source src="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-cudnn.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, cuDNN SDPA</strong> — Exact attention with another kernel. PSNR Y 40.55 dB, SSIM Y 0.978 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-fa2-poster.jpg" aria-label="LTX 2.3 video sample: BF16, FlashAttention 2"><source src="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-fa2.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, FlashAttention 2</strong> — Exact attention with another kernel. PSNR Y 36.69 dB, SSIM Y 0.964 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-sol-poster.jpg" aria-label="LTX 2.3 video sample: BF16, Sol-Attn (sparse)"><source src="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-bf16-sol.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, Sol-Attn (sparse)</strong> — Approximate attention; the scene changes. PSNR Y 23.73 dB, SSIM Y 0.727 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-int8-sdpa-poster.jpg" aria-label="LTX 2.3 video sample: INT8 transformer, default SDPA"><source src="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-int8-sdpa.mp4" type="video/mp4"></video>
    <figcaption><strong>INT8 transformer, default SDPA</strong> — Experimental. PSNR Y 33.44 dB, SSIM Y 0.940 against BF16 with the same attention.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-int8-fa2-poster.jpg" aria-label="LTX 2.3 video sample: INT8 transformer, FlashAttention 2"><source src="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-int8-fa2.mp4" type="video/mp4"></video>
    <figcaption><strong>INT8 transformer, FlashAttention 2</strong> — Experimental. PSNR Y 34.94 dB, SSIM Y 0.954 against BF16 with FlashAttention 2.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-int8-sol-poster.jpg" aria-label="LTX 2.3 video sample: INT8 transformer, Sol-Attn (sparse)"><source src="../../assets/samples/ltx23-video/windows/ltx23-video-8s-windows-int8-sol.mp4" type="video/mp4"></video>
    <figcaption><strong>INT8 transformer, Sol-Attn (sparse)</strong> — Experimental. PSNR Y 36.16 dB, SSIM Y 0.963 against BF16 with Sol-Attn.</figcaption>
  </figure>
</div>

<a id="linux"></a>

## Native Linux

<div class="ddo-gallery">
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-sdpa-poster.jpg" aria-label="LTX 2.3 video sample: BF16, default SDPA"><source src="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-sdpa.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, default SDPA</strong> — Shared by official Leaf, <code>one_shot_fast</code>, <code>low_ram_safe</code>, <code>vmm_fast</code> and the cumulative model features through frame modulation: all write this file byte for byte. Reference for the comparisons below.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-chunked-poster.jpg" aria-label="LTX 2.3 video sample: BF16, feed-forward and normalization chunks 1024"><source src="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-chunked.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, feed-forward and normalization chunks 1024</strong> — The last two cumulative model-feature cases. PSNR Y 41.42 dB, SSIM Y 0.979 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-cudnn-poster.jpg" aria-label="LTX 2.3 video sample: BF16, cuDNN SDPA"><source src="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-cudnn.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, cuDNN SDPA</strong> — Exact attention with another kernel. PSNR Y 38.51 dB, SSIM Y 0.971 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-fa2-poster.jpg" aria-label="LTX 2.3 video sample: BF16, FlashAttention 2"><source src="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-fa2.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, FlashAttention 2</strong> — Exact attention with another kernel. PSNR Y 41.23 dB, SSIM Y 0.978 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-sol-poster.jpg" aria-label="LTX 2.3 video sample: BF16, Sol-Attn (sparse)"><source src="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-bf16-sol.mp4" type="video/mp4"></video>
    <figcaption><strong>BF16, Sol-Attn (sparse)</strong> — Approximate attention; the scene changes. PSNR Y 23.89 dB, SSIM Y 0.733 against the reference.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-int8-sdpa-poster.jpg" aria-label="LTX 2.3 video sample: INT8 transformer, default SDPA"><source src="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-int8-sdpa.mp4" type="video/mp4"></video>
    <figcaption><strong>INT8 transformer, default SDPA</strong> — Experimental. PSNR Y 34.31 dB, SSIM Y 0.947 against BF16 with the same attention.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-int8-fa2-poster.jpg" aria-label="LTX 2.3 video sample: INT8 transformer, FlashAttention 2"><source src="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-int8-fa2.mp4" type="video/mp4"></video>
    <figcaption><strong>INT8 transformer, FlashAttention 2</strong> — Experimental. PSNR Y 34.54 dB, SSIM Y 0.948 against BF16 with FlashAttention 2.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-int8-sol-poster.jpg" aria-label="LTX 2.3 video sample: INT8 transformer, Sol-Attn (sparse)"><source src="../../assets/samples/ltx23-video/linux/ltx23-video-8s-linux-int8-sol.mp4" type="video/mp4"></video>
    <figcaption><strong>INT8 transformer, Sol-Attn (sparse)</strong> — Experimental. PSNR Y 35.37 dB, SSIM Y 0.957 against BF16 with Sol-Attn.</figcaption>
  </figure>
</div>
