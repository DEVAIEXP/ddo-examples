# Benchmark gallery

One validated reference output per model. Routes that produced the same image
byte for byte share one entry; a route with a different image gets its own entry.
Select an image to open it at full size, and see the linked benchmark page for the
workload, routes and measurements.

<div class="ddo-gallery">
  <figure>
    <a href="../../assets/gallery/sdxl/sdxl-bf16-1024-seed42.png"><img src="../../assets/gallery/sdxl/sdxl-bf16-1024-seed42.png" alt="Stable Diffusion XL BF16 reference output"></a>
    <figcaption><a href="../sdxl/">Stable Diffusion XL</a> — <code>elismasilva/stable-diffusion-xl-bf16</code> @ <code>2902f756</code>, BF16, 1024×1024, 30 steps, CFG 7.5, seed 42, default negative prompt. Prompt: "A capybara wearing a wizard hat, reading by candlelight, oil painting". Identical for official resident, official Leaf and <code>one_shot_fast</code>. Generated output of a model under the CreativeML Open RAIL++-M License.</figcaption>
  </figure>
  <figure>
    <video controls preload="none" poster="../../assets/gallery/minimax-h3/minimax-h3-1280x704-leaf-poster.jpg" aria-label="MiniMax-H3 reference video with audio"><source src="../../assets/gallery/minimax-h3/minimax-h3-1280x704-leaf.mp4" type="video/mp4"></video>
    <figcaption><a href="../minimax-h3/">MiniMax-H3</a> — <code>MiniMaxAI/MiniMax-H3</code> @ <code>12253298</code>, <code>t2va</code>, BF16, 1280×704, 124 frames with audio, 20 grid points, seed 2236370900, speech close-up prompt from the <a href="../minimax-h3-details/#workload-and-measurement-scope">measurement details</a>. Identical for official Leaf and <code>vmm_fast</code> with unmodified blocks. AI-generated output of a model under the MiniMax H3 Community License Agreement.</figcaption>
  </figure>
</div>
