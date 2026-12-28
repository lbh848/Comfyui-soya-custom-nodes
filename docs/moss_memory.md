# Sequential offloading and automatic VRAM guard for MOSS and ANIMA

Set `workflow.sequential_offload` to `true` in the JSON supplied to the MOSS or ANIMA
V2 nodes to force phase-based VRAM handoff on every stage. The default is `false`.

```json
{
  "workflow": {
    "sequential_offload": true
  }
}
```

This is one field within the existing controller; keep the other workflow and
MOSS layout fields. No additional nodes or model files are required.

## Automatic MOSS VRAM safety guard

When `workflow.sequential_offload` is `false`, MOSS inference stages (dialogue
repair, text encoding, reference/i2i VAE encoding, first-pass sampling, and
hires.fix) still run an automatic VRAM pressure check before each CUDA phase:

- If currently free VRAM is already large enough for the active model's unloaded
  weights plus its phase working margin (for example on a 24 GB+ GPU), no
  inactive models are offloaded and both the text encoder and DiT stay resident
  in VRAM. AIMDO keeps a conservative headroom floor (up to 2 GiB, capped at a
  quarter of VRAM) above its 256 MB compile-time floor.
- If currently free VRAM is below the active model's unloaded working weights
  plus its phase working margin (3 GiB for DiT, 2.5 GiB for text encoder, 2 GiB
  for VAE), the guard first trims unused allocator caches (`soft_empty_cache`)
  and, if pressure remains outside DiT, releases auxiliary GPU caches before
  evicting any model weights. DynamicVRAM models also track their observed
  non-tight working peak so untouched weights (such as unused heads on quantized
  text encoders) do not trigger phantom evictions.
- When VRAM is still below the phase requirement (for example on 8–12 GB GPUs or
  tight desktop VRAM), only the estimated VRAM shortfall is freed from inactive
  models on the same CUDA device (least-recently-used first, at 32 MiB
  DynamicVRAM page granularity while retaining host caches). Remaining pages of
  the inactive model stay hot in VRAM and are reused on the next phase via
  ComfyUI's native block prefetch. AIMDO keeps the 2 GiB headroom floor when the
  active model fits after partial eviction, and raises it to up to 3 GiB (capped
  at half of VRAM) only when the single active model still exceeds free VRAM
  (such as on an 8 GB GPU).
- After MOSS sampling completes, if free VRAM is below the downstream VAE
  margin (up to 2.5 GiB, capped at a third of VRAM), only that shortfall is
  freed from the active DiT before the downstream `VAEDecode` runs; on GPUs
  with enough headroom left after sampling, the DiT stays fully warm in VRAM.
- With the workshop VRAM manager (`SOYA_VRAM_MANAGER=workshop_beta`), the guard
  does not evict models ahead of the load. The manager swaps inactive units out
  as the active model's units come in, then keeps the phase margin free.

## Explicit sequential offloading (`workflow.sequential_offload: true`)

Before text encoding, dialogue repair, or sampling, inactive models on the same
CUDA device always return their VRAM allocations to the allocator. After
successful sampling, the diffusion model always returns its VRAM allocations
before the downstream VAE decode. Positive and negative encoding share the same
encoder residency. Reference-image encoding also uses phase boundaries between
its VAE and text encoder.

For ANIMA, `workflow.clip` selects the installed text encoder filename.
Older documents inherit the CLIP loader widget. `workflow.clip_device` accepts
`"default"`, `"gpu"`, or `"cpu"` for both MOSS and ANIMA CLIP loaders
(`"default"` follows ComfyUI's VRAM setting, `"gpu"` forces `load_device` to the
active GPU while keeping ComfyUI's standard offload device, and `"cpu"` keeps
the text encoder on CPU). The first sampler, high-resolution
pass and detailers give the VAE, text encoder and DiT their own phases, including
the encoding calls inside SnapRef and Spectrum.

During each explicit sequential phase (or guarded MOSS phase under VRAM
pressure), AIMDO keeps up to 3 GiB of headroom (at most half the device
capacity, and never less than an existing larger user reservation). On an 8 GiB
device this leaves about 5 GiB for AIMDO-tracked weights and Torch allocations.
As activations grow, AIMDO can return weight pages to RAM instead of retaining
the whole encoder. The previous reservation is restored after the phase,
including when an exception is raised. When DynamicVRAM is disabled, inactive
models on the same CUDA device are released through ComfyUI's standard
non-dynamic memory free path instead. This conservative budget is not a hard
cap on all driver allocations or a guarantee against Windows paging.

With DynamicVRAM enabled, model objects, conditioning results, LoRA
definitions, and host weight caches remain available in RAM. Uploads continue
through ComfyUI's managed loading path. The option does not discard host caches,
disable DynamicVRAM, or change the selected GPU.

Use `workflow.sequential_offload: true` when you want strict phase-by-phase
offloading unconditionally, such as on an 8 GB GPU. Uploading weights again at
each phase can add overhead. It does not guarantee that a single model's own
working set fits in VRAM or recover a CUDA operation that is already stalled.
Logs prefixed `[Soya:ModelMemory]` report auto-guard triggers, phase timing,
VRAM residency, and retained host weight sizes.
