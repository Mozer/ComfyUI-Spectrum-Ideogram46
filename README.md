# Spectrum for Ideogram 4 / 4.6

![Spectrum for Ideogram 4 / 4.6](SpectrumIdeogram4.png)

This custom node adds Spectrum feature forecasting to ComfyUI's native
Ideogram transformer. It forecasts image-token features between selected
actual evaluations while retaining the native Ideogram output head and falling
back to an actual evaluation when a forecast is not safe.

It works with both generations of ComfyUI's native model
(`comfy.ldm.ideogram4.model.Ideogram4Transformer2DModel`):

- **Ideogram 4** — the packed `[text, image]` sequence;
- **Ideogram 4.6** — the same native model with reference-image conditioning
  (`ref_latent_proj`, the packed `[text, references, image]` sequence).
  Ideogram 4.6 is now part of ComfyUI itself, so this node reads the native
  model's references directly;

## Installation

From the ComfyUI installation directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Mozer/ComfyUI-Spectrum-Ideogram46.git
```

Restart ComfyUI after installation.

## Workflow placement

**Ideogram 4.6 has just one sampler.** It is CFG-free, so there is no second
model, negative pass, or dual-model guider. Insert the Spectrum node between
the model loader and **Basic Guider**:

```text
Load Diffusion Model -> Spectrum Apply Ideogram 4 / 4.6 -> Basic Guider
```

Build the rest of the workflow with ComfyUI's native Ideogram 4.6 setup:
**Ideogram 4 Scheduler** with 12 steps (mu 1.25, std 2.25, alpha 0.25) into
**Basic Guider**, then the **euler** sampler. For edits, attach reference images
to the conditioning with the **ReferenceLatent** chain.

References, prompt truncation and the reference positions are taken from the
native model's own conditioning path, so whatever attaches `reference_latents`
to the conditioning (ReferenceLatent, an edit-capable conditioning node) works
unchanged.

The older Ideogram 4 model is also supported by this node.

## Default settings

| Setting | Default |
| --- | ---: |
| Blend weight | `0.50` |
| Degree | `1` |
| Ridge lambda | `0.1` |
| Window size | `2.0` |
| Flex window | `0.75` |
| Warmup steps | `3` |
| Tail actual steps | `1` |
| Max history | `8` |
| History storage | `auto` |
| Max consecutive forecasts | `2` |
| Forecast target | `hidden` |

The defaults are tuned for Ideogram 4.6 at 4 MP on a 12-step schedule. Warmup
`3` keeps the first three evaluations actual; the adaptive window then skips
solver steps while the consecutive-forecast cap keeps the forecast streak
bounded. At 12 steps the scheduler resolves to seven actual and five forecast
solver steps, with the final actual step included.

Measured speed for Ideogram 4.6 (t2i, 4 MP, 12 steps, int8, SageAttention,
RTX 3090, 3 warmup steps):

```text
No Spectrum:             00:30
Spectrum default settings: 00:16
```

That is roughly 1.9x faster with the defaults above. On Ideogram 4's 20-step
schedule use warmup `15` and tail `2` if you want fewer forecasts there.

`history_storage=auto` keeps the bounded history in VRAM when it fits
comfortably in free VRAM and otherwise falls back to pinned system RAM. The
forecaster uses one preallocated ring buffer, so forecast steps need a single
vectorized weighted sum rather than streaming each history entry separately.

`forecast_target=output` is an experimental speed path: it forecasts the much
smaller final tokens instead of the 4608-wide hidden features. It removes the
final projection from forecast steps and shrinks history traffic dramatically,
but compare quality against the default `hidden` target before relying on it.

If forecasts introduce artifacts, raise `warmup_steps` to `4` and set
`max_consecutive_forecasts` to `1`. For deliberately aggressive testing try
`warmup_steps=2`, `window_size=3.0`, `flex_window=1.0`, and
`max_consecutive_forecasts=3`, or switch `forecast_target` to `output`.

The node requires ComfyUI's native `Ideogram4Transformer2DModel`. Spectrum step
tracking is supported for Euler, Euler CFG++, RES multistep, and RES multistep
CFG++; other samplers continue through the native path.
