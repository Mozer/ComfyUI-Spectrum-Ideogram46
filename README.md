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
  model's references directly; the old `ComfyUI-Ideogram46` community pack is
  no longer required to run 4.6 and this node does not depend on it.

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
| Max history | `15` |

The defaults suit Ideogram 4.6's 12-step schedule: steps 0–2 run actual,
steps 3–10 are forecast, and the last step runs actual again. On Ideogram 4's
20-step schedule the same defaults forecast more aggressively; the earlier
tuning (warmup `15`, tail `2`) is still available as node inputs if you want
fewer forecasts there.

The node requires ComfyUI's native `Ideogram4Transformer2DModel`. Spectrum step
tracking is supported for Euler, Euler CFG++, RES multistep, and RES multistep
CFG++; other samplers continue through the native path.