from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F

import comfy.model_prefetch

from .runtime import SpectrumIdeogram4Runtime
from .sampling import (
    ACTUAL_KEY,
    COORDINATE_KEY,
    REASON_KEY,
    RUNTIME_KEY,
    RUN_ID_KEY,
    STEP_ID_KEY,
)

from comfy.ldm.ideogram4.model import (
    ASSISTANT_PROMPT_TOKENS,
    IMAGE_POSITION_OFFSET,
    SEQUENCE_PADDING_INDICATOR,
    _split_half_rope_matrix,
)
from comfy.text_encoders.llama import precompute_freqs_cis

LOG = logging.getLogger(__name__)


def locate_native_ideogram4(model: Any) -> tuple[Any | None, str | None]:
    candidates = (
        (getattr(getattr(model, "model", None), "diffusion_model", None), "model.diffusion_model"),
        (getattr(model, "diffusion_model", None), "diffusion_model"),
    )
    for inner, path in candidates:
        if is_native_ideogram4(inner):
            return inner, path
    return None, None


def is_native_ideogram4(inner: Any) -> bool:
    """True for ComfyUI's native Ideogram 4 / 4.6 transformer.

    One class covers both generations: Ideogram 4.6 adds the reference-image
    weights (``ref_latent_proj`` / ``reference_latent_indicator``), which
    ``is_ideogram46`` checks separately.
    """
    if inner is None:
        return False
    if inner.__class__.__name__ != "Ideogram4Transformer2DModel":
        return False
    if not inner.__class__.__module__.startswith("comfy.ldm.ideogram4.model"):
        return False
    return all(
        hasattr(inner, name)
        for name in (
            "input_proj",
            "llm_cond_norm",
            "llm_cond_proj",
            "t_embedding",
            "adaln_proj",
            "embed_image_indicator",
            "layers",
            "final_layer",
            "_img_to_tokens",
            "_tokens_to_img",
            "_grid_position_ids",
        )
    )


def is_ideogram46(inner: Any) -> bool:
    """True when the native transformer carries the Ideogram 4.6 reference weights."""
    return is_native_ideogram4(inner) and getattr(inner, "ref_latent_proj", None) is not None


def require_native_ideogram4(model: Any) -> Any:
    inner, _ = locate_native_ideogram4(model)
    if inner is None:
        raise RuntimeError(
            "Spectrum Apply Ideogram 4 / 4.6 requires ComfyUI's native "
            "comfy.ldm.ideogram4.model.Ideogram4Transformer2DModel (Ideogram 4 or 4.6)."
        )
    return inner


def _hashable(value: Any) -> Any:
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _branch_labels(transformer_options: dict[str, Any], batch_size: int) -> tuple[Any, ...] | None:
    cond_or_uncond = transformer_options.get("cond_or_uncond")
    uuids = transformer_options.get("uuids")
    cond = None if cond_or_uncond is None else tuple(_hashable(value) for value in cond_or_uncond)
    ids = None if uuids is None else tuple(_hashable(value) for value in uuids)
    if cond is not None and len(cond) != batch_size:
        cond = None
    if ids is not None and len(ids) != batch_size:
        ids = None
    if cond is not None and ids is not None:
        return tuple((cond[index], ids[index]) for index in range(batch_size))
    if cond is not None:
        return cond
    if ids is not None:
        return tuple(("uuid", value) for value in ids)
    if batch_size == 1:
        return (0,)
    return None


def _model_branch_labels(
    inner: Any,
    transformer_options: dict[str, Any],
    batch_size: int,
) -> tuple[Any, ...] | None:
    labels = _branch_labels(transformer_options, batch_size)
    if labels is None:
        return None
    model_identity = id(inner)
    return tuple(("ideogram4_model", model_identity, label) for label in labels)


def _feature_width(inner: Any) -> int:
    normalized_shape = getattr(getattr(inner.final_layer, "norm_final", None), "normalized_shape", None)
    if normalized_shape is not None:
        return int(normalized_shape[0])
    return int(inner.head_dim * inner.num_heads)


def reference_latents(inner: Any, kwargs: dict[str, Any]) -> tuple[torch.Tensor, ...]:
    """The reference latents this call uses, mirroring the native ``_forward``.

    The native model drops references when it has no reference projection
    (Ideogram 4) and keeps them for Ideogram 4.6 even on the image-only
    unconditional pass.  Raises ``ValueError`` for malformed conditioning.
    """
    if getattr(inner, "ref_latent_proj", None) is None:
        return ()
    refs = kwargs.get("ref_latents", None)
    if refs is None:
        return ()
    if torch.is_tensor(refs):
        refs = (refs,)
    try:
        resolved = tuple(refs)
    except TypeError as exc:
        raise ValueError("Ideogram 4.6 ref_latents must be an iterable of tensors") from exc
    if not resolved:
        return ()
    if not all(torch.is_tensor(ref) and ref.ndim == 4 for ref in resolved):
        raise ValueError("Ideogram 4.6 ref_latents must be 4D tensors")
    return resolved


def reference_grids(refs: tuple[torch.Tensor, ...]) -> tuple[tuple[int, int], ...]:
    """Token grids of the reference latents, as the native ``_ref_to_tokens`` yields them.

    A reference token is a 2x2 patch of the packed latent after circular padding
    to an even size, so the grid is ``(ceil(h / 2), ceil(w / 2))``.
    """
    return tuple(
        ((int(ref.shape[-2]) + 1) // 2, (int(ref.shape[-1]) + 1) // 2) for ref in refs
    )


def _topology_signature(
    inner: Any,
    x: torch.Tensor,
    context: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    image_token_count: int,
    ref_grids: tuple[tuple[int, int], ...],
) -> tuple[Any, ...]:
    """Identify the packed sequence and hidden layout for history reuse.

    Ideogram 4.6 packs reference tokens between text and image tokens; a
    changed reference set must invalidate the actual history.
    """
    context_shape = None if context is None else tuple(int(value) for value in context.shape[1:])
    mask_shape = None if attention_mask is None else tuple(int(value) for value in attention_mask.shape[1:])
    return (
        "ideogram46" if is_ideogram46(inner) else "ideogram4",
        tuple(int(value) for value in x.shape[1:]),
        context_shape,
        mask_shape,
        int(image_token_count),
        _feature_width(inner),
        int(len(inner.layers)),
        int(inner.head_dim),
        tuple(int(value) for value in inner.mrope_section),
        tuple((int(row), int(col)) for row, col in ref_grids),
    )


def _sequence_inputs(
    inner: Any,
    x: torch.Tensor,
    context: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    gh: int,
    gw: int,
    ref_latents: tuple[torch.Tensor, ...],
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    int,
    int,
]:
    """Build the packed inputs exactly like the native ``_forward`` does.

    Ideogram 4 packs ``[text, image]``; Ideogram 4.6 packs
    ``[text, references, image]`` and drops the prompt template's trailing
    ``<|im_start|>assistant\\n`` when references are present.  Returns
    ``(llm_features, ref_tokens, img_tokens, position_ids, text_mask,
    text_length, ref_count)``.
    """
    device = x.device
    img_tokens = inner._img_to_tokens(x)

    text_length = 0
    positions: list[torch.Tensor] = []
    if context is not None:
        if ref_latents:
            # the encoder is causal, so dropping the trailing tokens equals
            # encoding the prompt without them
            context = context[:, :-ASSISTANT_PROMPT_TOKENS]
            if attention_mask is not None:
                attention_mask = attention_mask[:, :-ASSISTANT_PROMPT_TOKENS]
        text_length = int(context.shape[1])
        positions.append(
            torch.arange(text_length, device=device).view(-1, 1).expand(text_length, 3)
        )

    ref_tokens = None
    ref_count = 0
    if ref_latents:
        # Qwen-VL style: each reference grid starts one position past the
        # previous one's extent, the first right after the text.
        parts = []
        start = text_length
        for ref in ref_latents:
            tokens, rh, rw = inner._ref_to_tokens(ref)
            parts.append(tokens)
            positions.append(inner._grid_position_ids(rh, rw, start, device))
            start += max(rh, rw) + 1
        ref_tokens = torch.cat(parts, dim=1)
        ref_count = int(ref_tokens.shape[1])

    positions.append(inner._grid_position_ids(gh, gw, IMAGE_POSITION_OFFSET, device))
    position_ids = torch.cat(positions, dim=0)
    return context, ref_tokens, img_tokens, position_ids, attention_mask, text_length, ref_count


def _backbone_features(
    inner: Any,
    llm_features: torch.Tensor | None,
    ref_tokens: torch.Tensor | None,
    img_tokens: torch.Tensor,
    t: torch.Tensor,
    position_ids: torch.Tensor,
    text_mask: torch.Tensor | None,
    transformer_options: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the native packed backbone, returning ``(hidden, adaln_input)``.

    This mirrors ``Ideogram4Transformer._backbone`` up to (but excluding) the
    native final head, so Spectrum can forecast the image-token hidden features
    and still emit through ComfyUI's native output head.
    """
    batch_size, image_token_count, _ = img_tokens.shape
    device = img_tokens.device

    t_cond = inner.t_embedding(t, dtype=img_tokens.dtype)
    if t.dim() == 1:
        t_cond = t_cond.unsqueeze(1)
    adaln_input = F.silu(inner.adaln_proj(t_cond))

    parts = []
    text_length = 0
    if llm_features is not None:
        text_length = int(llm_features.shape[1])
        if text_mask is None:
            parts.append(inner.llm_cond_proj(inner.llm_cond_norm(llm_features)))
        else:
            # native rebinds text_mask to (B, L, 1) here; the segment mask below
            # relies on that shape
            text_mask = text_mask.to(llm_features.dtype).unsqueeze(-1)
            parts.append(inner.llm_cond_proj(inner.llm_cond_norm(llm_features * text_mask)) * text_mask)
    if ref_tokens is not None:
        parts.append(inner.ref_latent_proj(ref_tokens))
    parts.append(inner.input_proj(img_tokens))
    hidden = torch.cat(parts, dim=1)
    conditional_length = int(hidden.shape[1]) - image_token_count

    is_image = torch.zeros(hidden.shape[1], dtype=torch.long, device=device)
    is_image[conditional_length:] = 1
    hidden = hidden + inner.embed_image_indicator(is_image, out_dtype=hidden.dtype)
    if inner.reference_latent_indicator is not None:  # 4.6 adds it to every token, index 0 off the references
        is_ref = torch.zeros(hidden.shape[1], dtype=torch.long, device=device)
        is_ref[text_length:conditional_length] = 1
        hidden = hidden + inner.reference_latent_indicator(is_ref, out_dtype=hidden.dtype)

    # Qwen3-VL interleaved MRoPE; position_ids (L, 3) -> (3, L) (same across batch).
    freqs_cis = precompute_freqs_cis(
        inner.head_dim,
        position_ids.transpose(0, 1),
        inner.rope_theta,
        rope_dims=inner.mrope_section,
        interleaved_mrope=True,
        device=device,
    )
    freqs_cis = _split_half_rope_matrix(freqs_cis)

    # Block-diagonal mask from segment ids: padded text tokens form their own segment.
    attn_mask = None
    if text_mask is not None:
        segment_ids = torch.ones(batch_size, hidden.shape[1], dtype=torch.long, device=device)
        segment_ids[:, :text_length][text_mask[..., 0] == 0] = SEQUENCE_PADDING_INDICATOR
        attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
        attn_mask = torch.zeros_like(attn_mask, dtype=hidden.dtype).masked_fill_(
            ~attn_mask, -torch.finfo(hidden.dtype).max
        )

    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(inner.layers), device, transformer_options)
    for layer in inner.layers:
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, layer, hidden.dtype)
        hidden = layer(hidden, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None)
    return hidden, adaln_input


def _sanitize_prediction(feature: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | None:
    if not dtype.is_floating_point:
        return None
    if feature.dtype != dtype:
        feature = feature.to(dtype)
    limits = torch.finfo(dtype)
    try:
        # In-place sanitization avoids the previous fp32 round-trip and GPU
        # synchronization on every forecast step.
        feature.nan_to_num_(nan=0.0, posinf=limits.max, neginf=limits.min)
        feature.clamp_(min=limits.min, max=limits.max)
        return feature
    except RuntimeError:
        sanitized = feature.to(torch.float32)
        sanitized.nan_to_num_(nan=0.0, posinf=limits.max, neginf=limits.min)
        sanitized.clamp_(min=limits.min, max=limits.max)
        return sanitized.to(dtype)


def _run_with_spectrum(
    executor,
    inner: Any,
    runtime: SpectrumIdeogram4Runtime,
    run_id: int,
    step_id: int,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    transformer_options: dict[str, Any],
    ref_latents: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    batch_size, _, gh, gw = x.shape
    image_token_count = gh * gw
    ref_grids = reference_grids(ref_latents)
    labels = _model_branch_labels(inner, transformer_options, batch_size)
    topology = _topology_signature(
        inner,
        x,
        context,
        attention_mask,
        image_token_count,
        ref_grids,
    )
    forecast_target = str(runtime.config.forecast_target)
    if forecast_target == "output":
        expected_shape = (batch_size, image_token_count, int(getattr(inner, "in_channels", x.shape[1])))
    else:
        expected_shape = (batch_size, image_token_count, _feature_width(inner))
    call_id, actual = runtime.begin_model_call(
        run_id,
        step_id,
        topology=topology,
        labels=labels,
        expected_shape=expected_shape,
    )

    t = 1.0 - timesteps
    if not actual:
        predicted = runtime.predict(
            run_id,
            step_id,
            call_id,
            device=x.device,
            dtype=x.dtype,
        )
        if predicted is not None:
            sanitized = _sanitize_prediction(predicted, x.dtype)
            if sanitized is not None:
                if forecast_target == "output":
                    return -inner._tokens_to_img(sanitized, gh, gw)
                t_cond = inner.t_embedding(t, dtype=x.dtype)
                if t.dim() == 1:
                    t_cond = t_cond.unsqueeze(1)
                adaln_input = F.silu(inner.adaln_proj(t_cond))
                output = inner.final_layer(sanitized, adaln_input)
                return -inner._tokens_to_img(output, gh, gw)
            runtime.fallback_current_step(run_id, step_id, "forecast feature sanitization produced no finite values")

    llm_features, ref_tokens, img_tokens, position_ids, text_mask, text_length, ref_count = _sequence_inputs(
        inner,
        x,
        context,
        attention_mask,
        gh,
        gw,
        ref_latents,
    )
    hidden, adaln_input = _backbone_features(
        inner,
        llm_features,
        ref_tokens,
        img_tokens,
        t,
        position_ids,
        text_mask,
        transformer_options,
    )
    feature_start = text_length + ref_count
    feature = hidden[:, feature_start:]
    output = inner.final_layer(feature, adaln_input)
    if forecast_target == "output":
        runtime.observe_actual(run_id, step_id, call_id, output)
    else:
        runtime.observe_actual(run_id, step_id, call_id, feature)
    return -inner._tokens_to_img(output, gh, gw)


def diffusion_model_wrapper(
    executor,
    x,
    timesteps,
    context=None,
    attention_mask=None,
    transformer_options=None,
    **kwargs,
):
    options = transformer_options or {}
    runtime = options.get(RUNTIME_KEY)
    run_id = options.get(RUN_ID_KEY)
    step_id = options.get(STEP_ID_KEY)
    if not isinstance(runtime, SpectrumIdeogram4Runtime) or run_id is None or step_id is None:
        return executor(x, timesteps, context, attention_mask, options, **kwargs)

    inner = executor.class_obj
    if not is_native_ideogram4(inner):
        runtime.fallback_current_step(int(run_id), int(step_id), "diffusion model is not the native Ideogram 4/4.6 transformer")
        return executor(x, timesteps, context, attention_mask, options, **kwargs)
    if not torch.is_tensor(x) or x.ndim != 4 or not torch.is_tensor(timesteps):
        runtime.fallback_current_step(int(run_id), int(step_id), "Ideogram 4/4.6 input tensors are not in the native layout")
        return executor(x, timesteps, context, attention_mask, options, **kwargs)
    if context is not None and not torch.is_tensor(context):
        runtime.fallback_current_step(int(run_id), int(step_id), "Ideogram 4/4.6 context is not a tensor")
        return executor(x, timesteps, context, attention_mask, options, **kwargs)
    if attention_mask is not None and not torch.is_tensor(attention_mask):
        runtime.fallback_current_step(int(run_id), int(step_id), "Ideogram 4/4.6 attention mask is not a tensor")
        return executor(x, timesteps, context, attention_mask, options, **kwargs)

    try:
        ref_latents = reference_latents(inner, kwargs)
    except ValueError as exc:
        LOG.warning(
            "Spectrum Ideogram 4/4.6 could not read reference conditioning, re-running natively: %s",
            exc,
        )
        runtime.fallback_current_step(
            int(run_id), int(step_id), "Ideogram 4.6 reference conditioning could not be read"
        )
        return executor(x, timesteps, context, attention_mask, options, **kwargs)

    return _run_with_spectrum(
        executor,
        inner,
        runtime,
        int(run_id),
        int(step_id),
        x,
        timesteps,
        context,
        attention_mask,
        options,
        ref_latents,
    )


def install_ideogram4_wrapper(model: Any) -> None:
    import comfy.patcher_extension

    require_native_ideogram4(model)
    wrapper_type = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    if not model.get_wrappers(wrapper_type, "spectrum_ideogram4"):
        model.add_wrapper_with_key(wrapper_type, "spectrum_ideogram4", diffusion_model_wrapper)