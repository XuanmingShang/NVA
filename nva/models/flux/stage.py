"""FLUX.1-dev model loading, first stage and native view capture."""
import torch

from ...cascade import native_noise, pack
from ...native_view import exact_mass
from .pipeline import FluxPipeline
from .transformer import FluxTransformer2DModel


def load(weights):
    transformer = FluxTransformer2DModel.from_pretrained(
        str(weights), subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe = FluxPipeline.from_pretrained(
        str(weights), transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda:0")


def _capture(pipe, packed, embeddings, pooled, text_ids):
    processors = tuple(pipe.transformer.attn_processors.values())
    records = {}

    def capture_at(layer):
        def capture(stage, q, k, v, rope):
            if stage == "post":
                mass = exact_mass(q, k)
                if layer < 4:
                    records[layer] = mass.bfloat16().cpu()
                else:
                    records[layer] = mass.to(torch.bfloat16).detach()
        return capture

    for layer, processor in enumerate(processors):
        processor.native_qkv_hook = capture_at(layer)
    ids = pipe._prepare_latent_image_ids(1, 64, 64, packed.device, packed.dtype)
    try:
        pipe.transformer(
            hidden_states=packed,
            encoder_hidden_states=embeddings,
            pooled_projections=pooled,
            timestep=torch.tensor([.89], device=packed.device, dtype=packed.dtype),
            guidance=torch.tensor([4.5], device=packed.device, dtype=packed.dtype),
            img_ids=ids,
            txt_ids=text_ids,
            return_dict=False,
        )
    finally:
        for processor in processors:
            processor.native_qkv_hook = None
    assert set(records) == set(range(len(processors)))
    return records


def first_stage(pipe, prompt, seed):
    device = pipe._execution_device
    embeddings, pooled, text_ids = pipe.encode_prompt(prompt, device=device, max_sequence_length=512)
    noise = native_noise(seed)
    packed = pipe(
        prompt_embeds=embeddings, pooled_prompt_embeds=pooled, height=1024, width=1024,
        guidance_scale=4.5, num_inference_steps=28, latents=pack(pipe, noise).to(device),
        output_type="latent",
    ).images
    assert torch.isfinite(packed).all()
    native = pipe._unpack_latents(packed, 1024, 1024, pipe.vae_scale_factor)
    route_noise = native_noise(seed + 3000000).to(device)
    sigma = .89
    noisy = pack(pipe, (1-sigma)*native+sigma*route_noise)
    records = _capture(pipe, noisy, embeddings, pooled, text_ids)
    return {
        "native": native.cpu(), "initial_noise": noise, "embeddings": embeddings.cpu(),
        "pooled": pooled.cpu(), "text_ids": text_ids.cpu(),
    }, records
