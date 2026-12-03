"""First-to-second-stage latent handoff."""
import torch

from .attention import Controller
from .schedule import schedule


def native_noise(seed):
    return torch.randn((1,16,128,128),generator=torch.Generator('cpu').manual_seed(seed),dtype=torch.bfloat16)

def correlated_noise(low, seed):
    """Replace each iid block's orthonormal DC coefficient with the native noise.

    A zero-mean Gaussian residual has covariance I-11'/f²; low/f restores
    11'/f². The sum is white N(0,I), while its normalized DC equals low.
    """
    factor=4
    batch,channels,height,width=low.shape
    generator=torch.Generator('cpu').manual_seed(seed)
    values=torch.randn((batch,channels,height,factor,width,factor),generator=generator,dtype=torch.float32)
    residual=values-values.mean((3,5),keepdim=True)
    noise=residual+low.float()[:,:,:,None,:,None]/factor
    return noise.reshape(batch,channels,height*factor,width*factor).to(low.dtype)

def upscale(latent, size):
    import torch.nn.functional as F
    return F.interpolate(latent.float(),size=(size,size),mode='bicubic',align_corners=False).to(latent.dtype)

def pack(pipe, latent):
    return pipe._pack_latents(latent,latent.shape[0],latent.shape[1],latent.shape[2],latent.shape[3])

def second_stage(pipe, data, records, seed):
    device = pipe._execution_device
    target, raw = schedule()
    noise = correlated_noise(data["initial_noise"], seed+1000000)
    base = upscale(data["native"], noise.shape[-1])
    sigma = float(target[0])
    initial = pack(pipe, (1-sigma)*base.cpu()+sigma*noise).to(device)

    try:
        with Controller(pipe, records):
            packed = pipe(
                prompt_embeds=data["embeddings"].to(device),
                pooled_prompt_embeds=data["pooled"].to(device),
                guidance_scale=4.5, height=4096, width=4096, num_inference_steps=len(raw),
                sigmas=raw, latents=initial, output_type="latent",
            ).images
            assert torch.isfinite(packed).all(), "Nonfinite NVA latent"
            actual = pipe.scheduler.sigmas[:-1].double().cpu()
            assert torch.allclose(actual, torch.tensor(target), atol=1e-6, rtol=0), (actual, target)
            latent = pipe._unpack_latents(packed, 4096, 4096, pipe.vae_scale_factor)
            latent = latent/pipe.vae.config.scaling_factor+pipe.vae.config.shift_factor
            value = pipe.vae.decode(latent, return_dict=False)[0]
            assert torch.isfinite(value).all(), "Nonfinite VAE output"
            return pipe.image_processor.postprocess(value, output_type="pil")[0]
    finally:
        torch.cuda.empty_cache()
