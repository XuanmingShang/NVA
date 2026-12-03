# Native View Attention

Native View Attention (NVA) is training-free attention for diffusion transformers
that generate images beyond their training resolution, counting each image area
once with linear cost. This repository generates 4096 × 4096 images with FLUX.1-dev.

[![Project page](https://img.shields.io/badge/Project-Page-blue)](https://nvattention.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.41443-b31b1b.svg)](https://arxiv.org/abs/2611.41443)

## Kernel

NVA runs as one fused block-sparse attention kernel written in Triton Gluon
(`nva/kernel/`). Triton compiles it on the first call, so no CUDA build is
needed. At 4096 × 4096 on FLUX.1-dev, one attention layer is 6.2× faster than
dense FlashAttention-2, and the full generation is 2.5× faster than the same
cascade with dense attention.

## Hardware

One NVIDIA A100 (80 GB) or H100 GPU.

## Install

Requires Linux, Python 3.11 and a CUDA 12.6-compatible driver.

```bash
python3.11 -m venv .venv/flux-dev
source .venv/flux-dev/bin/activate
python -m pip install -r requirements/flux-dev.txt
python -m pip install --no-deps triton==3.8.0
python -m pip install --no-deps .
```

## Download weights

Accept the FLUX.1-dev terms on Hugging Face and run `hf auth login`.

```bash
hf download black-forest-labs/FLUX.1-dev --local-dir weights/flux-dev
```

## Generate an image

```bash
CUDA_VISIBLE_DEVICES=0 python -m nva \
  --model flux-dev --weights weights/flux-dev \
  --prompt "A slate-roofed library in the rain" --output image.png --seed 0
```

```python
from nva import generate

image = generate(
    "A slate-roofed library in the rain",
    model="flux-dev",
    weights="weights/flux-dev",
    seed=0,
)
image.save("image.png")
```

## License

Code: [Apache-2.0](LICENSE). FLUX.1-dev weights: [FLUX.1-dev Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md).

## Acknowledgments

The code builds on [Hugging Face Diffusers](https://github.com/huggingface/diffusers).

## Citation

```bibtex
@article{shang2026nva,
  title={Native View Attention: Training-Free Ultra-High-Resolution Image Generation in Linear Time},
  author={Shang, Xuanming and Zhang, Weijia and Liu, Yuehao and Ren, Xiangxuan and Ma, Chao},
  journal={arXiv preprint arXiv:2611.41443},
  year={2026}
}
```
