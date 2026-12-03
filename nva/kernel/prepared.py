"""Prepare Q/K/V and dispatch the frozen 4096-specific operator."""
import torch

from ..positions import frequencies
from . import gluon_core, pooling

_coefficients = {}


def operator(q, k, v, n, support, text_cos, text_sin):
    batch, total, heads, dim = q.shape
    assert batch == 1 and dim == 128 and n == 512 and total == n + 256**2
    assert heads*total*128 < 2**31
    for value in (q, k, v):
        assert value.stride(-1) == 1 and (total-1)*value.stride(1) + (heads-1)*value.stride(2) + 127 < 2**32

    if q.device not in _coefficients:
        freq = frequencies(q.device)
        # Keep the exact FP32 positions before the FP64 phase multiplication.
        coordinate = torch.arange(256, device=q.device, dtype=torch.float32) - 1.5
        coordinates = torch.stack([coordinate/4, coordinate])
        angle = coordinates.double()[..., None]*freq.double()[None, None, :]
        angle[..., :16] = 0.
        _coefficients[q.device] = (angle.cos().float().contiguous(), angle.sin().float().contiguous())
    cosine, sine = _coefficients[q.device]
    kn, kl, vp = [torch.empty((1, heads, total, 128), device=q.device, dtype=q.dtype) for _ in range(3)]
    tc, ts = text_cos[:n].float().contiguous(), text_sin[:n].float().contiguous()
    kf, vf = pooling.prepare(k, v, n, cosine, sine, tc, ts, kn, kl, vp)
    result = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    return gluon_core.attention(kn, kl, vp, kf, vf, tc, ts, support, q, result)
