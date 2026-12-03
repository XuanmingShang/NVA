"""Pack the rotated keys and values and pool the uncovered native cells."""
import torch
import triton as tr
import triton.language as tl

from ..positions import frequencies

_coefficients = {}


@tr.jit
def _text(K, V, TC, TS, KN, KL, VP, T: tl.constexpr, N: tl.constexpr,
          H: tl.constexpr, KTS: tl.constexpr, KHS: tl.constexpr, VTS: tl.constexpr, VHS: tl.constexpr):
    at = tl.program_id(0)*256 + tl.arange(0, 256)
    d = at % 128
    row = at // 128 % N
    h = at // (N*128)
    valid = at < H*N*128
    source = row.to(tl.uint32)*KTS + h.to(tl.uint32)*KHS
    k = tl.load(K + source + d.to(tl.uint32), mask=valid, other=0.).to(tl.float32)
    pair = tl.load(K + source + (d^1).to(tl.uint32), mask=valid, other=0.).to(tl.float32)
    v = tl.load(V + row.to(tl.uint32)*VTS + h.to(tl.uint32)*VHS + d.to(tl.uint32), mask=valid, other=0.)
    cosine = tl.load(TC + row*128 + d, mask=valid, other=1.)
    sine = tl.load(TS + row*128 + d, mask=valid, other=0.)
    rotated = k*cosine + tl.where(d%2 == 0, -pair, pair)*sine
    out = (h.to(tl.uint32)*T + row.to(tl.uint32))*128 + d.to(tl.uint32)
    tl.store(KN + out, rotated, mask=valid)
    tl.store(KL + out, rotated, mask=valid)
    tl.store(VP + out, v, mask=valid)


@tr.jit
def _quarters(K, V, PCOS, PSIN, KN, KL, VP, BCOS, BSIN, KF, VF,
              H: tl.constexpr, T: tl.constexpr, N: tl.constexpr,
              KTS: tl.constexpr, KHS: tl.constexpr, VTS: tl.constexpr, VHS: tl.constexpr):
    cell = tl.program_id(0) // H
    h = tl.program_id(0) % H
    d = tl.arange(0, 128)
    local = tl.arange(0, 16)
    y = cell//64*4 + local//4
    x = cell%64*4 + local%4
    token = N + y*256 + x
    k = tl.load(K + token[:, None].to(tl.uint32)*KTS + h.to(tl.uint32)*KHS + d[None, :].to(tl.uint32)).to(tl.float32)
    v = tl.load(V + token[:, None].to(tl.uint32)*VTS + h.to(tl.uint32)*VHS + d[None, :].to(tl.uint32)).to(tl.float32)
    mean_k = tl.sum(k, 0)/16
    mean_v = tl.sum(v, 0)/16

    packed = N + ((y//8)*32 + x//8)*64 + (y%8)*8 + x%8
    address = (h.to(tl.uint32)*T + packed[:, None].to(tl.uint32))*128 + d[None, :].to(tl.uint32)
    tl.store(VP + address, v)
    pair = tl.gather(k, tl.broadcast_to((tl.arange(0, 128)^1)[None, :], (16, 128)), 1)
    turned = tl.where(d[None, :]%2 == 0, -pair, pair)
    coordinate = tl.where(d[None, :] < 72, y[:, None], x[:, None])
    index = coordinate*128 + d[None, :]
    low_cos = tl.load(PCOS + index)
    low_sin = tl.load(PSIN + index)
    high_cos = tl.load(PCOS + 256*128 + index)
    high_sin = tl.load(PSIN + 256*128 + index)
    tl.store(KL + address, k*low_cos + turned*low_sin)
    tl.store(KN + address, k*high_cos + turned*high_sin)

    # Round pooled keys and values to the source dtype before the key rotation.
    mk = mean_k.to(K.dtype.element_ty)
    mv = mean_v.to(V.dtype.element_ty)
    pair_mean = tl.gather(mk, tl.arange(0, 128)^1, 0)
    turned_mean = tl.where(d%2 == 0, -pair_mean, pair_mean).to(tl.float32)
    coordinate = tl.where(d < 72, cell//64, cell%64)
    index = coordinate*128 + d
    cosine = tl.load(BCOS + index)
    sine = tl.load(BSIN + index)
    destination = (h*4096 + cell)*128 + d
    tl.store(KF + destination, mk.to(tl.float32)*cosine + turned_mean*sine)
    tl.store(VF + destination, mv)


def prepare(k, v, n, cosine, sine, tc, ts, kn, kl, vp):
    _, total, heads, d = k.shape
    assert n == 512 and total == n + 256**2 and d == 128 and v.shape == k.shape
    for value in (k, v):
        assert value.stride(-1) == 1 and (total-1)*value.stride(1) + (heads-1)*value.stride(2) + 127 < 2**32
    assert heads*total*128 < 2**32

    device = k.device
    if device not in _coefficients:
        freq = frequencies(device)
        coordinate = torch.arange(64, device=device, dtype=torch.float32)
        angle = coordinate.double()[:, None]*freq.double()[None, :]
        angle[..., :16] = 0.
        _coefficients[device] = (angle.cos().float().contiguous(), angle.sin().float().contiguous())
    bc, bs = _coefficients[device]
    kf = torch.empty((1, 1, heads, 4096, 128), device=device, dtype=k.dtype)
    vf = torch.empty_like(kf)
    _quarters[(4096*heads,)](
        k, v, cosine, sine, kn, kl, vp, bc, bs, kf, vf,
        heads, total, n, k.stride(1), k.stride(2), v.stride(1), v.stride(2),
        num_warps=4, enable_fp_fusion=False,
    )
    _text[(tr.cdiv(heads*n*128, 256),)](
        k, v, tc, ts, kn, kl, vp, total, n, heads,
        k.stride(1), k.stride(2), v.stride(1), v.stride(2),
        num_warps=4, enable_fp_fusion=False,
    )
    return kf, vf
