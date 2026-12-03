"""Coverage bitmaps and per-class pooled-cell counts."""
import torch
import triton as tr
import triton.language as tl

from . import layout as base


@tr.jit
def _direct_compress(COVER, SY, SX, BITS, COUNTS, NQ: tl.constexpr):
    qb = tl.program_id(0)
    h = tl.program_id(1)
    c = tl.arange(0, 4096)
    row = h*(NQ+1) + qb
    covered = tl.load(COVER + (h*NQ+qb)*4096 + c, mask=qb < NQ, other=0)
    word = tl.sum((covered.to(tl.uint32) << (c%32)).reshape(128,32), 1)
    tl.store(BITS + row*128 + tl.arange(0, 128), word)

    sy = tl.load(SY + qb, mask=qb < NQ, other=0)*8
    sx = tl.load(SX + qb, mask=qb < NQ, other=0)*8
    ey = tl.load(SY + NQ + qb, mask=qb < NQ, other=0)
    ex = tl.load(SX + NQ + qb, mask=qb < NQ, other=0)
    cy = c//64*4 + 1.5
    cx = c%64*4 + 1.5
    ys = tl.where(cy < sy, -1, tl.where(cy >= ey, 1, 0))
    xs = tl.where(cx < sx, -1, tl.where(cx >= ex, 1, 0))
    cls = tl.where(qb < NQ, (ys+1)*3 + xs+1, 4)
    for group in tl.static_range(9):
        tl.store(COUNTS + row*9 + group, tl.sum(((covered == 0) & (cls == group)).to(tl.int32), 0))


def build(support, cover):
    layout = base.metadata(support)
    heads, nq = support["indices"].shape[:2]
    device = cover.device
    layout.base_bits = torch.empty((heads, nq+1, 128), device=device, dtype=torch.int32)
    layout.base_counts = torch.empty((heads, nq+1, 9), device=device, dtype=torch.int16)
    _direct_compress[(nq+1, heads)](cover, layout.sy, layout.sx, layout.base_bits, layout.base_counts, nq, num_warps=8)

    def bounds(axis):
        return (
            torch.ceil((axis[:nq]*8 - 1.5)/4).clamp(0, 64),
            torch.ceil((axis[nq:] - 1.5)/4).clamp(0, 64),
        )

    yl, yh = bounds(layout.sy)
    xl, xh = bounds(layout.sx)
    rectangles = torch.stack([yl, yh, xl, xh], -1)
    layout.bounds = torch.cat([rectangles, torch.tensor([[0, 64, 0, 64]], device=device)], 0).short().contiguous()
    return layout
