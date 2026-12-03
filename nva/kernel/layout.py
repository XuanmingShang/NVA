"""Persistent compact layout cache."""
from collections import OrderedDict
from dataclasses import dataclass
import weakref

import torch
import triton as tr
import triton.language as tl

from ..geometry import exact_area_bias, coverage, query_bounds, query_coordinates

_cache = OrderedDict()
_cache_limit = 24*1024**3


@tr.jit
def _selectors(IX,SY,SX,SELECTOR,NQ:tl.constexpr,EXACT:tl.constexpr,
               NN:tl.constexpr,GRID:tl.constexpr,BLOCK:tl.constexpr,
               B:tl.constexpr):
    qb=tl.program_id(0);h=tl.program_id(1)
    at=tl.arange(0,B);index=(h*NQ+qb)*EXACT+at
    block=tl.load(IX+index,mask=at<EXACT,other=0)
    cy=(block//GRID)*BLOCK+(BLOCK-1)/2
    cx=(block%GRID)*BLOCK+(BLOCK-1)/2
    sy=tl.load(SY+qb)*BLOCK;sx=tl.load(SX+qb)*BLOCK
    ey=tl.load(SY+NQ+qb);ex=tl.load(SX+NQ+qb)
    ys=tl.where(cy<sy,-1,tl.where(cy>=ey,1,0))
    xs=tl.where(cx<sx,-1,tl.where(cx>=ex,1,0))
    cls=(ys+1)*3+xs+1
    tl.store(SELECTOR+index,tl.where(at<NN,9,cls),mask=at<EXACT)


@dataclass
class Layout:
    sy: torch.Tensor
    sx: torch.Tensor
    coordinates: torch.Tensor
    selectors: torch.Tensor
    exact_bias: float


def metadata(support):
    side=support['side'];alpha=support['alpha'];block=8
    nq=side*side//(block*block)
    heads=support['indices'].shape[0]
    sy,sx=query_bounds(support)
    exact=support['indices'].shape[-1]
    selectors=torch.empty_like(support['indices'],dtype=torch.int8)
    _selectors[(nq,heads)](support['indices'],sy,sx,selectors,nq,exact,
        support['near_blocks'],side//block,block,tr.next_power_of_2(exact),num_warps=4)
    coordinates=query_coordinates(support,sy,sx)
    return Layout(sy,sx,coordinates,selectors,exact_area_bias(alpha))


def _identity(tensor):
    root=tensor
    while root._base is not None:root=root._base
    version=None if tensor.is_inference() else tensor._version
    return (tensor.data_ptr(),tuple(tensor.shape),tuple(tensor.stride()),version),weakref.ref(root)


def _bytes(layout):
    return sum(x.numel()*x.element_size() for x in vars(layout).values() if isinstance(x,torch.Tensor))


def get(support):
    """Reuse only live, unchanged support tensors under the fixed geometry.

    The operator derives cover deterministically from support. Tensor versions
    invalidate in-place updates. Weak roots prevent pointer recycling from
    matching a dead capture; no Q/K/V or frozen native weights are retained.
    """
    from .compact_layout import build

    # The controller owns each frozen support for one generation.
    identities=[_identity(support[name]) for name in ['indices','start_y','start_x']]
    key=(str(support['indices'].device),tuple(x[0] for x in identities),support['side'],support['alpha'],
         support['near_width'],support['near_blocks'],support['route_blocks'])
    for old,(roots,layout) in list(_cache.items()):
        if any(ref() is None for ref in roots):del _cache[old]
    if key in _cache:
        roots,layout=_cache.pop(key)
        if all(left() is right[1]() for left,right in zip(roots,identities)):
            _cache[key]=(roots,layout)
            return layout
    layout=build(support,coverage(support))
    _cache[key]=([x[1] for x in identities],layout)
    while sum(_bytes(value[1]) for value in _cache.values())>_cache_limit and len(_cache)>1:
        _cache.popitem(last=False)
    return layout
