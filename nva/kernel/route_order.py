"""Stable class grouping of frozen routed blocks for a generic layout reader."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _group(IX,SELECTOR,OUT,RANGES,NQ:tl.constexpr,EXACT:tl.constexpr,
           NN:tl.constexpr,NR:tl.constexpr,B:tl.constexpr):
    qb=tl.program_id(0);h=tl.program_id(1);at=tl.arange(0,B)
    cls=tl.load(SELECTOR+(h*NQ+qb)*EXACT+NN+at,mask=at<NR,other=0).to(tl.int32)
    encoded=tl.where(at<NR,cls*B+at,2147483647)
    ordered=tl.sort(encoded,descending=False)%B
    index=tl.load(IX+(h*NQ+qb)*EXACT+NN+ordered,mask=at<NR,other=0)
    tl.store(OUT+(h*NQ+qb)*NR+at,index,mask=at<NR)
    for group in tl.static_range(10):
        count=tl.sum(((at<NR)&(cls<group)).to(tl.int32),0)
        tl.store(RANGES+(h*NQ+qb)*10+group,count)


def extra_layout(layout,support):
    if not hasattr(layout,'route_order'):
        indices=support['indices'];h,nq,exact=indices.shape;nr=support['route_blocks']
        assert exact==support['near_blocks']+nr
        layout.route_order=torch.empty((h,nq,nr),device=indices.device,dtype=torch.int32)
        layout.route_ranges=torch.empty((h,nq,10),device=indices.device,dtype=torch.int32)
        _group[(nq,h)](indices,layout.selectors,layout.route_order,layout.route_ranges,nq,exact,support['near_blocks'],nr,tr.next_power_of_2(nr),num_warps=4)
    return layout.route_order,layout.route_ranges
