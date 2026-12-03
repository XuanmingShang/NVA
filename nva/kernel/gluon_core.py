"""Compact Gluon attention with fused near-field normalization."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.extra import libdevice as gl_device
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.ampere import mma_v2

from . import layout
from .query_geometry import bank
from .route_order import extra_layout

_MASK_SHARED = gl.constexpr(gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]))
_Q_SHARED = gl.constexpr(gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0]))
_K_SHARED = gl.constexpr(gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0]))
_V_SHARED = gl.constexpr(gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0]))


@gluon.jit
def _raw_rotate_into(memory, FIRST: gl.constexpr, Q, TC, TS, COS, SIN, h, row, ys, xs, qb,
                     NQ: gl.constexpr, QTS: gl.constexpr, QHS: gl.constexpr,
                     HIGH: gl.constexpr, IMAGE: gl.constexpr):
    LOAD: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    rows = gl.convert_layout(row, gl.SliceLayout(1, LOAD))
    local = (rows-512) % 64
    if IMAGE:
        i = rows-512
        y = i//64//32*8 + local//8
        x = i//64%32*8 + local%8
        raster = 512 + y*256 + x
        valid = gl.full(rows.shape, True, gl.int1, rows.type.layout)
    else:
        raster = rows
        valid = rows < 512

    for part in gl.static_range(FIRST, 4):
        feature = part*32 + gl.arange(0, 32, layout=gl.SliceLayout(0, LOAD))
        if IMAGE:
            axis = gl.where(feature < 72, 0, 1)
            direction = gl.where(feature < 72, ys, xs)
            plane = gl.full((32,), 3, gl.int32, feature.type.layout) if HIGH else gl.where(direction < 0, 1, gl.where(direction > 0, 2, 0))
            position = gl.where(axis[None, :] == 0, local[:, None]//8, local[:, None]%8)
            frequency = (feature - gl.where(feature < 72, 16, 72))//2
            index = (((plane[None, :]*NQ + qb)*2 + axis[None, :])*8 + position)*32 + frequency[None, :]
            cosine = gl.load(COS + index, mask=feature[None, :] >= 16, other=1.).to(gl.float32)
            sine = gl.load(SIN + index, mask=feature[None, :] >= 16, other=0.).to(gl.float32)
        else:
            cosine = gl.load(TC + rows[:, None]*128 + feature[None, :], mask=valid[:, None], other=1.)
            sine = gl.load(TS + rows[:, None]*128 + feature[None, :], mask=valid[:, None], other=0.)
        source = raster[:, None].to(gl.uint32)*QTS + h.to(gl.uint32)*QHS + feature[None, :].to(gl.uint32)
        value = gl.load(Q + source, mask=valid[:, None], other=0.)
        pair_index = gl.arange(0, 32, layout=gl.SliceLayout(0, LOAD))^1
        indices = gl.full((64, 32), 0, gl.int32, LOAD) + pair_index[None, :]
        pair = gl.gather(value, indices, 1)
        turned = gl.where(feature[None, :]%2 == 0, -pair, pair).to(gl.float32)
        rotated = (value.to(gl.float32)*cosine + turned*sine).to(value.dtype)
        memory.slice(part*32, 32, dim=1).store(rotated)
    gl.barrier()


@gluon.jit
def _online(q, k, V, value_stage, valid, bias, maximum, normalizer, accum,
            MMA: gl.constexpr, VWAIT: gl.constexpr):
    query = q.load(gl.DotOperandLayout(0, MMA, 2))
    scores = mma_v2(query, k, gl.full((q.shape[0], k.shape[1]), 0., gl.float32, MMA))
    scale: gl.constexpr = 0.08838834764831845*1.4426950408889634
    shift = bias*1.4426950408889634
    scores = gl.where(valid[None, :], scores, -float("inf"))
    updated_max = gl.maximum(maximum, gl.max(scores, 1)*scale + shift)
    factor = gl.exp2(maximum - updated_max)
    factor = gl.where(updated_max == -float("inf"), 1., factor)
    probability = gl.exp2(scores*scale + (shift-updated_max)[:, None])
    normalizer = normalizer*factor + gl.sum(probability, 1)
    accum = accum*factor[:, None]
    if VWAIT >= 0:
        cp.wait_group(VWAIT)
        gl.barrier()
    values = value_stage.load(gl.DotOperandLayout(1, MMA, 2))
    weights = gl.convert_layout(probability.to(V.dtype.element_ty), gl.DotOperandLayout(0, MMA, 2))
    return updated_max, normalizer, mma_v2(weights, values, accum)


@gluon.jit
def _native_window_logsum(q, KF, IX, h, qb, EB: gl.constexpr, NQ: gl.constexpr,
                         EXACT: gl.constexpr, MMA: gl.constexpr, LOAD: gl.constexpr):
    # The first near block anchors the full 6 × 6 window of native cells.
    # This normalizer includes cells whose keys are covered by exact blocks.
    RN: gl.constexpr = gl.SliceLayout(0, MMA)
    at = gl.arange(0, 64, layout=RN)
    first = gl.load(IX + (h*NQ+qb)*EXACT)
    sy = first//32*2
    sx = first%32*2
    cells = (sy + at//6)*64 + sx + at%6
    index = gl.convert_layout(h*4096 + cells, gl.SliceLayout(1, LOAD))
    mask = gl.convert_layout(at < 36, gl.SliceLayout(1, LOAD))
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, LOAD))
    shared = gl.allocate_shared_memory(KF.dtype.element_ty, [64, 128], _K_SHARED)
    cp.async_load(shared, KF + index[:, None]*128 + d[None, :], mask=mask[:, None])
    cp.commit_group()
    cp.wait_group(0)
    gl.barrier()
    key = shared.permute((1, 0)).load(gl.DotOperandLayout(1, MMA, 2))
    query = q.load(gl.DotOperandLayout(0, MMA, 2))
    scores = mma_v2(query, key, gl.full((q.shape[0], 64), 0., gl.float32, MMA))
    scores = scores*0.08838834764831845 + (EB+2.772588722239781)
    scores = gl.where((at < 36)[None, :], scores, -float("inf"))
    maximum = gl.max(scores, 1)
    return maximum + gl_device.log(gl.sum(gl_device.exp(scores-maximum[:, None]), 1))


@gluon.jit
def _base_keys2(BITS,layout_row,offset,rectangle,h,ystart,xstart,width,inv,
                BK:gl.constexpr,L:gl.constexpr):
    at=offset+gl.arange(0,BK,layout=L);inside=at<rectangle
    row=gl.fma(at.to(gl.float32),inv,inv*0.5).to(gl.int32)
    column=at-row*width
    cell=(ystart+row)*64+xstart+column
    ucell=cell.to(gl.uint32)
    word=gl.load(BITS+layout_row*(4096//32)+(ucell>>5),mask=inside,other=0).to(gl.uint32)
    valid=inside & (((word>>(ucell&31))&1)==0)
    return h*4096+cell,valid


@gluon.jit
def _far_codes(BITS,layout_row,offset,rectangle,h,ystart,xstart,width,inv,
               KC:gl.constexpr):
    rows,valid=_base_keys2(BITS,layout_row,offset,rectangle,h,ystart,xstart,width,inv,64,KC)
    return gl.where(valid,rows,-1)


@gluon.jit
def _far_cell(offset,rectangle,ystart,xstart,width,inv,KC:gl.constexpr):
    at=offset+gl.arange(0,64,layout=KC);inside=at<rectangle
    row=gl.fma(at.to(gl.float32),inv,inv*0.5).to(gl.int32)
    column=at-row*width
    return inside,(ystart+row)*64+xstart+column


@gluon.jit
def _far_word(BITS,layout_row,offset,rectangle,ystart,xstart,width,inv,KC:gl.constexpr):
    inside,cell=_far_cell(offset,rectangle,ystart,xstart,width,inv,KC)
    return gl.load(BITS+layout_row*(4096//32)+(cell.to(gl.uint32)>>5),mask=inside,other=0).to(gl.uint32)


@gluon.jit
def _far_finish(word,offset,rectangle,h,ystart,xstart,width,inv,KC:gl.constexpr):
    inside,cell=_far_cell(offset,rectangle,ystart,xstart,width,inv,KC)
    valid=inside & (((word>>(cell.to(gl.uint32)&31))&1)==0)
    return gl.where(valid,h*4096+cell,-1)


@gluon.jit
def _far_bulk_codes(q,K,V,BITS,layout_row,ntiles,rectangle,h,ystart,xstart,width,inv,m,l,acc,
                    MMA:gl.constexpr,LOAD:gl.constexpr):
    # Row codes of tile t live in ring slot t%3. Slot (t+2)%3 is rewritten in
    # iteration t after its top barrier: its last readers (tile t-1 mask, tile t-1 copy issue in
    # iteration t-2) ran before that barrier. Codes written in iteration t are read after the
    # barrier of iteration t+1.
    LK:gl.constexpr=gl.SliceLayout(1,LOAD)
    KC:gl.constexpr=gl.BlockedLayout([1],[32],[4],[0])
    d=gl.arange(0,128,layout=gl.SliceLayout(0,LOAD))
    kbuf=gl.allocate_shared_memory(K.dtype.element_ty,[2,64,128],_K_SHARED)
    vbuf=gl.allocate_shared_memory(V.dtype.element_ty,[2,64,128],_V_SHARED)
    rbuf=gl.allocate_shared_memory(gl.int32,[3,64],_MASK_SHARED)
    rbuf.index(0).store(_far_codes(BITS,layout_row,0,rectangle,h,ystart,xstart,width,inv,KC))
    rbuf.index(1).store(_far_codes(BITS,layout_row,64,rectangle,h,ystart,xstart,width,inv,KC))
    word=_far_word(BITS,layout_row,2*64,rectangle,ystart,xstart,width,inv,KC)
    gl.barrier()
    codes=rbuf.index(0).load(LK);valid=codes>=0;rows=gl.maximum(codes,0)
    cp.async_load(kbuf.index(0),K+rows[:,None]*128+d[None,:],mask=valid[:,None])
    cp.async_load(vbuf.index(0),V+rows[:,None]*128+d[None,:],mask=valid[:,None])
    cp.commit_group()
    for t in range(ntiles):
        stage=t%2
        cp.wait_group(0)
        gl.barrier()
        if t+1<ntiles:
            codes=rbuf.index((t+1)%3).load(LK);valid=codes>=0;rows=gl.maximum(codes,0)
            cp.async_load(kbuf.index(1-stage),K+rows[:,None]*128+d[None,:],mask=valid[:,None])
        if t+1<ntiles:
            cp.async_load(vbuf.index(1-stage),V+rows[:,None]*128+d[None,:],mask=valid[:,None])
        cp.commit_group()
        if t+2<ntiles:
            rbuf.index((t+2)%3).store(_far_finish(word,(t+2)*64,rectangle,h,ystart,xstart,width,inv,KC))
        word=_far_word(BITS,layout_row,(t+3)*64,rectangle,ystart,xstart,width,inv,KC)
        valid_rn=rbuf.index(t%3).load(gl.SliceLayout(0,MMA))>=0
        k=kbuf.index(stage).permute((1,0)).load(gl.DotOperandLayout(1,MMA,2))
        m,l,acc=_online(q,k,V,vbuf.index(stage),valid_rn,0.,m,l,acc,MMA,-1)
    cp.wait_group(0)
    return m,l,acc


@gluon.jit
def _exact_double(q,K,V,IDX,index_base,begin,end,h,bias,m,l,acc,T:gl.constexpr,
                  MMA:gl.constexpr,LOAD:gl.constexpr):
    # Exact 64-key blocks IDX[index_base+begin:end], with double buffering.
    LK:gl.constexpr=gl.SliceLayout(1,LOAD)
    cl=gl.arange(0,64,layout=LK);d=gl.arange(0,128,layout=gl.SliceLayout(0,LOAD))
    valid=gl.full((64,),True,gl.int1,gl.SliceLayout(0,MMA))
    kbuf=gl.allocate_shared_memory(K.dtype.element_ty,[2,64,128],_K_SHARED)
    vbuf=gl.allocate_shared_memory(V.dtype.element_ty,[2,64,128],_V_SHARED)
    block=gl.load(IDX+index_base+begin)
    rows=h*T+512+block*64+cl
    cp.async_load(kbuf.index(0),K+rows[:,None]*128+d[None,:])
    cp.async_load(vbuf.index(0),V+rows[:,None]*128+d[None,:])
    cp.commit_group()
    following=gl.load(IDX+index_base+gl.minimum(begin+1,end-1))
    for t in range(begin,end):
        stage=(t-begin)%2
        cp.wait_group(0)
        gl.barrier()
        rows=h*T+512+following*64+cl
        if t+1<end:cp.async_load(kbuf.index(1-stage),K+rows[:,None]*128+d[None,:])
        if t+1<end:cp.async_load(vbuf.index(1-stage),V+rows[:,None]*128+d[None,:])
        cp.commit_group()
        following=gl.load(IDX+index_base+gl.minimum(t+2,end-1))
        k=kbuf.index(stage).permute((1,0)).load(gl.DotOperandLayout(1,MMA,2))
        m,l,acc=_online(q,k,V,vbuf.index(stage),valid,bias,m,l,acc,MMA,-1)
    cp.wait_group(0)
    return m,l,acc


@gluon.jit
def _read_kv_rows_mask(K,V,index,mask,MMA:gl.constexpr,LOAD:gl.constexpr):
    # As _read_kv_rows; also returns the mask in the MMA column layout. The mask is
    # written before the K-copy barrier and read after it; the next write follows the
    # V barrier of this tile, so no extra barrier is needed.
    d=gl.arange(0,128,layout=gl.SliceLayout(0,LOAD))
    kmem=gl.allocate_shared_memory(K.dtype.element_ty,[index.shape[0],128],_K_SHARED)
    vmem=gl.allocate_shared_memory(V.dtype.element_ty,[index.shape[0],128],_V_SHARED)
    mmem=gl.allocate_shared_memory(gl.int8,[index.shape[0]],_MASK_SHARED)
    mmem.store(mask.to(gl.int8))
    cp.async_load(kmem,K+index[:,None]*128+d[None,:],mask=mask[:,None])
    cp.commit_group()
    cp.async_load(vmem,V+index[:,None]*128+d[None,:],mask=mask[:,None])
    cp.commit_group();cp.wait_group(1);gl.barrier()
    valid=mmem.load(gl.SliceLayout(0,MMA))!=0
    return kmem.permute((1,0)).load(gl.DotOperandLayout(1,MMA,2)),vmem,valid


@gluon.jit
def _read_kv_rows(K,V,index,mask,MMA:gl.constexpr,LOAD:gl.constexpr):
    # index/mask already in SliceLayout(1,LOAD): the copy addresses need no conversion.
    d=gl.arange(0,128,layout=gl.SliceLayout(0,LOAD))
    kmem=gl.allocate_shared_memory(K.dtype.element_ty,[index.shape[0],128],_K_SHARED)
    vmem=gl.allocate_shared_memory(V.dtype.element_ty,[index.shape[0],128],_V_SHARED)
    cp.async_load(kmem,K+index[:,None]*128+d[None,:],mask=mask[:,None])
    cp.commit_group()
    cp.async_load(vmem,V+index[:,None]*128+d[None,:],mask=mask[:,None])
    cp.commit_group();cp.wait_group(1);gl.barrier()
    return kmem.permute((1,0)).load(gl.DotOperandLayout(1,MMA,2)),vmem


@gluon.jit
def _compact_core(Q, KN, KL, V, KF, VF, IX, OUT, ROUTE, ROUTE_RANGES, TC, TS, QCOS, QSIN,
                  BITS, COUNTS, BOUNDS, T: gl.constexpr, NQ: gl.constexpr, EXACT: gl.constexpr,
                  NR: gl.constexpr, EB: gl.constexpr, QTS: gl.constexpr, QHS: gl.constexpr,
                  OTS: gl.constexpr, OHS: gl.constexpr, IMAGE: gl.constexpr):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
    LOAD: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
    RM: gl.constexpr = gl.SliceLayout(1, MMA)
    RN: gl.constexpr = gl.SliceLayout(0, MMA)
    LK: gl.constexpr = gl.SliceLayout(1, LOAD)
    tile = gl.program_id(0)
    h = gl.program_id(1)
    if IMAGE:
        tile += 8
    row = tile*64 + gl.arange(0, 64, layout=RM)
    qb = tile - 8
    d = gl.arange(0, 128, layout=RN)
    cl = gl.arange(0, 64, layout=LK)
    maximum = gl.full((64,), -float("inf"), gl.float32, RM)
    normalizer = gl.full((64,), 0., gl.float32, RM)
    accum = gl.full((64, 128), 0., gl.float32, MMA)
    if IMAGE:
        high_query = gl.allocate_shared_memory(Q.dtype.element_ty, [64, 128], _Q_SHARED)
        _raw_rotate_into(high_query, 0, Q, TC, TS, QCOS, QSIN, h, row, 0, 0, qb, NQ, QTS, QHS, True, True)
        maximum, normalizer, accum = _exact_double(
            high_query, KN, V, IX, (h*NQ+qb)*EXACT, 0, 9, h, EB,
            maximum, normalizer, accum, T, MMA, LOAD,
        )

    near_logsum = gl.where(normalizer > 0, (maximum + gl.log2(gl.maximum(normalizer, 1.e-30)))*0.6931471805599453, -float("inf"))
    accum = gl.where(normalizer[:, None] > 0, accum/gl.maximum(normalizer[:, None], 1.e-30), 0.)
    normalizer = gl.where(normalizer > 0, 1., 0.)
    low_query = gl.allocate_shared_memory(Q.dtype.element_ty, [64, 128], _Q_SHARED)
    _raw_rotate_into(low_query, 0, Q, TC, TS, QCOS, QSIN, h, row, 0, 0, qb, NQ, QTS, QHS, False, IMAGE)
    if IMAGE:
        native_logsum = _native_window_logsum(low_query, KF, IX, h, qb, EB, NQ, EXACT, MMA, LOAD)
        # Keep the original subtraction and addition order.
        near_logsum = near_logsum + (native_logsum-near_logsum)
    maximum = near_logsum*1.4426950408889634
    for block in range(8):
        key_row = block*64 + cl
        k, vstage = _read_kv_rows(KL, V, h*T+key_row, key_row < 512, MMA, LOAD)
        valid = gl.full((64,), True, gl.int1, RN)
        maximum, normalizer, accum = _online(low_query, k, V, vstage, valid, 0., maximum, normalizer, accum, MMA, 0)

    bound_row = qb if IMAGE else NQ
    layout_row = h*(NQ+1) + bound_row
    yl = gl.load(BOUNDS + bound_row*4).to(gl.int32)
    yh = gl.load(BOUNDS + bound_row*4+1).to(gl.int32)
    xl = gl.load(BOUNDS + bound_row*4+2).to(gl.int32)
    xh = gl.load(BOUNDS + bound_row*4+3).to(gl.int32)
    class_query = gl.allocate_shared_memory(Q.dtype.element_ty, [64, 128], _Q_SHARED)
    last_ys = -2
    for cls in range(9):
        rb = 0
        re = 0
        if IMAGE:
            rb = gl.load(ROUTE_RANGES + (h*NQ+qb)*10+cls)
            re = gl.load(ROUTE_RANGES + (h*NQ+qb)*10+cls+1)
        count = gl.load(COUNTS + layout_row*9+cls).to(gl.int32)
        if (rb < re) | (count > 0):
            if cls//3-1 != last_ys:
                _raw_rotate_into(class_query, 0, Q, TC, TS, QCOS, QSIN, h, row,
                                 cls//3-1, cls%3-1, qb, NQ, QTS, QHS, False, IMAGE)
            else:
                _raw_rotate_into(class_query, 2, Q, TC, TS, QCOS, QSIN, h, row,
                                 cls//3-1, cls%3-1, qb, NQ, QTS, QHS, False, IMAGE)
            last_ys = cls//3-1
            if IMAGE:
                if rb < re:
                    maximum, normalizer, accum = _exact_double(
                        class_query, KL, V, ROUTE, (h*NQ+qb)*NR, rb, re, h, EB,
                        maximum, normalizer, accum, T, MMA, LOAD,
                    )
            if count > 0:
                yi = cls//3
                xi = cls%3
                ystart = gl.where(yi == 0, 0, gl.where(yi == 1, yl, yh))
                ystop = gl.where(yi == 0, yl, gl.where(yi == 1, yh, 64))
                xstart = gl.where(xi == 0, 0, gl.where(xi == 1, xl, xh))
                xstop = gl.where(xi == 0, xl, gl.where(xi == 1, xh, 64))
                width = xstop-xstart
                rectangle = (ystop-ystart)*width
                inv = 1./gl.maximum(width, 1).to(gl.float32)
                if rectangle >= 64:
                    maximum, normalizer, accum = _far_bulk_codes(
                        class_query, KF, VF, BITS, layout_row, rectangle//64, rectangle, h,
                        ystart, xstart, width, inv, maximum, normalizer, accum, MMA, LOAD,
                    )
                for offset in range(rectangle//64*64, rectangle, 32):
                    key_rows, valid_rows = _base_keys2(BITS, layout_row, offset, rectangle, h, ystart, xstart, width, inv, 32, LK)
                    k, vstage, valid = _read_kv_rows_mask(KF, VF, key_rows, valid_rows, MMA, LOAD)
                    maximum, normalizer, accum = _online(class_query, k, VF, vstage, valid, 0., maximum, normalizer, accum, MMA, 0)
    if IMAGE:
        block = (row-512)//64
        local = (row-512)%64
        y = block//32*8 + local//8
        x = block%32*8 + local%8
        destination = 512 + y*256 + x
    else:
        destination = row
    offset = destination[:, None].to(gl.uint32)*OTS + h.to(gl.uint32)*OHS + d[None, :].to(gl.uint32)
    gl.store(OUT + offset, accum/normalizer[:, None])


def attention(kn, kl, v, kf, vf, text_cos, text_sin, support, raw_query, output):
    _, heads, total, dim = kn.shape
    assert support["side"] == 256 and support["near_width"] == 3
    assert dim == 128 and total == 512+256**2 and kf.shape == vf.shape == (1, 1, heads, 4096, 128)
    assert all(x.is_contiguous() for x in (kn, kl, v, kf, vf))
    assert heads*total*128 < 2**31 and 4*heads*total*128 < 2**32

    assert raw_query.shape == output.shape == (1, total, heads, 128)
    assert raw_query.dtype == output.dtype == kn.dtype and raw_query.device == output.device == kn.device
    assert raw_query.stride(-1) == output.stride(-1) == 1
    for value in (raw_query, output):
        assert (total-1)*value.stride(1) + (heads-1)*value.stride(2) + 127 < 2**32

    work = layout.get(support)
    coefficients = bank(work)
    route, ranges = extra_layout(work, support)
    pointers = (
        raw_query, kn, kl, v, kf, vf, support["indices"], output, route, ranges, text_cos, text_sin,
        coefficients.cosine, coefficients.sine, work.base_bits, work.base_counts, work.bounds,
    )
    constants = dict(
        T=total, NQ=work.base_counts.shape[1]-1, EXACT=support["indices"].shape[-1],
        NR=support["route_blocks"], EB=work.exact_bias, QTS=raw_query.stride(1), QHS=raw_query.stride(2),
        OTS=output.stride(1), OHS=output.stride(2), num_warps=4, num_stages=1,
    )
    _compact_core[(8, heads)](*pointers, IMAGE=False, **constants)
    _compact_core[(1024, heads)](*pointers, IMAGE=True, **constants)
    return output
