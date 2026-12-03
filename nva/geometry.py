"""Fixed attention supports and native-view geometry."""
import math
import torch


def support(weights):
    """Select a clipped near field and 42 distinct routed blocks per head."""
    side = 256
    near_width = 3
    alpha=side//64;g=side//8;heads=weights.shape[1]
    nr=51-near_width**2
    qy,qx=torch.meshgrid(torch.arange(g,device=weights.device),torch.arange(g,device=weights.device),indexing='ij')
    qy= qy.flatten();qx=qx.flatten();start_y=(qy-(near_width-1)//2).clamp(0,g-near_width);start_x=(qx-(near_width-1)//2).clamp(0,g-near_width)
    oy,ox=torch.meshgrid(torch.arange(near_width,device=weights.device),torch.arange(near_width,device=weights.device),indexing='ij')
    near=(start_y[:,None]+oy.flatten())*g+start_x[:,None]+ox.flatten()
    near=near[None].expand(heads,-1,-1)
    native_qy=((qy*8+3.5)/alpha/2).long().clamp(0,31);native_qx=((qx*8+3.5)/alpha/2).long().clamp(0,31)
    # Caller passes image-query weights only, excluding text query groups.
    mass=weights[0,:,native_qy*32+native_qx].float()
    source=torch.arange(1024,device=mass.device)
    ky=(((source//32+.5)*2*alpha)/8).floor().long().clamp(0,g-1)
    kx=(((source%32+.5)*2*alpha)/8).floor().long().clamp(0,g-1)
    anchors=ky*g+kx
    in_near=(anchors[None,None,:,None]==near[:,:,:,None].transpose(-1,-2)).any(-1)
    # Stable native ranking with flattened native key index as exact tie break.
    ranked=mass.masked_fill(in_near,-torch.inf).argsort(dim=-1,descending=True,stable=True)[...,:nr]
    routed=anchors[ranked]
    exact=torch.cat([near,routed],-1).to(torch.int32).contiguous()
    assert bool((exact.sort(-1).values[...,1:]!=exact.sort(-1).values[...,:-1]).all())
    return {'indices':exact,'near_blocks':near_width**2,'route_blocks':nr,'near_width':near_width,'start_y':start_y.to(torch.int32),'start_x':start_x.to(torch.int32),'side':side,'alpha':alpha,'grid':g}


def coverage(support):
    """Mark each whole native cell covered by an exact block."""
    ix=support['indices'].long();g=support['grid'];a=support['alpha'];h,nq,k=ix.shape
    out=torch.zeros((h,nq,4096),dtype=torch.uint8,device=ix.device)
    per=8//a
    oy,ox=torch.meshgrid(torch.arange(per,device=ix.device),torch.arange(per,device=ix.device),indexing='ij')
    ids=((ix//g)[...,None]*per+oy.flatten())*64+(ix%g)[...,None]*per+ox.flatten()
    out.scatter_(-1,ids.flatten(-2),1)
    return out


def exact_area_bias(alpha):
    return -math.log(alpha**2)


def query_bounds(support):
    block=8
    sy=torch.cat([support['start_y'],(support['start_y']+support['near_width'])*block]).contiguous()
    sx=torch.cat([support['start_x'],(support['start_x']+support['near_width'])*block]).contiguous()
    return sy,sx


def query_coordinates(support, sy, sx):
    side=support['side'];alpha=support['alpha'];block=8
    nq=side*side//(block*block)
    tile=torch.arange(nq,device=support['indices'].device)[:,None]
    local=torch.arange(block*block,device=support['indices'].device)[None,:]
    delta=(alpha-1)/2;grid=side//block
    yh=(tile//grid)*block+local//block-delta
    xh=(tile%grid)*block+local%block-delta
    yb=yh/alpha;xb=xh/alpha
    ym=yh-(sy[:nq,None]*block-.5-delta)*(1-1/alpha)
    xm=xh-(sx[:nq,None]*block-.5-delta)*(1-1/alpha)
    yp=yh-(sy[nq:,None]-.5-delta)*(1-1/alpha)
    xp=xh-(sx[nq:,None]-.5-delta)*(1-1/alpha)
    coordinates=torch.stack([torch.stack([y,x],-1) for y,x in [(yb,xb),(ym,xm),(yp,xp),(yh,xh)]]).float().contiguous()
    return coordinates
