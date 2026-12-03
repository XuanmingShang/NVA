"""Native attention mass for routed block selection."""
import math
import torch

def block_order(x):
    side,block,text=64,2,512
    image=x[:,text:]
    image=image.reshape(x.shape[0],side//block,block,side//block,block,*x.shape[2:])
    image=image.permute(0,1,3,2,4,*range(5,image.ndim)).reshape_as(x[:,text:])
    return torch.cat([x[:,:text],image],1)

def exact_mass(q,k):
    """Average query-token probability mass of each spatial key block.

    Native 2×2 and high-resolution 8×8 produce the same 32×32 block grid.
    Text queries are grouped in 64s. Only a query chunk × all keys is resident.
    """
    side,block,text=64,2,512
    q=block_order(q).transpose(1,2)
    k=block_order(k).transpose(1,2)
    b,h,t,d=q.shape;nimage=(side//block)**2;area=block*block
    text_blocks=text//64
    result=torch.empty(b,h,text_blocks+nimage,nimage,device=q.device,dtype=torch.bfloat16)
    for is_text,start,end,group in [(True,0,text,64),(False,text,t,area)]:
        stride=128
        for at in range(start,end,stride):
            stop=min(end,at+stride)
            probability=(q[...,at:stop,:].float()@k.float().transpose(-1,-2)/math.sqrt(d)).softmax(-1)
            mass=probability[...,text:].reshape(b,h,(stop-at)//group,group,nimage,area).sum(-1).mean(-2)
            offset=at//64 if is_text else text_blocks+(at-text)//area
            result[...,offset:offset+mass.shape[-2],:]=mass
    result=result.float()
    return result/result.sum(-1,keepdim=True)
