"""Geometry-only query coefficients, with bounded storage and live layout checks."""
from collections import OrderedDict
from dataclasses import dataclass
import math
import weakref
import torch
from nva.positions import frequencies

_cache={}
_banks=OrderedDict()
_bank_bytes=0
_bank_limit=1024*1024**2
assert _bank_limit>=0
_serial=0


def frequency(device):
    key=str(device)
    if key not in _cache:_cache[key]=frequencies(device)
    return _cache[key]


def version(tensor):return None if tensor.is_inference() else tensor._version


@dataclass(eq=False)
class QueryBank:
    coordinates:torch.Tensor
    coordinate_version:object
    frequencies:torch.Tensor
    frequency_version:object
    cosine:torch.Tensor
    sine:torch.Tensor
    block:int
    cache_key:int=0

    def valid(self):
        return version(self.coordinates)==self.coordinate_version and version(self.frequencies)==self.frequency_version

    @property
    def nbytes(self):
        return sum(x.numel()*x.element_size() for x in [self.coordinates,self.cosine,self.sine])


def bank(layout):
    """Deduplicate actual coordinates; never infer equality from width alone.

    Coordinates created during inference are immutable by the layout's owned
    construction contract. Ordinary tensor versions invalidate mutations.
    Layouts retain only weak links, so global eviction releases bank storage.
    """
    global _bank_bytes,_serial
    coordinates=layout.coordinates
    saved=getattr(layout,'_query_bank',None)
    if saved:
        value=saved[0]()
        if value is not None and saved[1]() is coordinates and saved[2]==version(coordinates) and value.valid():
            if _banks.get(value.cache_key) is value:_banks.move_to_end(value.cache_key)
            return value
    freq=frequency(coordinates.device)
    for key,value in list(_banks.items()):
        if not value.valid():
            _bank_bytes-=value.nbytes;del _banks[key];continue
        if value.frequencies is freq and value.coordinates.shape==coordinates.shape and value.coordinates.device==coordinates.device and torch.equal(value.coordinates,coordinates):
            _banks.move_to_end(key)
            layout._query_bank=(weakref.ref(value),weakref.ref(coordinates),version(coordinates))
            return value
    assert coordinates.ndim==4 and coordinates.shape[0]==4 and coordinates.shape[-1]==2
    block=math.isqrt(coordinates.shape[2]);assert block*block==coordinates.shape[2]
    view=coordinates.reshape(4,coordinates.shape[1],block,block,2)
    assert torch.equal(view[...,0],view[:,:,:,0,0][...,None].expand_as(view[...,0]))
    assert torch.equal(view[...,1],view[:,:,0,:,1][:,:,None,:].expand_as(view[...,1]))
    positions=torch.stack([view[:,:,:,0,0],view[:,:,0,:,1]],2)
    # A 128-dim head uses 16 features for the first axis and 56 per spatial axis, in adjacent pairs.
    pair_frequency=torch.nn.functional.pad(torch.stack([freq[16:72:2],freq[72:128:2]]).double(),(0,4))
    angle=positions.double()[...,None]*pair_frequency[None,None,:,None,:]
    cosine,sine=angle.cos().float().to(torch.float32).contiguous(),angle.sin().float().to(torch.float32).contiguous()
    value=QueryBank(coordinates,version(coordinates),freq,version(freq),cosine,sine,block)
    if value.nbytes<=_bank_limit:
        while _banks and _bank_bytes+value.nbytes>_bank_limit:
            _,old=_banks.popitem(last=False);_bank_bytes-=old.nbytes
        _serial+=1;value.cache_key=_serial;_banks[_serial]=value;_bank_bytes+=value.nbytes
    layout._query_bank=(weakref.ref(value),weakref.ref(coordinates),version(coordinates))
    return value
