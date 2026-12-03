"""Frequencies for native-view rotary coordinates."""
import torch


def frequencies(device):
    return torch.cat([
        (10000.**(-torch.arange(0, dim, 2, device=device, dtype=torch.float64)/dim)).repeat_interleave(2)
        for dim in (16, 56, 56)
    ]).float()
