"""Fixed native schedule and second-stage suffix."""
import math

import numpy as np


def schedule():
    count = 28
    raw = np.linspace(1., 1./count, count, dtype=np.float64)
    e = math.exp(1.15)
    full = e*raw/(1+(e-1)*raw)
    index = int(np.argmin(abs(full-.89)))
    target = np.concatenate([[.89], full[index+1:]])
    raw = target/(e-(e-1)*target)
    return target, raw
