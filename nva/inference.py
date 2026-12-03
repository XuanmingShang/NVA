"""Single-image inference entry point."""
import os
import random
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from PIL.Image import Image

Model = Literal["flux-dev"]
_generation_lock = Lock()
_loaded = None
_allocator_warning_issued = False
_allocator_set_before_import = False
_library_warning_issued = False
_max_seed = 2**63 - 1 - 3_000_000  # stage noise uses seed + 3,000,000


def _warn_library_versions():
    global _library_warning_issued
    if _library_warning_issued:
        return

    mismatches = []
    for package, expected in (("diffusers", "0.35.1"), ("transformers", "4.56.2")):
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = "missing"
        if installed != expected:
            mismatches.append(f"{package} {installed} (expected {expected})")

    if mismatches:
        warnings.warn(
            "flux-dev library versions differ from requirements/flux-dev.txt: "
            + ", ".join(mismatches),
            RuntimeWarning,
            stacklevel=3,
        )
        _library_warning_issued = True


def _configure_process():
    global _allocator_warning_issued, _allocator_set_before_import
    if "torch" not in sys.modules:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        _allocator_set_before_import = True
    elif (
        not _allocator_set_before_import
        and not _allocator_warning_issued
        and "expandable_segments:True" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    ):
        warnings.warn(
            "PyTorch is already imported. Set "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before importing PyTorch "
            "to use the expected allocator configuration.",
            RuntimeWarning,
            stacklevel=3,
        )
        _allocator_warning_issued = True

    import torch

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) not in {(8, 0), (9, 0)}:
        raise RuntimeError("NVA requires one CUDA GPU with compute capability sm80 or sm90.")


def _load(weights):
    import triton

    if triton.__version__ != "3.8.0":
        raise RuntimeError(f"NVA requires Triton 3.8.0, found {triton.__version__}.")

    from .models.flux.stage import load

    return load(weights)


def _seed(seed):
    import numpy as np
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def _generate_image(pipe, prompt, seed):
    import torch

    from .cascade import second_stage
    from .models.flux import stage

    with torch.inference_mode():
        data, native_weights = stage.first_stage(pipe, prompt, seed)
        return second_stage(pipe, data, native_weights, seed)


def generate(
    prompt: str, *, model: Model, weights: str | Path, seed: int = 0
) -> "Image":
    """Generate one 4096 × 4096 RGB image from local model weights.

    The first call loads the model. Later calls with the same weights reuse it.

    NVA changes process-wide state: it seeds the Python, NumPy and PyTorch
    random generators, sets 4 CPU threads, disables TF32, and selects CUDA
    device 0. If an error occurs during a call, the loaded model is released
    and the next call loads it again.
    """
    global _loaded
    if model != "flux-dev":
        raise ValueError("model must be 'flux-dev'.")
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if not 0 <= seed <= _max_seed:
        raise ValueError(f"seed must be between 0 and {_max_seed}.")
    weights = Path(weights).expanduser()
    if not (weights / "model_index.json").is_file():
        raise ValueError(f"weights must be a local Diffusers model directory: {weights}")

    with _generation_lock:
        key = weights.resolve()
        if _loaded is None:
            _warn_library_versions()
            _configure_process()
            _loaded = (key, _load(weights))
        elif _loaded[0] != key:
            raise RuntimeError("Start a new process to load a different weights directory.")
        _, pipe = _loaded
        import torch

        torch.cuda.set_device(0)
        _seed(seed)
        try:
            return _generate_image(pipe, prompt, seed)
        except BaseException:
            _loaded = pipe = None
            torch.cuda.empty_cache()
            raise
