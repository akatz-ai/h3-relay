"""Version-bounded upstream runtime fixes; no workflow nodes or model policies."""
import importlib.metadata
import logging
from threading import Lock

_LOCK = Lock()
_KERNELS = ("_int8_matmul_dequant_kernel", "_int8_matmul_dequant_per_row_kernel")


def _install_if_original(upstream, fixed):
    # Triton wraps each Python function with jit and autotune. Leave both
    # kernels alone if another extension has already replaced either one.
    with _LOCK:
        for name in _KERNELS:
            kernel = getattr(upstream, name, None)
            if kernel is getattr(fixed, name):
                continue
            function = getattr(kernel, "base_fn", None)
            if function is None:
                function = getattr(getattr(kernel, "fn", None), "fn", None)
            if (getattr(function, "__module__", None) != upstream.__name__
                    or getattr(function, "__name__", None) != name):
                logging.getLogger(__name__).warning("Leaving custom Comfy Kitchen INT8 kernels unchanged")
                return
        for name in _KERNELS:
            setattr(upstream, name, getattr(fixed, name))


def prepare_h3_int8():
    """Defer the process-wide CUDA correction until a Relay H3 job runs."""
    import torch
    if not torch.cuda.is_available():
        return
    from comfy.cli_args import args
    if args.cpu:
        return
    try:
        version = importlib.metadata.version("comfy-kitchen")
    except importlib.metadata.PackageNotFoundError:
        return
    if version == "0.2.35":
        import comfy_kitchen.backends.triton.quantization as upstream
        from . import triton_int8_large as fixed
        _install_if_original(upstream, fixed)
