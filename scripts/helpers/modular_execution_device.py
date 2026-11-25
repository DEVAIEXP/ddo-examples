"""Give one ModularPipeline instance an authoritative execution device.

Official Modular blocks place latents, timesteps and conditioning on
``components._execution_device``. Diffusers resolves that property only from
its own group-offload hooks or Accelerate ``_hf_hook`` markers; otherwise it
falls back to the device of the first parameter. A third-party offloader such
as DDO keeps streamed weights on the CPU, so that fallback can report ``cpu``
while the forwards run on CUDA.

The host already knows the execution device. This helper pins it on one
pipeline instance through a per-instance subclass: no Diffusers class, block or
global state is modified. It is a host-side workaround for the missing
offloader extension point, not model code.
"""


def pin_execution_device(pipeline, device):
    """Make ``pipeline._execution_device`` return ``device``; return the pipeline."""
    import torch

    target = torch.device(device)
    base = type(pipeline)
    if getattr(base, "_pinned_execution_device", None) is not None:
        base = base.__mro__[1]
    pinned = type(
        f"{base.__name__}WithPinnedExecutionDevice",
        (base,),
        {
            "__module__": base.__module__,
            "_pinned_execution_device": target,
            "_execution_device": property(lambda self: type(self)._pinned_execution_device),
        },
    )
    pipeline.__class__ = pinned
    return pipeline
