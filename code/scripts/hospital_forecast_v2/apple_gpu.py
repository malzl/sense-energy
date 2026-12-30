"""Chronos-3 (chronos-forecasting 3.0.0) on an Apple GPU.

Two operations in the library do not exist on Apple GPUs: float64 arithmetic and, on the M1
family, 64-bit atomic integers. ``enable`` moves these two small steps to the CPU. Both are index
calculations, so the results are the same. It stops if the library source has changed. Nothing
here is used on an NVIDIA GPU.
"""

import inspect

CHANGES = {
    ("text_layers", "context_scale_features"): [
        ("n = (L - first).to(torch.float64)", "n = (L - first).cpu().to(torch.float64)"),
        ("k = torch.floor(n * f).long()", "k = torch.floor(n * f).long().to(x.device)"),
    ],
    ("model", "_first_observed_position"): [
        (
            'per_group.scatter_reduce(0, inverse, position, reduce="amin", include_self=True)[inverse]',
            "per_group.cpu().scatter_reduce("
            '0, inverse.cpu(), position.cpu(), reduce="amin", include_self=True'
            ")[inverse.cpu()].to(position.device)",
        ),
    ],
}
_done = False


def enable():
    global _done
    if _done:
        return
    from chronos.chronos3 import model, text_layers

    modules = {"model": model, "text_layers": text_layers}
    for (name, function), changes in CHANGES.items():
        source = inspect.getsource(getattr(modules[name], function))
        for old, new in changes:
            if source.count(old) != 1:
                raise RuntimeError(f"chronos {name}.{function} has changed; check apple_gpu.py")
            source = source.replace(old, new)
        exec(source, modules[name].__dict__)  # noqa: S102
    _done = True
