"""Compiled forwards for a stack of layers."""

import mlx.core as mx
import mlx.nn as nn


def compiled_calls(owner: nn.Module, layers: list[nn.Module]) -> list:
    """Each layer's forward under mx.compile, built once per owner.

    The weights are frozen at inference, so each compiled forward captures them as constants. A new input shape
    (another capture size) traces once more.
    """
    if "_compiled" not in owner.__dict__:
        object.__setattr__(owner, "_compiled", [mx.compile(layer.__call__) for layer in layers])
    return owner.__dict__["_compiled"]
