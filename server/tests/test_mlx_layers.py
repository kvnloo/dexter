import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="MLX runs on Apple Silicon")

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
layers = pytest.importorskip("dexter_mlx.layers")


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)

    def __call__(self, x, scale):
        return x + self.down(nn.silu(self.up(x))) * scale


class Stack(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.blocks = [Block(width) for _ in range(depth)]


def test_compiled_layers_compute_the_layers_and_are_built_once():
    mx.random.seed(0)
    stack = Stack(16, 3)
    x, scale = mx.random.normal((2, 5, 16)), mx.array(0.5)
    want = x
    for block in stack.blocks:
        want = block(want, scale)
    calls = layers.compiled_calls(stack, stack.blocks)
    got = x
    for call in calls:
        got = call(got, scale)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=0)
    assert layers.compiled_calls(stack, stack.blocks) is calls
    assert "_compiled" not in dict(stack.items())


def test_a_compiled_layer_takes_a_new_input_shape():
    stack = Stack(8, 2)
    calls = layers.compiled_calls(stack, stack.blocks)
    for length in (3, 7):
        x = mx.ones((1, length, 8))
        np.testing.assert_allclose(
            np.asarray(calls[0](x, mx.array(1.0))), np.asarray(stack.blocks[0](x, mx.array(1.0))), atol=1e-5, rtol=0
        )
