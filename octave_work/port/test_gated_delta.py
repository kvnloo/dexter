import math
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="the gated delta kernel is Metal")

mx = pytest.importorskip("mlx.core")
gated_delta = pytest.importorskip("dexter_mlx.gated_delta")

# (batch, length, key heads, value heads, key dim, value dim). Lengths straddle the tiled kernel's step tile, a key
# dim below a full SIMD width leaves lanes idle, and the last row is the published model's language shape.
SHAPES = [
    (1, 1, 2, 2, 32, 8),
    (1, 7, 2, 4, 48, 12),
    (2, 37, 2, 4, 64, 32),
    (1, 1114, 16, 16, 128, 128),
]


def reference(query, key, value, log_decay, beta, state):
    """The gated delta rule one step at a time in float64: decay the state, write the beta-gated error, read."""
    batch, length, key_heads, key_dim = query.shape
    value_heads = value.shape[2]
    query = query / np.sqrt((query * query).sum(-1, keepdims=True) + 1e-6) / math.sqrt(key_dim)
    key = key / np.sqrt((key * key).sum(-1, keepdims=True) + 1e-6)
    state = state.astype(np.float64).copy()
    out = np.zeros(value.shape)
    group = value_heads // key_heads
    for b in range(batch):
        for h in range(value_heads):
            s = state[b, h]
            for t in range(length):
                q, k = query[b, t, h // group], key[b, t, h // group]
                s *= np.exp(log_decay[b, t, h])
                s += np.outer((value[b, t, h] - s @ k) * beta[b, t, h], k)
                out[b, t, h] = s @ q
    return out, state


def inputs(shape, seed):
    batch, length, key_heads, value_heads, key_dim, value_dim = shape
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((batch, length, key_heads, key_dim)).astype(np.float32),
        rng.standard_normal((batch, length, key_heads, key_dim)).astype(np.float32),
        rng.standard_normal((batch, length, value_heads, value_dim)).astype(np.float32),
        -rng.uniform(0.0, 0.5, (batch, length, value_heads)).astype(np.float32),
        rng.uniform(0.0, 1.0, (batch, length, value_heads)).astype(np.float32),
        (0.1 * rng.standard_normal((batch, value_heads, value_dim, key_dim))).astype(np.float32),
    )


@pytest.mark.parametrize("variant", ["serial", "tiled"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_each_kernel_computes_the_gated_delta_rule(shape, variant):
    arrays = inputs(shape, seed=sum(shape))
    want_out, want_state = reference(*(a.astype(np.float64) for a in arrays))
    assert np.isfinite(want_out).all() and np.isfinite(want_state).all()
    got_out, got_state = gated_delta.gated_delta_rule(*(mx.array(a) for a in arrays), variant=variant)
    np.testing.assert_allclose(np.asarray(got_out), want_out, atol=1e-4, rtol=0, equal_nan=False)
    np.testing.assert_allclose(np.asarray(got_state), want_state, atol=1e-4, rtol=0, equal_nan=False)
