import functools
import math

import mlx.core as mx

from dexter_mlx import tuning
from dexter_mlx.config import L2_EPS, SIMD_WIDTH, SOURCE, TILED_ROWS, TILED_SOURCE, TILED_STEPS, VALUE_ROWS_PER_GROUP


@functools.cache
def build_kernel(variant: str = "serial"):
    return mx.fast.metal_kernel(
        name=f"dexter_gated_delta_{variant}",
        input_names=["q", "k", "v", "decay", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=SOURCE if variant == "serial" else TILED_SOURCE,
    )


def l2_normalize(x: mx.array) -> mx.array:
    x = x.astype(mx.float32)
    return x * mx.rsqrt((x * x).sum(axis=-1, keepdims=True) + L2_EPS)


def gated_delta_rule(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    state: mx.array,
    variant: str | None = None,
) -> tuple[mx.array, mx.array]:
    variant = variant or tuning.CURRENT.gdn_kernel
    batch, length, key_heads, key_dim = query.shape
    value_heads, value_dim = value.shape[-2:]
    if value_heads % key_heads:
        raise ValueError(f"{value_heads} value heads do not group over {key_heads} key heads")
    query = l2_normalize(query) * (1.0 / math.sqrt(key_dim))
    key = l2_normalize(key)
    template = [
        ("Hk", key_heads),
        ("Hv", value_heads),
        ("Dk", key_dim),
        ("Dv", value_dim),
        ("PER_LANE", -(-key_dim // SIMD_WIDTH)),
        ("FILLS_LANES", key_dim % SIMD_WIDTH == 0),
    ]
    if variant == "serial":
        rows = math.gcd(value_dim, VALUE_ROWS_PER_GROUP)
    else:
        rows = math.gcd(value_dim, TILED_ROWS)
        template += [("R", rows), ("TT", TILED_STEPS)]
    return build_kernel(variant)(
        inputs=[
            query,
            key,
            value.astype(mx.float32),
            mx.exp(log_decay.astype(mx.float32)),
            beta.astype(mx.float32),
            state.astype(mx.float32),
            length,
        ],
        template=template,
        grid=(SIMD_WIDTH, value_dim, batch * value_heads),
        threadgroup=(SIMD_WIDTH, rows, 1),
        output_shapes=[(batch, length, value_heads, value_dim), state.shape],
        output_dtypes=[mx.float32, mx.float32],
    )
