import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server" / "src"))
import mlx.core as mx
from dexter_mlx import gated_delta as G
def tm(f, n=50):
    for _ in range(5): mx.eval(f())
    t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    return (time.perf_counter() - t) / n * 1e3
B, T, Hk, Hv, D = 1, 1114, 16, 16, 128
mx.random.seed(0)
q = mx.random.normal((B, T, Hk, D)).astype(mx.bfloat16); k = mx.random.normal((B, T, Hk, D)).astype(mx.bfloat16)
v = mx.random.normal((B, T, Hv, D)).astype(mx.bfloat16)
ld = -mx.random.uniform(0, 0.5, (B, T, Hv)); beta = mx.random.uniform(0, 1, (B, T, Hv)); st = mx.zeros((B, Hv, D, D))
print("full gated_delta_rule", tm(lambda: G.gated_delta_rule(q, k, v, ld, beta, st)))
qn = G.l2_normalize(q) / math.sqrt(D); kn = G.l2_normalize(k); vf = v.astype(mx.float32); dec = mx.exp(ld); mx.eval(qn, kn, vf, dec)
def kern():
    return G.build_kernel()(inputs=[qn, kn, vf, dec, beta, st, T], template=[("Hk", Hk), ("Hv", Hv), ("Dk", D), ("Dv", D), ("PER_LANE", 4), ("FILLS_LANES", True)],
        grid=(32, D, B * Hv), threadgroup=(32, 4, 1), output_shapes=[(B, T, Hv, D), st.shape], output_dtypes=[mx.float32, mx.float32])
print("kernel only", tm(kern))
print("l2norm prep", tm(lambda: [G.l2_normalize(q) / math.sqrt(D), G.l2_normalize(k), v.astype(mx.float32), mx.exp(ld)]))
