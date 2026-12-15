import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server" / "src"))
import mlx.core as mx
from dexter_mlx import gated_delta as G
from dexter_mlx.config import SOURCE

def tm(f, n=50):
    for _ in range(5): mx.eval(f())
    t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    return (time.perf_counter() - t) / n * 1e3

# tiled: each threadgroup = R value rows of one head; k/q tiles of TT steps staged in threadgroup memory.
TILED = """
    auto n = threadgroup_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    auto lane = thread_position_in_threadgroup.x;
    auto row = thread_position_in_threadgroup.y;
    auto dv_idx = thread_position_in_grid.y;
    uint flat = row * 32 + lane;
    constexpr uint NTHREADS = 32 * R;

    auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk;
    auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk;
    auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv + dv_idx;
    auto decay_ = decay + b_idx * T * Hv + hv_idx;
    auto beta_ = beta + b_idx * T * Hv + hv_idx;
    auto y_ = y + (b_idx * T * Hv + hv_idx) * Dv + dv_idx;
    auto row_in = state_in + (n * Dv + dv_idx) * Dk;
    auto row_out = state_out + (n * Dv + dv_idx) * Dk;

    threadgroup float ks[TT * Dk];
    threadgroup float qs[TT * Dk];

    float state[PER_LANE];
    for (int i = 0; i < PER_LANE; ++i) {
        int d = PER_LANE * lane + i;
        state[i] = (FILLS_LANES || d < Dk) ? static_cast<float>(row_in[d]) : 0.0f;
    }
    for (int t0 = 0; t0 < T; t0 += TT) {
        int steps = min((int)TT, (int)T - t0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = flat; j < (uint)(steps * Dk); j += NTHREADS) {
            uint s = j / Dk, d = j % Dk;
            ks[j] = static_cast<float>(k_[(t0 + s) * Hk * Dk + d]);
            qs[j] = static_cast<float>(q_[(t0 + s) * Hk * Dk + d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 0; s < steps; ++s) {
            int t = t0 + s;
            float gate = static_cast<float>(decay_[t * Hv]);
            float memory = 0.0f;
            for (int i = 0; i < PER_LANE; ++i) {
                int d = PER_LANE * lane + i;
                state[i] *= gate;
                if (FILLS_LANES || d < Dk) {
                    memory += state[i] * ks[s * Dk + d];
                }
            }
            memory = simd_sum(memory);
            float delta = (static_cast<float>(v_[t * Hv * Dv]) - memory) * static_cast<float>(beta_[t * Hv]);
            float out = 0.0f;
            for (int i = 0; i < PER_LANE; ++i) {
                int d = PER_LANE * lane + i;
                if (FILLS_LANES || d < Dk) {
                    state[i] += ks[s * Dk + d] * delta;
                    out += state[i] * qs[s * Dk + d];
                }
            }
            out = simd_sum(out);
            if (lane == 0) {
                y_[t * Hv * Dv] = out;
            }
        }
    }
    for (int i = 0; i < PER_LANE; ++i) {
        int d = PER_LANE * lane + i;
        if (FILLS_LANES || d < Dk) {
            row_out[d] = state[i];
        }
    }
"""
TILED2 = """
    auto n = threadgroup_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    auto lane = thread_position_in_threadgroup.x;
    auto row = thread_position_in_threadgroup.y;
    auto dv_idx = thread_position_in_grid.y;
    uint flat = row * 32 + lane;
    constexpr uint NTHREADS = 32 * R;

    auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk;
    auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk;
    auto vbase = v + (b_idx * T * Hv + hv_idx) * Dv + (dv_idx - row);
    auto decay_ = decay + b_idx * T * Hv + hv_idx;
    auto beta_ = beta + b_idx * T * Hv + hv_idx;
    auto ybase = y + (b_idx * T * Hv + hv_idx) * Dv + (dv_idx - row);
    auto row_in = state_in + (n * Dv + dv_idx) * Dk;
    auto row_out = state_out + (n * Dv + dv_idx) * Dk;

    threadgroup float ks[TT * Dk];
    threadgroup float qs[TT * Dk];
    threadgroup float vs[TT * R];
    threadgroup float ys[TT * R];
    threadgroup float gs[TT];
    threadgroup float bs[TT];

    float state[PER_LANE];
    for (int i = 0; i < PER_LANE; ++i) {
        int d = PER_LANE * lane + i;
        state[i] = (FILLS_LANES || d < Dk) ? static_cast<float>(row_in[d]) : 0.0f;
    }
    for (int t0 = 0; t0 < T; t0 += TT) {
        int steps = min((int)TT, (int)T - t0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = flat; j < (uint)(steps * Dk); j += NTHREADS) {
            uint s = j / Dk, d = j % Dk;
            ks[j] = static_cast<float>(k_[(t0 + s) * Hk * Dk + d]);
            qs[j] = static_cast<float>(q_[(t0 + s) * Hk * Dk + d]);
        }
        for (uint j = flat; j < (uint)(steps * R); j += NTHREADS) {
            uint s = j / R, r = j % R;
            vs[j] = static_cast<float>(vbase[(t0 + s) * Hv * Dv + r]);
        }
        for (uint j = flat; j < (uint)steps; j += NTHREADS) {
            gs[j] = static_cast<float>(decay_[(t0 + j) * Hv]);
            bs[j] = static_cast<float>(beta_[(t0 + j) * Hv]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 0; s < steps; ++s) {
            float gate = gs[s];
            float memory = 0.0f;
            for (int i = 0; i < PER_LANE; ++i) {
                int d = PER_LANE * lane + i;
                state[i] *= gate;
                if (FILLS_LANES || d < Dk) {
                    memory += state[i] * ks[s * Dk + d];
                }
            }
            memory = simd_sum(memory);
            float delta = (vs[s * R + row] - memory) * bs[s];
            float out = 0.0f;
            for (int i = 0; i < PER_LANE; ++i) {
                int d = PER_LANE * lane + i;
                if (FILLS_LANES || d < Dk) {
                    state[i] += ks[s * Dk + d] * delta;
                    out += state[i] * qs[s * Dk + d];
                }
            }
            out = simd_sum(out);
            if (lane == 0) {
                ys[s * R + row] = out;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = flat; j < (uint)(steps * R); j += NTHREADS) {
            uint s = j / R, r = j % R;
            ybase[(t0 + s) * Hv * Dv + r] = ys[j];
        }
    }
    for (int i = 0; i < PER_LANE; ++i) {
        int d = PER_LANE * lane + i;
        if (FILLS_LANES || d < Dk) {
            row_out[d] = state[i];
        }
    }
"""


B, T, Hk, Hv, D = 1, 1114, 16, 16, 128
mx.random.seed(0)
q = mx.random.normal((B, T, Hk, D)); k = mx.random.normal((B, T, Hk, D)); v = mx.random.normal((B, T, Hv, D))
ld = -mx.random.uniform(0, 0.5, (B, T, Hv)); beta = mx.random.uniform(0, 1, (B, T, Hv)); st = mx.random.normal((B, Hv, D, D)) * 0.1
qn = G.l2_normalize(q) / math.sqrt(D); kn = G.l2_normalize(k); dec = mx.exp(ld); mx.eval(qn, kn, v, dec)
tmpl = [("Hk", Hk), ("Hv", Hv), ("Dk", D), ("Dv", D), ("PER_LANE", 4), ("FILLS_LANES", True)]
def run(src, R=4, TT=None, name="x"):
    kern = mx.fast.metal_kernel(name=name, input_names=["q", "k", "v", "decay", "beta", "state_in", "T"], output_names=["y", "state_out"], source=src)
    t = tmpl + ([("R", R), ("TT", TT)] if TT else [])
    return lambda: kern(inputs=[qn, kn, v, dec, beta, st, T], template=t, grid=(32, D, B * Hv), threadgroup=(32, R, 1),
                        output_shapes=[(B, T, Hv, D), st.shape], output_dtypes=[mx.float32, mx.float32])
ref = run(SOURCE, name="orig")
y0, s0 = ref(); mx.eval(y0, s0)
print("orig R4", round(tm(ref), 3))
for R in (8, 16, 32):
    for TT in (8, 16, 32, 64):
        if (2 * TT * D + 2 * TT * R + 2 * TT) * 4 > 32768: continue
        f = run(TILED2, R, TT, name=f"tiled2_{R}_{TT}")
        y, s = f(); mx.eval(y, s)
        print(f"tiled2 R{R} TT{TT}", round(tm(f), 3), "bitexact", bool(mx.array_equal(y, y0)) and bool(mx.array_equal(s, s0)))
