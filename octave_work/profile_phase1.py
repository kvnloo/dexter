"""Phase 1 profiler for MlxRunner.run(fire).

End-to-end: 5 warmups (outside the timer) + 20 timed runs per fixture fire; run() already ends in
mx.eval + host copies, so each timed sample is fully synchronized.  Components are timed in isolation
on pre-evaluated inputs with mx.eval() inside the timer (median of 20) - they therefore include one
GPU sync each and are an upper bound on their in-graph share.
"""
import argparse, json, statistics, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
# --src upstream profiles `git archive HEAD server/src` (the stock reference); --src port (default) the worktree's server/src.
SRC = sys.argv[sys.argv.index("--src") + 1] if "--src" in sys.argv else "port"
if SRC == "upstream":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream_src"))
from dexter_server.mlx_runner import MlxRunner
from dexter_server.runner import download_model_dir
from dexter_server.config import CAPTURE_SIZES
from dexter_mlx.backbone import gather_slots
from dexter_mlx import decoder as D
from dexter_mlx.gated_delta import gated_delta_rule
from tests.support import load_parity_fire

DT = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}


def tm(fn, reps=20, warm=3):
    for _ in range(warm):
        fn()
    xs = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); xs.append((time.perf_counter() - t) * 1e3)
    return statistics.median(xs)


def ev(x):
    mx.eval(x)
    return x


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", choices=("port", "upstream"), default="port")
    a = ap.parse_args()
    t0 = time.perf_counter()
    r = MlxRunner.load(download_model_dir(), DT[a.dtype], CAPTURE_SIZES)
    load_s = time.perf_counter() - t0
    fires = [load_parity_fire(i) for i in range(3)]
    mx.reset_peak_memory()
    e2e = {}
    allx = []
    for i, f in enumerate(fires):
        for _ in range(5):
            r.run(f)
        xs = []
        for _ in range(20):
            t = time.perf_counter(); r.run(f); xs.append((time.perf_counter() - t) * 1e3)
        e2e[f"fire_{i}"] = {"p50": pct(xs, 50), "p95": pct(xs, 95), "min": min(xs), "max": max(xs)}
        allx += xs
    peak = mx.get_peak_memory() / 2**30
    f = fires[0]
    comp = {}
    # ---- prepare sub-steps
    comp["prepare_total"] = tm(lambda: r.prepare(f))
    comp["prepare.read_fire(jpeg decode)"] = tm(lambda: r.read_fire(f))
    frames, states = r.read_fire(f)
    comp["prepare.rows.prepare(resize/crop)"] = tm(lambda: r.rows.prepare(frames, states, f.task))
    p = r.prepare(f)
    from dexter_model.policy import frame_pixels, fovea_pixels
    comp["prepare.frame_pixels"] = tm(lambda: frame_pixels(r.model_config, p.batch, r.stats, r.max_image_pixels))
    comp["prepare.fovea_pixels"] = tm(lambda: fovea_pixels(r.model_config, p.batch, r.stats))
    [fi] = frame_pixels(r.model_config, p.batch, r.stats, r.max_image_pixels)
    [vi] = fovea_pixels(r.model_config, p.batch, r.stats)
    comp["prepare.patchify(frame+fovea,torch->numpy)"] = tm(lambda: (r.patchify(fi), r.patchify(vi)))
    bb = r.backbone
    inp = p.inputs
    comp["visual(fovea)"] = tm(lambda: ev(bb.encode_image(inp.fovea)))
    comp["visual(frame)"] = tm(lambda: ev(bb.encode_image(inp.frame)))
    lang = bb.language
    comp["text_rotary_tables(numpy)"] = tm(lambda: ev(D.text_rotary_tables(lang.shape, inp.positions)))
    dtype = bb.embed_tokens.weight.dtype
    sources = {inp.segments["TEXT"]: bb.embed_tokens(mx.array(inp.token_ids)),
               inp.segments["STATE"]: bb.state_proj(mx.array(inp.projection_state).astype(dtype)),
               inp.segments["FOVEA"]: bb.encode_image(inp.fovea)[None],
               inp.segments["HEAD"]: bb.head_tokens.weight[None],
               inp.segments["FRAME"]: bb.encode_image(inp.frame)[None]}
    mx.eval(list(sources.values()))
    embeds = ev(gather_slots(inp, sources))
    comp["gather_slots"] = tm(lambda: ev(gather_slots(inp, sources)))
    comp["language(total)"] = tm(lambda: ev(lang(embeds, inp.positions)))
    cos, sin = D.text_rotary_tables(lang.shape, inp.positions)
    mx.eval(cos, sin)
    # per-layer breakdown
    sh = lang.shape
    g = {k: 0.0 for k in ["gdn.in_proj(qkv,z,b,a)", "gdn.conv1d+silu", "gdn.l2norm+gated_delta_kernel", "gdn.gated_norm", "gdn.out_proj",
                          "attn(full)", "mlp", "layernorms"]}
    h = embeds
    for layer in lang.layers:
        x = ev(D.centred_rms_norm(h, layer.input_layernorm.weight, sh.eps))
        g["layernorms"] += tm(lambda: ev(D.centred_rms_norm(h, layer.input_layernorm.weight, sh.eps)), reps=10)
        if layer.layer_type == D.FULL_ATTENTION:
            g["attn(full)"] += tm(lambda: ev(layer.self_attn(x, cos, sin)), reps=10)
            mixed = ev(h + layer.self_attn(x, cos, sin))
        else:
            la = layer.linear_attn
            B, L, _ = x.shape
            g["gdn.in_proj(qkv,z,b,a)"] += tm(lambda: ev([la.in_proj_qkv(x), la.in_proj_z(x), la.in_proj_b(x), la.in_proj_a(x)]), reps=10)
            m = ev(la.in_proj_qkv(x))
            def conv():
                padded = mx.pad(m, [(0, 0), (sh.conv_kernel - 1, 0), (0, 0)])
                cdt = mx.float32 if a.src == "port" else m.dtype  # the port runs the short conv in float32
                return ev(nn.silu(mx.conv1d(padded.astype(cdt), la.conv_weight.astype(cdt), groups=m.shape[-1]).astype(m.dtype)))
            g["gdn.conv1d+silu"] += tm(conv, reps=10)
            mm = conv()
            q = mm[..., :la.key_width].reshape(B, L, sh.linear_key_heads, sh.linear_key_dim)
            k = mm[..., la.key_width:2 * la.key_width].reshape(B, L, sh.linear_key_heads, sh.linear_key_dim)
            v = mm[..., 2 * la.key_width:].reshape(B, L, sh.linear_value_heads, sh.linear_value_dim)
            beta = mx.sigmoid(la.in_proj_b(x).astype(mx.float32))
            ld = -mx.exp(la.A_log.astype(mx.float32)) * nn.softplus(la.in_proj_a(x).astype(mx.float32) + la.dt_bias.astype(mx.float32))
            st = mx.zeros((B, sh.linear_value_heads, sh.linear_value_dim, sh.linear_key_dim))
            mx.eval(q, k, v, beta, ld, st)
            g["gdn.l2norm+gated_delta_kernel"] += tm(lambda: ev(gated_delta_rule(q, k, v, ld, beta, st)), reps=10)
            out, _ = gated_delta_rule(q, k, v, ld, beta, st)
            z = ev(la.in_proj_z(x).reshape(B, L, sh.linear_value_heads, sh.linear_value_dim))
            out = ev(out.astype(x.dtype))
            g["gdn.gated_norm"] += tm(lambda: ev(la.norm(out, z)), reps=10)
            o2 = ev(la.norm(out, z).reshape(B, L, la.value_width))
            g["gdn.out_proj"] += tm(lambda: ev(la.out_proj(o2)), reps=10)
            mixed = ev(h + la(x))
        y = ev(D.centred_rms_norm(mixed, layer.post_attention_layernorm.weight, sh.eps))
        g["mlp"] += tm(lambda: ev(layer.mlp(y)), reps=10)
        h = ev(mixed + layer.mlp(y))
    comp.update({f"language.{k}(sum over layers)": v for k, v in g.items()})
    comp["encode_prefix(total incl host copy)"] = tm(lambda: bb.encode_prefix(inp))
    outs = bb.encode_prefix(inp)
    comp["read_heads(torch cpu)"] = tm(lambda: r.read_heads(p, outs.embeds, outs.hidden))
    import dexter_mlx
    res = {"dtype": a.dtype, "src": a.src, "dexter_mlx_path": dexter_mlx.__file__, "load_s": load_s, "seq_len": int(embeds.shape[1]),
           "frame_grid": [inp.frame.height, inp.frame.width], "fovea_grid": [inp.fovea.height, inp.fovea.width],
           "e2e_per_fire": e2e, "e2e_all": {"n": len(allx), "p50": pct(allx, 50), "p95": pct(allx, 95), "hz_p50": 1e3 / pct(allx, 50)},
           "peak_mem_gib": peak, "components_ms_median": comp,
           "mlx": mx.__version__, "torch": torch.__version__, "device": str(mx.default_device())}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
