"""Octave evaluator for one Dexter candidate bundle. Run from server/ with ``uv run``.

    uv run python ../octave_work/bench_dexter.py --artifact BUNDLE --mode tier_s
    uv run python ../octave_work/bench_dexter.py --artifact BUNDLE --mode tier_b --seed 7

A bundle is text: ``#%octave-bundle v1``, ``#%config {json Tuning}``, then ``#%file <relpath>`` sections
holding the full candidate ``dexter_mlx`` package and ``dexter_server/mlx_runner.py``. The bundle is
unpacked to a temp dir that goes first on ``sys.path``; the overlay mlx_runner is registered as
``dexter_server.mlx_runner`` so the rest of upstream ``dexter_server`` is unchanged.

Timing contract: 5 warmups per fixture fire outside the timer, then 20 timed ``runner.run(fire)`` per
fire; ``run`` ends in ``mx.eval`` plus host copies of every output, so each sample is synchronized.
Tier-B rotates the fire order by seed. The last stdout line is the Octave JSON measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent / "server"
UPSTREAM = HERE / "upstream_src"
WARMUP, RUNS, POINTER_PX = 5, 20, 2.0


def unpack(bundle: bytes, root: Path) -> dict:
    text = bundle.decode()
    lines = text.split("\n")
    if lines[0] != "#%octave-bundle v1" or not lines[1].startswith("#%config "):
        raise ValueError("not an octave bundle")
    config = json.loads(lines[1][len("#%config "):])
    files = re.split(r"^#%file (.+)$", "\n".join(lines[2:]), flags=re.M)
    for rel, body in zip(files[1::2], files[2::2]):
        rel = rel.strip()
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"bad bundle path {rel}")
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body[1:] if body.startswith("\n") else body)
    return config


def load_upstream(dtype: str):
    """Unmodified upstream server/src runner (the bundle's overlay is ignored): the labelled stock reference."""
    sys.path.insert(0, str(UPSTREAM))  # `git archive HEAD server/src`: the worktree's server/src carries the port
    sys.path.insert(1, str(SERVER))
    import mlx.core as mx
    import dexter_mlx
    import dexter_server
    from dexter_server.config import CAPTURE_SIZES
    from dexter_server.mlx_runner import MlxRunner
    from dexter_server.runner import download_model_dir

    for module in (dexter_mlx, dexter_server):
        assert Path(module.__file__).resolve().is_relative_to(UPSTREAM.resolve()), module.__file__
    return MlxRunner.load(download_model_dir(), {"bf16": mx.bfloat16, "fp32": mx.float32}[dtype], CAPTURE_SIZES)


def load_runner(overlay: Path, config: dict):
    if "upstream" in config:
        return load_upstream(config["upstream"])
    sys.path.insert(0, str(overlay))
    sys.path.insert(1, str(SERVER))
    for name in [m for m in sys.modules if m.split(".")[0] in ("dexter_mlx", "dexter_server")]:
        del sys.modules[name]
    import dexter_mlx  # noqa: F401  (the overlay copy)
    import dexter_server

    assert Path(dexter_mlx.__file__).resolve().is_relative_to(overlay.resolve()), dexter_mlx.__file__
    spec = importlib.util.spec_from_file_location("dexter_server.mlx_runner", overlay / "dexter_server" / "mlx_runner.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["dexter_server.mlx_runner"] = module
    dexter_server.mlx_runner = module
    spec.loader.exec_module(module)
    from dexter_mlx import tuning
    from dexter_server.config import CAPTURE_SIZES
    from dexter_server.runner import download_model_dir

    settings = tuning.Tuning.from_dict(config)
    return module.MlxRunner.load(download_model_dir(), settings.mx_dtype, CAPTURE_SIZES, settings=settings)


def gpu_util() -> float:
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True,
                             timeout=5).stdout
        found = re.search(r'"Device Utilization %"=(\d+)', out)
        return float(found.group(1)) if found else -1.0
    except Exception:
        return -1.0


def fixtures(runner) -> tuple[dict, list]:
    from dexter_server.runner import decode_jpeg_chw
    from tests.support import PARITY_FIXTURES, load_parity_fire

    expected = json.loads((PARITY_FIXTURES / "results_mlx.json").read_text())
    fires = [load_parity_fire(i) for i in range(len(expected))]
    per, worst, status_ok, gesture_ok = [], 0.0, 0, 0
    for fire, want in zip(fires, expected):
        got = runner.run(fire)
        _, h, w = decode_jpeg_chw(fire.jpegs[-1]).shape
        gap = np.abs(np.asarray(got.pointer_xy) - np.asarray(want["pointer_xy"])) * (w, h)
        s_ok = int(np.argmax(got.task_status) == np.argmax(want["task_status"]))
        g_ok = int(np.array_equal(np.asarray(got.actions)[:, 2:], np.asarray(want["actions"])[:, 2:]))
        per.append({"gap_px": [float(gap[0]), float(gap[1])], "status_ok": s_ok, "gesture_ok": g_ok})
        worst, status_ok, gesture_ok = max(worst, float(gap.max())), status_ok + s_ok, gesture_ok + g_ok
    return {"fixture_max_px": worst, "fixture_status_ok": status_ok, "fixture_gesture_ok": gesture_ok,
            "per_fire": per}, fires


def timing(runner, fires, seed: int) -> dict:
    order = list(range(len(fires)))
    shift = seed % len(order)
    order = order[shift:] + order[:shift]
    samples = []
    for i in order:
        for _ in range(WARMUP):
            runner.run(fires[i])
        for _ in range(RUNS):
            t = time.perf_counter()
            runner.run(fires[i])
            samples.append((time.perf_counter() - t) * 1e3)
    return {"p50": float(np.percentile(samples, 50)), "p95": float(np.percentile(samples, 95)),
            "min": float(min(samples)), "n": len(samples)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--mode", choices=("tier_s", "tier_b", "fixtures"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args()
    bundle = Path(args.artifact).read_bytes()
    sha = hashlib.sha256(bundle).hexdigest()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            config = unpack(bundle, Path(tmp))
            gpu_before = gpu_util()
            runner = load_runner(Path(tmp), config)
            fix, fires = fixtures(runner)
            if args.mode == "fixtures":
                print(json.dumps({"ok": True, "config": config, **fix}))
                return
            times = timing(runner, fires, args.seed)
            metrics = {k: v for k, v in fix.items() if k != "per_fire"}
            metrics.update({"p50_ms": times["p50"], "p95_ms": times["p95"], "min_ms": times["min"],
                            "hz_p50": 1e3 / times["p50"], "gpu_util_before": gpu_before,
                            "gpu_util_after": gpu_util()})
            detail = {"per_fire": fix["per_fire"], "timing": times}
            if args.mode == "tier_s":
                sys.path.insert(0, str(HERE))
                import dexter_cua_eval

                suite, manifest_sha = dexter_cua_eval.load_frozen_suite()
                phase2 = dexter_cua_eval.score_suite(runner, suite)
                metrics.update({k: float(v) for k, v in phase2["summary"].items()})
                metrics["p2_total_correct"] = sum(metrics[k] for k in (
                    "p2_ground_hits", "p2_closed_loop_success", "p2_stop_correct", "p2_prompt_hits"))
                detail["phase2_manifest_sha256"] = manifest_sha
                detail["phase2"] = phase2
        if args.out:
            Path(args.out).write_text(json.dumps({"bundle_sha256": sha, "config": config, "metrics": metrics,
                                                  **detail}, indent=1, default=float))
        descriptor = {"target": f"upstream-{config['upstream']}"} if "upstream" in config else {"target": "dtype={dtype}|q{quant_bits}g{quant_group}|{gdn_kernel}".format(
            **{"quant_bits": 0, "quant_group": 64, "gdn_kernel": "serial", "dtype": "bf16", **config})}
        print(json.dumps({"ok": True, "value": times["p50"], "descriptor": descriptor, "metrics": metrics,
                          "bundle_sha256": sha}))
    except Exception as exc:  # fail closed: Octave reads ok=false as a failed measurement
        print(json.dumps({"ok": False, "detail": f"{type(exc).__name__}: {exc}", "bundle_sha256": sha}))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
