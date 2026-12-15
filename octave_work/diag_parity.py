"""Diagnose official parity fixtures: determinism, bf16 vs fp32, heatmap margins."""
import json, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))
from dexter_server.mlx_runner import MlxRunner
from dexter_server.runner import download_model_dir
from dexter_server.config import CAPTURE_SIZES
from dexter_model.episode import decode_jpeg_chw
from tests.support import PARITY_FIXTURES, load_parity_fire

EXPECTED = json.loads((PARITY_FIXTURES / "results_mlx.json").read_text())
md = download_model_dir()
out = {}
for name, dt in (("bf16", mx.bfloat16), ("fp32", mx.float32), ("fp16", mx.float16)):
    r = MlxRunner.load(md, dt, CAPTURE_SIZES)
    rows = []
    for i, want in enumerate(EXPECTED):
        fire = load_parity_fire(i)
        _, h, w = decode_jpeg_chw(fire.jpegs[-1]).shape
        gaps = []
        for rep in range(3):
            got = r.run(fire)
            gaps.append((np.abs(np.asarray(got.pointer_xy) - want["pointer_xy"]) * (w, h)).tolist())
        rows.append({"i": i, "wh": [w, h], "gaps": gaps, "pointer": list(got.pointer_xy), "want": want["pointer_xy"],
                     "status": list(got.task_status), "gest_ok": bool((np.asarray(got.actions)[:, 2:] == np.asarray(want["actions"])[:, 2:]).all())})
    out[name] = rows
    print(name, json.dumps(rows, indent=None)[:2000])
    del r
