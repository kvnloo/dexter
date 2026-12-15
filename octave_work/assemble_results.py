"""Collect every measured number for the Dexter x Octave run into dexter_octave_results.json (labels inline)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str):
    return json.loads((HERE / name).read_text())


def log_rows() -> list[dict]:
    return [json.loads(line) for line in (HERE / "octave_log.jsonl").read_text().splitlines() if line.strip()]


def speedup(mean: float) -> float:
    """Octave's paired diff is (t_ref - t_cand)/t_ref, so t_ref/t_cand = 1/(1 - mean)."""
    return 1.0 / (1.0 - mean)


def main(extra: dict) -> None:
    rows = log_rows()
    by_phase = {}
    for row in rows:
        by_phase.setdefault(row["phase"], []).append(row)
    ledger = list(csv.DictReader((HERE / "ledger/decision.tsv").open(), delimiter="\t"))
    steps = [r for r in ledger if r["split"] != "admission"]
    verdicts = {}
    for r in steps:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1

    def abba(phase: str) -> dict:
        r = [x for x in by_phase.get(phase, []) if "verdict" in x][-1]
        keys = ("verdict", "n", "mean", "ci_low", "ci_high", "p_value", "wins", "losses", "ties")
        out = {k: r[k] for k in keys}
        out.update({"speedup": speedup(r["mean"]), "speedup_ci": [speedup(r["ci_low"]), speedup(r["ci_high"])],
                    "label": "[measured] ABBA n=10 tier_b, Octave paired relative diff; speedup [inferred]"})
        return out

    champion = load("champion_tier_s.json")
    stock_prof, champ_prof = load("phase1_profile_stock_bf16_fresh.json"), load("phase1_profile_champion_fp16.json")
    results = {
        "model": "SteelmanLabs/Dexter-1-0.8B",
        "host": "Apple M5 Max, 36 GB, mlx 0.32.5, torch 2.10.0",
        "date": "2026-12-14",
        "budget_ms": 133.0,
        "stretch_ms": 50.0,
        "champion": {
            "config": champion["config"],
            "bundle_sha256": champion["bundle_sha256"],
            "tier_s": {"label": "[measured] 3 fires x (5 warmup + 20 timed), mx.eval inside timer",
                       **champion["metrics"], "per_fire": champion["per_fire"], "timing": champion["timing"]},
            "under_budget_133ms": champion["metrics"]["p95_ms"] < 133.0,
            "under_stretch_50ms": champion["metrics"]["p50_ms"] < 50.0,
        },
        "phase1_profiles": {
            "label": "[measured] profile_phase1.py, 5 warmup + 20 timed per fire, back to back on one host state",
            "stock_bf16_upstream": stock_prof,
            "champion_fp16_port": champ_prof,
        },
        "abba": {
            "champion_vs_stock_bf16": abba("compare-vs-stock-bf16"),
            "champion_vs_genesis_fp32": abba("compare-vs-genesis-fp32"),
            "diag_tiled_gdn_vs_champion_not_admitted": abba("diag-C3-tiled-vs-champion"),
            "aa_control": abba("aa"),
        },
        "ledger": {
            "path": str(HERE / "ledger"),
            "decision_tsv_step_rows": len(steps),
            "verdicts": verdicts,
            "admissions": [r["candidate_sha256"] for r in ledger if r["split"] == "admission"],
            "rows": ledger,
            "ladder_log": by_phase.get("ladder", []),
            "stock_admission": by_phase.get("stock", []),
            "genesis": by_phase.get("genesis", []),
            "cutlist_selftest": [{k: v for k, v in r.items() if k != "bundles"} for r in by_phase.get("selftest", [])],
        },
        "phase2": {
            "label": "[measured] frozen suite, manifest sha in each record",
            "stock_fp32": load("p2_stock_fp32.json"),
            "stock_bf16": load("p2_stock_bf16.json"),
            "champion_fp16": champion["phase2"],
            "champion_manifest_sha256": champion["phase2_manifest_sha256"],
        },
        "infra_incidents": [r for r in rows if "error" in r],
        **extra,
    }
    text = json.dumps(results, indent=1, default=float) + "\n"
    for out in sys.argv[2:]:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "dexter_octave_results.json").write_text(text)
    print(len(text), "bytes")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
