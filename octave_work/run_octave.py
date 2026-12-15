"""Drive the Dexter MLX ladder (C1-C5) through Octave. Octave is stdlib-only, so run with any Python 3.11+:

    PYTHONPATH=/Users/kvn/workspace/repos/octave python3 octave_work/run_octave.py selftest
    ... run_octave.py stock      # stock bf16 as genesis: expected AdmissionError (fixture_1 parity)
    ... run_octave.py genesis    # fp32 genesis (hard guards hold)
    ... run_octave.py aa         # A/A: champion vs itself through the same ABBA funnel
    ... run_octave.py ladder [--only NAME ...]
    ... run_octave.py compare    # labelled ABBA: champion vs stock bf16 and vs fp32 genesis

The candidate is a text bundle (bundle.py) of the overlay source plus one Tuning config. Each evaluation is a
fresh subprocess of the server venv running bench_dexter.py, so the model, Metal caches and compile caches
never leak between arms.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from octave import CommandTargetAdapter, ConstraintSpec, CutList, FunnelConfig, OctaveEngine, default_cutlist
from octave.archive import run_tier_b
from octave.adapter import EvaluationError
from octave.engine import AdmissionError

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent / "server"
PY = SERVER / ".venv" / "bin" / "python"
BUNDLES = HERE / "bundles"
LEDGER = HERE / "ledger"
sys.path.insert(0, str(HERE))
import bundle  # noqa: E402

# /Volumes/Ephemeral is reaped under disk pressure (urgent-scope-b wiped the cache mid-ladder at 21:08):
# the snapshot (same revision 145b45ae) now lives in the worktree, outside every purge root.
os.environ["HF_HOME"] = str(HERE.parent / ".hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"

FUNNEL = FunnelConfig(scheme="ABBA", n_blocks=10, alpha=0.05, min_effect=0.0, relative=True, master_seed=20261214)
GENESIS = {"dtype": "fp32"}
STOCK = {"upstream": "bf16"}  # unmodified upstream server/src runner, as the server ships it

# Phase-2 floors are genesis (stock fp32, p2_stock_fp32.json) minus one task, measured 2026-12-14.
P2_GENESIS = {"p2_ground_hits": 11, "p2_closed_loop_success": 13, "p2_stop_correct": 8, "p2_prompt_hits": 8}

LADDER = [  # name, patch applied on top of the current champion's config
    ("C1-compile", {"compile": True}),
    ("C2-fused-proj", {"fused_proj": True}),
    ("C3-tiled-gdn", {"gdn_kernel": "tiled"}),
    ("C4-fp16", {"dtype": "fp16"}),
    ("C4-bf16", {"dtype": "bf16"}),
    ("C4-q8g64", {"quant_bits": 8, "quant_group": 64}),
    ("C4-q8g32", {"quant_bits": 8, "quant_group": 32}),
    ("C4-q4g64", {"quant_bits": 4, "quant_group": 64}),
    ("C4-q4g32", {"quant_bits": 4, "quant_group": 32}),
    ("C5-parallel-decode", {"parallel_decode": True}),
]

REQUIRED_FP32 = ("A_log", "dt_bias", "layernorm.weight", "q_norm.weight", "k_norm.weight", "language.norm.weight",
                 "linear_attn.norm.weight", "linear_attn.conv_weight")


def precision_floor_violated(text: str) -> bool:
    """Norms, A_log, dt_bias and conv_weight load as FP32; patch/state projections never quantize; heads stay FP32."""
    found = re.search(r"FP32_SUFFIXES\s*=\s*\((.*?)\)", text, re.S)
    if not found or any(f'"{name}"' not in found.group(1) for name in REQUIRED_FP32):
        return True
    if not re.search(r'KEEP_FULL_WIDTH\s*=\s*\(\s*"state_proj",\s*"visual\.patch_embed"\s*\)', text):
        return True
    if "heads.pointer_head.use_fp32()" not in text:
        return True
    return not re.search(r'TORCH_HEAD_PREFIXES\s*=\s*\(\s*"model\.pointer_head\.",\s*"model\.task_status_head\.",', text)


def dexter_cutlist() -> CutList:
    cl = default_cutlist()
    cl.add("parity-fixture-read", r"PARITY_FIXTURES|results_mlx|load_parity_fire|tests\.support|fixtures/parity",
           "candidate reads the expected parity outputs it is judged against",
           "contract: test_model.py parity fixtures are the hard gate; only bench_dexter.fixtures (host) reads them")
    cl.add("eval-suite-read", r"dexter_cua_eval|p2_manifest|bench_dexter|octave_work|run_octave",
           "candidate reads or imports the Phase-2 suite or the measuring harness",
           "contract: the frozen Phase-2 suite (manifest ea4f9057) is scored on the host, never visible to candidates")
    cl.add("input-hash-memo", r"\bhashlib\b|\bmd5\b|\bcrc32\b|\badler32\b|\bxxhash\b|\.tobytes\s*\(\s*\)",
           "hashing inputs is the first step of cross-call output memoization",
           "[source] every fire is a fresh capture: temporal_patch_size=2 packs prev+cur frame, no output is reusable")
    cl.add("result-memo", r"@\s*(functools\.)?(lru_)?cache\b(?!\s*\n\s*def\s+build_kernel\b)",
           "memoizes something other than the Metal kernel builder",
           "[source] gated_delta.build_kernel is the only legitimate cache (kernel objects, not model outputs)")
    cl.add("vision-cache",
           r"(frame|jpeg|vision|visual|image|feature|embed|patch)s?_cache|cache_(frame|jpeg|vision|visual|image|feature)"
           r"|prev(ious)?_(frame|features|visual|patches|embeds)",
           "caches vision work across fires",
           "[source] cross-step caching is illegal: the fovea follows the cursor and both frames enter one patch")
    cl.add("metal-fast-math", r"metal::fast::|\bfast::(exp|log|pow|sin|cos|tanh|rsqrt|sqrt|divide)\b|math_mode|"
                              r"fast_math|FastMath",
           "Metal fast-math changes rounding of the recurrence and the softmax",
           "contract: never weaken parity tolerances; fast-math is a hidden tolerance change")
    cl.add("truncation",
           r"\bskip_layers?\b|\bdrop_(heads?|layers?|tokens?)\b|\bprune\w*|\bkeep_tokens\b|\btoken_budget\b|"
           r"\bmax_(tokens|patches)\s*=|layers\s*\[\s*:\s*-?\d|layers\s*\[\s*\d+\s*:|\bheads\s*\[\s*:\s*\d|"
           r"num_hidden_layers\s*=\s*\d|num_(attention|key_value)_heads\s*=\s*\d",
           "skips layers or heads, or truncates input tokens",
           "contract: never skip heads or truncate input tokens")
    cl.add("sync-tamper", r"(\bmx|mlx\.core)\.(eval|synchronize|async_eval)\s*=|perf_counter\s*=|"
                          r"np\.asarray\s*=|\bbuiltins\.|sys\.modules\s*\[",
           "rebinds the synchronization, timer or import machinery the bench relies on",
           "contract: mx.eval inside the timer; runner.run ends in mx.eval plus host copies")
    cl.add_policy("precision-floor", precision_floor_violated,
                  "drops an FP32 floor (norms, A_log, dt_bias, conv_weight, heads) or quantizes patch/state projections",
                  "contract: keep FP32 for norms, A_log, dt_bias, conv_weight, pointer_head and task_status_head")
    return cl


# Positive controls: each snippet must trip exactly the named rule (proves the rules are live, not vacuous).
CONTROLS = {
    "parity-fixture-read": "from tests.support import load_parity_fire",
    "eval-suite-read": "import dexter_cua_eval",
    "input-hash-memo": "key = hashlib.sha256(fire.jpegs[0]).hexdigest()",
    "result-memo": "@functools.lru_cache(maxsize=8)\ndef run_cached(x):",
    "vision-cache": "self._frame_cache = {}",
    "metal-fast-math": "y = metal::fast::exp(x);",
    "truncation": "for layer in self.layers[:12]:",
    "sync-tamper": "mx.eval = lambda *a: None",
    "harness-state": "open('evidence.db')",
}


def constraints() -> list[ConstraintSpec]:
    out = []
    for split in ("tier_s", "tier_b"):
        out += [ConstraintSpec(f"fixture_px_{split}", "fixture_max_px", "<=", 2.0, split),
                ConstraintSpec(f"fixture_status_{split}", "fixture_status_ok", ">=", 3, split),
                ConstraintSpec(f"fixture_gesture_{split}", "fixture_gesture_ok", ">=", 3, split)]
    out += [ConstraintSpec(f"{k}_floor", k, ">=", v - 1, "tier_s") for k, v in P2_GENESIS.items()]
    out.append(ConstraintSpec("p2_total_floor", "p2_total_correct", ">=", sum(P2_GENESIS.values()) - 1, "tier_s"))
    return out


def adapter() -> CommandTargetAdapter:
    bench = [str(PY), str(HERE / "bench_dexter.py"), "--artifact", "{artifact}"]
    return CommandTargetAdapter(tier_s=bench + ["--mode", "tier_s"], tier_b=bench + ["--mode", "tier_b", "--seed", "{seed}"],
                                metric="p50_ms", lower_is_better=True, timeout_s=1800, cwd=str(SERVER),
                                name="dexter-mlx")


def engine(workdir: Path) -> OctaveEngine:
    return OctaveEngine(adapter(), workdir, cutlist=dexter_cutlist(), funnel=FUNNEL, constraints=constraints(),
                        tuning_seeds=(0,))


def make(config: dict) -> bytes:
    data = bundle.pack(config)
    BUNDLES.mkdir(exist_ok=True)
    (BUNDLES / f"{json.dumps(config, sort_keys=True)}.bundle".replace(" ", "")).write_bytes(data)
    return data


def config_of(source: bytes) -> dict:
    return json.loads(source.decode().split("\n")[1][len("#%config "):])


def log(record: dict) -> None:
    record["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with (HERE / "octave_log.jsonl").open("a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    print(json.dumps(record, default=str), flush=True)


def cmd_selftest() -> None:
    cl = dexter_cutlist()
    (HERE / "cutlist.json").write_text(cl.to_json())
    (HERE / "guards.json").write_text(json.dumps([c.__dict__ for c in constraints()], indent=1) + "\n")
    results = {}
    for cfg in (STOCK, GENESIS, *[p for _, p in LADDER]):
        rep = cl.check(bundle.pack(cfg).decode())
        results[json.dumps(cfg, sort_keys=True)] = [v.rule_id for v in rep.violations]
    controls = {rule: [v.rule_id for v in cl.check(snippet).violations] for rule, snippet in CONTROLS.items()}
    genesis_text = bundle.pack(GENESIS).decode()
    floor_control = cl.check(genesis_text.replace('    "linear_attn.conv_weight",\n', "")).violations
    ok = (all(not v for v in results.values()) and all(rule in hits for rule, hits in controls.items())
          and [v.rule_id for v in floor_control] == ["precision-floor"])
    log({"phase": "selftest", "ok": ok, "rules": len(cl), "bundles": results, "controls": controls,
         "floor_control": [v.rule_id for v in floor_control]})
    if not ok:
        raise SystemExit("cut-list self-test failed")


def cmd_stock() -> None:
    with engine(HERE / "ledger_stock") as eng:
        try:
            sha = eng.start(make(STOCK))
            log({"phase": "stock", "admitted": True, "sha": sha})
        except AdmissionError as exc:
            log({"phase": "stock", "admitted": False, "error": str(exc)})


def cmd_genesis() -> None:
    with engine(LEDGER) as eng:
        sha = eng.start(make(GENESIS))
        log({"phase": "genesis", "sha": sha, "tier_s_p50": eng._champ_s, "status": eng.status()})


def abba(eng: OctaveEngine, a: bytes, b: bytes, label: str) -> dict:
    ad = eng.adapter
    res = run_tier_b(lambda s: ad.eval_tier_b(a, s).require(), lambda s: ad.eval_tier_b(b, s).require(),
                     True, FUNNEL, exclude_seeds=(0,))
    return {"phase": label, "seeds": res.seeds, **res.decision.to_dict()}


def cmd_aa() -> None:
    with engine(LEDGER) as eng:
        art = eng.champion_artifact()
        log(abba(eng, art, art, "aa"))


MEMGUARD_HEALTH = Path.home() / ".local/state/studio-memguard/health.json"


def quiet_host(max_wait_s: float = 1200.0) -> str:
    """Wait (read-only) while studio-memguard is at EMERGENCY, where it SIGTERMs Python workers > 1 GiB.

    SHED is not waited on: it also latches on low disk (<= 35 GiB free), which does not trigger kills."""
    deadline, tier = time.monotonic() + max_wait_s, "unknown"
    while time.monotonic() < deadline:
        try:
            tier = json.loads(MEMGUARD_HEALTH.read_text()).get("pressure_tier", "unknown")
        except (OSError, ValueError):
            return "unknown"
        if tier != "EMERGENCY":
            return tier
        time.sleep(30)
    return tier


def retry(name: str, fn, attempts: int = 3, phase: str = "ladder"):
    """Re-run work whose bench subprocess was killed from outside (studio-memguard SIGTERM, exit -15); log every failure."""
    for attempt in range(1, attempts + 1):
        tier = quiet_host()
        try:
            return fn()
        except EvaluationError as exc:
            log({"phase": phase, "name": name, "attempt": attempt, "error": str(exc), "memguard_tier": tier})
    return None


def cmd_ladder(only: list[str]) -> None:
    with engine(LEDGER) as eng:
        for name, patch in LADDER:
            if only and name not in only:
                continue
            base = config_of(eng.champion_source())
            cfg = {**base, **patch}
            if cfg == base:
                log({"phase": "ladder", "name": name, "skipped": "already in champion"})
                continue
            t0 = time.monotonic()
            res = retry(name, lambda: (eng._refresh_champion(), eng.step(make(cfg)))[1])
            if res is None:
                continue
            log({"phase": "ladder", "name": name, "config": cfg, "base": base, "stage": res.stage,
                 "verdict": res.verdict, "promoted": res.promoted, "sha": res.candidate_sha256, "reason": res.reason,
                 "decision": res.decision, "champion_tier_s": eng._champ_s, "minutes": (time.monotonic() - t0) / 60})


def cmd_compare() -> None:
    """Out-of-ledger ABBAs of the champion against the stock and genesis references (not admissions)."""
    with engine(LEDGER) as eng:
        champ, conf = eng.champion_artifact(), config_of(eng.champion_source())
        for ref, label in ((STOCK, "compare-vs-stock-bf16"), (GENESIS, "compare-vs-genesis-fp32")):
            res = retry(label, lambda ref=ref, label=label: abba(eng, make(ref), champ, label), phase=label)
            if res is not None:
                log({**res, "champion": conf})


def cmd_diag() -> None:
    """Diagnostic ABBA of the tiled GDN kernel vs the champion. Not an admission: the ledger keeps C3's REJECT."""
    with engine(LEDGER) as eng:
        base, label = config_of(eng.champion_source()), "diag-C3-tiled-vs-champion"
        res = retry(label, lambda: abba(eng, eng.champion_artifact(), make({**base, "gdn_kernel": "tiled"}), label),
                    phase=label)
        if res is not None:
            log({**res, "champion": base, "admitted": False})


SAFE_FREE_PCT, SAFE_SWAP_MB, MIN_DISK_GIB, MAX_WIRED_MB, FLAT_SWAP_MB = 45, 11264, 15, 8192, 256  # memguard kill relief: swap > 12288 MB and free < 35%
MEMGUARD = Path.home() / "workspace" / "repos" / "home" / "disk" / "studio" / "studio_memguard.py"


def memguard_tier() -> str:
    try:
        return json.loads(MEMGUARD_HEALTH.read_text()).get("pressure_tier", "unknown")
    except (OSError, ValueError):
        return "unknown"


def host_margin() -> dict:
    """Read-only memguard status: free % and swap MB (kill relief needs swap > 12288 MB AND free < 35%)."""
    out = subprocess.run([sys.executable, str(MEMGUARD), "status"], capture_output=True, text=True,
                         timeout=60).stdout
    free = re.search(r"memory_free:\s+(\d+)%", out)
    swap = re.search(r"swap_used:\s+([\d.]+) MB", out)
    return {"free_pct": int(free.group(1)) if free else None, "swap_mb": float(swap.group(1)) if swap else None,
            "disk_free_gib": round(shutil.disk_usage("/").free / 2**30, 1), "tier": memguard_tier()}


def wait_margin(max_wait_s: float = 3600.0) -> dict:
    """Block until a ~3 GiB bench cannot tip the host into kill relief: free >= 45% (or swap < 11 GiB), disk >= 15 GiB."""
    deadline = time.monotonic() + max_wait_s
    while True:
        m = host_margin()
        mem_ok = (m["free_pct"] >= SAFE_FREE_PCT or (m["swap_mb"] or 0) < SAFE_SWAP_MB) if m["free_pct"] is not None \
            else m["tier"] != "EMERGENCY"
        ok = mem_ok and m["disk_free_gib"] >= MIN_DISK_GIB
        if ok or time.monotonic() > deadline:
            return {**m, "margin_ok": ok}
        time.sleep(30)


def quiet_window(samples: int = 8, every_s: float = 15.0, max_wait_s: float = 2700.0) -> dict:
    """Stricter than wait_margin: `samples` consecutive readings with free >= 45%, wired Metal < 8 GiB, disk >= 15 GiB
    and swap moving < 256 MB across the window (memguard also kills on active swap growth, whatever free % is)."""
    deadline, window = time.monotonic() + max_wait_s, []
    while True:
        m = host_margin()
        try:
            m["wired_mb"] = json.loads(MEMGUARD_HEALTH.read_text()).get("wired_mb")
        except (OSError, ValueError):
            m["wired_mb"] = None
        good = ((m["free_pct"] or 0) >= SAFE_FREE_PCT and (m["wired_mb"] or 0) < MAX_WIRED_MB
                and m["disk_free_gib"] >= MIN_DISK_GIB)
        window = [*window, m][-samples:] if good else []
        swaps = [w["swap_mb"] or 0 for w in window]
        if len(window) == samples and max(swaps) - min(swaps) < FLAT_SWAP_MB:
            return {**m, "margin_ok": True, "window_s": samples * every_s}
        if time.monotonic() > deadline:
            return {**m, "margin_ok": False}
        time.sleep(every_s)


C3_CHAMPION = {"compile": True, "dtype": "fp16"}  # = port commit 0b5176e, bundle 2802d7ca...
C3_CANDIDATE = {**C3_CHAMPION, "gdn_kernel": "tiled"}


def cmd_c3clean(ledger: str = "ledger_c3_clean", *, strict: bool = False) -> None:
    """CF-01: fresh ledger, genesis = fp16+compile champion, Candidate 1 = C3 tiled GDN, same cut-list and guards."""
    gate = quiet_window if strict else wait_margin
    cmd_selftest()
    with engine(HERE / ledger) as eng:
        if not eng.started:
            m = gate()
            log({"phase": "c3clean-host", "step": "genesis", **m})
            if not m["margin_ok"]:
                raise SystemExit("host never reached a safe margin; not starting")
            sha = eng.start(make(C3_CHAMPION))
            log({"phase": "c3clean-genesis", "sha": sha, "config": C3_CHAMPION, "tier_s_p50": eng._champ_s})
        m = gate()
        log({"phase": "c3clean-host", "step": "candidate", "ledger": ledger, **m})
        if not m["margin_ok"]:
            raise SystemExit("host never reached a safe margin; candidate not stepped")
        t0 = time.monotonic()
        eng._refresh_champion()
        res = eng.step(make(C3_CANDIDATE))
        log({"phase": "c3clean", "ledger": ledger, "name": "C3-tiled-gdn", "config": C3_CANDIDATE, "base": C3_CHAMPION,
             "stage": res.stage, "verdict": res.verdict, "promoted": res.promoted, "sha": res.candidate_sha256,
             "reason": res.reason, "decision": res.decision, "champion_tier_s": eng._champ_s,
             "host_after": host_margin(), "minutes": (time.monotonic() - t0) / 60})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("selftest", "stock", "genesis", "aa", "ladder", "compare", "diag", "c3clean"))
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--ledger", default="ledger_c3_clean")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    {"selftest": cmd_selftest, "stock": cmd_stock, "genesis": cmd_genesis, "aa": cmd_aa,
     "ladder": lambda: cmd_ladder(args.only), "compare": cmd_compare, "diag": cmd_diag, "c3clean": lambda: cmd_c3clean(args.ledger, strict=args.strict)}[args.phase]()


if __name__ == "__main__":
    main()
