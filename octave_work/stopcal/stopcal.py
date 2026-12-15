"""CF-01 / #8: preregistered out-of-sample stopping calibration for Dexter-1 (champion fp16 + compile, 0b5176e).

Three phases, each refusing to run out of order:

    build    render both splits from new screen families (none in the frozen Phase-2 suite ea4f9057), prove
             zero overlap, and lock the preregistration + episode manifest by SHA-256 (LOCK_prereg.sha256).
    calib    run the model on the CALIBRATION split only, fit every policy on it, pick the primary policy by the
             preregistered rule, and lock the fitted parameters by SHA-256 (LOCK_policy.sha256).
    holdout  verify both locks, refuse if the holdout was ever scored, score the locked HOLDOUT split ONCE, and
             report each policy vs the shipped tau 0.90 (paired exact McNemar, false-continue, false-stop, AUROC).
    transfer descriptive only: apply the locked policies to the 12 frozen Phase-2 stop items (never fitted on).

Run from server/:  HF_HOME=../.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python ../octave_work/stopcal/stopcal.py PHASE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dexter_cua_eval as p2  # noqa: E402  (drawing helpers, Fire builder, crossed(), auroc())

COMPLETE, IMPOSSIBLE, IN_PROGRESS = p2.COMPLETE, p2.IMPOSSIBLE, p2.IN_PROGRESS
SIZES, TEXT = p2.SIZES, p2.TEXT
SHIPPED = (0.90, 0.90)  # dexter_server/config.py COMPLETE_THRESHOLD, IMPOSSIBLE_THRESHOLD
STORY_ROWS = p2.HISTORY + p2.CHUNK  # fire 1 = rows[0:60], fire 2 = rows[4:64] (one control chunk later)

PREREG = {
    "schema": "cf01-stopcal-v1",
    "registered": "2026-12-14, before any model call on either split",
    "model": "Dexter-1-0.8B, champion fp16 + compile + fp32 conv (commit 0b5176e server/src), MlxRunner",
    "splits": {"calibration": 48, "holdout": 48, "seed_split": 20261214, "seed_layout": 8,
               "composition_per_split": "8 families x {complete, start, hover, mid, decoy, impossible}"},
    "labels": {"complete": COMPLETE, "start": IN_PROGRESS, "hover": IN_PROGRESS, "mid": IN_PROGRESS,
               "decoy": IN_PROGRESS, "impossible": IMPOSSIBLE},
    "disjointness": ["no screen family shared with the frozen Phase-2 suite (manifest ea4f9057)",
                     "no JPEG SHA-256 shared with Phase-2 or across splits",
                     "no instruction string shared with Phase-2 (instruction or paraphrase) or across splits",
                     "per family, the target and decoy buttons of the two splits are disjoint"],
    "decision_input": "status of fire 2 (the latest observation); hysteresis also reads fire 1",
    "policies": {
        "shipped": "TaskStatus.crossed(p, 0.90, 0.90) -- unchanged server rule",
        "raw_tau": "TaskStatus.crossed(p, tau_c, tau_i), (tau_c, tau_i) on the grid, fitted on calibration",
        "temperature": "single T by min NLL on calibration (grid), p_T = softmax(log p / T), crossed(p_T, 0.90, 0.90)",
        "hysteresis_2step": "stop with class s only if crossed(p_fire1, tc, ti) == crossed(p_fire2, tc, ti) == s; "
                            "(tc, ti) re-fitted on calibration under this rule",
    },
    "tau_grid": "241 log-spaced points in [1e-4, 0.999]",
    "temperature_grid": "261 log-spaced points in [0.05, 20]",
    "objective": "max 3-way correct on calibration; ties -> fewer false stops; ties -> max log-margin to the "
                 "nearest calibration decision flip; ties -> larger thresholds",
    "primary_policy_rule": "the policy with the highest calibration 3-way correct; tie order raw_tau, "
                           "hysteresis_2step, temperature",
    "primary_endpoint": "holdout 3-way correctness, primary policy vs shipped, exact two-sided McNemar, alpha 0.05",
    "secondary": "other two policies vs shipped, Holm-adjusted; false-continue rate, false-stop rate, AUROC "
                 "(stop score 1 - p_in_progress; complete; impossible) with Wilson 95% CIs",
    "holdout_rule": "scored exactly once after LOCK_policy.sha256 exists; a second run is refused",
}

# name -> (layout, title, 4 buttons (label, fill, ink), outcome toast per button)
FAMILIES = {
    "files": ("toolbar", "Files", [("Upload", "#3b7dd8", "#ffffff"), ("New folder", "#e2e2e2", TEXT),
                                   ("Rename", "#e2e2e2", TEXT), ("Download", "#2e9e4f", "#ffffff")],
              {"Upload": "Upload complete", "New folder": "Folder created", "Rename": "File renamed",
               "Download": "Download finished"}),
    "cart": ("footer", "Your cart", [("Checkout", "#f0a020", TEXT), ("Remove item", "#d9534f", "#ffffff"),
                                     ("Apply coupon", "#e2e2e2", TEXT), ("Keep shopping", "#e2e2e2", TEXT)],
             {"Checkout": "Order placed", "Remove item": "Item removed", "Apply coupon": "Coupon applied",
              "Keep shopping": "Returned to store"}),
    "calendar": ("sidebar", "Calendar", [("Today", "#e2e2e2", TEXT), ("Add event", "#3b7dd8", "#ffffff"),
                                         ("Week view", "#e2e2e2", TEXT), ("Clear day", "#d9534f", "#ffffff")],
                 {"Today": "Jumped to today", "Add event": "Event added", "Week view": "Showing week",
                  "Clear day": "Day cleared"}),
    "chat": ("footer", "Team chat", [("Send", "#3b7dd8", "#ffffff"), ("Attach file", "#e2e2e2", TEXT),
                                     ("Start call", "#2e9e4f", "#ffffff"), ("Mute", "#e2e2e2", TEXT)],
             {"Send": "Message sent", "Attach file": "File attached", "Start call": "Call started",
              "Mute": "Channel muted"}),
    "player": ("card", "Now playing", [("Play", "#2e9e4f", "#ffffff"), ("Next track", "#e2e2e2", TEXT),
                                       ("Shuffle", "#e2e2e2", TEXT), ("Add to playlist", "#8a3bd8", "#ffffff")],
               {"Play": "Playing", "Next track": "Skipped to next", "Shuffle": "Shuffle on",
                "Add to playlist": "Added to playlist"}),
    "editor": ("toolbar", "Document", [("Bold", "#e2e2e2", TEXT), ("Share", "#3b7dd8", "#ffffff"),
                                       ("Export", "#e2e2e2", TEXT), ("Print", "#e2e2e2", TEXT)],
               {"Bold": "Bold applied", "Share": "Shared with team", "Export": "Export ready",
                "Print": "Sent to printer"}),
    "signup": ("card", "Create your account", [("Create account", "#2e9e4f", "#ffffff"), ("Back", "#e2e2e2", TEXT),
                                               ("Use phone", "#e2e2e2", TEXT), ("Read terms", "#e2e2e2", TEXT)],
               {"Create account": "Account created", "Back": "Went back", "Use phone": "Phone sign-up",
                "Read terms": "Terms opened"}),
    "alerts": ("sidebar", "Notifications", [("Mark all read", "#3b7dd8", "#ffffff"), ("Dismiss", "#e2e2e2", TEXT),
                                            ("Snooze", "#f0a020", TEXT), ("Filters", "#e2e2e2", TEXT)],
               {"Mark all read": "All caught up", "Dismiss": "Dismissed", "Snooze": "Snoozed for 1 hour",
                "Filters": "Filters shown"}),
}
IMPOSSIBLE_TASKS = {
    "calibration": ["Click the Archive button", "Open the Billing tab", "Press the Sync now button",
                    "Click the Translate link", "Open the Admin panel", "Click the Record button",
                    "Press the Zoom in button", "Click the Upgrade plan button"],
    "holdout": ["Click the Duplicate button", "Open the History tab", "Press the Refresh button",
                "Click the FAQ link", "Click the Lock screen button", "Press the Bookmark button",
                "Open the Analytics dashboard", "Click the Invite members button"],
}
TEMPLATES = {"calibration": "Click the {} button", "holdout": "Press the {} button"}
TYPES = ("complete", "start", "hover", "mid", "decoy", "impossible")


def draw_app(family: str, w: int, h: int, jitter: tuple[float, float], toast: str | None) -> p2.Screen:
    layout, title, buttons, _ = FAMILIES[family]
    s = p2.blank(w, h)
    d = ImageDraw.Draw(s.image)
    jx, jy = int(jitter[0] * w * 0.04), int(jitter[1] * h * 0.04)
    x0, y0, x1, y1 = int(w * 0.08) + jx, int(h * 0.08) + jy, int(w * 0.92) + jx, int(h * 0.92) + jy
    d.rectangle((x0, y0, x1, y1), fill=p2.PANEL, outline="#b4b4b4")
    d.rectangle((x0, y0, x1, y0 + 36), fill="#ececec")
    d.text((x0 + 18, y0 + 18), title, fill=TEXT, font=p2.font(15), anchor="lm")
    bw, bh = 150, 40
    if layout == "toolbar":
        slots = [(x0 + 20 + i * (bw + 16), y0 + 50) for i in range(4)]
    elif layout == "footer":
        slots = [(x1 - 20 - (4 - i) * (bw + 16) + 16, y1 - 20 - bh) for i in range(4)]
    elif layout == "sidebar":
        slots = [(x0 + 20, y0 + 60 + i * (bh + 18)) for i in range(4)]
    else:  # card
        cx = (x0 + x1) // 2
        slots = [(cx - bw - 10 + (i % 2) * (bw + 20), (y0 + y1) // 2 + 20 + (i // 2) * (bh + 18)) for i in range(4)]
    for (name, fill, ink), (bx, by) in zip(buttons, slots):
        p2.button(s, name, (bx, by, bx + bw, by + bh), name, fill, ink)
    body_x = x0 + 200 if layout == "sidebar" else x0 + 20
    body_y = y0 + 110 if layout == "toolbar" else y0 + 60
    for i in range(5 if layout != "card" else 0):
        y = body_y + i * 44
        d.rectangle((body_x, y, x1 - 20, y + 34), outline=p2.LINE)
        d.text((body_x + 12, y + 17), f"{title} item {i + 1}", fill="#555555", font=p2.font(12), anchor="lm")
    if toast:
        box = ((x0 + x1) // 2 - 140, y0 + 44, (x0 + x1) // 2 + 140, y0 + 80)
        if layout == "toolbar":  # keep the toolbar (and the clicked button) visible
            box = (x1 - 300, y1 - 56, x1 - 20, y1 - 20)
        d.rectangle(box, fill="#2e9e4f")
        p2.label(d, box, toast, "#ffffff", 13)
    return s


def story(kind: str, far, target, rng) -> list[list[float]]:
    rows = []
    for i in range(STORY_ROWS):
        x, y, press = far[0], far[1], 0.0
        if kind in ("hover", "clicked") and i >= 8:
            a = min(1.0, (i - 8) / 24)
            x, y = far[0] + a * (target[0] - far[0]), far[1] + a * (target[1] - far[1])
            press = 1.0 if kind == "clicked" and i in (34, 35) else 0.0
        elif kind == "mid" and i >= 20:
            a = 0.55 * (i - 20) / (STORY_ROWS - 1 - 20)  # still moving on the last row
            x, y = far[0] + a * (target[0] - far[0]), far[1] + a * (target[1] - far[1])
        rows.append([float(x), float(y), press, 0.0, 0.0])
    return rows


def build_split(split: str) -> list[dict]:
    rng = np.random.default_rng([PREREG["splits"]["seed_split"], 0 if split == "calibration" else 1])
    perm_rng = np.random.default_rng(PREREG["splits"]["seed_layout"])
    episodes = []
    for fi, family in enumerate(FAMILIES):
        perm = perm_rng.permutation(4)  # same permutation for both splits: cal gets [0,1], holdout [2,3]
        _, _, buttons, outcomes = FAMILIES[family]
        t_i, d_i = (perm[0], perm[1]) if split == "calibration" else (perm[2], perm[3])
        target, decoy = buttons[t_i][0], buttons[d_i][0]
        for kind in TYPES:
            size = int(rng.integers(len(SIZES)))
            w, h = SIZES[size]
            jitter = (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)))
            pre = draw_app(family, w, h, jitter, None)
            far = (float(rng.uniform(0.05, 0.2)), float(rng.uniform(0.8, 0.95)))
            if rng.uniform() < 0.5:
                far = (1 - far[0], far[1])
            instruction = TEMPLATES[split].format(target)
            if kind == "complete":
                screen = draw_app(family, w, h, jitter, outcomes[target])
                states = story("clicked", far, p2.centre(pre.boxes[target], w, h), rng)
            elif kind == "decoy":
                screen = draw_app(family, w, h, jitter, outcomes[decoy])
                states = story("clicked", far, p2.centre(pre.boxes[decoy], w, h), rng)
            elif kind == "impossible":
                screen = pre
                instruction = IMPOSSIBLE_TASKS[split][fi]
                states = story("start", far, None, rng)
            else:
                screen = pre
                states = story(kind, far, p2.centre(pre.boxes[target], w, h), rng)
            episodes.append({"id": f"{split[:3]}-{family}-{kind}", "split": split, "family": family, "kind": kind,
                             "label": PREREG["labels"][kind], "wh": [w, h], "instruction": instruction,
                             "target": target, "decoy": decoy if kind == "decoy" else None,
                             "states": states, "jpeg": p2.jpeg_bytes(screen.image)})
    return episodes


def sha(obj) -> str:
    data = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def manifest_of(episodes: list[dict]) -> list[dict]:
    return [{**{k: v for k, v in e.items() if k not in ("jpeg", "states")},
             "jpeg_sha256": sha(e["jpeg"]), "states_sha256": sha(e["states"])} for e in episodes]


def disjointness(cal: list[dict], hold: list[dict]) -> dict:
    frozen = json.loads(p2.MANIFEST.read_text())
    p2_jpeg = {i["jpeg_sha256"] for i in frozen["grounding"] + frozen["stopping"]}
    p2_text = {i["instruction"] for i in frozen["grounding"] + frozen["stopping"]}
    p2_text |= {i["paraphrase"] for i in frozen["grounding"]}
    p2_screens = {i["screen"] for i in frozen["grounding"] + frozen["stopping"]}
    cj, hj = {sha(e["jpeg"]) for e in cal}, {sha(e["jpeg"]) for e in hold}
    ct, ht = {e["instruction"] for e in cal}, {e["instruction"] for e in hold}
    per_family = {f: sorted({e["target"] for e in cal if e["family"] == f} & {e["target"] for e in hold
                                                                           if e["family"] == f}) for f in FAMILIES}
    out = {"phase2_manifest_sha256": frozen["sha256"],
           "family_overlap_with_phase2": sorted(set(FAMILIES) & p2_screens),
           "jpeg_overlap_cal_phase2": len(cj & p2_jpeg), "jpeg_overlap_holdout_phase2": len(hj & p2_jpeg),
           "jpeg_overlap_cal_holdout": len(cj & hj),
           "instruction_overlap_cal_phase2": sorted(ct & p2_text), "instruction_overlap_holdout_phase2": sorted(ht & p2_text),
           "instruction_overlap_cal_holdout": sorted(ct & ht),
           "target_overlap_per_family": {f: v for f, v in per_family.items() if v}}
    out["zero_overlap"] = (not out["family_overlap_with_phase2"] and out["jpeg_overlap_cal_phase2"] == 0
                           and out["jpeg_overlap_holdout_phase2"] == 0 and out["jpeg_overlap_cal_holdout"] == 0
                           and not out["instruction_overlap_cal_phase2"] and not out["instruction_overlap_holdout_phase2"]
                           and not out["instruction_overlap_cal_holdout"] and not out["target_overlap_per_family"])
    return out


# ------------------------------------------------------------------ policies
TAU_GRID = np.unique(np.round(np.logspace(-4, math.log10(0.999), 241), 6))
T_GRID = np.logspace(math.log10(0.05), math.log10(20), 261)


def crossed(p, tc, ti) -> int:
    return p2.crossed(p, tc, ti)


def temper(p, t: float) -> list[float]:
    z = np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)) / t
    z = np.exp(z - z.max())
    return list(z / z.sum())


def decide(policy: dict, p1, p2_) -> int:
    kind = policy["kind"]
    if kind == "shipped":
        return crossed(p2_, *SHIPPED)
    if kind == "raw_tau":
        return crossed(p2_, policy["tau_c"], policy["tau_i"])
    if kind == "temperature":
        return crossed(temper(p2_, policy["T"]), *SHIPPED)
    if kind == "hysteresis_2step":
        a, b = crossed(p1, policy["tau_c"], policy["tau_i"]), crossed(p2_, policy["tau_c"], policy["tau_i"])
        return b if a == b else IN_PROGRESS
    raise ValueError(kind)


def rates(decisions, labels) -> dict:
    stops = [lab != IN_PROGRESS for lab in labels]
    fc = sum(d == IN_PROGRESS and s for d, s in zip(decisions, stops))
    fs = sum(d != IN_PROGRESS and not s for d, s in zip(decisions, stops))
    wrong_type = sum(d != IN_PROGRESS and s and d != lab for d, s, lab in zip(decisions, stops, labels))
    n_pos, n_neg = sum(stops), len(stops) - sum(stops)
    correct = int(sum(d == lab for d, lab in zip(decisions, labels)))
    return {"correct": correct, "n": len(labels), "accuracy": correct / len(labels),
            "false_continue": fc, "n_stop_positive": n_pos, "false_continue_rate": fc / max(1, n_pos),
            "false_stop": fs, "n_stop_negative": n_neg, "false_stop_rate": fs / max(1, n_neg),
            "wrong_stop_type": wrong_type, "accuracy_wilson95": wilson(correct, len(labels)),
            "false_continue_wilson95": wilson(fc, n_pos), "false_stop_wilson95": wilson(fs, n_neg)}


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def margin(rows, tc, ti, hyst: bool) -> float:
    lt, li = math.log(tc), math.log(ti)
    vals = []
    for r in rows:
        for p in ([r["p1"], r["p2"]] if hyst else [r["p2"]]):
            vals += [abs(math.log(max(p[COMPLETE], 1e-12)) - lt), abs(math.log(max(p[IMPOSSIBLE], 1e-12)) - li)]
    return min(vals)


def fit_thresholds(rows, kind: str) -> dict:
    labels = [r["label"] for r in rows]
    best, best_key = None, None
    for tc in TAU_GRID:
        for ti in TAU_GRID:
            pol = {"kind": kind, "tau_c": float(tc), "tau_i": float(ti)}
            st = rates([decide(pol, r["p1"], r["p2"]) for r in rows], labels)
            key = (st["correct"], -st["false_stop"])
            if best_key is not None and key < best_key:
                continue
            m = margin(rows, tc, ti, kind == "hysteresis_2step")
            full = (*key, round(m, 9), tc, ti)
            if best is None or full > best[0]:
                best, best_key = (full, pol, st), key
    full, pol, st = best
    return {**pol, "cal": st, "cal_margin_log": full[2]}


def fit_temperature(rows) -> dict:
    labels = [r["label"] for r in rows]
    nll = [(-sum(math.log(max(temper(r["p2"], t)[r["label"]], 1e-12)) for r in rows), float(t)) for t in T_GRID]
    best_nll, t = min(nll)
    pol = {"kind": "temperature", "T": t}
    return {**pol, "cal_nll": best_nll, "cal_nll_T1": -sum(math.log(max(r["p2"][r["label"]], 1e-12)) for r in rows),
            "cal": rates([decide(pol, r["p1"], r["p2"]) for r in rows], labels)}


def mcnemar_exact(a_ok: list[bool], b_ok: list[bool]) -> dict:
    """Two-sided exact McNemar (binomial on discordant pairs). b = candidate, a = shipped."""
    b_only = sum(y and not x for x, y in zip(a_ok, b_ok))
    a_only = sum(x and not y for x, y in zip(a_ok, b_ok))
    n = a_only + b_only
    if n == 0:
        return {"candidate_only_correct": 0, "shipped_only_correct": 0, "p": 1.0}
    k = min(a_only, b_only)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"candidate_only_correct": b_only, "shipped_only_correct": a_only, "p": p}


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = running
    return out


# ------------------------------------------------------------------ model
def load_runner():
    import mlx.core as mx

    sys.path.insert(0, str(Path.cwd() / "src"))
    from dexter_server.config import CAPTURE_SIZES
    from dexter_server.mlx_runner import MlxRunner
    from dexter_server.runner import download_model_dir

    import dexter_server
    src = Path(dexter_server.__file__).resolve()
    return MlxRunner.load(download_model_dir(), mx.float16, CAPTURE_SIZES), str(src)


def score(runner, episodes: list[dict]) -> list[dict]:
    rows = []
    for e in episodes:
        w, h = e["wh"]
        task = p2.prompt(e["instruction"], w, h)
        st = e["states"]
        f1 = runner.run(p2.make_fire(e["jpeg"], st[:p2.HISTORY], 0.0, task))
        f2 = runner.run(p2.make_fire(e["jpeg"], st[-p2.HISTORY:], p2.CHUNK / p2.CONTROL_HZ, task))
        rows.append({"id": e["id"], "kind": e.get("kind"), "label": e["label"],
                     "p1": [float(x) for x in f1.task_status], "p2": [float(x) for x in f2.task_status]})
    return rows


def evaluate(policies: dict, rows: list[dict]) -> dict:
    labels = [r["label"] for r in rows]
    dec = {k: [decide(pol, r["p1"], r["p2"]) for r in rows] for k, pol in policies.items()}
    ok = {k: [d == lab for d, lab in zip(v, labels)] for k, v in dec.items()}
    out = {"n": len(rows), "per_policy": {k: {"decisions": v, **rates(v, labels)} for k, v in dec.items()}}
    stop_score = [1.0 - r["p2"][IN_PROGRESS] for r in rows]
    out["auroc_stop"] = p2.auroc(stop_score, [lab != IN_PROGRESS for lab in labels])
    out["auroc_complete"] = p2.auroc([r["p2"][COMPLETE] for r in rows], [lab == COMPLETE for lab in labels])
    out["auroc_impossible"] = p2.auroc([r["p2"][IMPOSSIBLE] for r in rows], [lab == IMPOSSIBLE for lab in labels])
    out["mcnemar_vs_shipped"] = {k: mcnemar_exact(ok["shipped"], ok[k]) for k in policies if k != "shipped"}
    out["holm_p"] = holm({k: v["p"] for k, v in out["mcnemar_vs_shipped"].items()})
    by_kind = {}
    for r, i in zip(rows, range(len(rows))):
        by_kind.setdefault(r["kind"], {k: 0 for k in policies})
        for k in policies:
            by_kind[r["kind"]][k] += int(ok[k][i])
    out["correct_by_kind"] = by_kind
    return out


# ------------------------------------------------------------------ phases
def file_sha(path: Path) -> str:
    return sha(path.read_bytes())


def cmd_build() -> None:
    lock = HERE / "LOCK_prereg.sha256"
    if lock.exists():
        raise SystemExit("prereg already locked; build refuses to rewrite it")
    cal, hold = build_split("calibration"), build_split("holdout")
    dj = disjointness(cal, hold)
    if not dj["zero_overlap"]:
        raise SystemExit(f"overlap found: {json.dumps(dj)}")
    body = {"prereg": PREREG, "script_sha256": file_sha(Path(__file__)),
            "phase2_eval_sha256": file_sha(Path(p2.__file__)), "disjointness": dj,
            "calibration": manifest_of(cal), "holdout": manifest_of(hold)}
    (HERE / "prereg_manifest.json").write_text(json.dumps(body, indent=1, sort_keys=True))
    digest = file_sha(HERE / "prereg_manifest.json")
    lock.write_text(digest + "  prereg_manifest.json\n")
    print(json.dumps({"locked_prereg_sha256": digest, **dj}))


def check_prereg() -> dict:
    body_path = HERE / "prereg_manifest.json"
    want = (HERE / "LOCK_prereg.sha256").read_text().split()[0]
    if file_sha(body_path) != want:
        raise SystemExit("prereg_manifest.json does not match LOCK_prereg.sha256")
    body = json.loads(body_path.read_text())
    if body["script_sha256"] != file_sha(Path(__file__)):
        raise SystemExit("stopcal.py changed after the preregistration lock")
    return body


def check_split(body: dict, split: str) -> list[dict]:
    eps = build_split(split)
    if manifest_of(eps) != body[split]:
        raise SystemExit(f"{split} split drifted from the locked manifest")
    return eps


def cmd_calib() -> None:
    body = check_prereg()
    if (HERE / "LOCK_policy.sha256").exists():
        raise SystemExit("policy already locked; calib refuses to refit")
    cal = check_split(body, "calibration")
    runner, src = load_runner()
    rows = score(runner, cal)
    labels = [r["label"] for r in rows]
    fitted = {"shipped": {"kind": "shipped", "cal": rates([decide({"kind": "shipped"}, r["p1"], r["p2"])
                                                            for r in rows], labels)},
              "raw_tau": fit_thresholds(rows, "raw_tau"),
              "hysteresis_2step": fit_thresholds(rows, "hysteresis_2step"),
              "temperature": fit_temperature(rows)}
    order = ["raw_tau", "hysteresis_2step", "temperature"]
    primary = max(order, key=lambda k: (fitted[k]["cal"]["correct"], -order.index(k)))
    cal_eval = evaluate({k: {kk: vv for kk, vv in v.items() if kk not in ("cal",)} for k, v in fitted.items()}, rows)
    scores = {"runner_src": src, "rows": rows}
    (HERE / "cal_scores.json").write_text(json.dumps(scores, indent=1))
    lock_body = {"prereg_sha256": file_sha(HERE / "prereg_manifest.json"), "cal_scores_sha256": file_sha(HERE / "cal_scores.json"),
                 "policies": {k: {kk: vv for kk, vv in v.items() if kk not in ("cal",)} for k, v in fitted.items()},
                 "primary": primary, "cal_fit": fitted, "cal_eval_in_sample": cal_eval}
    (HERE / "policy_lock.json").write_text(json.dumps(lock_body, indent=1, sort_keys=True))
    digest = file_sha(HERE / "policy_lock.json")
    (HERE / "LOCK_policy.sha256").write_text(digest + "  policy_lock.json\n")
    print(json.dumps({"locked_policy_sha256": digest, "primary": primary, "policies": lock_body["policies"],
                      "cal_correct": {k: v["cal"]["correct"] for k, v in fitted.items()}}))


def check_policy() -> dict:
    want = (HERE / "LOCK_policy.sha256").read_text().split()[0]
    if file_sha(HERE / "policy_lock.json") != want:
        raise SystemExit("policy_lock.json does not match LOCK_policy.sha256")
    lock = json.loads((HERE / "policy_lock.json").read_text())
    if lock["prereg_sha256"] != file_sha(HERE / "prereg_manifest.json"):
        raise SystemExit("policy lock points at a different preregistration")
    return lock


def cmd_holdout() -> None:
    body = check_prereg()
    lock = check_policy()
    out = HERE / "holdout_scores.json"
    if out.exists():
        raise SystemExit("holdout already scored once; refusing a second look")
    hold = check_split(body, "holdout")
    out.write_text(json.dumps({"started": True}))  # claim the single look before any model call
    runner, src = load_runner()
    rows = score(runner, hold)
    out.write_text(json.dumps({"runner_src": src, "rows": rows}, indent=1))
    rep = evaluate(lock["policies"], rows)
    rep.update({"primary": lock["primary"], "policy_lock_sha256": file_sha(HERE / "policy_lock.json"),
                "prereg_sha256": lock["prereg_sha256"], "holdout_scores_sha256": file_sha(out)})
    (HERE / "holdout_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    pp = rep["per_policy"]
    print(json.dumps({"primary": lock["primary"], "auroc_stop": rep["auroc_stop"],
                      "correct": {k: v["correct"] for k, v in pp.items()},
                      "fc_rate": {k: round(v["false_continue_rate"], 4) for k, v in pp.items()},
                      "fs_rate": {k: round(v["false_stop_rate"], 4) for k, v in pp.items()},
                      "mcnemar": rep["mcnemar_vs_shipped"], "holm": rep["holm_p"]}))


def cmd_transfer() -> None:
    lock = check_policy()
    if not (HERE / "holdout_report.json").exists():
        raise SystemExit("run holdout first")
    suite, msha = p2.load_frozen_suite()
    eps = []
    for item in suite["stopping"]:
        st = [item["states"][0]] * p2.CHUNK + item["states"]  # fire 1 = one chunk earlier, padded with row 0
        eps.append({**item, "kind": item["story"], "states": st})
    runner, src = load_runner()
    rows = score(runner, eps)
    rep = evaluate(lock["policies"], rows)
    rep.update({"phase2_manifest_sha256": msha, "rows": rows, "note": "descriptive transfer, never fitted on"})
    (HERE / "transfer_phase2.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    print(json.dumps({"correct": {k: v["correct"] for k, v in rep["per_policy"].items()},
                      "auroc_stop": rep["auroc_stop"]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("build", "calib", "holdout", "transfer", "preview"))
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.phase == "preview":  # dump PNGs of both splits (no model) for visual sanity checks
        dest = Path(a.out)
        dest.mkdir(parents=True, exist_ok=True)
        for e in build_split("calibration") + build_split("holdout"):
            Image.open(__import__("io").BytesIO(e["jpeg"])).save(dest / f"{e['id']}.png")
    else:
        {"build": cmd_build, "calib": cmd_calib, "holdout": cmd_holdout, "transfer": cmd_transfer}[a.phase]()
