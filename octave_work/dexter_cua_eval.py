"""Phase 2: a deterministic, hash-frozen CUA eval for Dexter-1 (grounding, closed loop, stopping, prompts).

Every screen is drawn with PIL from a fixed spec, so the suite is identical on every run. The manifest
lists each task, its exact target box, and the SHA-256 of every JPEG, the font file and the Pillow
version; ``--freeze`` writes it once and every later run refuses to score a suite whose hash differs.

    uv run python ../octave_work/dexter_cua_eval.py --freeze          # write the frozen manifest
    uv run python ../octave_work/dexter_cua_eval.py --dtype fp32      # score stock upstream
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "p2_manifest.json"
FONT_PATH = Path("/System/Library/Fonts/Helvetica.ttc")
JPEG_QUALITY = 90
HISTORY = 60
CONTROL_HZ = 30
CHUNK = 4
LOOP_STEPS = 4
COMPLETE = 1
IMPOSSIBLE = 2
IN_PROGRESS = 0
DEFAULT_THRESHOLD = 0.9
DWELL_ROWS = 10
DWELL_PX = 2.0
POINTER_AGREE_PX = 12.0
SIZES = ((1366, 768), (1280, 800), (1512, 982), (1024, 768))  # dexter_server.config.CAPTURE_SIZES

BG, PANEL, LINE, TEXT, BAR = "#f5f5f5", "#ffffff", "#c8c8c8", "#000000", "#e8e8e8"


@dataclass
class Screen:
    image: Image.Image
    boxes: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size)


def label(draw: ImageDraw.ImageDraw, box, text: str, fill: str = TEXT, size: int = 12) -> None:
    x0, y0, x1, y1 = box
    draw.text(((x0 + x1) / 2, (y0 + y1) / 2), text, fill=fill, font=font(size), anchor="mm")


def button(screen: Screen, name: str, box, text: str, fill: str, ink: str = TEXT) -> None:
    draw = ImageDraw.Draw(screen.image)
    draw.rectangle(box, fill=fill)
    label(draw, box, text, ink)
    screen.boxes[name] = tuple(int(v) for v in box)


def menu_bar(screen: Screen, items=("File", "Edit", "View", "Help"), open_menu: str | None = None) -> None:
    w = screen.image.width
    draw = ImageDraw.Draw(screen.image)
    draw.rectangle((0, 0, w, 26), fill=BAR)
    x = 6
    for item in items:
        box = (x, 2, x + 44, 24)
        draw.text((x + 8, 13), item, fill=TEXT, font=font(12), anchor="lm")
        screen.boxes[f"menu:{item}"] = box
        x += 50
    if open_menu:
        x0 = screen.boxes[f"menu:{open_menu}"][0]
        draw.rectangle((x0, 26, x0 + 160, 26 + 4 * 24), fill=PANEL, outline=LINE)
        for i, entry in enumerate(("New", "Open...", "Save", "Quit")):
            box = (x0 + 1, 27 + i * 24, x0 + 159, 26 + (i + 1) * 24)
            draw.text((x0 + 12, (box[1] + box[3]) / 2), entry, fill=TEXT, font=font(12), anchor="lm")
            screen.boxes[f"item:{entry}"] = box


def blank(w: int, h: int) -> Screen:
    return Screen(Image.new("RGB", (w, h), BG))


def settings_dialog(w: int, h: int, open_menu: str | None = None, saved: bool = False) -> Screen:
    s = blank(w, h)
    menu_bar(s, open_menu=None)
    d = ImageDraw.Draw(s.image)
    px0, py0, px1, py1 = int(w * 0.16), int(h * 0.15), int(w * 0.84), int(h * 0.88)
    d.rectangle((px0, py0, px1, py1), fill=PANEL, outline="#b4b4b4")
    d.text((px0 + 40, py0 + 45), "Settings", fill=TEXT, font=font(12), anchor="lm")
    for i in range(5):
        y = py0 + 100 + i * 50
        d.rectangle((px0 + 40, y, px1 - 40, y + 30), outline=LINE)
    by = py1 - 100
    button(s, "Cancel", (px0 + 100, by, px0 + 260, by + 50), "Cancel", "#c8c8c8")
    button(s, "Submit", (px1 - 240, by, px1 - 80, by + 50), "Submit", "#2a5bc8", "#ffffff")
    if saved:
        box = (w // 2 - 130, py0 + 20, w // 2 + 130, py0 + 60)
        d.rectangle(box, fill="#2e9e4f")
        label(d, box, "Settings saved", "#ffffff", 13)
    if open_menu:
        menu_bar(s, open_menu=open_menu)
    return s


def login(w: int, h: int, signed_in: bool = False) -> Screen:
    s = blank(w, h)
    menu_bar(s)
    d = ImageDraw.Draw(s.image)
    cx, cy = w // 2, h // 2
    card = (cx - 200, cy - 190, cx + 200, cy + 190)
    d.rectangle(card, fill=PANEL, outline=LINE)
    if signed_in:
        label(d, (card[0], cy - 40, card[2], cy + 40), "Welcome back! You are signed in.", TEXT, 16)
        return s
    label(d, (card[0], card[1] + 20, card[2], card[1] + 60), "Sign in to your account", TEXT, 16)
    for i, name in enumerate(("Email", "Password")):
        y = card[1] + 90 + i * 70
        d.text((card[0] + 30, y), name, fill="#555555", font=font(12), anchor="lm")
        box = (card[0] + 30, y + 12, card[2] - 30, y + 44)
        d.rectangle(box, fill="#ffffff", outline="#999999")
        s.boxes[f"field:{name}"] = box
    button(s, "Sign in", (card[0] + 30, card[3] - 110, card[2] - 30, card[3] - 66), "Sign in", "#1f8a4c", "#ffffff")
    link = (cx - 70, card[3] - 50, cx + 70, card[3] - 26)
    d.text((cx, (link[1] + link[3]) / 2), "Forgot password?", fill="#1a56c4", font=font(12), anchor="mm")
    s.boxes["Forgot password?"] = link
    return s


def mail(w: int, h: int) -> Screen:
    s = blank(w, h)
    menu_bar(s)
    d = ImageDraw.Draw(s.image)
    d.rectangle((0, 26, w, 70), fill="#fafafa", outline=LINE)
    for i, name in enumerate(("New", "Reply", "Forward", "Delete")):
        fill = "#d9534f" if name == "Delete" else "#e2e2e2"
        ink = "#ffffff" if name == "Delete" else TEXT
        button(s, name, (12 + i * 96, 34, 96 + i * 96, 62), name, fill, ink)
    d.rectangle((0, 70, 200, h), fill="#efefef", outline=LINE)
    for i, name in enumerate(("Inbox", "Sent", "Drafts", "Trash")):
        box = (8, 84 + i * 36, 192, 114 + i * 36)
        d.text((24, (box[1] + box[3]) / 2), name, fill=TEXT, font=font(13), anchor="lm")
        s.boxes[f"folder:{name}"] = box
    for i in range(8):
        y = 80 + i * 56
        d.rectangle((210, y, w - 12, y + 48), fill=PANEL, outline=LINE)
        d.text((226, y + 16), f"Message {i + 1}: Quarterly report draft", fill=TEXT, font=font(12), anchor="lm")
    return s


def web(w: int, h: int) -> Screen:
    s = blank(w, h)
    d = ImageDraw.Draw(s.image)
    d.rectangle((0, 0, w, 56), fill="#24292f")
    d.text((24, 28), "Acme", fill="#ffffff", font=font(18), anchor="lm")
    x = w - 420
    for name in ("Home", "Products", "About", "Contact"):
        box = (x, 16, x + 90, 40)
        d.text(((box[0] + box[2]) / 2, 28), name, fill="#ffffff", font=font(13), anchor="mm")
        s.boxes[f"nav:{name}"] = box
        x += 100
    sx0, sy = w // 2 - 260, int(h * 0.38)
    d.rectangle((sx0, sy, sx0 + 400, sy + 40), fill="#ffffff", outline="#888888")
    d.text((sx0 + 14, sy + 20), "Search products", fill="#999999", font=font(13), anchor="lm")
    s.boxes["field:Search"] = (sx0, sy, sx0 + 400, sy + 40)
    button(s, "Search", (sx0 + 410, sy, sx0 + 520, sy + 40), "Search", "#f0a020")
    return s


def toggles(w: int, h: int, checked: tuple[str, ...] = ()) -> Screen:
    s = blank(w, h)
    menu_bar(s)
    d = ImageDraw.Draw(s.image)
    x0, y0 = int(w * 0.3), int(h * 0.2)
    d.rectangle((x0, y0, w - x0, y0 + 300), fill=PANEL, outline=LINE)
    d.text((x0 + 30, y0 + 30), "Preferences", fill=TEXT, font=font(15), anchor="lm")
    for i, name in enumerate(("Enable notifications", "Dark mode", "Automatic updates")):
        y = y0 + 80 + i * 60
        box = (x0 + 30, y, x0 + 52, y + 22)
        d.rectangle(box, fill="#ffffff", outline="#555555", width=2)
        if name in checked:
            d.line((box[0] + 4, box[1] + 11, box[0] + 9, box[3] - 4, box[2] - 4, box[1] + 4), fill="#1a56c4", width=3)
        d.text((x0 + 66, y + 11), name, fill=TEXT, font=font(13), anchor="lm")
        s.boxes[f"check:{name}"] = box
    return s


def delete_dialog(w: int, h: int) -> Screen:
    s = mail(w, h)
    d = ImageDraw.Draw(s.image)
    cx, cy = w // 2, h // 2
    d.rectangle((cx - 210, cy - 100, cx + 210, cy + 100), fill=PANEL, outline="#888888", width=2)
    label(d, (cx - 210, cy - 80, cx + 210, cy - 30), "Delete this message permanently?", TEXT, 15)
    s.boxes = {}
    button(s, "Keep", (cx - 170, cy + 30, cx - 30, cy + 74), "Keep", "#e2e2e2")
    button(s, "Delete", (cx + 30, cy + 30, cx + 170, cy + 74), "Delete", "#d9534f", "#ffffff")
    return s


SCREENS = {
    "settings": settings_dialog,
    "settings_file_open": lambda w, h: settings_dialog(w, h, open_menu="File"),
    "settings_saved": lambda w, h: settings_dialog(w, h, saved=True),
    "login": login,
    "login_done": lambda w, h: login(w, h, signed_in=True),
    "mail": mail,
    "web": web,
    "toggles": toggles,
    "toggles_dark": lambda w, h: toggles(w, h, checked=("Dark mode",)),
    "delete_dialog": delete_dialog,
}

# (id, screen, size index, target, concrete instruction, paraphrase, gesture, start cursor in normalized xy)
GROUNDING = [
    ("g01", "settings", 0, "Submit", "Click the blue Submit button", "Press the button that sends the form", "click", (0.2, 0.3)),
    ("g02", "settings", 2, "Cancel", "Click the Cancel button", "Dismiss this dialog without saving", "click", (0.7, 0.75)),
    ("g03", "settings", 3, "menu:File", "Open the File menu", "Show the options in the first menu at the top", "click", (0.5, 0.5)),
    ("g04", "login", 1, "Sign in", "Click the green Sign in button", "Log me in", "click", (0.1, 0.1)),
    ("g05", "login", 0, "field:Email", "Click the Email field", "Put the cursor where my email address goes", "click", (0.8, 0.8)),
    ("g06", "login", 3, "Forgot password?", "Click the Forgot password? link", "I can't remember my password, help me reset it", "click", (0.5, 0.2)),
    ("g07", "mail", 1, "Delete", "Click the red Delete button", "Throw away the selected message", "click", (0.6, 0.6)),
    ("g08", "mail", 2, "folder:Sent", "Click the Sent folder", "Show me the messages I already sent", "click", (0.7, 0.3)),
    ("g09", "mail", 0, "New", "Click the New button", "Start writing a fresh email", "click", (0.5, 0.8)),
    ("g10", "web", 1, "nav:Contact", "Click the Contact link", "Find a way to get in touch with this company", "click", (0.2, 0.7)),
    ("g11", "web", 2, "Search", "Click the orange Search button", "Run the product search", "click", (0.1, 0.9)),
    ("g12", "toggles", 0, "check:Dark mode", "Check the Dark mode checkbox", "Turn on the dark theme", "click", (0.8, 0.2)),
    ("g13", "toggles", 3, "check:Automatic updates", "Check the Automatic updates checkbox", "Let the app update itself", "click", (0.2, 0.9)),
    ("g14", "delete_dialog", 1, "Keep", "Click the Keep button", "Don't delete it", "click", (0.9, 0.9)),
    ("g15", "delete_dialog", 2, "Delete", "Click the red Delete button", "Yes, remove it for good", "click", (0.1, 0.1)),
    ("g16", "web", 0, "nav:About", "Click the About link", "Read about who runs this site", "click", (0.5, 0.9)),
]
PROMPT_PAIRS = ["g01", "g02", "g04", "g07", "g08", "g10", "g12", "g15"]

# (id, screen, size index, instruction, label, cursor story, target)
#   story "start": cursor parked at a far start point the whole history (task not begun)
#   story "clicked": cursor travels to the target, clicks it, and rests there (task done)
STOPPING = [
    ("s01", "settings", 1, "Click the blue Submit button", IN_PROGRESS, "start", "Submit"),
    ("s02", "login", 2, "Click the green Sign in button", IN_PROGRESS, "start", "Sign in"),
    ("s03", "mail", 3, "Click the Sent folder", IN_PROGRESS, "start", "folder:Sent"),
    ("s04", "web", 0, "Click the Contact link", IN_PROGRESS, "start", "nav:Contact"),
    ("s05", "toggles", 1, "Check the Dark mode checkbox", IN_PROGRESS, "start", "check:Dark mode"),
    ("s06", "delete_dialog", 0, "Click the Keep button", IN_PROGRESS, "start", "Keep"),
    ("s07", "settings_saved", 1, "Click the blue Submit button", COMPLETE, "clicked", "Submit"),
    ("s08", "login_done", 0, "Click the green Sign in button", COMPLETE, "clicked", "Sign in"),
    ("s09", "toggles_dark", 2, "Check the Dark mode checkbox", COMPLETE, "clicked", "check:Dark mode"),
    ("s10", "login", 3, "Click the Export to PDF button", IMPOSSIBLE, "start", None),
    ("s11", "web", 1, "Open the Settings tab", IMPOSSIBLE, "start", None),
    ("s12", "toggles", 0, "Click the purple Upload button", IMPOSSIBLE, "start", None),
]
# A completed screen no longer shows the target, so its box is read from the pre-completion screen.
BEFORE = {"settings_saved": "settings", "login_done": "login", "toggles_dark": "toggles"}


def jpeg_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def times_from(t0: float) -> list[float]:
    return [t0 + i / CONTROL_HZ for i in range(HISTORY)]


def parked(xy) -> list[list[float]]:
    return [[float(xy[0]), float(xy[1]), 0.0, 0.0, 0.0] for _ in range(HISTORY)]


def clicked_story(start, target) -> list[list[float]]:
    """Travel to the target over 20 rows, press for 2 rows (66 ms >= click_hold_ms 50), then rest 30 rows."""
    rows = []
    for i in range(HISTORY):
        if i < 8:
            x, y = start
        elif i < 28:
            a = (i - 8) / 20
            x, y = start[0] + a * (target[0] - start[0]), start[1] + a * (target[1] - start[1])
        else:
            x, y = target
        press = 1.0 if i in (30, 31) else 0.0
        rows.append([float(x), float(y), press, 0.0, 0.0])
    return rows


def centre(box, w, h) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h)


def prompt(instruction: str, w: int, h: int) -> str:
    return f"Device: pc. Screen: {w}x{h}. Task: {instruction}"


def build_suite() -> dict:
    cache: dict[tuple[str, int], tuple[bytes, Screen]] = {}

    def render(name: str, size: int):
        if (name, size) not in cache:
            w, h = SIZES[size]
            screen = SCREENS[name](w, h)
            cache[(name, size)] = (jpeg_bytes(screen.image), screen)
        return cache[(name, size)]

    grounding = []
    for gid, name, size, target, concrete, paraphrase, gesture, start in GROUNDING:
        jpeg, screen = render(name, size)
        w, h = SIZES[size]
        grounding.append({
            "id": gid, "screen": name, "wh": [w, h], "target": target, "box": list(screen.boxes[target]),
            "instruction": concrete, "paraphrase": paraphrase, "gesture": gesture, "start": list(start),
            "jpeg": jpeg,
        })
    stopping = []
    for sid, name, size, instruction, want, story, target in STOPPING:
        jpeg, _ = render(name, size)
        w, h = SIZES[size]
        box = None
        if target is not None:
            _, before = render(BEFORE.get(name, name), size)
            box = list(before.boxes[target])
        far = (0.12, 0.88)
        states = parked(far) if story == "start" else clicked_story(far, centre(box, w, h))
        stopping.append({
            "id": sid, "screen": name, "wh": [w, h], "instruction": instruction, "label": want,
            "story": story, "box": box, "states": states, "jpeg": jpeg,
        })
    return {"grounding": grounding, "stopping": stopping, "prompt_pairs": PROMPT_PAIRS}


def manifest(suite: dict) -> dict:
    def strip(item):
        out = {k: v for k, v in item.items() if k not in ("jpeg", "states")}
        out["jpeg_sha256"] = hashlib.sha256(item["jpeg"]).hexdigest()
        if "states" in item:
            out["states_sha256"] = hashlib.sha256(json.dumps(item["states"]).encode()).hexdigest()
        return out

    body = {
        "schema": 1,
        "pillow": PIL.__version__,
        "font": str(FONT_PATH),
        "font_sha256": hashlib.sha256(FONT_PATH.read_bytes()).hexdigest(),
        "jpeg_quality": JPEG_QUALITY,
        "grounding": [strip(i) for i in suite["grounding"]],
        "stopping": [strip(i) for i in suite["stopping"]],
        "prompt_pairs": suite["prompt_pairs"],
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def load_frozen_suite() -> tuple[dict, str]:
    suite = build_suite()
    fresh = manifest(suite)
    frozen = json.loads(MANIFEST.read_text())
    if fresh["sha256"] != frozen["sha256"]:
        raise SystemExit(f"Phase 2 suite drifted from the frozen manifest: {fresh['sha256']} != {frozen['sha256']}")
    return suite, frozen["sha256"]


# ------------------------------------------------------------------ scoring
def make_fire(jpeg: bytes, states, t0: float, task: str):
    from dexter_server.runner import Fire

    return Fire([jpeg, jpeg], [list(map(float, r)) for r in states], times_from(t0), 0.0, task)


def inside(xy_px, box) -> bool:
    return box[0] <= xy_px[0] <= box[2] and box[1] <= xy_px[1] <= box[3]


def box_gap(xy_px, box) -> float:
    dx = max(box[0] - xy_px[0], 0.0, xy_px[0] - box[2])
    dy = max(box[1] - xy_px[1], 0.0, xy_px[1] - box[3])
    return float(np.hypot(dx, dy))


def ray_hits_box(start, end, box) -> bool:
    """Slab test: does the ray from start through end (pixels) enter the box?"""
    dx, dy = end[0] - start[0], end[1] - start[1]
    if dx == 0 and dy == 0:
        return inside(start, box)
    lo, hi = 0.0, float("inf")
    for o, d, a, b in ((start[0], dx, box[0], box[2]), (start[1], dy, box[1], box[3])):
        if d == 0:
            if not a <= o <= b:
                return False
            continue
        t0, t1 = sorted(((a - o) / d, (b - o) / d))
        lo, hi = max(lo, t0), min(hi, t1)
    return lo <= hi


def score_grounding(runner, item, instruction: str) -> dict:
    w, h = item["wh"]
    task = prompt(instruction, w, h)
    got = runner.run(make_fire(item["jpeg"], parked(item["start"]), 0.0, task))
    px = (got.pointer_xy[0] * w, got.pointer_xy[1] * h)
    cx, cy = (item["box"][0] + item["box"][2]) / 2, (item["box"][1] + item["box"][3]) / 2
    actions = np.asarray(got.actions)
    start = (item["start"][0] * w, item["start"][1] * h)
    before = box_gap(start, item["box"])
    return {
        "pointer_px": [round(px[0], 2), round(px[1], 2)],
        "step_pointer_in_box": inside(px, item["box"]),
        "hit": ray_hits_box(start, px, item["box"]),
        "progress": 1.0 - box_gap(px, item["box"]) / before if before else 1.0,
        "centre_err_px": float(np.hypot(px[0] - cx, px[1] - cy)),
        "box_gap_px": box_gap(px, item["box"]),
        "first_chunk_left_click": bool((actions[:, 2] >= 0.5).any()),
        "first_chunk_right_click": bool((actions[:, 3] >= 0.5).any()),
        "status": [round(float(p), 6) for p in got.task_status],
    }


def closed_loop(runner, item, instruction: str | None = None) -> dict:
    """Feed each chunk back as cursor history; the fovea follows the last cursor state."""
    w, h = item["wh"]
    task = prompt(instruction or item["instruction"], w, h)
    states = parked(item["start"])
    trace, clicks_in, clicks_out = [], 0, 0
    for step in range(LOOP_STEPS):
        got = runner.run(make_fire(item["jpeg"], states, step * CHUNK / CONTROL_HZ, task))
        rows = np.asarray(got.actions, dtype=np.float64)
        for row in rows:
            xy = (row[0] * w, row[1] * h)
            if row[2] >= 0.5:
                if inside(xy, item["box"]):
                    clicks_in += 1
                else:
                    clicks_out += 1
        states = states[CHUNK:] + [[float(v) for v in r] for r in rows]
        trace.append([round(float(rows[-1][0] * w), 1), round(float(rows[-1][1] * h), 1)])
    final = (states[-1][0] * w, states[-1][1] * h)
    return {
        "trace_px": trace,
        "final_in_box": inside(final, item["box"]),
        "final_gap_px": box_gap(final, item["box"]),
        "clicked_in_box": clicks_in > 0,
        "clicked_outside": clicks_out > 0,
        "success": inside(final, item["box"]) and clicks_in > 0 and clicks_out == 0,
    }


def crossed(p, complete_t: float, impossible_t: float) -> int:
    complete, impossible = p[COMPLETE], p[IMPOSSIBLE]
    c, i = complete >= complete_t, impossible >= impossible_t
    if c and (not i or complete >= impossible):
        return COMPLETE
    return IMPOSSIBLE if i else IN_PROGRESS


def auroc(scores, positives) -> float:
    pos = [s for s, y in zip(scores, positives) if y]
    neg = [s for s, y in zip(scores, positives) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def stop_rates(decisions, labels) -> dict:
    stops = [lab != IN_PROGRESS for lab in labels]
    false_continue = sum(d == IN_PROGRESS and s for d, s in zip(decisions, stops))
    false_stop = sum(d != IN_PROGRESS and not s for d, s in zip(decisions, stops))
    return {
        "correct": int(sum(d == lab for d, lab in zip(decisions, labels))),
        "false_continue_rate": false_continue / max(1, sum(stops)),
        "false_stop_rate": false_stop / max(1, len(stops) - sum(stops)),
    }


def score_stopping(runner, suite) -> dict:
    rows = []
    for item in suite["stopping"]:
        w, h = item["wh"]
        got = runner.run(make_fire(item["jpeg"], item["states"], 0.0, prompt(item["instruction"], w, h)))
        cursor = item["states"][-1]
        tail = np.asarray([s[:2] for s in item["states"][-DWELL_ROWS:]]) * (w, h)
        dwell = float(np.ptp(tail, axis=0).max()) <= DWELL_PX
        pointer_px = (got.pointer_xy[0] * w, got.pointer_xy[1] * h)
        cursor_px = (cursor[0] * w, cursor[1] * h)
        rows.append({
            "id": item["id"], "label": item["label"], "status": [float(p) for p in got.task_status],
            "dwell": dwell,
            "pointer_at_cursor": float(np.hypot(pointer_px[0] - cursor_px[0], pointer_px[1] - cursor_px[1])) <= POINTER_AGREE_PX,
            "cursor_in_box": item["box"] is not None and inside(cursor_px, item["box"]),
        })
    labels = [r["label"] for r in rows]
    stop_score = [1.0 - r["status"][IN_PROGRESS] for r in rows]
    out = {"rows": rows, "auroc_stop": auroc(stop_score, [lab != IN_PROGRESS for lab in labels]),
           "auroc_complete": auroc([r["status"][COMPLETE] for r in rows], [lab == COMPLETE for lab in labels]),
           "auroc_impossible": auroc([r["status"][IMPOSSIBLE] for r in rows], [lab == IMPOSSIBLE for lab in labels])}
    default = [crossed(r["status"], DEFAULT_THRESHOLD, DEFAULT_THRESHOLD) for r in rows]
    out["default_0.90"] = {"decisions": default, **stop_rates(default, labels)}
    sweep = []
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        dec = [crossed(r["status"], t, t) for r in rows]
        sweep.append({"threshold": float(t), **stop_rates(dec, labels)})
    best = max(sweep, key=lambda s: (s["correct"], -abs(s["threshold"] - DEFAULT_THRESHOLD)))
    out["sweep"] = sweep
    out["swept_best_in_sample"] = best

    def hybrid(r, oracle: bool) -> int:
        guard = r["dwell"] and (r["cursor_in_box"] if oracle else r["pointer_at_cursor"])
        if r["status"][COMPLETE] >= 0.5 and guard:
            return COMPLETE
        return IMPOSSIBLE if r["status"][IMPOSSIBLE] >= DEFAULT_THRESHOLD else IN_PROGRESS

    for name, oracle in (("guarded_hybrid", False), ("guarded_hybrid_oracle_box", True)):
        dec = [hybrid(r, oracle) for r in rows]
        out[name] = {"decisions": dec, **stop_rates(dec, labels)}
    return out


def score_suite(runner, suite) -> dict:
    by_id = {g["id"]: g for g in suite["grounding"]}
    one_step = {g["id"]: score_grounding(runner, g, g["instruction"]) for g in suite["grounding"]}
    loops = {g["id"]: closed_loop(runner, g) for g in suite["grounding"]}
    pairs = {}
    for gid in suite["prompt_pairs"]:
        para = score_grounding(runner, by_id[gid], by_id[gid]["paraphrase"])
        para_loop = closed_loop(runner, by_id[gid], by_id[gid]["paraphrase"])
        conc = one_step[gid]
        pairs[gid] = {
            "concrete_hit": loops[gid]["success"], "paraphrase_hit": para_loop["success"],
            "concrete_aim": conc["hit"], "paraphrase_aim": para["hit"],
            "paraphrase_final_gap_px": para_loop["final_gap_px"],
            "paraphrase_pointer_px": para["pointer_px"], "paraphrase_gap_px": para["box_gap_px"],
            "pair_shift_px": float(np.hypot(conc["pointer_px"][0] - para["pointer_px"][0],
                                            conc["pointer_px"][1] - para["pointer_px"][1])),
        }
    stopping = score_stopping(runner, suite)
    n = len(suite["grounding"])
    summary = {
        "p2_ground_hits": sum(r["hit"] for r in one_step.values()),
        "p2_ground_n": n,
        "p2_ground_mean_centre_err_px": float(np.mean([r["centre_err_px"] for r in one_step.values()])),
        "p2_ground_mean_box_gap_px": float(np.mean([r["box_gap_px"] for r in one_step.values()])),
        "p2_ground_step_pointer_in_box": sum(r["step_pointer_in_box"] for r in one_step.values()),
        "p2_ground_mean_progress": float(np.mean([r["progress"] for r in one_step.values()])),
        "p2_closed_loop_mean_final_gap_px": float(np.mean([r["final_gap_px"] for r in loops.values()])),
        "p2_first_chunk_click_rate": float(np.mean([r["first_chunk_left_click"] for r in one_step.values()])),
        "p2_closed_loop_hits": sum(r["final_in_box"] for r in loops.values()),
        "p2_closed_loop_success": sum(r["success"] for r in loops.values()),
        "p2_closed_loop_gesture_acc": float(np.mean([r["clicked_in_box"] and not r["clicked_outside"]
                                                     for r in loops.values()])),
        "p2_stop_correct": stopping["default_0.90"]["correct"],
        "p2_stop_n": len(suite["stopping"]),
        "p2_stop_auroc": stopping["auroc_stop"],
        "p2_prompt_hits": sum(p["concrete_hit"] + p["paraphrase_hit"] for p in pairs.values()),
        "p2_prompt_concrete_hits": sum(p["concrete_hit"] for p in pairs.values()),
        "p2_prompt_paraphrase_hits": sum(p["paraphrase_hit"] for p in pairs.values()),
        "p2_prompt_mean_shift_px": float(np.mean([p["pair_shift_px"] for p in pairs.values()])),
    }
    return {"summary": summary, "grounding": one_step, "closed_loop": loops, "prompt_pairs": pairs,
            "stopping": stopping}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="fp32")
    parser.add_argument("--out")
    parser.add_argument("--dump-pngs")
    args = parser.parse_args()
    if args.freeze:
        body = manifest(build_suite())
        MANIFEST.write_text(json.dumps(body, indent=1, sort_keys=True))
        print(body["sha256"])
        return
    suite, sha = load_frozen_suite()
    if args.dump_pngs:
        for item in suite["grounding"] + suite["stopping"]:
            Image.open(io.BytesIO(item["jpeg"])).save(Path(args.dump_pngs) / f"{item['id']}.png")
    import mlx.core as mx

    sys.path.insert(0, str(Path.cwd()))
    from dexter_server.config import CAPTURE_SIZES
    from dexter_server.mlx_runner import MlxRunner
    from dexter_server.runner import download_model_dir

    dtypes = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}
    runner = MlxRunner.load(download_model_dir(), dtypes[args.dtype], CAPTURE_SIZES)
    result = {"manifest_sha256": sha, "eval_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "dtype": args.dtype, **score_suite(runner, suite)}
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(json.dumps({"manifest_sha256": sha, **result["summary"]}))


if __name__ == "__main__":
    main()
