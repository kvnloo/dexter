"""Pack the candidate overlay (octave_work/cand_src) plus one Tuning config into an Octave bundle."""

from __future__ import annotations

import json
from pathlib import Path

SRC = Path(__file__).resolve().parent / "cand_src"


def pack(config: dict, src: Path = SRC) -> bytes:
    parts = ["#%octave-bundle v1", "#%config " + json.dumps(config, sort_keys=True)]
    for path in sorted(p for p in src.rglob("*.py") if "__pycache__" not in p.parts):
        parts.append(f"#%file {path.relative_to(src).as_posix()}")
        parts.append(path.read_text().rstrip("\n"))
    return ("\n".join(parts) + "\n").encode()


if __name__ == "__main__":
    import sys

    sys.stdout.buffer.write(pack(json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")))
