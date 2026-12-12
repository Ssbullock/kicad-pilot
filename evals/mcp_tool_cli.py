#!/usr/bin/env python3
"""Headless traced tool dispatcher for parallel KiCad Pilot eval subagents.

Usage:
    python evals/mcp_tool_cli.py <trial_dir> <tool_name> '<json_args>'
    python evals/mcp_tool_cli.py <trial_dir> --list

Runs the exact tool from `tools.ALL_TOOLS` against `<trial_dir>/work.kicad_pcb`
using `KICAD_PILOT_HEADLESS_PCB` and appends a structured record to `<trial_dir>/trace.jsonl`.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _serialize_result(res) -> str:
    if isinstance(res, str):
        return res
    if isinstance(res, list):
        parts = []
        for item in res:
            if getattr(item, "type", None) == "image" or hasattr(item, "mimeType"):
                mime = getattr(item, "mimeType", "image/png")
                parts.append(f"[ImageContent: {mime} (omitted base64; read image_path above)]")
            elif hasattr(item, "text"):
                parts.append(item.text)
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return json.dumps(res, indent=2, default=str)


def main() -> None:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: mcp_tool_cli.py <trial_dir> <tool_name|--list|--describe> [json_args|tool_name]\n")
        sys.exit(2)

    trial_dir = Path(sys.argv[1]).resolve()
    tool_name = sys.argv[2].strip()
    work_pcb = trial_dir / "work.kicad_pcb"

    os.environ["KICAD_PILOT_HEADLESS_PCB"] = str(work_pcb)
    fine_tune = os.path.expanduser(os.environ.get("KICAD_PILOT_EVAL_DIR", "~/Fine Tune"))
    if Path(fine_tune).is_dir():
        os.environ.setdefault("VLM_RENDERER_DIR", fine_tune)

    from tools import ALL_TOOLS

    by_name = {fn.__name__: fn for fn in ALL_TOOLS}

    if tool_name == "--list":
        for name, fn in sorted(by_name.items()):
            sig = inspect.signature(fn)
            doc = (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""
            print(f"{name}{sig} — {doc}")
        return

    if tool_name == "--describe":
        if len(sys.argv) < 4:
            sys.stderr.write("Usage: mcp_tool_cli.py <trial_dir> --describe <tool_name>\n")
            sys.exit(2)
        target = sys.argv[3].strip()
        if target not in by_name:
            print(json.dumps({"status": "error", "error": f"Unknown tool '{target}'."}))
            sys.exit(1)
        fn = by_name[target]
        print(f"{target}{inspect.signature(fn)}\n\n{(fn.__doc__ or '').strip()}")
        return

    if tool_name not in by_name:
        print(json.dumps({"status": "error", "error": f"Unknown tool '{tool_name}'."}))
        sys.exit(1)

    raw_args = sys.argv[3] if len(sys.argv) >= 4 else "{}"
    try:
        kwargs = json.loads(raw_args) if raw_args.strip() else {}
        if not isinstance(kwargs, dict):
            raise ValueError("Tool arguments must be a JSON object.")
    except Exception as exc:
        print(json.dumps({"status": "error", "error": f"Invalid JSON args: {exc}"}))
        sys.exit(1)

    fn = by_name[tool_name]
    t0 = time.time()
    err_str = None
    out_text = ""
    try:
        res = fn(**kwargs)
        out_text = _serialize_result(res)
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        out_text = json.dumps({"status": "error", "error": err_str}, indent=2)
    dt = round(time.time() - t0, 3)

    # Append trace entry
    trace_file = trial_dir / "trace.jsonl"
    step_num = 1
    if trace_file.exists():
        step_num = sum(1 for _ in trace_file.open("r", encoding="utf-8")) + 1

    parsed_summary: dict = {}
    try:
        j = json.loads(out_text)
        if isinstance(j, dict):
            for k in ("status", "error", "placed_count", "unrouted_airwire_count", "unrouted_nets", "segments_added", "vias_added", "error_count", "drc_delta", "image_path"):
                if k in j:
                    parsed_summary[k] = j[k]
    except Exception:
        parsed_summary["preview"] = out_text[:240]

    rec = {
        "step": step_num,
        "ts": round(time.time(), 2),
        "tool": tool_name,
        "args": kwargs,
        "duration_s": dt,
        "error": err_str,
        "summary": parsed_summary,
    }
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")

    print(out_text)


if __name__ == "__main__":
    main()
