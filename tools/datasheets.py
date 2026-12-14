"""Interoperable KiCad MCP Datasheet & Component Constraint Engine.

Agent-agnostic (works identically across Antigravity, Claude Code, Codex CLI, and Cursor):
- Dual-tier canonical storage:
    1. Project-local: `<kicad_project_dir>/datasheets/` (`<MPN>.pdf` + `datasheet_index.json`)
    2. Global shared cache: `~/.kicad-mcp/datasheets/` (or `KICAD_MCP_DATASHEET_DIR` env var)
- Automatically resolves `Datasheet`, `MPN`, `Value`, `Manufacturer`, and `LCSC` properties from
  the live KiCad schematic/PCB, downloads and verifies PDFs, extracts text via `pypdf`, and builds
  a structured machine-readable pin-constraint matrix (strapping/boot pins, ADC1 vs ADC2/Wi-Fi
  conflicts, USB/JTAG/PSRAM/Flash/UART0 fixed pins, electrical ratings, and layout guidance).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)

from tools.ipc_client import connect, fp_by_ref, get_board_file_path
from tools.schematic import _extract_schematic_data, _find_project_schematics

GLOBAL_DATASHEET_DIR = Path(
    os.environ.get("KICAD_MCP_DATASHEET_DIR", str(Path.home() / ".kicad-mcp" / "datasheets"))
).expanduser()

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
}

_DIGITAL_NET_RE = re.compile(
    r"(sda|scl|tx$|rx$|_tx|_rx|mosi|miso|sck|cs$|clk|pwm|led|dosing|^g_|sw$|btn|irq|int$|en$|rst|reset|usb|d\+|d\-)",
    re.IGNORECASE,
)
_ANALOG_NET_RE = re.compile(
    r"(^|_)(adc|ain|ec[+\-]?|ph[+\-]|vref|vsense|isense|sense|analog|ntc|therm|vbat_mon|curr)(_|$)",
    re.IGNORECASE,
)


def _sanitize_key(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._\-]+", "_", (text or "").strip()).strip("_")
    return s[:80] or "unknown_part"


def _resolve_project_datasheet_dir() -> Path:
    try:
        _, board = connect()
        bp = get_board_file_path(board)
        if bp is not None:
            d = bp.parent / "datasheets"
            d.mkdir(parents=True, exist_ok=True)
            return d
    except Exception:
        pass
    try:
        proj_dir, _ = _find_project_schematics()
        if proj_dir is not None:
            d = proj_dir / "datasheets"
            d.mkdir(parents=True, exist_ok=True)
            return d
    except Exception:
        pass
    GLOBAL_DATASHEET_DIR.mkdir(parents=True, exist_ok=True)
    return GLOBAL_DATASHEET_DIR


def _load_index(index_path: Path) -> dict[str, Any]:
    if index_path.exists():
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"schema_version": 1, "parts": {}}


def _save_index(index_path: Path, data: dict[str, Any]) -> None:
    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    except Exception:
        pass


def _unwrap_vendor_url(url: str) -> str:
    """Unwrap redirect wrapper URLs (e.g. TI suppproductinfo.tsp?gotoUrl=...)."""
    u = (url or "").strip()
    if not u or u == "~":
        return ""
    try:
        parsed = urllib.parse.urlparse(u)
        qs = urllib.parse.parse_qs(parsed.query)
        if "gotoUrl" in qs and qs["gotoUrl"]:
            inner = urllib.parse.unquote(qs["gotoUrl"][0])
            if inner.startswith("http"):
                return inner
    except Exception:
        pass
    return u


def _get_symbol_metadata(reference: str) -> dict[str, Any]:
    """Read symbol Value, MPN, Manufacturer, Datasheet URL, and lib pin table from schematic/PCB."""
    meta: dict[str, Any] = {
        "reference": reference,
        "value": "",
        "mpn": "",
        "manufacturer": "",
        "lcsc": "",
        "datasheet_url": "",
        "lib_id": "",
        "lib_pins": [],
    }
    try:
        _, sheets = _find_project_schematics()
        for sh in sheets:
            data = _extract_schematic_data(sh)
            sym = next((s for s in (data.get("symbols") or []) if s["reference"] == reference), None)
            if sym:
                props = sym.get("properties") or {}
                meta["value"] = sym.get("value") or ""
                meta["lib_id"] = sym.get("lib_id") or ""
                meta["mpn"] = (
                    props.get("MPN")
                    or props.get("Manufacturer_Part_Number")
                    or props.get("PartNumber")
                    or meta["value"]
                )
                meta["manufacturer"] = props.get("Manufacturer") or ""
                meta["lcsc"] = props.get("LCSC") or props.get("LCSC Part") or ""
                meta["datasheet_url"] = _unwrap_vendor_url(props.get("Datasheet") or "")
                meta["lib_pins"] = (data.get("lib_pins") or {}).get(meta["lib_id"], [])
                return meta
    except Exception:
        pass

    # Fallback: read from live PCB footprint if schematic wasn't found
    try:
        _, board = connect()
        fp = fp_by_ref(board).get(reference)
        if fp:
            val = fp.value_field.text.value if fp.value_field else ""
            meta["value"] = val
            meta["mpn"] = val
    except Exception:
        pass
    return meta


def _download_pdf(url: str, dest: Path) -> tuple[bool, str]:
    """Download a PDF URL to `dest`, verifying PDF magic header (never saves HTML error pages)."""
    if not url:
        return (False, "No datasheet URL found on symbol.")
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=25, allow_redirects=True)
        if resp.status_code != 200:
            return (False, f"HTTP {resp.status_code} downloading {url}")
        raw = resp.content
        if not raw.startswith(b"%PDF") and b"%PDF-" not in raw[:1024]:
            # Sometimes vendor pages link to a PDF inside HTML (e.g. TI gpn -> lit/ds/symlink/*.pdf)
            ctype = resp.headers.get("Content-Type", "")
            return (False, f"URL returned non-PDF content ({ctype or 'unknown'}) from {resp.url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        return (True, str(dest))
    except Exception as exc:
        return (False, f"Download failed ({url}): {exc}")


def _extract_pdf_pages(pdf_path: Path, max_pages: int = 120) -> list[str]:
    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages):
        if idx >= max_pages:
            break
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return pages


def _normalize_gpio_aliases(pin_name: str) -> list[str]:
    """Generate canonical name aliases for matching datasheet text (e.g. IO0 <-> GPIO0)."""
    pn = (pin_name or "").strip().upper()
    aliases = [pn] if pn else []
    m = re.match(r"^IO(\d+)$", pn)
    if m:
        aliases.append(f"GPIO{m.group(1)}")
    m2 = re.match(r"^GPIO(\d+)$", pn)
    if m2:
        aliases.append(f"IO{m2.group(1)}")
    return aliases


def _extract_section_excerpts(pages: list[str], pattern: str, max_hits: int = 4, window: int = 420) -> list[dict[str, Any]]:
    rx = re.compile(pattern, re.IGNORECASE)
    hits: list[dict[str, Any]] = []
    for pno, text in enumerate(pages, start=1):
        for m in rx.finditer(text):
            start = max(0, m.start() - 80)
            end = min(len(text), m.end() + window)
            snippet = re.sub(r"\s+", " ", text[start:end]).strip()
            hits.append({"page": pno, "excerpt": snippet})
            if len(hits) >= max_hits:
                return hits
            break
    return hits


def _parse_datasheet_constraints(
    pages: list[str],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Parse structured hardware & GPIO constraints directly from extracted PDF pages."""
    full_text = "\n".join(pages)
    lib_pins = meta.get("lib_pins") or []

    # 1. Detect global chip-level constraints directly from datasheet prose
    adc2_wifi_conflict = bool(
        re.search(
            r"ADC2[^\n.]{0,160}(?:cannot be used|conflict|shared|unavailable|not available|used by)[^\n.]{0,100}Wi[\-\s]?Fi"
            r"|Wi[\-\s]?Fi[^\n.]{0,140}ADC2",
            full_text,
            re.IGNORECASE,
        )
    )
    has_wifi_and_adc2 = bool(
        re.search(r"Wi[\-\s]?Fi", full_text, re.IGNORECASE)
        and re.search(r"\bADC1_CH\d+\b", full_text)
        and re.search(r"\bADC2_CH\d+\b", full_text)
    )
    if has_wifi_and_adc2:
        adc2_wifi_conflict = True

    # 2. Detect Strapping / Boot pins from "Strapping Pins" sections/tables in the datasheet
    strapping_pins: set[str] = set()
    strapping_excerpts = _extract_section_excerpts(
        pages, r"strapping\s+pins?|boot\s+mode\s+select|boot\s+configuration", max_hits=4, window=650
    )
    for hit in strapping_excerpts:
        txt = hit["excerpt"]
        # Match explicit GPIO/IO/BOOT pin tokens mentioned in strapping context
        for m in re.finditer(r"\b((?:GPIO|IO|BOOT)\d+|MTDI|MTDO|BOOT0|BOOT1)\b", txt, re.IGNORECASE):
            tok = m.group(1).upper()
            strapping_pins.add(tok)
            if tok.startswith("GPIO"):
                strapping_pins.add("IO" + tok[4:])
            elif tok.startswith("IO"):
                strapping_pins.add("GPIO" + tok[2:])

    # Also catch explicit "GPIOx is a strapping pin" or "Strapping pin: GPIO0, GPIO3, GPIO45, GPIO46"
    for m in re.finditer(
        r"strapping\s+pins?\s*(?:are|:|include)?\s*([^\n.;]{0,160})",
        full_text,
        re.IGNORECASE,
    ):
        for pm in re.finditer(r"\b((?:GPIO|IO)\d+)\b", m.group(1), re.IGNORECASE):
            tok = pm.group(1).upper()
            strapping_pins.add(tok)
            if tok.startswith("GPIO"):
                strapping_pins.add("IO" + tok[4:])
            elif tok.startswith("IO"):
                strapping_pins.add("GPIO" + tok[2:])

    # 3. Detect SPI Flash / PSRAM / Octal-SPI reserved pins from datasheet warnings
    flash_psram_pins: set[str] = set()
    for m in re.finditer(
        r"(?:SPI\s*flash|PSRAM|octal\s*SPI)[^\n.]{0,220}",
        full_text,
        re.IGNORECASE,
    ):
        span_txt = m.group(0)
        if re.search(r"not\s*(?:recommend|available)|reserved|used\s*for|occupied|connected\s*to", span_txt, re.IGNORECASE):
            for rm in re.finditer(r"(?:GPIO|IO)(\d+)\s*(?:[-~–]|to)\s*(?:GPIO|IO)?(\d+)", span_txt, re.IGNORECASE):
                a, b = int(rm.group(1)), int(rm.group(2))
                if 0 <= a <= b <= 64 and (b - a) <= 16:
                    for k in range(a, b + 1):
                        flash_psram_pins.add(f"GPIO{k}")
                        flash_psram_pins.add(f"IO{k}")
            for pm in re.finditer(r"\b((?:GPIO|IO)\d+)\b", span_txt, re.IGNORECASE):
                tok = pm.group(1).upper()
                flash_psram_pins.add(tok)
                if tok.startswith("GPIO"):
                    flash_psram_pins.add("IO" + tok[4:])
                elif tok.startswith("IO"):
                    flash_psram_pins.add("GPIO" + tok[2:])

    # 4. Parse per-pin capabilities directly from exact single-row Pin Definitions entries in the PDF
    #    Supports BOTH `<Name> [footnote] <No.> <Type> <Function>` (Espressif/Nordic)
    #    AND `<No.> <Name> <Type> <Function>` (TI/STM32/Microchip), WITHOUT bleeding into adjacent rows!
    pin_table_text = "\n".join(pages[:35])
    pin_lines = [re.sub(r"\s+", " ", ln).strip() for ln in pin_table_text.splitlines() if ln.strip()]
    next_row_re = re.compile(
        r"^(?:[A-Za-z][A-Za-z0-9_+\-/]{0,14}(?:\s+[a-z])?\s+\d{1,3}\s+(?:I/O(?:/T)?|I|O|P|IO|Power|Input|Output)\b"
        r"|\d{1,3}\s+[A-Za-z][A-Za-z0-9_+\-/]{0,14}\s+(?:I/O(?:/T)?|I|O|P|IO|Power|Input|Output)\b)",
        re.IGNORECASE,
    )

    pin_profiles: dict[str, dict[str, Any]] = {}
    for lp in lib_pins:
        pnum = str(lp.get("number") or "").strip()
        pname = str(lp.get("name") or "").strip()
        if not pnum:
            continue
        aliases = _normalize_gpio_aliases(pname)
        # Also handle USB_D- / USB_D+ named differently from IO19/IO20 by pin number
        row_matches: list[str] = []
        p_esc = re.escape(pnum)
        for idx, ln in enumerate(pin_lines):
            # Strict single-row match: (a) `<Name> [a-z]? <pnum> <type> ...` or `<pnum> <Name> <type> ...`
            exact_name_num = any(
                re.match(
                    rf"^(?:{re.escape(al)}(?:\s+[a-z])?\s+{p_esc}|{p_esc}\s+{re.escape(al)})\s+(?:I/O(?:/T)?|I|O|P|IO|Power|Input|Output)\b",
                    ln,
                    re.IGNORECASE,
                )
                for al in aliases
            )
            # Or fallback for aliased pins (e.g. schematic calls pin 13 `USB_D-`, datasheet calls it `IO19 13 I/O/T ... USB_D-`)
            exact_num_with_alias = (
                not exact_name_num
                and re.match(rf"^[A-Za-z][A-Za-z0-9_+\-/]{{0,14}}(?:\s+[a-z])?\s+{p_esc}\s+(?:I/O(?:/T)?|I|O|P|IO)\b", ln)
                and any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(al)}(?![A-Za-z0-9_])", ln, re.IGNORECASE) for al in aliases)
            )
            if exact_name_num or exact_num_with_alias:
                chunk_parts = [ln]
                # Only append a wrapped continuation line if it is NOT the start of another pin row or footer
                if idx + 1 < len(pin_lines):
                    nxt = pin_lines[idx + 1]
                    if (
                        not next_row_re.match(nxt)
                        and not re.match(r"^(Table|Cont|Espressif|Submit|Name\s+No\.|[a-c][A-Z])", nxt)
                        and len(nxt) < 120
                        and re.search(r"(ADC|GPIO|USB|SPI|I2C|UART|CLK|TOUCH|Low:|High:|Note:)", nxt)
                    ):
                        chunk_parts.append(nxt)
                row_matches.append(" ".join(chunk_parts))
                break

        blob = " | ".join(row_matches)
        p_upper = pname.upper()

        is_power = bool(re.search(r"^(GND|VCC|VDD|VSS|3V3|5V|12V|VBAT|VBUS|VREF|VIN|VOUT|EP|EPAD|PAD|SHIELD)$", p_upper))
        is_en_rst = bool(re.search(r"^(EN|CHIP_PU|RST|NRST|RESET)$", p_upper))
        is_usb = bool(re.search(r"USB_D[\+\-]|USB_D[MP]|\bOTG\b", p_upper + " " + blob, re.IGNORECASE))
        is_uart0 = bool(re.search(r"\b(TXD0|RXD0|U0TXD|U0RXD)\b", p_upper + " " + blob, re.IGNORECASE))
        # Only lock crystal pins if the primary pin name itself is XTAL/OSC (not optional 32kHz GPIO alt-func)
        is_xtal = bool(re.search(r"^(XTAL|OSC)", p_upper))
        is_jtag = bool(re.search(r"\b(MTMS|MTDI|MTCK|MTDO|SWDIO|SWCLK)\b", p_upper + " " + blob, re.IGNORECASE))
        is_strapping = any(al in strapping_pins for al in aliases) or bool(
            re.search(r"strapping|boot\s+mode", blob, re.IGNORECASE)
        )
        # Lock internal flash/PSRAM only when datasheet footnote/prose marks pins unavailable (not external user FSPI)
        is_flash_psram = any(al in flash_psram_pins for al in aliases) or bool(
            re.search(r"\b(SPICS0|SPICLK|SPID|SPIQ|SPIWP|SPIHD|SPIIO\d|SPIDQS)\b", blob)
        )
        is_input_only = bool(re.search(r"input[\s\-]only", blob, re.IGNORECASE))

        adc1_chs = sorted(set(re.findall(r"\bADC1_CH\d+\b", blob, re.IGNORECASE)))
        adc2_chs = sorted(set(re.findall(r"\bADC2_CH\d+\b", blob, re.IGNORECASE)))
        adc_generic = sorted(set(re.findall(r"\bADC_?IN\d+\b|\bAIN\d+\b", blob, re.IGNORECASE)))
        touch_chs = sorted(set(re.findall(r"\bTOUCH\d+\b", blob, re.IGNORECASE)))
        is_gpio = bool(re.match(r"^(GPIO|IO|P[A-H]|GP)\d+$", p_upper))

        pin_profiles[pnum] = {
            "pin": pnum,
            "name": pname,
            "is_gpio": is_gpio,
            "power": is_power,
            "en_reset": is_en_rst,
            "strapping": is_strapping,
            "usb": is_usb,
            "uart0_console": is_uart0,
            "flash_psram": is_flash_psram,
            "xtal": is_xtal,
            "jtag_swd": is_jtag,
            "input_only": is_input_only,
            "adc1": adc1_chs,
            "adc2": adc2_chs,
            "adc_other": adc_generic,
            "touch": touch_chs,
            "datasheet_excerpt": row_matches[0][:200] if row_matches else "",
        }

    # 5. General engineering excerpts (useful for power ICs, op-amps, isolators, MCUs alike!)
    layout_notes = _extract_section_excerpts(
        pages, r"PCB\s+layout|layout\s+guideline|keep[\-\s]?out|antenna\s+clearance|thermal\s+pad", max_hits=3, window=380
    )
    ratings_notes = _extract_section_excerpts(
        pages, r"absolute\s+maximum\s+ratings|recommended\s+operating\s+conditions", max_hits=2, window=400
    )
    adc_notes = _extract_section_excerpts(
        pages, r"ADC2[^\n.]{0,80}Wi[\-\s]?Fi|analog[\-\s]to[\-\s]digital", max_hits=2, window=360
    )

    return {
        "mpn": meta.get("mpn") or meta.get("value") or "",
        "value": meta.get("value") or "",
        "manufacturer": meta.get("manufacturer") or "",
        "adc2_wifi_conflict": adc2_wifi_conflict,
        "strapping_pins": sorted(p for p in strapping_pins if p.startswith(("IO", "BOOT", "MT"))),
        "flash_psram_pins": sorted(p for p in flash_psram_pins if p.startswith("IO")),
        "pins": pin_profiles,
        "notes": {
            "strapping": strapping_excerpts[:2],
            "adc": adc_notes[:2],
            "layout": layout_notes[:3],
            "electrical_ratings": ratings_notes[:2],
        },
    }


def _ensure_datasheet_cached(
    reference: str,
    refresh: bool = False,
    datasheet_url: str = "",
) -> dict[str, Any]:
    """Resolve, download (if needed), cache in BOTH global + project stores, and parse datasheet."""
    meta = _get_symbol_metadata(reference)
    url = _unwrap_vendor_url(datasheet_url) if datasheet_url else meta.get("datasheet_url", "")
    part_key = _sanitize_key(meta.get("mpn") or meta.get("value") or reference)

    proj_dir = _resolve_project_datasheet_dir()
    GLOBAL_DATASHEET_DIR.mkdir(parents=True, exist_ok=True)

    proj_index_path = proj_dir / "datasheet_index.json"
    global_index_path = GLOBAL_DATASHEET_DIR / "datasheet_index.json"
    proj_pdf = proj_dir / f"{part_key}.pdf"
    global_pdf = GLOBAL_DATASHEET_DIR / f"{part_key}.pdf"

    proj_idx = _load_index(proj_index_path)
    global_idx = _load_index(global_index_path)

    # Fast cache hit if already parsed in project index and PDF exists
    if not refresh and part_key in proj_idx.get("parts", {}) and proj_pdf.exists():
        entry = proj_idx["parts"][part_key]
        if entry.get("constraints") and entry["constraints"].get("pins"):
            return {
                "ok": True,
                "cached": "project",
                "part_key": part_key,
                "pdf_path": str(proj_pdf),
                "global_pdf_path": str(global_pdf),
                "project_index": str(proj_index_path),
                "meta": meta,
                "entry": entry,
            }

    # Sync PDF from global cache if present
    downloaded = False
    download_err = ""
    if not refresh and not proj_pdf.exists() and global_pdf.exists():
        shutil.copy2(global_pdf, proj_pdf)
    elif refresh or not proj_pdf.exists():
        ok_dl, msg = _download_pdf(url, global_pdf)
        if ok_dl:
            downloaded = True
            shutil.copy2(global_pdf, proj_pdf)
        else:
            download_err = msg

    if not proj_pdf.exists():
        return {
            "ok": False,
            "error": download_err or f"No PDF datasheet available for {reference} ({part_key}).",
            "part_key": part_key,
            "source_url": url,
            "project_dir": str(proj_dir),
            "global_dir": str(GLOBAL_DATASHEET_DIR),
            "meta": meta,
        }

    # Reuse parsed constraints from global index if sha256 matches and not refreshing
    sha = hashlib.sha256(proj_pdf.read_bytes()).hexdigest()
    g_entry = (global_idx.get("parts") or {}).get(part_key)
    if (
        not refresh
        and g_entry
        and g_entry.get("sha256") == sha
        and g_entry.get("constraints")
        and len(g_entry["constraints"].get("pins") or {}) >= len(meta.get("lib_pins") or [])
    ):
        entry = dict(g_entry)
        entry["pdf_path"] = str(proj_pdf)
        entry["global_pdf_path"] = str(global_pdf)
        proj_idx.setdefault("parts", {})[part_key] = entry
        _save_index(proj_index_path, proj_idx)
        return {
            "ok": True,
            "cached": "global",
            "part_key": part_key,
            "pdf_path": str(proj_pdf),
            "global_pdf_path": str(global_pdf),
            "project_index": str(proj_index_path),
            "meta": meta,
            "entry": entry,
        }

    pages = _extract_pdf_pages(proj_pdf)
    constraints = _parse_datasheet_constraints(pages, meta)
    entry = {
        "part_key": part_key,
        "mpn": meta.get("mpn") or meta.get("value") or "",
        "value": meta.get("value") or "",
        "manufacturer": meta.get("manufacturer") or "",
        "lcsc": meta.get("lcsc") or "",
        "source_url": url,
        "pdf_path": str(proj_pdf),
        "global_pdf_path": str(global_pdf),
        "sha256": sha,
        "page_count": len(pages),
        "fetched_at": time.time(),
        "constraints": constraints,
    }
    proj_idx.setdefault("parts", {})[part_key] = entry
    global_idx.setdefault("parts", {})[part_key] = entry
    _save_index(proj_index_path, proj_idx)
    _save_index(global_index_path, global_idx)

    return {
        "ok": True,
        "cached": "downloaded" if downloaded else "parsed_local",
        "part_key": part_key,
        "pdf_path": str(proj_pdf),
        "global_pdf_path": str(global_pdf),
        "project_index": str(proj_index_path),
        "meta": meta,
        "entry": entry,
    }


def get_component_datasheet(
    reference: str,
    query: str = "",
    refresh: bool = False,
    datasheet_url: str = "",
) -> str:
    """Fetch, cache, and inspect the official PDF datasheet for any KiCad component (`U3`, `U1`, `PS1`, `U7`, etc.).

    Call this BEFORE modifying, moving, swapping pins on, or routing around any IC, MCU, power
    converter, regulator, sensor, or active device! Automatically downloads the symbol's official
    datasheet PDF into BOTH `<project>/datasheets/` (project-local) and `~/.kicad-mcp/datasheets/`
    (cross-project cache) so Antigravity, Claude Code, Codex, and Cursor all share one source of truth.

    Args:
        reference: Component reference designator (e.g., 'U3', 'U1', 'PS1', 'U7', 'Q1').
        query: Optional search query or regex (e.g., 'strapping', 'ADC', 'layout', 'thermal', 'decoupling')
            to pull exact page-numbered excerpts from the PDF.
        refresh: Force re-download and re-parse of the PDF.
        datasheet_url: Optional override PDF URL if the symbol lacks a Datasheet property.
    """
    res = _ensure_datasheet_cached(reference, refresh=refresh, datasheet_url=datasheet_url)
    if not res.get("ok"):
        return json.dumps({"status": "error", **res}, separators=(",", ":"))

    entry = res["entry"]
    constraints = entry.get("constraints") or {}
    out: dict[str, Any] = {
        "status": "ok",
        "reference": reference,
        "mpn": entry.get("mpn"),
        "value": entry.get("value"),
        "manufacturer": entry.get("manufacturer"),
        "lcsc": entry.get("lcsc"),
        "cache_source": res.get("cached"),
        "pdf_path": res.get("pdf_path"),
        "global_pdf_path": res.get("global_pdf_path"),
        "project_index": res.get("project_index"),
        "page_count": entry.get("page_count"),
        "source_url": entry.get("source_url"),
        "adc2_wifi_conflict": constraints.get("adc2_wifi_conflict", False),
        "strapping_pins": constraints.get("strapping_pins") or [],
        "flash_psram_pins": constraints.get("flash_psram_pins") or [],
        "pin_count_indexed": len(constraints.get("pins") or {}),
        "notes": constraints.get("notes") or {},
    }

    if query.strip():
        pages = _extract_pdf_pages(Path(res["pdf_path"]))
        out["query"] = query
        out["query_matches"] = _extract_section_excerpts(pages, query, max_hits=6, window=460)

    return json.dumps(out, separators=(",", ":"))


def get_mcu_pin_constraints(reference: str, refresh: bool = False) -> str:
    """Return the datasheet-backed, live-circuit-verified pin constraint matrix for an MCU or IC.

    Combines the component's downloaded PDF datasheet (strapping/boot pins, ADC1 vs ADC2 Wi-Fi
    conflicts, USB/PSRAM/Flash/UART0/JTAG/XTAL locks) with the live KiCad PCB & Schematic topology
    (unlabeled direct wires `Net-(...)`, button switches `SW*`, precision analog/sensor nets) to
    compute exact locked pins and safe swappable GPIO equivalence groups.

    Args:
        reference: Component reference designator (e.g., 'U3').
        refresh: Force re-parse of the component's datasheet PDF.
    """
    ds = _ensure_datasheet_cached(reference, refresh=refresh)
    constraints = (ds.get("entry") or {}).get("constraints") or {}
    pin_profiles = constraints.get("pins") or {}
    adc2_wifi_conflict = bool(constraints.get("adc2_wifi_conflict", False))

    # Inspect live board pads and what each net connects to across the board
    _, board = connect()
    by_ref = fp_by_ref(board)
    fp = by_ref.get(reference)
    if fp is None or not fp.definition:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found on live PCB."})

    # Collect schematic labels near `reference` to know which nets are cleanly label-swappable
    sch_labels_near: set[str] = set()
    try:
        _, sheets = _find_project_schematics()
        for sh in sheets:
            raw = sh.read_text(encoding="utf-8")
            sdata = _extract_schematic_data(sh)
            sym = next((s for s in (sdata.get("symbols") or []) if s["reference"] == reference), None)
            if sym:
                sx, sy = sym["at_mm"]
                for m in re.finditer(
                    r'\((?:label|global_label|hierarchical_label)\s+"([^"]+)"\s*(?:\(shape[^)]+\)\s*)?\(at\s+([\-0-9.]+)\s+([\-0-9.]+)',
                    raw,
                ):
                    lx, ly = float(m.group(2)), float(m.group(3))
                    if abs(lx - sx) <= 28.0 and abs(ly - sy) <= 32.0:
                        sch_labels_near.add(m.group(1))
                break
    except Exception:
        pass

    # Map every net -> external components it connects to (excluding `reference`)
    ext_by_net: dict[str, list[tuple[str, str]]] = {}
    for ofp in board.get_footprints():
        oref = ofp.reference_field.text.value if ofp.reference_field else ""
        oval = ofp.value_field.text.value if ofp.value_field else ""
        if oref == reference or not ofp.definition:
            continue
        for p in ofp.definition.pads:
            nn = p.net.name if p.net and p.net.name else ""
            if nn:
                ext_by_net.setdefault(nn, []).append((oref, oval))

    locked_pins: list[dict[str, Any]] = []
    adc1_group: list[dict[str, Any]] = []
    digital_group: list[dict[str, Any]] = []
    spare_adc1_pins: list[dict[str, Any]] = []
    spare_digital_pins: list[dict[str, Any]] = []

    seen_pnums: set[str] = set()
    for pad in sorted(fp.definition.pads, key=lambda x: (len(str(x.number)), str(x.number))):
        pnum = str(pad.number)
        if pnum in seen_pnums:
            continue
        seen_pnums.add(pnum)
        net = pad.net.name if pad.net and pad.net.name else ""
        prof = pin_profiles.get(pnum) or {}
        pname = prof.get("name") or ""
        is_nc = (not net) or net.lower().startswith("unconnected-")
        ext_conns = ext_by_net.get(net, [])
        ext_refs = sorted({r for r, _ in ext_conns})
        ext_vals = " ".join(v for _, v in ext_conns)

        reasons: list[str] = []
        bare_net = net.lstrip("/")
        if prof.get("power") or re.search(r"^(GND|AGND|DGND|PGND|\+?3V3|\+?3\.?3V|\+?5V|\+?12V|\+?24V|VBUS|VCC|VDD|VBAT|VCAP\d*)$", bare_net, re.IGNORECASE):
            reasons.append("power_or_ground")
        if prof.get("en_reset") or (not is_nc and re.search(r"^(EN|NRST|RST|RESET|ESP_EN)$", bare_net, re.IGNORECASE)):
            reasons.append("chip_enable_or_reset")
        if prof.get("strapping") or (not is_nc and re.search(r"^(BOOT\d*|GPIO0|IO0|GPIO9|STRAPPING)$", bare_net, re.IGNORECASE)):
            reasons.append("datasheet_strapping_boot_pin")
        if prof.get("usb") or (not is_nc and re.search(r"\bUSB|(?<![A-Za-z])D[\+\-](?![A-Za-z0-9])", bare_net, re.IGNORECASE)):
            reasons.append("fixed_usb_interface")
        if prof.get("flash_psram"):
            reasons.append("datasheet_flash_or_psram_reserved")
        if prof.get("uart0_console") or (not is_nc and re.search(r"^(TXD0|RXD0|ESP_TX|ESP_RX|SWDIO|SWCLK|SWO|JTAG_.*)$", bare_net, re.IGNORECASE)):
            reasons.append("uart0_or_debug_interface")
        if prof.get("xtal") or any(r.upper().startswith(("Y", "X")) for r in ext_refs) or (not is_nc and re.search(r"^(XTAL|OSC|PH0|PH1|PC14|PC15)", bare_net, re.IGNORECASE)):
            reasons.append("crystal_oscillator")
        if prof.get("input_only"):
            reasons.append("input_only_pin")
        if not prof.get("power") and any(r.upper().startswith("SW") for r in ext_refs):
            sw_list = [r for r in ext_refs if r.upper().startswith("SW")]
            reasons.append(f"wired_to_switch({','.join(sw_list)})")
        if not is_nc and net.startswith("Net-("):
            reasons.append("unlabeled_direct_schematic_wire")
        elif not is_nc and sch_labels_near and bare_net not in sch_labels_near and not prof.get("power"):
            reasons.append("no_local_schematic_label_near_symbol")

        is_adc1 = bool(prof.get("adc1"))
        is_adc2 = bool(prof.get("adc2"))
        # When no PDF datasheet pin profile is cached (e.g. PCB-only board), allow non-locked named signal nets
        # to participate in general_digital_gpio while clearly flagging `datasheet_verified: false`.
        is_gpio = (
            bool(prof.get("is_gpio"))
            or bool(re.match(r"^(GPIO|IO|P[A-H]|GP)\d+$", pname, re.IGNORECASE))
            or (not pin_profiles and not is_nc and not reasons)
        )

        # Detect whether this connected net requires ADC1 (analog sensing / Wi-Fi-safe ADC)
        needs_adc1 = False
        if not is_nc and is_adc1 and not _DIGITAL_NET_RE.search(net):
            has_precision_analog = bool(
                _ANALOG_NET_RE.search(net)
                or re.search(r"0\.1%|opamp|lmc|probe", ext_vals, re.IGNORECASE)
            )
            if has_precision_analog:
                needs_adc1 = True

        rec = {
            "pin": pnum,
            "name": pname,
            "net": "" if is_nc else net,
            "adc1": prof.get("adc1") or [],
            "adc2": prof.get("adc2") or [],
            "strapping": bool(prof.get("strapping")),
            "connected_to": ext_refs[:6],
            "needs_adc1": needs_adc1,
        }

        if reasons or not is_gpio:
            if not is_nc or reasons:
                locked_pins.append({**rec, "lock_reasons": reasons or ["non_gpio_pin"]})
            continue

        if is_nc:
            if is_adc1:
                spare_adc1_pins.append(rec)
            else:
                spare_digital_pins.append(rec)
        elif needs_adc1:
            adc1_group.append(rec)
        else:
            digital_group.append(rec)

    swappable_groups: dict[str, list[dict[str, Any]]] = {}
    if adc1_group:
        swappable_groups["adc1_wifi_safe_analog"] = adc1_group
    if digital_group:
        swappable_groups["general_digital_gpio"] = digital_group

    meta_info = ds.get("meta") or {}
    return json.dumps(
        {
            "status": "ok",
            "reference": reference,
            "mpn": (ds.get("entry") or {}).get("mpn") or meta_info.get("mpn") or meta_info.get("value") or "",
            "datasheet_verified": bool(ds.get("ok")),
            "datasheet_pdf": ds.get("pdf_path"),
            "datasheet_cache_source": ds.get("cached"),
            "adc2_wifi_conflict": adc2_wifi_conflict,
            "strapping_pins_from_datasheet": constraints.get("strapping_pins") or [],
            "locked_pins": locked_pins,
            "swappable_groups": swappable_groups,
            "spare_adc1_pins": spare_adc1_pins,
            "spare_digital_pins": spare_digital_pins,
        },
        separators=(",", ":"),
    )


def sync_project_datasheets(references: list[str] | None = None) -> str:
    """Batch-download and index official PDF datasheets for all active ICs/PS/regulators in this KiCad project.

    Saves PDFs and `datasheet_index.json` into `<project>/datasheets/` AND `~/.kicad-mcp/datasheets/`
    so every MCP client (Antigravity, Claude Code, Codex, Cursor) shares the exact same local datasheet library.

    Args:
        references: Optional list of component references (e.g., ['U3', 'U1', 'PS1', 'U7']).
            When omitted, automatically syncs all `U*`, `PS*`, `VR*`, `Q*` unique MPNs on the schematic.
    """
    target_refs: list[str] = []
    if references:
        target_refs = [r.strip() for r in references if r.strip()]
    else:
        seen_mpns: set[str] = set()
        try:
            _, sheets = _find_project_schematics()
            for sh in sheets:
                data = _extract_schematic_data(sh)
                for s in data.get("symbols") or []:
                    ref = s["reference"]
                    if not re.match(r"^(U|PS|VR|IC|Q|D)\d+", ref, re.IGNORECASE):
                        continue
                    props = s.get("properties") or {}
                    ds_url = _unwrap_vendor_url(props.get("Datasheet") or "")
                    if not ds_url:
                        continue
                    mpn_key = _sanitize_key(props.get("MPN") or s.get("value") or ref)
                    if mpn_key in seen_mpns:
                        continue
                    seen_mpns.add(mpn_key)
                    target_refs.append(ref)
        except Exception:
            pass

    synced = []
    failed = []
    for ref in target_refs:
        r = _ensure_datasheet_cached(ref, refresh=False)
        if r.get("ok"):
            synced.append(
                {
                    "reference": ref,
                    "part_key": r.get("part_key"),
                    "source": r.get("cached"),
                    "pdf_path": r.get("pdf_path"),
                    "pages": (r.get("entry") or {}).get("page_count"),
                }
            )
        else:
            failed.append({"reference": ref, "error": r.get("error"), "url": r.get("source_url")})

    return json.dumps(
        {
            "status": "ok",
            "project_datasheet_dir": str(_resolve_project_datasheet_dir()),
            "global_datasheet_dir": str(GLOBAL_DATASHEET_DIR),
            "synced_count": len(synced),
            "failed_count": len(failed),
            "synced": synced,
            "failed": failed,
        },
        separators=(",", ":"),
    )


DATASHEET_TOOLS = [
    get_component_datasheet,
    get_mcu_pin_constraints,
    sync_project_datasheets,
]
