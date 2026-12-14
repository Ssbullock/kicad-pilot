"""Cross-platform KiCad 9/10 symbol & footprint library discovery, search, and inspection.

Supports macOS, Linux, and Windows KiCad system library locations plus project-local
`sym-lib-table` and `fp-lib-table` entries. Handles KiCad `(extends "BaseSymbol")`
inheritance cleanly for both search indexing and full symbol inspection.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Fast S-expression & Library Parsing Helpers
# ---------------------------------------------------------------------------

_SYM_INDEX_PAT = re.compile(
    r'\(\s*symbol\s+"((?:\\.|[^"\\])*)"'
    r'|\(\s*extends\s+"((?:\\.|[^"\\])*)"'
    r'|\(\s*property\s+"(Reference|Value|Footprint|Datasheet|Description|ki_keywords|ki_description)"\s+"((?:\\.|[^"\\])*)"'
    r'|\(\s*pin\s+'
)
_SUBUNIT_SUFFIX_RE = re.compile(r"^\d+_\d+$")
_PIN_NUM_SPLIT_RE = re.compile(r"(\d+)")
_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")

# In-memory caches keyed by (abs_path, mtime_ns, size) for instant repeat searches
_SYM_FILE_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
_FP_LIB_CACHE: dict[tuple[str, int], list[tuple[str, str]]] = {}


def _unescape_sexpr(text: str) -> str:
    return text.replace('\\"', '"').replace("\\\\", "\\")


def _natural_pin_key(pin_num: str) -> tuple[tuple[int, Any], ...]:
    out: list[tuple[int, Any]] = []
    for tok in _PIN_NUM_SPLIT_RE.split(pin_num.strip()):
        if not tok:
            continue
        if tok.isdigit():
            out.append((1, int(tok)))
        else:
            out.append((0, tok.upper()))
    return tuple(out)


def _tokenize_sexpr(text: str) -> list[str]:
    tokens: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
        elif ch in "()":
            tokens.append(ch)
            i += 1
        elif ch == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    buf.append(text[j])
                    j += 1
            tokens.append('"' + "".join(buf) + '"')
            i = j
        else:
            j = i
            while j < n and text[j] not in " \t\r\n()":
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def _parse_sexpr(text: str) -> list[Any]:
    tokens = _tokenize_sexpr(text)
    stack: list[list[Any]] = [[]]
    for tok in tokens:
        if tok == "(":
            lst: list[Any] = []
            stack[-1].append(lst)
            stack.append(lst)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        elif tok.startswith('"') and tok.endswith('"'):
            stack[-1].append(tok[1:-1])
        else:
            stack[-1].append(tok)
    return stack[0][0] if stack[0] else []


def _extract_top_level_symbol_blocks(text: str) -> dict[str, str]:
    """Extract top-level `(symbol "<name>" ...)` balanced S-expression blocks from a `.kicad_sym` file."""
    blocks: dict[str, str] = {}
    n = len(text)
    depth = 0
    in_str = False
    i = 0
    head_re = re.compile(r'^\(\s*symbol\s+"((?:\\.|[^"\\])*)"')

    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            if depth == 1 and text.startswith("(symbol", i) and (i + 7 < n and text[i + 7] in " \t\r\n"):
                start = i
                sub_depth = 0
                sub_str = False
                j = i
                while j < n:
                    c2 = text[j]
                    if sub_str:
                        if c2 == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if c2 == '"':
                            sub_str = False
                        j += 1
                        continue
                    if c2 == '"':
                        sub_str = True
                        j += 1
                        continue
                    if c2 == "(":
                        sub_depth += 1
                    elif c2 == ")":
                        sub_depth -= 1
                        if sub_depth == 0:
                            j += 1
                            break
                    j += 1
                block = text[start:j]
                m = head_re.match(block)
                if m:
                    sym_name = _unescape_sexpr(m.group(1))
                    blocks[sym_name] = block
                i = j
                continue
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        i += 1
    return blocks


def _iter_direct_child_blocks(block: str) -> list[tuple[int, int, str, str]]:
    """Return `(start, end, tag, text)` for each direct child S-expression inside a top-level `(symbol ...)` block."""
    out: list[tuple[int, int, str, str]] = []
    n = len(block)
    depth = 0
    in_str = False
    i = 0
    while i < n:
        ch = block[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            if depth == 1:
                start = i
                sub_depth = 0
                sub_str = False
                j = i
                while j < n:
                    c2 = block[j]
                    if sub_str:
                        if c2 == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if c2 == '"':
                            sub_str = False
                        j += 1
                        continue
                    if c2 == '"':
                        sub_str = True
                        j += 1
                        continue
                    if c2 == "(":
                        sub_depth += 1
                    elif c2 == ")":
                        sub_depth -= 1
                        if sub_depth == 0:
                            j += 1
                            break
                    j += 1
                child = block[start:j]
                m = re.match(r"^\(\s*([^\s()\"]+)", child)
                tag = m.group(1) if m else ""
                out.append((start, j, tag, child))
                i = j
                continue
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        i += 1
    return out


# ---------------------------------------------------------------------------
# Cross-Platform KiCad Library Discovery & lib-table Parsing
# ---------------------------------------------------------------------------

def _detect_active_project_dir() -> Path | None:
    """Best-effort detection of the active KiCad project directory without requiring live IPC."""
    headless_pcb = os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()
    if headless_pcb:
        p = Path(headless_pcb).expanduser()
        if p.parent.is_dir():
            return p.parent.resolve()

    try:
        from tools.ipc_client import connect, get_board_file_path

        _, board = connect()
        pcb_path = get_board_file_path(board)
        if pcb_path is not None and pcb_path.parent.is_dir():
            return pcb_path.parent.resolve()
    except Exception:
        pass

    env_cwd = os.environ.get("KICAD_PILOT_CWD") or os.environ.get("KICAD_AI_CWD")
    cand = Path(env_cwd).expanduser() if env_cwd else Path.cwd()
    if cand.is_dir() and (
        (cand / "sym-lib-table").is_file()
        or (cand / "fp-lib-table").is_file()
        or any(cand.glob("*.kicad_pro"))
    ):
        return cand.resolve()
    return None


def _system_library_candidates() -> tuple[list[Path], list[Path]]:
    """Return candidate KiCad 9/10 system `(symbol_dirs, footprint_dirs)` for the current OS."""
    sym_cands: list[Path] = []
    fp_cands: list[Path] = []

    for env_key in ("KICAD10_SYMBOL_DIR", "KICAD9_SYMBOL_DIR", "KICAD_SYMBOL_DIR"):
        v = os.environ.get(env_key, "").strip()
        if v:
            sym_cands.append(Path(v).expanduser())
    for env_key in ("KICAD10_FOOTPRINT_DIR", "KICAD9_FOOTPRINT_DIR", "KICAD_FOOTPRINT_DIR"):
        v = os.environ.get(env_key, "").strip()
        if v:
            fp_cands.append(Path(v).expanduser())

    if sys.platform == "darwin":
        for app_dir in (
            "/Applications/KiCad/KiCad.app/Contents/SharedSupport",
            "/Applications/KiCad 10/KiCad.app/Contents/SharedSupport",
            "/Applications/KiCad 9/KiCad.app/Contents/SharedSupport",
        ):
            base = Path(app_dir)
            sym_cands.append(base / "symbols")
            fp_cands.append(base / "footprints")
    elif sys.platform.startswith("win"):
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        local_app = os.environ.get("LOCALAPPDATA", "")
        win_bases = [
            Path(pf) / "KiCad" / "10.0" / "share" / "kicad",
            Path(pf) / "KiCad" / "9.0" / "share" / "kicad",
            Path(pf) / "KiCad" / "share" / "kicad",
        ]
        if local_app:
            win_bases.extend([
                Path(local_app) / "Programs" / "KiCad" / "10.0" / "share" / "kicad",
                Path(local_app) / "Programs" / "KiCad" / "9.0" / "share" / "kicad",
            ])
        for base in win_bases:
            sym_cands.append(base / "symbols")
            fp_cands.append(base / "footprints")
    else:
        for linux_base in (
            "/usr/share/kicad",
            "/usr/local/share/kicad",
            "/app/share/kicad",
            "/snap/kicad/current/usr/share/kicad",
        ):
            base = Path(linux_base)
            sym_cands.append(base / "symbols")
            fp_cands.append(base / "footprints")

    return sym_cands, fp_cands


def _expand_lib_uri(uri: str, project_dir: Path, var_map: dict[str, str]) -> Path:
    def _repl(m: re.Match[str]) -> str:
        key = m.group(1)
        if key in var_map:
            return var_map[key]
        return os.environ.get(key, m.group(0))

    expanded = _ENV_VAR_RE.sub(_repl, uri.strip())
    p = Path(expanded).expanduser()
    if not p.is_absolute():
        p = project_dir / p
    return p.resolve()


def _parse_lib_table(
    table_path: Path,
    project_dir: Path,
    var_map: dict[str, str],
) -> list[tuple[str, Path]]:
    """Parse a KiCad `sym-lib-table` or `fp-lib-table` and return `[(lib_name, resolved_path)]`."""
    if not table_path.is_file():
        return []
    try:
        tree = _parse_sexpr(table_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    entries: list[tuple[str, Path]] = []
    if not isinstance(tree, list) or len(tree) < 2:
        return entries
    for node in tree[1:]:
        if not isinstance(node, list) or not node or node[0] != "lib":
            continue
        name = ""
        uri = ""
        disabled = False
        for child in node[1:]:
            if isinstance(child, list) and child:
                if child[0] == "name" and len(child) > 1:
                    name = str(child[1]).strip()
                elif child[0] == "uri" and len(child) > 1:
                    uri = str(child[1]).strip()
                elif child[0] == "disabled":
                    disabled = True
        if disabled or not name or not uri:
            continue
        try:
            resolved = _expand_lib_uri(uri, project_dir, var_map)
            if resolved.exists():
                entries.append((name, resolved))
        except Exception:
            continue
    return entries


def discover_kicad_library_dirs(
    project_dir: str | Path | None = None,
    extra_symbol_dirs: Sequence[str | Path] | None = None,
    extra_footprint_dirs: Sequence[str | Path] | None = None,
    include_system: bool = True,
) -> dict[str, Any]:
    """Discover KiCad 9/10 symbol & footprint library directories and project lib-table entries.

    Returns a dict with:
      - `symbol_dirs`: list[Path] of discovered directories containing `.kicad_sym` files
      - `footprint_dirs`: list[Path] of discovered directories containing `.pretty` folders
      - `symbol_files`: dict[str, Path] mapping library nickname -> `.kicad_sym` file
      - `footprint_libs`: dict[str, Path] mapping library nickname -> `.pretty` directory
      - `roots`: list[Path] of all unique searched root paths/tables
    """
    sym_dirs: list[Path] = []
    fp_dirs: list[Path] = []
    roots: list[Path] = []
    seen_sym_dirs: set[Path] = set()
    seen_fp_dirs: set[Path] = set()
    seen_roots: set[Path] = set()

    def _add_root(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen_roots:
            seen_roots.add(rp)
            roots.append(rp)

    def _add_sym_dir(p: Path) -> None:
        if p.is_dir():
            rp = p.resolve()
            if rp not in seen_sym_dirs:
                seen_sym_dirs.add(rp)
                sym_dirs.append(rp)
                _add_root(rp)

    def _add_fp_dir(p: Path) -> None:
        if p.is_dir():
            rp = p.resolve()
            if rp not in seen_fp_dirs:
                seen_fp_dirs.add(rp)
                fp_dirs.append(rp)
                _add_root(rp)

    for d in extra_symbol_dirs or ():
        _add_sym_dir(Path(d).expanduser())
    for d in extra_footprint_dirs or ():
        _add_fp_dir(Path(d).expanduser())

    if include_system:
        sys_syms, sys_fps = _system_library_candidates()
        for d in sys_syms:
            _add_sym_dir(d)
        for d in sys_fps:
            _add_fp_dir(d)

    proj = Path(project_dir).expanduser().resolve() if project_dir is not None else _detect_active_project_dir()
    var_map: dict[str, str] = {}
    if proj is not None:
        var_map["KIPRJMOD"] = str(proj)
    if sym_dirs:
        first_sym = str(sym_dirs[0])
        for k in ("KICAD10_SYMBOL_DIR", "KICAD9_SYMBOL_DIR", "KICAD8_SYMBOL_DIR", "KICAD_SYMBOL_DIR"):
            var_map.setdefault(k, first_sym)
    if fp_dirs:
        first_fp = str(fp_dirs[0])
        for k in ("KICAD10_FOOTPRINT_DIR", "KICAD9_FOOTPRINT_DIR", "KICAD8_FOOTPRINT_DIR", "KICAD_FOOTPRINT_DIR"):
            var_map.setdefault(k, first_fp)

    symbol_files: dict[str, Path] = {}
    footprint_libs: dict[str, Path] = {}

    # 1. Project-local sym-lib-table / fp-lib-table entries take precedence over system libraries
    if proj is not None and proj.is_dir():
        sym_tbl = proj / "sym-lib-table"
        if sym_tbl.is_file():
            _add_root(sym_tbl)
            for name, resolved in _parse_lib_table(sym_tbl, proj, var_map):
                if resolved.is_file() and resolved.suffix.lower() == ".kicad_sym":
                    symbol_files[name] = resolved
                elif resolved.is_dir():
                    _add_sym_dir(resolved)
        fp_tbl = proj / "fp-lib-table"
        if fp_tbl.is_file():
            _add_root(fp_tbl)
            for name, resolved in _parse_lib_table(fp_tbl, proj, var_map):
                if resolved.is_dir() and resolved.suffix.lower() == ".pretty":
                    footprint_libs[name] = resolved
                elif resolved.is_dir():
                    _add_fp_dir(resolved)

    # 2. Scan discovered symbol directories (`*.kicad_sym`)
    for sdir in sym_dirs:
        try:
            for sf in sorted(sdir.glob("*.kicad_sym")):
                if sf.is_file():
                    symbol_files.setdefault(sf.stem, sf)
        except OSError:
            continue

    # 3. Scan discovered footprint directories (`*.pretty`)
    for fdir in fp_dirs:
        try:
            if fdir.suffix.lower() == ".pretty":
                footprint_libs.setdefault(fdir.stem, fdir)
                continue
            for pdir in sorted(fdir.glob("*.pretty")):
                if pdir.is_dir():
                    footprint_libs.setdefault(pdir.stem, pdir)
        except OSError:
            continue

    return {
        "symbol_dirs": sym_dirs,
        "footprint_dirs": fp_dirs,
        "symbol_files": symbol_files,
        "footprint_libs": footprint_libs,
        "roots": roots,
    }


# ---------------------------------------------------------------------------
# Indexed Symbol & Footprint Scanning
# ---------------------------------------------------------------------------

def _index_symbol_file(lib_name: str, sym_path: Path) -> list[dict[str, Any]]:
    """Parse lightweight symbol metadata from a `.kicad_sym` file with mtime/size caching."""
    try:
        st = sym_path.stat()
    except OSError:
        return []
    cache_key = (str(sym_path.resolve()), st.st_mtime_ns, st.st_size)
    cached = _SYM_FILE_CACHE.get(cache_key)
    if cached is not None:
        if not cached or cached[0]["library"] == lib_name:
            return cached
        # Same underlying file referenced under a different nickname in sym-lib-table
        return [{**item, "library": lib_name, "lib_id": f"{lib_name}:{item['name']}"} for item in cached]

    try:
        text = sym_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    raw_syms: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    cur: dict[str, Any] | None = None
    cur_name = ""

    for m in _SYM_INDEX_PAT.finditer(text):
        sname, ext_name, pkey, pval = m.groups()
        if sname is not None:
            uname = _unescape_sexpr(sname)
            if cur is not None and uname.startswith(cur_name + "_") and _SUBUNIT_SUFFIX_RE.match(uname[len(cur_name) + 1 :]):
                continue
            cur_name = uname
            cur = {
                "lib_id": f"{lib_name}:{uname}",
                "library": lib_name,
                "name": uname,
                "extends": "",
                "description": "",
                "datasheet": "",
                "footprint": "",
                "keywords": "",
                "pin_count": 0,
            }
            raw_syms[uname] = cur
            order.append(uname)
        elif cur is None:
            continue
        elif ext_name is not None:
            cur["extends"] = _unescape_sexpr(ext_name)
        elif pkey is not None:
            val = _unescape_sexpr(pval or "")
            if pkey in ("Description", "ki_description") and (pkey == "Description" or not cur["description"]):
                cur["description"] = val
            elif pkey == "Datasheet":
                cur["datasheet"] = val
            elif pkey == "Footprint":
                cur["footprint"] = val
            elif pkey == "ki_keywords":
                cur["keywords"] = val
        else:
            # Matched `(pin `
            cur["pin_count"] += 1

    # Resolve `(extends "BaseSymbol")` inheritance for pin_count and blank metadata fields
    resolved_list: list[dict[str, Any]] = []
    for name in order:
        item = raw_syms[name]
        if item["extends"]:
            chain_seen = {name}
            base_name = item["extends"]
            while base_name and base_name not in chain_seen and base_name in raw_syms:
                chain_seen.add(base_name)
                base = raw_syms[base_name]
                if item["pin_count"] == 0 and base["pin_count"] > 0:
                    item["pin_count"] = base["pin_count"]
                for fld in ("description", "datasheet", "footprint", "keywords"):
                    if not item[fld] and base[fld]:
                        item[fld] = base[fld]
                base_name = base["extends"]
        resolved_list.append(item)

    _SYM_FILE_CACHE[cache_key] = resolved_list
    return resolved_list


def _index_footprint_lib(pretty_dir: Path) -> list[tuple[str, str]]:
    """List `(fp_name, abs_path)` for all `.kicad_mod` files in a `.pretty` directory with mtime caching."""
    try:
        st = pretty_dir.stat()
    except OSError:
        return []
    cache_key = (str(pretty_dir.resolve()), st.st_mtime_ns)
    cached = _FP_LIB_CACHE.get(cache_key)
    if cached is not None:
        return cached
    out: list[tuple[str, str]] = []
    try:
        for p in sorted(pretty_dir.glob("*.kicad_mod")):
            if p.is_file():
                out.append((p.stem, str(p)))
    except OSError:
        return []
    _FP_LIB_CACHE[cache_key] = out
    return out


# ---------------------------------------------------------------------------
# Exposed MCP Tools
# ---------------------------------------------------------------------------

def search_kicad_libraries(query: str, kind: str = "both", limit: int = 20) -> str:
    """Search installed KiCad 9/10 symbol (`.kicad_sym`) and footprint (`.pretty/*.kicad_mod`) libraries.

    Supports case-insensitive multi-token substring matching across library name, part name,
    and symbol `Description` / `ki_keywords` (e.g. `'AMS1117'`, `'Device:R'`, `'0603 resistor'`,
    `'SOT-223'`, `'USBLC6'`).

    Args:
        query: Search terms (space-separated tokens, optionally `Library:PartName`).
        kind: What to search — `'both'` (default), `'symbol'`/`'symbols'`, or `'footprint'`/`'footprints'`.
        limit: Maximum number of matches returned per kind (default 20, max 100).
    """
    q_raw = (query or "").strip()
    if not q_raw:
        return json.dumps({"status": "error", "error": "Query must be a non-empty string."}, separators=(",", ":"))

    kind_l = (kind or "both").strip().lower()
    if kind_l in ("symbol", "symbols", "sym"):
        want_sym, want_fp, kind_norm = True, False, "symbol"
    elif kind_l in ("footprint", "footprints", "fp"):
        want_sym, want_fp, kind_norm = False, True, "footprint"
    else:
        want_sym, want_fp, kind_norm = True, True, "both"

    lim = max(1, min(int(limit), 100))
    lib_info = discover_kicad_library_dirs()
    roots_searched = [str(r) for r in lib_info["roots"]]

    q_lower = q_raw.lower()
    tokens = [t for t in re.split(r"\s+", q_lower) if t]

    # Optional fast library pre-filter when query is a single `Lib:Part` token
    lib_hint = ""
    if len(tokens) == 1 and ":" in tokens[0]:
        lib_hint = tokens[0].split(":", 1)[0].strip()

    sym_matches: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    if want_sym:
        sym_files: dict[str, Path] = lib_info["symbol_files"]
        # Prioritize matching library name first when `Lib:Part` syntax is used
        ordered_libs = list(sym_files.items())
        if lib_hint:
            narrowed = [(ln, p) for ln, p in ordered_libs if lib_hint in ln.lower()]
            if narrowed:
                ordered_libs = narrowed
        for lib_name, sym_path in ordered_libs:
            for item in _index_symbol_file(lib_name, sym_path):
                lib_id_l = item["lib_id"].lower()
                name_l = item["name"].lower()
                haystack = f"{lib_id_l} {item['description'].lower()} {item['keywords'].lower()} {item['footprint'].lower()}"
                if not all(tok in haystack for tok in tokens):
                    continue
                if lib_id_l == q_lower:
                    tier = 0
                elif name_l == q_lower:
                    tier = 1
                elif name_l.startswith(q_lower) or lib_id_l.startswith(q_lower):
                    tier = 2
                elif all(tok in lib_id_l for tok in tokens):
                    tier = 3
                else:
                    tier = 4
                sym_matches.append((
                    (tier, len(item["name"]), lib_id_l),
                    {
                        "lib_id": item["lib_id"],
                        "library": item["library"],
                        "name": item["name"],
                        "description": item["description"],
                        "datasheet": item["datasheet"],
                        "footprint": item["footprint"],
                        "pin_count": item["pin_count"],
                    },
                ))
        sym_matches.sort(key=lambda x: x[0])

    fp_matches: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    if want_fp:
        fp_libs: dict[str, Path] = lib_info["footprint_libs"]
        ordered_fp_libs = list(fp_libs.items())
        if lib_hint:
            narrowed_fp = [(ln, p) for ln, p in ordered_fp_libs if lib_hint in ln.lower()]
            if narrowed_fp:
                ordered_fp_libs = narrowed_fp
        for lib_name, pretty_dir in ordered_fp_libs:
            lib_l = lib_name.lower()
            for fp_name, mod_path in _index_footprint_lib(pretty_dir):
                name_l = fp_name.lower()
                fp_id = f"{lib_name}:{fp_name}"
                fp_id_l = f"{lib_l}:{name_l}"
                if not all(tok in fp_id_l for tok in tokens):
                    continue
                if fp_id_l == q_lower:
                    tier = 0
                elif name_l == q_lower:
                    tier = 1
                elif name_l.startswith(q_lower) or fp_id_l.startswith(q_lower):
                    tier = 2
                else:
                    tier = 3
                fp_matches.append((
                    (tier, len(fp_name), fp_id_l),
                    {
                        "fp_id": fp_id,
                        "library": lib_name,
                        "name": fp_name,
                        "path": mod_path,
                    },
                ))
        fp_matches.sort(key=lambda x: x[0])

    symbols_out = [m[1] for m in sym_matches[:lim]]
    footprints_out = [m[1] for m in fp_matches[:lim]]

    return json.dumps(
        {
            "status": "ok",
            "query": q_raw,
            "kind": kind_norm,
            "symbols": symbols_out,
            "footprints": footprints_out,
            "library_roots_searched": roots_searched,
        },
        separators=(",", ":"),
    )


def _extract_symbol_details_from_tree(tree: list[Any]) -> tuple[dict[str, str], list[dict[str, Any]], str]:
    """Parse properties, pins, and `(extends ...)` base name from a parsed `(symbol ...)` S-expression."""
    props: dict[str, str] = {}
    pins: list[dict[str, Any]] = []
    extends_name = ""

    def _walk_pins(node: list[Any]) -> None:
        if not isinstance(node, list) or not node:
            return
        if node[0] == "pin":
            elec_type = str(node[1]) if len(node) > 1 and isinstance(node[1], str) else ""
            x_mm, y_mm, angle_deg = 0.0, 0.0, 0.0
            pname, pnum = "", ""
            for child in node[1:]:
                if not isinstance(child, list) or not child:
                    continue
                ctag = child[0]
                if ctag == "at" and len(child) >= 3:
                    try:
                        x_mm = round(float(child[1]), 4)
                        y_mm = round(float(child[2]), 4)
                        angle_deg = round(float(child[3]), 2) if len(child) >= 4 else 0.0
                    except (TypeError, ValueError):
                        pass
                elif ctag == "name" and len(child) > 1:
                    pname = str(child[1])
                elif ctag == "number" and len(child) > 1:
                    pnum = str(child[1])
            if pnum or pname:
                pins.append({
                    "number": pnum,
                    "name": pname,
                    "type": elec_type,
                    "x_mm": x_mm,
                    "y_mm": y_mm,
                    "angle_deg": angle_deg,
                })
            return
        for child in node[1:]:
            if isinstance(child, list):
                _walk_pins(child)

    for child in tree[1:]:
        if not isinstance(child, list) or not child:
            continue
        tag = child[0]
        if tag == "extends" and len(child) > 1:
            extends_name = str(child[1])
        elif tag == "property" and len(child) >= 3:
            props[str(child[1])] = str(child[2])
        elif tag == "symbol":
            _walk_pins(child)
        elif tag == "pin":
            _walk_pins(child)

    return props, pins, extends_name


def _flatten_extended_symbol_sexpr(
    target_name: str,
    chain_names: list[str],
    blocks: dict[str, str],
) -> str:
    """Build a self-contained `(symbol "<target_name>" ...)` S-expression by flattening `(extends ...)`."""
    if len(chain_names) <= 1:
        return blocks[target_name]

    # Collect non-property directives, properties (child overrides base), and sub-unit symbol blocks
    prop_order: list[str] = []
    prop_blocks: dict[str, str] = {}
    other_directives: dict[str, str] = {}
    subunit_blocks: list[str] = []
    prop_name_re = re.compile(r'^\(\s*property\s+"((?:\\.|[^"\\])*)"')
    sub_name_re = re.compile(r'^(\(\s*symbol\s+")((?:\\.|[^"\\])*)(")')

    for sname in chain_names:
        blk = blocks[sname]
        for _, _, tag, child in _iter_direct_child_blocks(blk):
            if tag == "extends":
                continue
            if tag == "property":
                pm = prop_name_re.match(child)
                if pm:
                    pk = _unescape_sexpr(pm.group(1))
                    if pk not in prop_blocks:
                        prop_order.append(pk)
                    prop_blocks[pk] = child
            elif tag == "symbol":
                # Rename sub-unit "<Ancestor>_u_s" -> "<target_name>_u_s"
                def _rename_sub(m: re.Match[str]) -> str:
                    old_sub = _unescape_sexpr(m.group(2))
                    if old_sub.startswith(sname + "_"):
                        new_sub = target_name + old_sub[len(sname) :]
                    else:
                        new_sub = old_sub
                    esc = new_sub.replace("\\", "\\\\").replace('"', '\\"')
                    return f"{m.group(1)}{esc}{m.group(3)}"

                subunit_blocks.append(sub_name_re.sub(_rename_sub, child, count=1))
            elif tag:
                other_directives[tag] = child

    esc_target = target_name.replace("\\", "\\\\").replace('"', '\\"')
    lines = [f'(symbol "{esc_target}"']
    for directive in other_directives.values():
        lines.append("\t" + directive)
    for pk in prop_order:
        lines.append("\t" + prop_blocks[pk])
    for sb in subunit_blocks:
        lines.append("\t" + sb)
    lines.append(")")
    return "\n".join(lines)


def inspect_library_symbol(lib_id: str, include_sexpr: bool = False) -> str:
    """Inspect a KiCad library symbol (`'Library:SymbolName'`), resolving `(extends ...)` inheritance cleanly.

    Extracts exact pin definitions (`number`, `name`, `type`, `x_mm`, `y_mm`, `angle_deg`),
    symbol properties (`Reference`, `Value`, `Footprint`, `Datasheet`, `Description`), and
    optionally the ready-to-embed `(symbol ...)` S-expression block (`include_sexpr=True`).

    Args:
        lib_id: Library-qualified symbol identifier (e.g. `'Device:R'`, `'Regulator_Linear:AMS1117-3.3'`).
        include_sexpr: If True, includes the extracted (and inheritance-flattened) `(symbol ...)` S-expression.
    """
    raw_id = (lib_id or "").strip()
    if ":" not in raw_id:
        return json.dumps(
            {"status": "error", "error": f"Invalid lib_id '{raw_id}'. Expected 'Library:SymbolName'."},
            separators=(",", ":"),
        )
    lib_name_req, sym_name_req = [s.strip() for s in raw_id.split(":", 1)]
    if not lib_name_req or not sym_name_req:
        return json.dumps(
            {"status": "error", "error": f"Invalid lib_id '{raw_id}'. Expected 'Library:SymbolName'."},
            separators=(",", ":"),
        )

    lib_info = discover_kicad_library_dirs()
    sym_files: dict[str, Path] = lib_info["symbol_files"]
    resolved_lib_name = lib_name_req if lib_name_req in sym_files else next(
        (k for k in sym_files if k.lower() == lib_name_req.lower()), ""
    )
    if not resolved_lib_name:
        return json.dumps(
            {
                "status": "error",
                "error": f"Symbol library '{lib_name_req}' not found.",
                "library_roots_searched": [str(r) for r in lib_info["roots"]],
            },
            separators=(",", ":"),
        )

    sym_file = sym_files[resolved_lib_name]
    try:
        text = sym_file.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return json.dumps({"status": "error", "error": f"Failed to read '{sym_file}': {exc}"}, separators=(",", ":"))

    blocks = _extract_top_level_symbol_blocks(text)
    target_name = sym_name_req if sym_name_req in blocks else next(
        (k for k in blocks if k.lower() == sym_name_req.lower()), ""
    )
    if not target_name:
        return json.dumps(
            {
                "status": "error",
                "error": f"Symbol '{sym_name_req}' not found in library '{resolved_lib_name}'.",
                "source_file": str(sym_file),
            },
            separators=(",", ":"),
        )

    # Walk `(extends "BaseSymbol")` chain from root ancestor -> target_name (with cycle guard)
    chain_rev: list[str] = []
    parsed_by_name: dict[str, tuple[dict[str, str], list[dict[str, Any]], str]] = {}
    cur_name = target_name
    seen: set[str] = set()
    direct_extends = ""
    while cur_name and cur_name not in seen and cur_name in blocks:
        seen.add(cur_name)
        chain_rev.append(cur_name)
        tree = _parse_sexpr(blocks[cur_name])
        props_c, pins_c, ext_c = _extract_symbol_details_from_tree(tree)
        parsed_by_name[cur_name] = (props_c, pins_c, ext_c)
        if cur_name == target_name:
            direct_extends = ext_c
        cur_name = ext_c if ext_c in blocks else ""

    chain = list(reversed(chain_rev))  # root_base -> ... -> target_name

    merged_props: dict[str, str] = {}
    merged_pins: list[dict[str, Any]] = []
    for sname in chain:
        props_c, pins_c, _ = parsed_by_name[sname]
        for pk, pv in props_c.items():
            merged_props[pk] = pv
        if pins_c:
            merged_pins.extend(pins_c)

    merged_pins.sort(key=lambda p: (_natural_pin_key(p["number"]), p["name"]))

    # Order standard KiCad symbol properties cleanly first
    std_keys = ("Reference", "Value", "Footprint", "Datasheet", "Description")
    ordered_props: dict[str, str] = {}
    for k in std_keys:
        if k in merged_props:
            ordered_props[k] = merged_props[k]
    for k, v in merged_props.items():
        if k not in ordered_props:
            ordered_props[k] = v

    payload: dict[str, Any] = {
        "status": "ok",
        "lib_id": f"{resolved_lib_name}:{target_name}",
        "library": resolved_lib_name,
        "name": target_name,
        "extends": direct_extends or None,
        "source_file": str(sym_file),
        "properties": ordered_props,
        "pin_count": len(merged_pins),
        "pins": merged_pins,
    }
    if include_sexpr:
        payload["sexpr"] = _flatten_extended_symbol_sexpr(target_name, chain, blocks)

    return json.dumps(payload, separators=(",", ":"))


LIBRARY_LOOKUP_TOOLS = [
    search_kicad_libraries,
    inspect_library_symbol,
]
