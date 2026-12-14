# KiCad Pilot

**A 99-tool KiCad 9/10 MCP Engineering Harness + Native Docked `AI Chat` Plugin for PCB & Schematic Editors.**

Plug KiCad directly into **Claude Code**, **Cursor**, **OpenAI Codex**, **Antigravity**, or any MCP-compatible AI workflow — or use the built-in native docked **AI Chat** panel right inside KiCad's PCB Editor and Schematic Editor with Cursor-style **Accept / Reject** review diffs.

![KiCad Pilot live demo: group move with rerouting, multi-channel replication, and per-change diff review inside KiCad](docs/screenshots/demo.gif)

---

## Screenshots

### Docked `AI Chat` in KiCad PCB Editor (Live Diff & Review Changes)
Move component clusters, preserve trace widths & differential pairs, and accept or revert individual copper/placement edits live in RAM:

![Docked AI Chat in KiCad PCB Editor showing expanded Review Changes diff](docs/screenshots/pcb-docked-diff.png)

### Docked `AI Chat` in KiCad Schematic Editor (Cross-Probed Pin Swaps & Diffs)
The same shared conversation auto-docks inside Schematic Editor with live selection sync, cross-probing highlights, and per-change Accept/Reject:

![Docked AI Chat in KiCad Schematic Editor showing Review Changes and live cross-probing](docs/screenshots/schematic-docked-diff.png)

### Color-Coded Pin-Swap Crossing Diff & Staged Schematic SVG Preview (Dark & Light Themes)
Inspect before/after pin assignments with an interactive color-coded signal crossing map (left) and a tightly cropped vector schematic SVG preview with highlighted diff boxes before committing edits to `.kicad_sch` (right):

![Color-coded pin-swap diff and cropped staged schematic SVG preview in dark and light mode](docs/screenshots/pinswap-and-schematic-svg-diff.png)

### Multi-Channel Copper Replication (`replicate_channel`)
Select a routed channel and replicate its exact placement, trace widths, layers, and vias across identical channels with live DRC delta reporting:

![Multi-channel PCB replication inside KiCad PCB Editor](docs/screenshots/pcb-channel-replication.png)

### Interactive Plan Mode & Whole-Board Floorplanning (`save_board_plan` + `render_floorplan_plan`)
Before moving a single footprint or laying copper, Plan Mode analyzes schematic connectivity and board geometry to produce a feasibility-checked floorplan with color-coded functional zones, RF/isolation keepout moats, edge-connector assignments, zone fill-density budgets, and ordered execution phases:

![Plan Mode whole-board floorplan showing color-coded functional zones, RF and isolation keepouts, edge assignments, and zone density budgets](docs/screenshots/plan-mode-floorplan.png)

---

## Highlights

- **Pure KiCad IPC MCP Server (`--mcp-only` = Zero SWIG):** `mcp_server.py` and all 99 tools run purely over the KiCad 9/10 IPC API (`kicad-python`) + `kicad-cli` with **zero `pcbnew` / SWIG dependency** by default (only the opt-in headless mode, `KICAD_PILOT_HEADLESS_PCB`, used by `evals/`, drives a `pcbnew` subprocess), compatible with both `mcp` 1.x and 2.x. *(See [Architecture & KiCad API Notes](#architecture--kicad-api-notes) below regarding the optional docked UI plugin.)*
- **Non-Destructive Live IPC Editing:** Every PCB edit happens live in KiCad RAM via the KiCad 9/10 IPC API (`kicad-python`). Tools never overwrite your saved `.kicad_pcb` on disk — `Cmd+Z` / `Ctrl+Z` and **Discard Changes** always work cleanly.
- **Hardened Local Backend & Least-Privilege Agent Execution:** Strict `Host` allowlist (anti-DNS-rebinding), `Origin`/`Referer`/`Sec-Fetch-Site` enforcement (anti-CSRF), race-safe `0600` session token (`X-KiCad-Pilot-Token`, zero cookies on `127.0.0.1`), attachment path confinement + upload size caps, and sandboxed least-privilege CLI flags (no `--dangerously-skip-permissions` by default).
- **Native Docked `AI Chat` Panel (PCB + Schematic):** Embeds a native WebView dock pane inside KiCad's `wxAuiManager` that auto-docks in both **PCB Editor** and **Schematic Editor**, syncs live selection pills, supports `@mentions` (footprints, nets, `@DRC`, `@unrouted`), screenshot capture/paste, Stop/Cancel generation (`■`), and dark/light theme matching.
- **Bring Your Own Agent (BYO CLI):** Switch between **Claude Code** (`sonnet`/`haiku`/`opus`), **OpenAI Codex**, and **Antigravity** inside the docked panel — or use the `kicad-pilot` MCP server standalone from your favorite IDE/CLI.
- **Cursor-Style Review Changes & Staged Schematic Diffs:**
  - Click any change row to highlight footprints/nets/pins live across PCB and Schematic.
  - **Accept / Reject / Accept All / Reject All** with atomic pre-turn snapshots.
  - Color-coded MCU pin-swap diffs with staged `.kicad_sch` writes (zero schematic disk writes until **Accept**) and an inline cropped vector **SVG** before/after preview lightbox.
  - Automatic **Discard Changes** reconciliation when closing a board without saving.
- **Closed-Loop Human-Style Routing, Tuning & Channel Replication:**
  - **High-Speed Atomic Batch & Context Tools:** `inspect_subcircuit_context` gathers footprint, pad, net, and corridor context in 1 call; `route_segments_batch` and `add_schematic_wires_batch` commit multi-net routes/wires atomically with exact rotated pad OBB collision checking.
  - **3-Stage `move_group_and_reroute`:** Slides/extends traces planarly first, locally rips only collided windows, preserves original track widths, stationary vias, and coupled differential pairs, and reports live `drc_delta`.
  - **True Copper-Cloning `replicate_channel`:** Clones exact internal channel tracks, widths, layers, and vias, automatically stacks off-board target channels inside `Edge.Cuts`, taps power buses locally at exact bus width, and routes remaining signal nets.
  - **Off-Board Ratsnest Placement (`place_offboard_parts`):** Pulls off-board footprints inside `Edge.Cuts` near their ratsnest gravity centers while avoiding existing courtyards and keepout zones.
  - **Obstacle X-Ray, Blocker Shove & Diff-Pair Tuning (`diagnose_unrouted_net`, `autoroute_nets`, `autoroute_diff_pairs`, `tune_trace_length`):** Inspects blocking traces/vias and open 2-layer via-escape sites, shoves blocking traces or inserts clean escape stubs + vias, routes Dubins coupled diff pairs, and inserts obstacle-/pair-aware single-sided length-matching meanders.
  - **Collision- & Keepout-Safe Power Integrity (`add_copper_pour`, `add_keepout_zone`, `stitch_gnd_vias`, `fix_gnd_islands_and_thermals`, `resize_net_tracks_and_vias`):** Multi-layer track/pad/NPTH/keepout-aware GND stitching with automatic board-rule via clamping, uniform board distribution, thermal/island repair, and automatic zone refills.
- **Datasheet-First Co-Design:** Automatically fetches and caches official component PDF datasheets (`<project>/datasheets/` + `~/.kicad-mcp/datasheets/`), extracts strapping/ADC1/USB/keepout constraints (with net-name lock fallback on PCB-only boards), and scopes schematic sync strictly to the active board's `.kicad_sch` and hierarchical sub-sheets.
- **Interactive Floorplanning & Plan Mode:** `analyze_board_for_planning`, `save_board_plan`, `render_floorplan_plan`, and `preview_floorplan_overlay` support structured multi-phase board planning before copper edits.
- **Built-In Spatial Vision & 3D Rendering:** Renders `[0..100]` UV-gridded board views with DRC hotspots directly from live IPC (pure Pillow, zero external dependencies) plus photorealistic 3D views via `kicad-cli`.

---

## Requirements

- **KiCad 9.0 or 10.0** with IPC API enabled (`Preferences -> Plugins -> [x] Enable KiCad API`)
- **Python 3.10+**
- **Linux (Debian/Ubuntu) — for the docked `AI Chat` panel only:** `sudo apt install python3-wxgtk-webview4.0` *(provides `wx.html2` WebView for KiCad's system wxPython; not needed for `--mcp-only`)*
- At least one MCP client or CLI agent:
  - [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (`claude`)
  - [Cursor](https://cursor.com)
  - [OpenAI Codex CLI](https://github.com/openai/codex) (`codex`)
  - Antigravity (`agy`)
- *(Optional, recommended for Rust A\* & Dubins diff-pair autorouting)* [KiCadRoutingTools](https://github.com/drandyhaas/KiCadRoutingTools) — installed automatically with `--with-router`, at the exact commit pinned in [`router.lock`](router.lock) (the installer refuses to fetch an unpinned version; bump the SHA and `KRT_TAG` there after testing a newer upstream commit). The installer runs the router's `build_router.py`, which downloads the prebuilt `grid_router` binary for that release, so no Rust toolchain is needed; it falls back to a `cargo` build only if no binary matches your platform. The router's `ortools` dependency is skipped: only its bus step (`awx/`) uses it, Pilot never calls that step, and `ortools` needs protobuf 6 while `kicad-python` needs protobuf < 6.

---

## Quick Start

### macOS & Linux

```bash
git clone https://github.com/Ssbullock/kicad-pilot.git
cd kicad-pilot

# Install MCP server + docked 'AI Chat' KiCad plugin:
./install.sh

# Or include the optional Rust A* / Dubins diff-pair autorouter:
./install.sh --with-router

# Or install the standalone MCP server only (no KiCad dock plugin):
./install.sh --mcp-only
```

### Windows (PowerShell)

```powershell
git clone https://github.com/Ssbullock/kicad-pilot.git
cd kicad-pilot
.\install.ps1 -WithRouter
```

### Enable KiCad IPC & Open `AI Chat`

1. Open KiCad 9/10 and enable the IPC API:
   **Preferences → Plugins → ☑ Enable KiCad API**
2. Open any `.kicad_pcb` in **PCB Editor**.
3. Click **Tools → External Plugins → AI Chat** (or the toolbar icon).
   - The **AI Chat** panel docks inside PCB Editor and automatically docks inside **Schematic Editor** when opened.

---

## Plug `kicad-pilot` MCP into Your Own Workflow

You can use the 99-tool MCP server directly inside any MCP client — with or without the docked KiCad plugin.

### Claude Code

```bash
claude mcp add kicad-pilot -- /ABSOLUTE/PATH/TO/kicad-pilot/.venv/bin/python /ABSOLUTE/PATH/TO/kicad-pilot/mcp_server.py
```

### Cursor / Antigravity / Standard MCP JSON

Add to your MCP config (`~/.cursor/mcp.json`, `.mcp.json`, etc. — templates in [`examples/`](examples/)):

```json
{
  "mcpServers": {
    "kicad-pilot": {
      "command": "/ABSOLUTE/PATH/TO/kicad-pilot/.venv/bin/python",
      "args": ["/ABSOLUTE/PATH/TO/kicad-pilot/mcp_server.py"]
    }
  }
}
```

### OpenAI Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.kicad-pilot]
command = "/ABSOLUTE/PATH/TO/kicad-pilot/.venv/bin/python"
args = ["/ABSOLUTE/PATH/TO/kicad-pilot/mcp_server.py"]
```

---

## Tool Suite (99 MCP Tools)

| Category | Count | Tools |
| --- | :---: | --- |
| **Placement & Channel Replication** | 15 | `get_board_summary`, `get_selected_footprints`, `find_footprints`, `get_net_connections`, `inspect_subcircuit_context`, `select_footprints`, `select_tracks`, `lock_footprints`, `move_footprints`, `move_with_connected_tracks`, `place_near_pin`, `place_offboard_parts`, `replicate_channel`, `align_and_distribute`, `snap_components_near` |
| **Routing & Rules** | 13 | `get_net_classes`, `set_net_class`, `get_tracks_and_vias`, `resize_net_tracks_and_vias`, `route_net_segments`, `route_segments_batch`, `add_vias`, `push_tracks_and_vias`, `delete_tracks_and_vias`, `measure_net_length`, `check_diff_pair_skew`, `apply_teardrops`, `round_tracks` |
| **Rust A\* & Diff-Pair Autorouting** | 5 | `get_unrouted_nets`, `diagnose_unrouted_net`, `autoroute_nets`, `autoroute_diff_pairs`, `move_group_and_reroute` |
| **Zones, Keepouts, Edge.Cuts & 3D** | 13 | `get_board_outline`, `get_zones`, `set_board_outline`, `add_board_cutout`, `add_keepout_zone`, `add_copper_pour`, `refill_zones`, `fix_gnd_islands_and_thermals`, `delete_zones`, `stitch_gnd_vias`, `inspect_3d_models`, `find_missing_3d_models`, `set_3d_model` |
| **PCB Polish & Fabrication** | 8 | `flip_footprints`, `swap_tracks_layer_with_vias`, `set_values_visibility`, `move_reference_text`, `tidy_silkscreen`, `tune_trace_length`, `fanout_ic`, `export_jlcpcb_fab` |
| **Schematic Authoring & Duplication** | 7 | `duplicate_schematic_circuit`, `move_schematic_circuit`, `delete_schematic_items`, `add_schematic_symbol`, `add_schematic_wire_and_label`, `add_schematic_wires_batch`, `rename_schematic_net_labels` |
| **Schematic Inspection & ERC** | 5 | `get_schematic_summary`, `inspect_schematic_part`, `find_schematic_pcb_mismatches`, `update_schematic_symbol_property`, `run_schematic_erc` |
| **Spatial Vision & 3D Rendering** | 6 | `inspect_spatial_map`, `inspect_region`, `propose_sections`, `run_live_drc`, `render_board_view`, `render_3d_view` |
| **Board Floorplanning & Plan Mode** | 6 | `analyze_board_for_planning`, `save_board_plan`, `get_board_plan`, `update_plan_phase`, `render_floorplan_plan`, `preview_floorplan_overlay` |
| **Design Review Audits** | 5 | `audit_decoupling`, `audit_pullups_and_buses`, `audit_power_rails`, `audit_bom_health`, `inspect_pin_sides` |
| **Datasheet Discovery & Constraints** | 3 | `get_component_datasheet`, `get_mcu_pin_constraints`, `sync_project_datasheets` |
| **Spatial Congestion & Packing** | 3 | `check_routing_congestion`, `pack_cluster`, `simplify_traces` |
| **Design Rules & Live DRC/ERC Delta** | 2 | `get_project_design_rules`, `verify_drc_and_erc` |
| **PCB-Schematic Co-Design & Pin Swaps** | 2 | `analyze_pin_swaps`, `apply_pin_swaps` |
| **Placement & Thermal Audits** | 2 | `check_local_routability`, `audit_placement` |
| **Schematic Legibility & Firmware Sync** | 2 | `check_schematic_legibility`, `sync_firmware_pinout` |
| **Parametric & Semantic Block Solvers** | 2 | `solve_component_values`, `semantic_block_sync` |

---

## Architecture & KiCad API Notes

```
┌──────────────────────────────────────────────────────────┐
│ KiCad 9/10 PCB Editor & Schematic Editor                 │
│  ├── Native Docked "AI Chat" Plugin (optional; uses      │
│  │   pcbnew.ActionPlugin + wxAuiManager + WebView)       │
│  └── KiCad IPC API (in-memory live board edits)          │
└───────────────┬──────────────────────────────┬───────────┘
                │ HTTP + SSE (127.0.0.1:8765)  │ IPC Socket
                │ Host/Origin + Session Token  │ (Pure IPC, 0 SWIG)
┌───────────────▼──────────────┐   ┌───────────▼───────────┐
│ server.py + ui.html          │   │ mcp_server.py         │
│ • BYO Agent Switcher         ├──►│ (kicad-pilot, stdio)  │
│ • Least-Privilege CLI Mode   │   │ • 99 Engineering Tools│
│ • Review Changes + SVG Diff  │   │ • Atomic Snapshots    │
│ • Live @mentions & Stop (■)  │   │ • Rust A* Autorouter  │
└──────────────────────────────┘   │ • kicad-cli DRC/ERC   │
                                   └───────────────────────┘
```

### Pure IPC vs. SWIG (`pcbnew`) Separation
- **`mcp_server.py` + all 99 tools (`tools/*.py`):** Pure KiCad 9/10 **IPC API** (`kicad-python` / `kipy`) + `kicad-cli` — **free of SWIG (`pcbnew`) by default**. The one exception is the opt-in headless mode: setting `KICAD_PILOT_HEADLESS_PCB` (used by `evals/`) loads the board through `tools/_pcbnew_headless_worker.py`, which runs under KiCad's Python and imports `pcbnew`. If you want a strictly SWIG-free setup, install with `./install.sh --mcp-only` and connect `kicad-pilot` directly to Claude Code, Cursor, or Codex.
- **`plugin/kicad_ai_chat_plugin.py` (optional docked UI):** Imports `pcbnew` (`pcbnew.ActionPlugin`, `pcbnew.GetBoard()`) solely because KiCad 9/10's IPC plugin API does not yet expose an in-process `wxAuiManager` dockable WebView pane hook. Once KiCad IPC adds native UI docking panes, this bridge can drop `pcbnew` completely.

---

## Security Model

The local `AI Chat` HTTP backend (`server.py`, bound to `127.0.0.1:8765`) enforces defense-in-depth protections against browser CSRF, DNS rebinding, and unintended shell execution:

1. **Anti-DNS-Rebinding (`Host` allowlist):** Rejects any request whose `Host` header is not strictly loopback (`127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>`) with `403 Forbidden`.
2. **Anti-CSRF (`Origin` / `Referer` / `Sec-Fetch-Site` + Zero CORS):** Rejects cross-origin `Origin`, `Referer`, `Sec-Fetch-Site: cross-site`, and `OPTIONS` preflights with `403 Forbidden`, and enforces `Content-Type: application/json` on JSON POST routes.
3. **Race-Safe Cryptographic Session Token (`0600`, Zero Cookies):** Generates a 256-bit token atomically (`O_CREAT|O_EXCL`, mode `0600`) in `~/.kicad-pilot/.session_token`. Cookies are intentionally **not** used on `127.0.0.1` (browsers share cookies across all localhost ports). Every `POST` and API `GET` route requires the `X-KiCad-Pilot-Token` header; `/ui`, `/events`, and `/attachments/*` accept `?token=`. `/health` returns only `{"ok": true, "ready": true}`.
4. **Attachment Confinement & Size Limits:** `/attachments/upload` enforces a 15 MB cap (`413 Payload Too Large`), and `/chat` strictly confines `attachments[].path` inside `.attachments/`.
5. **Least-Privilege CLI Sandboxing (No `--dangerously-skip-permissions` by default):**
   - **Claude Code:** Launched with `--strict-mcp-config`, `--tools Read`, `--allowedTools mcp__kicad-pilot__* Read`, and `--disallowedTools Bash Write Edit MultiEdit NotebookEdit WebFetch WebSearch` — shell and arbitrary file-write tools are completely disabled.
   - **Antigravity (`agy`):** Launched with `--sandbox` (terminal restrictions enabled).
   - **Codex CLI:** Launched with `--sandbox read-only`.
   - Set `KICAD_PILOT_ALLOW_UNSAFE_PERMISSIONS=1` **only** if you intentionally want unrestricted agent CLI permissions in an isolated environment.

---

## Environment Variables (Optional)

| Variable | Description | Default |
| --- | --- | --- |
| `KICAD_CLI` | Explicit path to `kicad-cli` binary | Auto-detected (macOS/Linux/Windows) |
| `KICAD_ROUTING_TOOLS_DIR` | Path to `KiCadRoutingTools` checkout | `./vendor/KiCadRoutingTools` |
| `KICAD_PILOT_DIR` | Override install directory used by the KiCad plugin | Read from `~/.kicad-pilot/config.json` |
| `KICAD_PILOT_CWD` | Default workspace directory for agent CLIs | Active KiCad board's project directory |
| `KICAD_PILOT_PORT` | Local port for the `AI Chat` backend server | `8765` |
| `KICAD_PILOT_TOKEN` | Optional fixed session token (otherwise generated per launch) | Random 256-bit token (`0600`) |
| `KICAD_PILOT_ALLOW_UNSAFE_PERMISSIONS` | Opt-in (`1`) to allow `--dangerously-skip-permissions` | `0` (disabled / sandboxed) |
| `KICAD_MCP_DATASHEET_DIR` | Shared global cache for downloaded PDF datasheets | `~/.kicad-mcp/datasheets` |
| `KICAD_PILOT_AUTO_RELOAD_SCH` | Set to `0` to stop the plugin from reloading the Schematic Editor (File → Revert) after agent edits | `1` |

---

## Schematic Edits While the Schematic Editor Is Open

Schematic tools edit `.kicad_sch` on disk, while KiCad's Schematic Editor keeps its own copy in memory. To avoid losing work on either side:

- The plugin publishes the Schematic Editor state (open / unsaved, from the `*` in the window title) to `.editor_state/<pid>.json`.
- Agent writes, Accept of staged pin swaps, and Reject are **refused while the Schematic Editor has unsaved changes**. Save (Ctrl+S) or discard your edits, then retry.
- After an agent write the plugin reloads a clean Schematic Editor automatically (File → Revert; KiCad may ask for confirmation). If it cannot (unsaved edits appeared meanwhile, or the menu item isn't found in a non-English UI) a warning appears in the chat: **don't save the editor before reloading**, or it will overwrite the agent's change.
- Reject only restores a `.kicad_sch` that still matches what the agent wrote; if you saved changes to it afterwards, Reject refuses instead of overwriting them.
- Without the plugin (MCP used from a plain CLI), the guard can't see the editor; it only blocks when a newer KiCad `_autosave-*` file exists and otherwise returns a warning.

---

## Running Tests

```bash
.venv/bin/python -m pytest -q tests/
```

---

## Troubleshooting

- **"AI Chat backend failed to start"**: Check `~/.kicad-pilot/server.log` for the exact Python traceback, or start `.venv/bin/python server.py` manually to test.
- **Plugin missing or WebView error on Linux**: Debian/Ubuntu ships `wx.html2` separately — install it with `sudo apt install python3-wxgtk-webview4.0` (Fedora: `sudo dnf install python3-wxpython4-webview`) and restart KiCad.
- **"Could not connect to KiCad IPC API"**: Make sure KiCad 9/10 PCB Editor is open with a `.kicad_pcb` loaded and **Preferences → Plugins → Enable KiCad API** is checked.
- **"KiCad PCB Editor is currently busy"**: Click the PCB canvas and press `Esc` (or close any open modal dialog such as DRC or Properties), then retry.
- **"Rust router module not found" / "Rust router version mismatch"**: Re-run `./install.sh --with-router` (or `cd vendor/KiCadRoutingTools && ../../.venv/bin/python build_router.py --tag <KRT_TAG from router.lock>`). There is no pure-Python fallback.
- **"KiCadRoutingTools not found"**: Run `./install.sh --with-router` (or set `KICAD_ROUTING_TOOLS_DIR` to your local checkout of [drandyhaas/KiCadRoutingTools](https://github.com/drandyhaas/KiCadRoutingTools)).
- **Schematic PNG capture (`rsvg-convert` not found)**: Install `librsvg` (`brew install librsvg` on macOS, `sudo apt install librsvg2-bin` on Debian/Ubuntu) if you use the camera Capture button inside Schematic Editor.

---

## License

[MIT](LICENSE)
