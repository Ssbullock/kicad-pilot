# KiCad Pilot

**An 87-tool KiCad 9/10 MCP Engineering Harness + Native Docked `AI Chat` Plugin for PCB & Schematic Editors.**

Plug KiCad directly into **Claude Code**, **Cursor**, **OpenAI Codex**, **Antigravity**, or any MCP-compatible AI workflow — or use the built-in native docked **AI Chat** panel right inside KiCad's PCB Editor and Schematic Editor with Cursor-style **Accept / Reject** review diffs.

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

---

## Highlights

- **Non-Destructive Live IPC Editing:** Every PCB edit happens live in KiCad RAM via the KiCad 9/10 IPC API (`kicad-python`). Tools never overwrite your saved `.kicad_pcb` on disk — `Cmd+Z` / `Ctrl+Z` and **Discard Changes** always work cleanly.
- **Native Docked `AI Chat` Panel (PCB + Schematic):** Embeds a native WebView dock pane inside KiCad's `wxAuiManager` that auto-docks in both **PCB Editor** and **Schematic Editor**, syncs live selection pills, supports `@mentions` (footprints, nets, `@DRC`, `@unrouted`), screenshot capture/paste, Stop/Cancel generation (`■`), and dark/light theme matching.
- **Bring Your Own Agent (BYO CLI):** Switch between **Claude Code** (`sonnet`/`haiku`/`opus`), **OpenAI Codex**, and **Antigravity** inside the docked panel — or use the `kicad-pilot` MCP server standalone from your favorite IDE/CLI.
- **Cursor-Style Review Changes & Staged Schematic Diffs:**
  - Click any change row to highlight footprints/nets/pins live across PCB and Schematic.
  - **Accept / Reject / Accept All / Reject All** with atomic pre-turn snapshots.
  - Color-coded MCU pin-swap diffs with staged `.kicad_sch` writes (zero schematic disk writes until **Accept**) and an inline cropped vector **SVG** before/after preview lightbox.
  - Automatic **Discard Changes** reconciliation when closing a board without saving.
- **Closed-Loop Human-Style Routing & Channel Replication:**
  - **3-Stage `move_group_and_reroute`:** Slides/extends traces planarly first, locally rips only collided windows, preserves original track widths and coupled differential pairs, and reports live `drc_delta`.
  - **True Copper-Cloning `replicate_channel`:** Clones exact internal channel tracks, widths, layers, and vias, automatically stacks off-board target channels inside `Edge.Cuts`, taps power buses locally at exact bus width, and routes remaining signal nets.
  - **Off-Board Ratsnest Placement (`place_offboard_parts`):** Pulls off-board footprints inside `Edge.Cuts` near their ratsnest gravity centers while avoiding existing courtyards and keepout zones.
  - **Obstacle X-Ray & Blocker Shove (`diagnose_unrouted_net` + `autoroute_nets`):** Inspects blocking traces/vias and open 2-layer via-escape sites, automatically shoves blocking traces or inserts short escape stubs + vias to reach zero airwires.
- **Datasheet-First Co-Design:** Automatically fetches and caches official component PDF datasheets (`<project>/datasheets/` + `~/.kicad-mcp/datasheets/`), extracts strapping/ADC/USB/keepout constraints, and protects critical MCU pins during scoped pin-swapping.
- **Built-In Spatial Vision & 3D Rendering:** Renders `[0..100]` UV-gridded board views with DRC hotspots directly from live IPC (pure Pillow, zero external dependencies) plus photorealistic 3D views via `kicad-cli`.

---

## Requirements

- **KiCad 9.0 or 10.0** with IPC API enabled (`Preferences -> Plugins -> [x] Enable KiCad API`)
- **Python 3.10+**
- At least one MCP client or CLI agent:
  - [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (`claude`)
  - [Cursor](https://cursor.com)
  - [OpenAI Codex CLI](https://github.com/openai/codex) (`codex`)
  - Antigravity (`agy`)
- *(Optional, recommended for Rust A\* & Dubins diff-pair autorouting)* [KiCadRoutingTools](https://github.com/drandyhaas/KiCadRoutingTools) — installed automatically with `--with-router`.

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

You can use the 87-tool MCP server directly inside any MCP client — with or without the docked KiCad plugin.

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

## Tool Suite (87 MCP Tools)

| Category | Count | Tools |
| --- | :---: | --- |
| **Placement & Channel Replication** | 13 | `get_board_summary`, `get_selected_footprints`, `find_footprints`, `get_net_connections`, `select_footprints`, `lock_footprints`, `move_footprints`, `move_with_connected_tracks`, `place_near_pin`, `place_offboard_parts`, `replicate_channel`, `align_and_distribute`, `snap_components_near` |
| **Routing & Rules** | 12 | `get_net_classes`, `set_net_class`, `get_tracks_and_vias`, `resize_net_tracks_and_vias`, `route_net_segments`, `add_vias`, `push_tracks_and_vias`, `delete_tracks_and_vias`, `measure_net_length`, `check_diff_pair_skew`, `apply_teardrops`, `round_tracks` |
| **Rust A\* & Diff-Pair Autorouting** | 5 | `get_unrouted_nets`, `diagnose_unrouted_net`, `autoroute_nets`, `autoroute_diff_pairs`, `move_group_and_reroute` |
| **Zones, Keepouts, Edge.Cuts & 3D** | 11 | `get_board_outline`, `set_board_outline`, `add_board_cutout`, `add_keepout_zone`, `add_copper_pour`, `refill_zones`, `delete_zones`, `stitch_gnd_vias`, `inspect_3d_models`, `find_missing_3d_models`, `set_3d_model` |
| **PCB Polish & Fabrication** | 8 | `flip_footprints`, `swap_tracks_layer_with_vias`, `set_values_visibility`, `move_reference_text`, `tidy_silkscreen`, `tune_trace_length`, `fanout_ic`, `export_jlcpcb_fab` |
| **Schematic Authoring & Duplication** | 6 | `duplicate_schematic_circuit`, `move_schematic_circuit`, `delete_schematic_items`, `add_schematic_symbol`, `add_schematic_wire_and_label`, `rename_schematic_net_labels` |
| **Schematic Inspection & ERC** | 5 | `get_schematic_summary`, `inspect_schematic_part`, `find_schematic_pcb_mismatches`, `update_schematic_symbol_property`, `run_schematic_erc` |
| **Spatial Vision & 3D Rendering** | 6 | `inspect_spatial_map`, `inspect_region`, `propose_sections`, `run_live_drc`, `render_board_view`, `render_3d_view` |
| **Design Review Audits** | 5 | `audit_decoupling`, `audit_pullups_and_buses`, `audit_power_rails`, `audit_bom_health`, `inspect_pin_sides` |
| **Datasheet Discovery & Constraints** | 3 | `get_component_datasheet`, `get_mcu_pin_constraints`, `sync_project_datasheets` |
| **Spatial Congestion & Packing** | 3 | `check_routing_congestion`, `pack_cluster`, `simplify_traces` |
| **Design Rules & Live DRC/ERC Delta** | 2 | `get_project_design_rules`, `verify_drc_and_erc` |
| **PCB-Schematic Co-Design & Pin Swaps** | 2 | `analyze_pin_swaps`, `apply_pin_swaps` |
| **Placement & Thermal Audits** | 2 | `check_local_routability`, `audit_placement` |
| **Schematic Legibility & Firmware Sync** | 2 | `check_schematic_legibility`, `sync_firmware_pinout` |
| **Parametric & Semantic Block Solvers** | 2 | `solve_component_values`, `semantic_block_sync` |

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│ KiCad 9/10 PCB Editor & Schematic Editor                 │
│  ├── Native Docked "AI Chat" Plugin (wxAuiManager +      │
│  │   wx.html2.WebView, crash-safe timers, Discard sync)  │
│  └── KiCad IPC API (in-memory live board edits)          │
└───────────────┬──────────────────────────────┬───────────┘
                │ HTTP + SSE (127.0.0.1:8765)  │ IPC Socket
┌───────────────▼──────────────┐   ┌───────────▼───────────┐
│ server.py + ui.html          │   │ mcp_server.py         │
│ • BYO Agent Switcher         ├──►│ (kicad-pilot, stdio)  │
│ • Review Changes + SVG Diff  │   │ • 87 Engineering Tools│
│ • Live @mentions & Stop (■)  │   │ • Atomic Snapshots    │
└──────────────────────────────┘   │ • Rust A* Autorouter  │
                                   │ • kicad-cli DRC/ERC   │
                                   └───────────────────────┘
```

---

## Environment Variables (Optional)

| Variable | Description | Default |
| --- | --- | --- |
| `KICAD_CLI` | Explicit path to `kicad-cli` binary | Auto-detected (macOS/Linux/Windows) |
| `KICAD_ROUTING_TOOLS_DIR` | Path to `KiCadRoutingTools` checkout | `./vendor/KiCadRoutingTools` |
| `KICAD_PILOT_DIR` | Override install directory used by the KiCad plugin | Read from `~/.kicad-pilot/config.json` |
| `KICAD_PILOT_CWD` | Default workspace directory for agent CLIs | Active KiCad board's project directory |
| `KICAD_PILOT_PORT` | Local port for the `AI Chat` backend server | `8765` |
| `KICAD_MCP_DATASHEET_DIR` | Shared global cache for downloaded PDF datasheets | `~/.kicad-mcp/datasheets` |
| `KICAD_PILOT_TOKEN` | Pin the local API token instead of using `.server_token` | Generated on first start |
| `KICAD_PILOT_ALLOWED_HOSTS` | Extra `Host` header values to accept (comma-separated) | Loopback only |
| `KICAD_PILOT_ALLOWED_ORIGINS` | Extra browser origins to accept (comma-separated) | Same origin only |

---

## Security Model

The `AI Chat` backend launches agent CLIs with `--dangerously-skip-permissions`, so the local HTTP server is treated as a privileged endpoint. Every request goes through `security.LocalOnlyGuard`, which rejects it unless:

- the `Host` header is `127.0.0.1`, `localhost` or `[::1]` on the configured port (blocks DNS rebinding);
- the browser-reported `Origin` / `Sec-Fetch-Site` is our own origin (blocks pages on other sites and on other localhost ports);
- it carries the per-install token from `.server_token` as `X-KiCad-Pilot-Token` header or `?token=` query parameter (only `/health` is exempt).

The KiCad plugin reads `.server_token` and passes it automatically. To open the UI in a regular browser, use `http://127.0.0.1:8765/ui?token=<contents of .server_token>`. Delete the file and restart the server to rotate the token. On Windows the file inherits the folder ACL, so keep the install under your user profile rather than a shared location such as `C:\`.

---

## Running Tests

```bash
.venv/bin/python tests/test_crash_and_discard.py
.venv/bin/python -m pytest tests/test_security.py
```

---

## Troubleshooting

- **"Could not connect to KiCad IPC API"**: Make sure KiCad 9/10 PCB Editor is open with a `.kicad_pcb` loaded and **Preferences → Plugins → Enable KiCad API** is checked.
- **"KiCad PCB Editor is currently busy"**: Click the PCB canvas and press `Esc` (or close any open modal dialog such as DRC or Properties), then retry.
- **"KiCadRoutingTools not found"**: Run `./install.sh --with-router` (or set `KICAD_ROUTING_TOOLS_DIR` to your local checkout of [drandyhaas/KiCadRoutingTools](https://github.com/drandyhaas/KiCadRoutingTools)).
- **Schematic PNG capture (`rsvg-convert` not found)**: Install `librsvg` (`brew install librsvg` on macOS, `sudo apt install librsvg2-bin` on Debian/Ubuntu) if you use the camera Capture button inside Schematic Editor.

---

## License

[MIT](LICENSE)
