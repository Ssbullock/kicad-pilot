# KiCad Pilot

**Cursor-style Tab Autocomplete, `Cmd+K` Inline Edits, Stamp-and-Chain Channel Replication, and a 55-Tool KiCad 9/10 MCP Engineering Harness — natively docked inside KiCad's PCB & Schematic Editors.**

Plug KiCad directly into **Claude Code**, **Cursor**, **OpenAI Codex**, **Antigravity**, or **Direct API (BYOK)** (Gemini / Anthropic / OpenAI / OpenRouter / TrustedRouter / MartLLM — no CLI required) — or use the native docked **AI Chat** panel and sub-second **Tab Assist** right inside KiCad with live **Accept / Reject** review diffs.

![KiCad Pilot live demo: group move with rerouting, multi-channel replication, and per-change diff review inside KiCad](docs/screenshots/demo.gif)

---

## Cursor-Style Tab Assist & Interactive Controls (PCB Editor)

Select any IC, connector, passive, or placed channel on the PCB canvas and drive placement, routing, and replication directly from the keyboard:

| Shortcut | Action |
| --- | --- |
| **`Tab`** | Preview & cycle **3 deterministic EE-grade placements** (`Direct` → `Aligned Open-Edge` → `Bottom Layer B.Cu` / `Reordered`) + cached **Smart** placement — or cycle routes when already previewing copper |
| **`Shift+Tab`** | Preview & cycle **4 routing profiles** (`Planar` → `Direct` → `Aggressive` → `Smart Route`) with bright highlighted preview copper, atomic zero-blank swaps, and persistent per-component caching |
| **`Space+Tab`** or **`Cmd+.`** | Trigger single-shot **Smart Place** or **Smart Route** (board-aware of downstream net destinations, keepouts, zones, and existing corridors; cached per unchanged component) |
| **`Shift+D`** | **Replicate** sibling channels one-by-one in **Stamp-and-Chain** mode (cursor-attached carry, magnetic snap onto locked board-edge connectors, affine copper/via cloning, auto-loads next sibling on click) |
| **`R`** / **`F`** *(while stamping)* | Rotate carried channel 90° CCW (`R`) or mirror & flip `F.Cu ↔ B.Cu` (`F`) |
| **`Left-Click`** or **`Enter`** | **Accept / Commit** the active placement, route, or channel stamp preview |
| **`Right-Click`** or **`Esc`** | **Cancel & Revert** cleanly to exact pre-preview poses, layers, and copper |
| **`Cmd+K`** / **`Ctrl+K`** | Open the floating **Inline Edit** bar scoped to your live PCB selection |

### Built for Veteran EE Control
- **Persistent Per-Component Caching:** Placements, routes, and Smart results stay cached for unchanged components so pressing `Esc` and returning never re-rolls the dice or burns extra LLM calls.
- **Elastic Move (`Shift+Tab` after nudging a routed part):** Surgically stitches/nudges broken trace stubs back to the moved pad in `< 15 ms` while preserving your original trace geometry.
- **Respectful Rerouting:** Preserves already-routed nets on partially routed clusters, and atomically replaces only internal cluster tracks (losslessly reversible on `Right-Click` / `Esc`) when explicitly rerouting an already-routed component.
- **Cross-Board Channel Recognition (`Shift+D`):** Handles repeated 12+/16+/24+-pin IC channels, shared buses (I2C/SPI/CAN/enable rails), and structural isomorphism across differently-tuned channels (e.g., 3.3V vs 5V vs 12V buck stages).
- **Physics Style Profiles:** Tune `Via Aversion`, `Spacing / 3W`, and `DFM Margin` sliders directly in the Tab Assist bar, with automatic candidate re-ranking learned from your choices.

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

### Multi-Channel Copper Replication (`Shift+D` / `replicate_channel`)
Select any part of a placed/routed channel and stamp its exact placement, trace widths, layers, and vias across identical channels with magnetic snap-to-anchor and live DRC delta reporting:

![Multi-channel PCB replication inside KiCad PCB Editor](docs/screenshots/pcb-channel-replication.png)

### Interactive Plan Mode & Whole-Board Floorplanning (`board_plan`)
Before moving a single footprint or laying copper, Plan Mode analyzes schematic connectivity and board geometry to produce a feasibility-checked floorplan with color-coded functional zones, RF/isolation keepout moats, edge-connector assignments, zone fill-density budgets, and ordered execution phases:

![Plan Mode whole-board floorplan showing color-coded functional zones, RF and isolation keepouts, edge assignments, and zone density budgets](docs/screenshots/plan-mode-floorplan.png)

---

## Highlights

- **Pure KiCad IPC MCP Server (`--mcp-only` = Zero SWIG):** `mcp_server.py` and all **55 consolidated tools** run purely over the KiCad 9/10 IPC API (`kicad-python`) + `kicad-cli` with **zero `pcbnew` / SWIG dependency** by default (only the opt-in headless mode, `KICAD_PILOT_HEADLESS_PCB`, used by `evals/`, drives a `pcbnew` subprocess), compatible with both `mcp` 1.x and 2.x.
- **Non-Destructive Live IPC Editing:** Every PCB edit happens live in KiCad RAM via the KiCad 9/10 IPC API (`kicad-python`). Tools never overwrite your saved `.kicad_pcb` on disk — `Cmd+Z` / `Ctrl+Z` and **Discard Changes** always work cleanly.
- **Direct API (BYOK) + BYO CLI Agents:** Paste an API key for **Gemini**, **Anthropic**, **OpenAI**, **OpenRouter**, **TrustedRouter**, or **MartLLM** right inside the docked `API` settings modal (zero CLI setup required), or switch between **Claude Code**, **OpenAI Codex**, and **Antigravity**.
- **Hardened Local Backend & Least-Privilege Execution:** Strict `Host` allowlist (anti-DNS-rebinding), `Origin`/`Referer`/`Sec-Fetch-Site` enforcement (anti-CSRF), race-safe `0600` session token (`X-KiCad-Pilot-Token`, zero cookies on `127.0.0.1`), attachment path confinement + upload size caps, and sandboxed least-privilege CLI flags.
- **Cursor-Style Review Changes & Staged Schematic Diffs:**
  - Click any change row or `@ref` / net chip in chat to highlight footprints, nets, tracks, or pins live across PCB and Schematic.
  - **Accept / Reject / Accept All / Reject All** with atomic pre-turn snapshots.
  - Color-coded MCU pin-swap diffs with staged `.kicad_sch` writes (zero schematic disk writes until **Accept**) and an inline cropped vector **SVG** before/after preview lightbox.
  - Automatic **Discard Changes** reconciliation when closing a board without saving.
- **In-Process Rust A\* & Dubins Diff-Pair Autorouting:**
  - Uses prebuilt `cp39-abi3` Rust wheels from [KiCadRoutingTools](https://github.com/Ssbullock/KiCadRoutingTools) (no Rust compiler required) with persistent `RouterSession`, native soft-cost component-body avoidance, fine-pitch pad neck-down, via-in-SMD-pad protection, background route pre-computation, and coupled Dubins differential pair routing.
- **Closed-Loop SI, Power Integrity & DFM:**
  - Stackup & controlled-impedance calculator (`analyze_stackup_and_impedance`), return-path reference-plane audit (`audit_reference_planes`), split power-plane synthesis (`split_power_plane`), collision-/keepout-safe GND via stitching (`stitch_ground`), automated board checkpoints (`checkpoint_board` / `rollback_board`), and turnkey JLCPCB fabrication export (`export_jlcpcb_fab`).
- **Datasheet-First Co-Design:** Automatically fetches and caches official component PDF datasheets (`<project>/datasheets/` + `~/.kicad-mcp/datasheets/`), extracts strapping/ADC1/USB/keepout constraints, and scopes schematic sync strictly to the active board's `.kicad_sch` and hierarchical sub-sheets.

---

## Requirements

- **KiCad 9.0 or 10.0** with IPC API enabled (`Preferences -> Plugins -> [x] Enable KiCad API`)
- **Python 3.10+**
- **Linux (Debian/Ubuntu) — for the docked `AI Chat` panel only:** `sudo apt install python3-wxgtk-webview4.0` *(not needed for `--mcp-only`)*
- At least one AI backend:
  - **Direct API (BYOK):** Gemini, Anthropic, OpenAI, OpenRouter, TrustedRouter, or [MartLLM](https://martllm.com/signup?ref=agent:kicad-pilot&next=/dashboard/keys) API key (configured inside the docked `API` button — no CLI needed)
  - **OR** an MCP client / CLI agent: [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (`claude`), [Cursor](https://cursor.com), [OpenAI Codex CLI](https://github.com/openai/codex) (`codex`), or Antigravity (`agy`)
- *(Optional, recommended for Rust A\* & Dubins diff-pair autorouting)* [KiCadRoutingTools](https://github.com/Ssbullock/KiCadRoutingTools) — installed automatically with PCM or `--with-router`, at the exact commit pinned in [`router.lock`](router.lock) using prebuilt wheels (no Rust toolchain required).

---

## Quick Start

### Option 1: Install via KiCad Plugin and Content Manager (PCM) — Easiest
1. Open KiCad 9/10 → **Plugin and Content Manager** → **Manage…** → **Add Repository**.
2. Paste the KiCad Pilot custom PCM feed URL:
   ```
   https://ssbullock.github.io/kicad-pilot/repository.json
   ```
3. Install **KiCad Pilot (AI Chat)** and click **Apply Pending Changes**.
4. Enable the IPC API: **Preferences → Plugins → ☑ Enable KiCad API**.
5. Open any `.kicad_pcb` in **PCB Editor** and click **Tools → External Plugins → AI Chat**.
   *(On first launch, KiCad Pilot automatically creates `~/.kicad-pilot/.venv` and installs its dependencies and prebuilt Rust router wheel.)*

### Option 2: Git Clone Install (macOS & Linux)

```bash
git clone https://github.com/Ssbullock/kicad-pilot.git
cd kicad-pilot

# Install MCP server + docked 'AI Chat' KiCad plugin + Rust A* autorouter:
./install.sh --with-router

# Or install the standalone MCP server only (no KiCad dock plugin):
./install.sh --mcp-only
```

### Option 3: Windows (PowerShell)

```powershell
git clone https://github.com/Ssbullock/kicad-pilot.git
cd kicad-pilot
.\install.ps1 -WithRouter
```

---

## Plug `kicad-pilot` MCP into Your Own Workflow

You can use the 55-tool MCP server directly inside any MCP client — with or without the docked KiCad plugin.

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

## Tool Suite (55 Consolidated MCP Tools)

| Category | Count | Tools |
| --- | :---: | --- |
| **Placement, Alignment & Channel Replication** | 8 | `get_board_summary`, `find_footprints`, `inspect_context`, `get_net_connections`, `move_footprints`, `place_parts`, `optimize_placement`, `replicate_channel` |
| **Routing, Autorouting & Trace Polish** | 11 | `get_design_rules`, `set_net_classes`, `get_tracks_and_vias`, `route_manual`, `edit_tracks`, `delete_tracks_and_vias`, `inspect_unrouted`, `autoroute`, `measure_nets`, `polish_traces`, `tune_trace_length` |
| **Zones, Planes, Keepouts & Outline** | 5 | `manage_zones`, `stitch_ground`, `split_power_plane`, `edit_board_outline`, `fanout_ic` |
| **Signal Integrity, Audits & Verification** | 5 | `run_verification`, `run_design_audit`, `analyze_stackup_and_impedance`, `audit_reference_planes`, `get_datasheet` |
| **Board Checkpoints & Vision** | 5 | `checkpoint_board`, `diff_since_checkpoint`, `rollback_board`, `render_board`, `highlight_in_kicad` |
| **Footprint, Silkscreen, 3D & Fab Export** | 4 | `edit_footprints`, `manage_silkscreen`, `manage_3d_models`, `export_jlcpcb_fab` |
| **Schematic Capture, Sync & Libraries** | 12 | `get_schematic_summary`, `inspect_schematic_part`, `find_schematic_pcb_mismatches`, `update_schematic_symbol_property`, `add_schematic_symbol`, `add_schematic_wires`, `duplicate_schematic_circuit`, `move_schematic_circuit`, `delete_schematic_items`, `rename_schematic_net_labels`, `search_kicad_libraries`, `inspect_library_symbol` |
| **Co-Design, Floorplanning & Solvers** | 5 | `board_plan`, `pin_swaps`, `sync_firmware_pinout`, `semantic_block_sync`, `solve_component_values` |

---

## Architecture & KiCad API Notes

```
┌──────────────────────────────────────────────────────────┐
│ KiCad 9/10 PCB Editor & Schematic Editor                 │
│  ├── Native Docked "AI Chat" Plugin (Tab Assist, Cmd+K,  │
│  │   Shift+D Stamp-and-Chain, wxAuiManager + WebView)    │
│  └── KiCad IPC API (in-memory live board edits)          │
└───────────────┬──────────────────────────────┬───────────┘
                │ HTTP + SSE (127.0.0.1:8765)  │ IPC Socket
                │ Host/Origin + Session Token  │ (Pure IPC, 0 SWIG)
┌───────────────▼──────────────┐   ┌───────────▼───────────┐
│ server.py + ui.html          │   │ mcp_server.py         │
│ • Direct API (BYOK) + CLIs   ├──►│ (kicad-pilot, stdio)  │
│ • Tab Assist + Pre-Warmer    │   │ • 55 Engineering Tools│
│ • Review Changes + SVG Diff  │   │ • Atomic Checkpoints  │
│ • Live @mentions & Stop (■)  │   │ • Rust A* Autorouter  │
└──────────────────────────────┘   │ • kicad-cli DRC/ERC   │
                                   └───────────────────────┘
```

### Pure IPC vs. SWIG (`pcbnew`) Separation
- **`mcp_server.py` + all 55 tools (`tools/*.py`):** Pure KiCad 9/10 **IPC API** (`kicad-python` / `kipy`) + `kicad-cli` — **free of SWIG (`pcbnew`) by default**. The one exception is the opt-in headless mode: setting `KICAD_PILOT_HEADLESS_PCB` (used by `evals/`) loads the board through `tools/_pcbnew_headless_worker.py`, which runs under KiCad's Python and imports `pcbnew`. If you want a strictly SWIG-free setup, install with `./install.sh --mcp-only` and connect `kicad-pilot` directly to Claude Code, Cursor, or Codex.
- **`plugin/kicad_ai_chat_plugin.py` (optional docked UI):** Imports `pcbnew` (`pcbnew.ActionPlugin`, `pcbnew.GetBoard()`) solely because KiCad 9/10's IPC plugin API does not yet expose an in-process `wxAuiManager` dockable WebView pane hook. Once KiCad IPC adds native UI docking panes, this bridge can drop `pcbnew` completely.

---

## Security Model

The local `AI Chat` HTTP backend (`server.py`, bound to `127.0.0.1:8765`) enforces defense-in-depth protections against browser CSRF, DNS rebinding, and unintended shell execution:

1. **Anti-DNS-Rebinding (`Host` allowlist):** Rejects any request whose `Host` header is not strictly loopback (`127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>`) with `403 Forbidden`.
2. **Anti-CSRF (`Origin` / `Referer` / `Sec-Fetch-Site` + Zero CORS):** Rejects cross-origin `Origin`, `Referer`, `Sec-Fetch-Site: cross-site`, and `OPTIONS` preflights with `403 Forbidden`, and enforces `Content-Type: application/json` on JSON POST routes.
3. **Race-Safe Cryptographic Session Token (`0600`, Zero Cookies):** Generates a 256-bit token atomically (`O_CREAT|O_EXCL`, mode `0600`) in `~/.kicad-pilot/.session_token`. Cookies are intentionally **not** used on `127.0.0.1`. Every `POST` and API `GET` route requires the `X-KiCad-Pilot-Token` header; `/ui`, `/events`, and `/attachments/*` accept `?token=`. `/health` returns only `{"ok": true, "ready": true}`.
4. **Attachment Confinement & Size Limits:** `/attachments/upload` enforces a 15 MB cap (`413 Payload Too Large`), and `/chat` strictly confines `attachments[].path` inside `.attachments/`.
5. **Least-Privilege CLI Sandboxing (No `--dangerously-skip-permissions` by default):**
   - **Claude Code:** Launched with `--strict-mcp-config`, `--tools Read`, `--allowedTools mcp__kicad-pilot__* Read`, and `--disallowedTools Bash Write Edit MultiEdit NotebookEdit WebFetch WebSearch`.
   - **Antigravity (`agy`):** Launched with `--sandbox`.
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

## License

MIT — see [`LICENSE`](LICENSE).
