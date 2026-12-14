# KiCad Pilot — Feature & Eval Backlog

Living backlog of features to develop and test, combining lessons from our HydroPCB layout/speed audits, PR reviews, and competitive evaluations (`Copperpour`, `kicad-splitplane`, `PCBuddy`).

---

## P0 — Routing & Layout Quality (High Impact)

- [ ] **Embedded-footprint keepout pad-exit stubbing (`U9` SHT4x class)**
  - *Problem:* Footprints like `Sensirion_DFN-4_1.5x1.5mm_P0.8mm_SHT4x_NoCentralPad` have an embedded `F.Cu` keepout with `0.30 mm` pad-exit slots; `KiCadRoutingTools` inflates keepouts by `clearance + half_width`, sealing those slots shut on the A* grid.
  - *Develop:* Detect pads sitting inside/adjacent to an embedded footprint keepout notch in `tools/autoroute.py`, emit a short straight outward pad-exit stub (`0.3–0.5 mm`, width `<= slot_width`) before calling `route.py` (with DRC rollback guard).
  - *Test:* Unit test on synthetic `SHT4x` keepout + re-run HydroPCB Task I benchmark to reach **0 unrouted airwires** alongside **0 DRC errors**.

- [ ] **Project rules file (`KICAD_PILOT.md` / `TRACE.md`)** *(inspired by PCBuddy)*
  - *Problem:* Net-width rules, layer stackup preferences, preferred passive sizes, and fab constraints have to be re-stated in chat prompts every session.
  - *Develop:* Auto-discover an optional project-root `KICAD_PILOT.md` (or `.kicad-pilot/rules.md`) in `server.py` / `tools/planning.py` and inject it into the system preamble and `analyze_board_for_planning` / `set_net_classes` defaults.
  - *Test:* Unit test rule discovery/injection + verify Plan Mode automatically applies declared power-rail track widths and clearance rules on turn 1.

- [ ] **Split power plane tool for 4L+ boards** *(inspired by `atuzlak/kicad-splitplane`)*
  - *Problem:* We pour and stitch single-net planes (`GND`, `PH+`), but don't yet partition a shared inner power layer (`In2.Cu`) into one continuous copper zone per supply rail (`+5V`, `+3.3V`, `+1.8V`).
  - *Develop:* Check `kicad-splitplane` license compatibility; either integrate as an optional MCP tool (`split_power_plane`) calling its CLI/library or implement a native Voronoi/Dijkstra plane-splitting tool in `tools/zones_and_3d.py` with one-commit undo and keepout respect. Hook into Plan Mode for `>= 4L` boards with multiple supply rails.
  - *Test:* Add a 4-layer multi-rail split-plane case to `evals/prepare_task_h.py` / `verify_task_h.py` (verify 1 continuous zone per rail, 0 islands, 0 DRC errors, all supply vias contained).

---

## P1 — Context Size, Speed & Architecture

- [ ] **On-demand toolset loading (lazy MCP toolsets)** *(inspired by Copperpour)*
  - *Problem:* Registering all `102` tools up front consumes a large chunk of context tokens on every turn.
  - *Develop:* Group tools into logical toolsets (e.g., `core`, `placement`, `routing`, `zones_3d`, `schematic`, `planning`, `audits`, `fab_export`) with a lightweight starter kit (~15 core tools + `enable_toolset` / `search_tools`) while keeping a `full` mode flag for clients that don't support dynamic tool list updates.
  - *Test:* Measure prompt token reduction vs full 102-tool listing; verify MCP `tools/list_changed` works across Claude Code, Codex, and Antigravity.

- [ ] **Revision-checked atomic `.kicad_sch` writes** *(inspired by Copperpour)*
  - *Problem:* Concurrent edits or external KiCad saves can race schematic file writes.
  - *Develop:* Track file mtime/SHA-256 revision on schematic reads and write via temp-file + `os.replace` with conflict detection in `tools/schematic.py`.
  - *Test:* Unit tests simulating external modification between read and write (must fail-safe instead of silently clobbering) + run Task J eval suite.

- [ ] **Specctra DSN/SES fallback router option** *(inspired by Copperpour)*
  - *Problem:* On dense boards where Rust A* (`KiCadRoutingTools`) struggles on a few stubborn nets, having an optional secondary router backend can close the last 1–2% of airwires.
  - *Develop:* Evaluate optional `autoroute_dsn_fallback` (export DSN -> local Freerouting -> one-transaction SES import gated by the same DRC + body-keepout + via-in-pad checks).
  - *Test:* Benchmark head-to-head against `KiCadRoutingTools` on the 5-board Task I corpus.

- [ ] **PR #10 follow-ups (model/effort picker + Codex resume)**
  - *Develop:* Verify Codex `-c sandbox_mode="read-only"` on a real resumed write attempt; make `~/.kicad-pilot/models_cache.json` writes atomic (`tmp` + `os.replace`); guard Windows `os.killpg`/`SIGKILL` fallback; verify `fable` alias; check Firefox slider & light theme CSS in `ui.html`.
  - *Test:* Real resumed-session write test + cross-browser UI smoke check.

---

## P2 — Packaging, Onboarding & UX

- [ ] **One-click AI client MCP registration & `.mcpb` bundle** *(inspired by Copperpour)*
  - *Problem:* Users currently have to manually wire up MCP configs for Claude Desktop, Claude Code, Codex, and Antigravity.
  - *Develop:* Add a Settings action / CLI command (`kicad-pilot setup-clients`) that detects and safely registers `mcp_server.py` in `~/.claude.json`, `~/.codex/config.toml`, `~/.gemini/config/mcp_config.json`, plus build a self-contained Claude Desktop `.mcpb` release artifact.
  - *Test:* Dry-run & temp-home tests verifying existing entries are preserved and conflicts are reported rather than overwritten.

- [ ] **Per-change Keep / Undo review polish & Manual/Auto mode toggle** *(inspired by PCBuddy)*
  - *Develop:* Expand Review Changes in `ui.html` / `tools/snapshots.py` to support granular per-step Keep/Undo and an explicit `Plan / Manual (confirm mutating) / Auto` mode selector.
  - *Test:* Browser smoke test in both dark and light themes on PCB and Schematic editors.

- [ ] **Optional BOM sourcing & stock lookup (`LCSC` / `DigiKey`)** *(inspired by Copperpour & PCBuddy)*
  - *Develop:* Lightweight optional part lookup/stock check tool writing LCSC/MPN fields into schematic symbols (kept optional / off-core so install stays fast).
  - *Test:* Mocked API unit tests + Task J schematic BOM update test.

---

## P3 — Evaluation & Benchmark Suite Expansion

- [ ] **Run full Task I 5-board suite with all quality + speed upgrades**
  - Re-run `evals/prepare_task_i.py` & `evals/verify_task_i.py` across all 5 boards (`HydroPCB`, `val4evr_esp32_devboard`, `esp32s3_devboard`, `atmega_board`, `can_crusher`) and record before/after wall time, DRC, unrouted count, via-in-pad, body-keepout hygiene, and mixed-width nets.
- [ ] **Run & baseline Tasks C–H, J, K**
  - Execute and record baselines for any eval tasks not yet run end-to-end (`prepare_task_c..k.py` + `verify_task_*.py`) and add CI/nightly regression tracking.
- [ ] **Head-to-head external benchmark (optional)**
  - Run Copperpour and `kicad-splitplane` on shared test boards (`HydroPCB` + a 4L multi-rail corpus board) to compare routing quality, DRC cleanliness, and wall time directly.
