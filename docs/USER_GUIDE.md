# KiCad Pilot — User Guide & Shortcut Reference

KiCad Pilot docks an AI engineering copilot and Cursor-style interactive placement/routing engine directly inside **KiCad 9/10** (PCB Editor & Schematic Editor).

---

## 1. Tab Assist (Sub-Second Placement & Routing)

Select any off-board or unrouted footprint in KiCad PCB Editor, then use:

| Shortcut | Action |
| :--- | :--- |
| **`Tab`** | Preview Candidate #1 and cycle through **3 deterministic EE-grade placements** (including Bottom Layer `B.Cu`) |
| **`Shift+Tab`** | Cycle **4 routing profiles**: Planar → Direct → 3W / Aggressive → Smart Route (with highlighted preview copper) |
| **`Space+Tab`** *(or `Cmd+.` / `Ctrl+.`)* | Jump straight to **Smart Place / Smart Route** (AI-guided) |
| **`Enter`** or **Left-Click** | Commit the active preview |
| **`Esc`** or **Right-Click** | Cancel preview and restore exact pre-preview footprints & copper |

- **Physics Style Profile (`Style` sliders):** Tune compactness, via aversion, and clearance bias directly in the Tab Assist banner.
- **Toggle on/off:** Click **`✦ Tab`** in the AI Chat topbar anytime.

---

## 2. Stamp-and-Chain Channel Replication (`Shift+D`) & Elastic Move

- **Stamp-and-Chain (`Shift+D`):**
  1. Select a routed multi-component channel (e.g., Pump Channel 1: connector + MOSFET + diode + resistor).
  2. Press **`Shift+D`** to pick up the matched off-board channel on your cursor.
  3. Press **`R`** to rotate 90°, **`F`** to flip (`F.Cu ↔ B.Cu`), hover near a locked board-edge connector for magnetic snap, and **Left-Click** to stamp with affine copper & via cloning.
  4. Automatically chains to the next matching channel; press **`Esc`** when done.
- **Elastic Move:** Move a routed footprint and KiCad Pilot surgically stitches/nudges broken trace stubs while preserving existing trace geometry.

---

## 3. Docked AI Chat, Plan Mode & Review Changes

- **Plan Mode (`Alt+P`):** Read-only architectural floorplanning. Analyzes schematic connectivity, reads component datasheets, draws a live zone overlay on `User.Drawings`, and saves an editable `BOARD_PLAN.md` before moving a single part.
- **`@` Mentions:** Type `@U3`, `@+3.3V`, or select parts/traces in KiCad to scope your request automatically.
- **Review Changes:** Every AI edit appears in the Review tray with **1-click Accept / Reject** and atomic rollback — and KiCad's native **`Cmd+Z` / `Ctrl+Z`** always works.

---

## 4. Choosing AI Providers & Models

You can use KiCad Pilot with **either** Direct API keys (zero CLI setup) **or** your installed CLI agents:

- **Direct API (BYOK):** Click **`⚙ API`** in the topbar, pick your provider (**Anthropic**, **OpenAI**, **Google Gemini**, **OpenRouter / Custom API**, **TrustedRouter**, or **AI API (aiapi.network)**), paste your API key (stored locally with `0600` permissions), and click **Save**.
- **Switching Models:** Click the **model picker pill** at the bottom of the chat window anytime to switch between models (e.g., `Claude Sonnet 4.6`, `Claude Opus 4.6`, `GPT-5.4`, `Gemini 3.1 Pro`, `Gemini 3 Flash`, or any custom model ID).
- **CLI Agents:** If you have **Claude Code**, **OpenAI Codex**, or **Antigravity** installed, they appear as tabs in the same chat-window model picker automatically.

---

## 5. High-Value Prompts to Try

- **Full-board P&R:** *"Plan the placement and routing of this board and ratsnest"*
- **Hardware design review:** *"Run decoupling, power-rail, pull-up, and placement audits and list any issues"*
- **Datasheet-safe pin swaps:** *"Analyze MCU pin swaps on U3 to untangle crossed signals and keep the schematic synced"*
- **Final polish:** *"Simplify traces, fix GND islands and starved thermals, hide values, and tidy silkscreen"*
- **Turnkey fab export:** *"Export a turnkey JLCPCB fabrication package (Gerbers, drill, zip, and CPL CSV)"*
