"""Automatic EMI / Noise-Zone Soft Keepout Classification & Zone Generation.

Identifies noisy switching/power/inductive components and noise-sensitive high-speed,
precision-serial, and analog nets from KiCad footprint metadata, then builds per-net
soft-penalty routing zones that steer sensitive traces cleanly around noisy zones
without ever blocking a component's own pins.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# Component & net classification patterns
# ---------------------------------------------------------------------------

_SWITCHER_RE = re.compile(
    r"(LM2596|TPS54\d*|MP1584|MT3608|XL4015|BUCK|BOOST|DC[-_]?DC|SMPS|SY8\d+|AP63\d*)",
    re.IGNORECASE,
)

_LDO_RE = re.compile(
    r"(AMS1117|LM1117|AP2112|ME6211|LD1117|LDO|7805|78M\d*|MCP1700|XC6206|RT9013|TPS7\d*)",
    re.IGNORECASE,
)

_MOTOR_DRIVER_RE = re.compile(
    r"(DRV8\d*|TB66\d*|L298\w*|ULN2003|ULN2803|L293\w*|TMC22\d*|A4988)",
    re.IGNORECASE,
)

_MOSFET_LOAD_NET_RE = re.compile(
    r"(PUMP|DOSING|SOLENOID|MOTOR|VALVE|RELAY|HEATER|FAN|COIL|PWM|LOAD|DRAIN|VMOT|V_MOTOR|\+?12V|\+?24V|VBAT)",
    re.IGNORECASE,
)

_MOSFET_PART_RE = re.compile(
    r"(MOSFET|IRLZ?\d+|IRF\d+|AO34\d+|SI23\d+|BS170|2N7002|FQP\d+|DMG\d+|BSS138|NDT\d+|STD\d+|TO-252|DPAK|TO-220)",
    re.IGNORECASE,
)

_SWITCH_NODE_NET_RE = re.compile(
    r"(?:^|[/_\-\s])(SW|SW\d+|LX|LX\d+|PH|VSW|SW_OUT|BUCK_SW|BOOST_SW)(?:$|[/_\-\s])",
    re.IGNORECASE,
)

_POWER_RAIL_RE = re.compile(
    r"^/?(\+?\d+(?:\.\d+)?V(?:[_\-A-Z0-9]*)?|V(?:CC|DD|IN|OUT|BAT|BUS|PWR|SYS|MAIN|MOT|REG|RAW|5V|3V3|3\.3V|12V|24V)(?:[_\-A-Z0-9]*)?)$",
    re.IGNORECASE,
)

_GND_NET_RE = re.compile(
    r"^/?(GND|AGND|DGND|PGND|VSS|GNDA|GNDD|GND_.*|.*_GND)$",
    re.IGNORECASE,
)

_INDUCTOR_REF_RE = re.compile(r"^L\d+$", re.IGNORECASE)
_RELAY_REF_RE = re.compile(r"^(?:K|RLY|RY)\d+$", re.IGNORECASE)
_MOSFET_REF_RE = re.compile(r"^Q\d+$", re.IGNORECASE)
_IC_REF_RE = re.compile(r"^(?:U|IC|VR|REG)\d+$", re.IGNORECASE)
_POWER_INDUCTOR_FP_RE = re.compile(
    r"(L_?\d+x\d+|CDRH|SRN|SDR|SRR|BOURNS|COILCRAFT|WUERTH|WE-PD|1210|1812|2520|POWER_?IND)",
    re.IGNORECASE,
)

# Sensitive net token patterns (high-speed / differential + precision serial / analog)
_SENSITIVE_HIGH_SPEED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[/_\-])USB(?:$|[/_\-A-Z0-9+-])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-A-Z0-9])D[+-]$", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])(?:USB)?D[PM](?:$|[/_\-\d])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])CAN(?:[HL]|_?[HL]|_?TX|_?RX|\d*)?(?:$|[/_\-])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])ETH(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])RMII(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])SWD(?:IO|CLK)?(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])SWCLK(?:$|[/_\-\d])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])JTAG(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])XTAL\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])(?:M|B|LR|REF|SYS|SPI|I2S|ETH)?CLK\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])OSC\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
)

_SENSITIVE_SERIAL_ANALOG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[/_\-])I2C\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])SDA\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])SCL\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])Q?H?V?SPI\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])MOSI\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])MISO\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])S?CLK\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])SCK\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])ADC\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])AIN\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])A?VREF(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])PH(?:[+-]|$|[/_\-](?:IN|OUT|SENSE|SIG|PROBE|AMP|ADC|P|N|\d+))", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])EC(?:[+-]|$|[/_\-](?:IN|OUT|SENSE|SIG|PROBE|AMP|ADC|P|N|\d+))", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])TEMP\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])HUMID(?:ITY)?\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])SENSE\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])THERM(?:ISTOR)?\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])MIC\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])AUDIO(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?:^|[/_\-])DAC\d*(?:$|[/_\-A-Z0-9])", re.IGNORECASE),
)

_PURE_POWER_EXCLUDE_RE = re.compile(
    r"^/?(GND|AGND|DGND|PGND|VSS|\+?\d+(?:\.\d+)?V|VCC|VDD|VBUS|VBAT|VIN|VOUT|3V3|5V|12V|24V)$",
    re.IGNORECASE,
)


def _extract_fp_nets(info: dict[str, Any]) -> list[str]:
    nets: list[str] = []
    seen: set[str] = set()
    for p in info.get("pads") or []:
        n = str(p.get("net") or "").strip() if isinstance(p, dict) else ""
        if n and n.lower() not in seen:
            seen.add(n.lower())
            nets.append(n)
    for n_raw in info.get("nets") or []:
        n = str(n_raw or "").strip()
        if n and n.lower() not in seen:
            seen.add(n.lower())
            nets.append(n)
    return nets


def _unique_pin_count(info: dict[str, Any]) -> int:
    pads = info.get("pads") or []
    if not pads:
        return int(info.get("pin_count") or 0)
    nums = {str(p.get("number") or i) for i, p in enumerate(pads) if isinstance(p, dict)}
    return len(nums) if nums else len(pads)


def _bbox_dimensions(info: dict[str, Any]) -> tuple[float, float]:
    bbox = info.get("bbox")
    if bbox and len(bbox) == 4:
        return (abs(float(bbox[2]) - float(bbox[0])), abs(float(bbox[3]) - float(bbox[1])))
    return (0.0, 0.0)


def _normalize_rail_token(net_name: str) -> str:
    return net_name.strip().lstrip("/").upper()


def classify_noisy_components(
    footprints_info: Sequence[dict[str, Any]],
    *,
    extra_noisy_refs: Iterable[str] | None = None,
    exclude_noisy_refs: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Detect noisy switching, power-inductor, LDO, and power-switching components.

    Each input entry matches the dicts from `_collect_body_infos(board)` (or a lightweight
    dict with `ref`, `value`, `footprint`, `layer`/`side`, `bbox`, and `pads` or `nets`).

    Optional overrides:
        - `extra_noisy_refs`: footprint references to treat as noisy even if regex heuristics don't match.
        - `exclude_noisy_refs`: footprint references to exclude from noisy classification.

    Returns a list of dicts:
        {
            "ref": str,
            "category": "switching_regulator" | "power_inductor" | "ldo" | "power_switch" | "custom_noisy",
            "reason": str,
            "value": str,
            "footprint": str,
            "layer": str,
            "bbox": tuple[float, float, float, float] | None,
            "nets": list[str],
        }
    """
    infos = list(footprints_info or [])
    if not infos:
        return []

    extra_noisy = {str(r).strip().upper() for r in (extra_noisy_refs or ()) if str(r).strip()}
    exclude_noisy = {str(r).strip().upper() for r in (exclude_noisy_refs or ()) if str(r).strip()}

    # First pass: find all nets attached to inductors (`L*`) so we can accurately identify
    # switching-node (`SW|LX|PH`) + inductor pairs without false-positiving pH-sensor op-amps.
    inductor_nets_lower: set[str] = set()
    for info in infos:
        ref = str(info.get("ref") or "").strip()
        if _INDUCTOR_REF_RE.match(ref):
            for n in _extract_fp_nets(info):
                if not _GND_NET_RE.match(n):
                    inductor_nets_lower.add(n.lower())

    noisy: list[dict[str, Any]] = []
    for info in infos:
        ref = str(info.get("ref") or "").strip()
        if not ref or ref.upper() in exclude_noisy:
            continue
        val = str(info.get("value") or "").strip()
        fpn = str(info.get("footprint") or "").strip()
        layer = str(info.get("side") or info.get("layer") or "F.Cu").strip()
        bbox = info.get("bbox")
        nets = _extract_fp_nets(info)
        blob = f"{val} {fpn}"

        category: str | None = None
        reason = ""

        # 1. Switching regulators / buck / boost / DC-DC ICs
        if _SWITCHER_RE.search(blob):
            category = "switching_regulator"
            reason = f"value/footprint matches switching regulator ({val or fpn})"
        elif not _INDUCTOR_REF_RE.match(ref):
            sw_ind_nets = [
                n for n in nets
                if _SWITCH_NODE_NET_RE.search(n) and n.lower() in inductor_nets_lower
            ]
            if sw_ind_nets:
                category = "switching_regulator"
                reason = f"connected to switching node {sw_ind_nets[0]} + inductor"

        # 2. Power inductors (L* connected to power/switching nets or footprint >= 3mm)
        if category is None and _INDUCTOR_REF_RE.match(ref):
            bw, bh = _bbox_dimensions(info)
            has_pwr_or_sw = any(
                _POWER_RAIL_RE.match(n) or _SWITCH_NODE_NET_RE.search(n)
                for n in nets
                if not _GND_NET_RE.match(n)
            )
            if has_pwr_or_sw:
                category = "power_inductor"
                reason = "inductor connected to power/switching net"
            elif max(bw, bh) >= 3.0 or _POWER_INDUCTOR_FP_RE.search(fpn):
                category = "power_inductor"
                reason = f"power inductor footprint >= 3mm ({max(bw, bh):.1f}mm)"

        # 3. Motor / pump drivers & relays
        if category is None and _MOTOR_DRIVER_RE.search(blob):
            category = "power_switch"
            reason = f"motor/load driver ({val or fpn})"
        elif category is None and (_RELAY_REF_RE.match(ref) or re.search(r"\bRELAY\b", blob, re.IGNORECASE)):
            category = "power_switch"
            reason = f"relay ({ref})"

        # 4. Linear regulators / LDOs
        if category is None:
            if _LDO_RE.search(blob):
                category = "ldo"
                reason = f"value/footprint matches LDO ({val or fpn})"
            elif _IC_REF_RE.match(ref):
                pin_count = _unique_pin_count(info)
                distinct_rails = {
                    _normalize_rail_token(n)
                    for n in nets
                    if _POWER_RAIL_RE.match(n) and not _GND_NET_RE.match(n)
                }
                if 0 < pin_count <= 5 and len(distinct_rails) >= 2:
                    category = "ldo"
                    reason = f"<=5-pin regulator bridging {', '.join(sorted(distinct_rails))}"

        # 5. Power MOSFETs (Q* switching power/inductive loads)
        if category is None and _MOSFET_REF_RE.match(ref):
            load_nets = [n for n in nets if _MOSFET_LOAD_NET_RE.search(n)]
            if load_nets:
                category = "power_switch"
                reason = f"power MOSFET switching {load_nets[0]}"
            elif _MOSFET_PART_RE.search(blob) and any(_POWER_RAIL_RE.match(n) for n in nets):
                category = "power_switch"
                reason = f"power MOSFET ({val or fpn})"

        if category is None and ref.upper() in extra_noisy:
            category = "custom_noisy"
            reason = f"explicit extra_noisy_refs override ({ref})"

        if category is not None:
            noisy.append(
                {
                    "ref": ref,
                    "category": category,
                    "reason": reason,
                    "value": val,
                    "footprint": fpn,
                    "layer": layer,
                    "bbox": tuple(float(v) for v in bbox) if (bbox and len(bbox) == 4) else None,
                    "nets": nets,
                }
            )

    return noisy


def is_sensitive_net(net_name: str, *, extra_sensitive_nets: Iterable[str] | None = None) -> bool:
    """Return True if `net_name` is a high-speed, differential, precision serial, or analog net."""
    n = str(net_name or "").strip()
    if not n:
        return False
    if extra_sensitive_nets:
        extra_low = {str(x).strip().lower() for x in extra_sensitive_nets if str(x).strip()}
        if n.lower() in extra_low:
            return True
    if _PURE_POWER_EXCLUDE_RE.match(n):
        return False
    for pat in _SENSITIVE_HIGH_SPEED_PATTERNS:
        if pat.search(n):
            return True
    for pat in _SENSITIVE_SERIAL_ANALOG_PATTERNS:
        if pat.search(n):
            return True
    return False


def classify_sensitive_nets(
    net_names: Iterable[str],
    *,
    extra_sensitive_nets: Iterable[str] | None = None,
) -> list[str]:
    """Filter `net_names` down to noise-sensitive high-speed, serial, and analog nets."""
    extra_low = {str(x).strip().lower() for x in (extra_sensitive_nets or ()) if str(x).strip()}
    out: list[str] = []
    seen: set[str] = set()
    for raw in net_names or []:
        n = str(raw or "").strip()
        if not n or n.lower() in seen:
            continue
        if (n.lower() in extra_low) or is_sensitive_net(n):
            seen.add(n.lower())
            out.append(n)
    return out


def build_emi_soft_penalty_zones(
    noisy_components: Sequence[dict[str, Any]],
    body_infos: Sequence[dict[str, Any]],
    layers: Sequence[str],
    margin_mm: float = 0.8,
    same_layer_penalty: int = 8000,
    other_layer_penalty: int = 2500,
    exclude_refs: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Build soft-penalty zone dicts covering noisy component footprints + `margin_mm`.

    Each returned dict includes both canonical EMI keys (`x_min`, `y_min`, `x_max`, `y_max`,
    `layer`, `penalty`) and `RouterSession` SoftPenaltyZone keys (`min_x`, `min_y`, `max_x`,
    `max_y`, `layers`, `track_cost`, `via_cost`, `owner_refs`, `exclude_refs`).

    Components in `exclude_refs` are skipped so a net never gets penalized over a component
    to which it actually connects!
    """
    excluded = {str(r).strip().upper() for r in (exclude_refs or ()) if str(r).strip()}
    body_by_ref: dict[str, dict[str, Any]] = {}
    for info in body_infos or []:
        r = str(info.get("ref") or "").strip()
        if r:
            body_by_ref[r.upper()] = info

    eff_layers = list(layers) if layers else ["F.Cu", "B.Cu"]
    zones: list[dict[str, Any]] = []
    margin = max(0.0, float(margin_mm))

    for nc in noisy_components or []:
        ref = str(nc.get("ref") or "").strip()
        if not ref or ref.upper() in excluded:
            continue
        binfo = body_by_ref.get(ref.upper()) or {}
        bbox = nc.get("bbox") or binfo.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in bbox)
        x_min = round(min(x0, x1) - margin, 4)
        y_min = round(min(y0, y1) - margin, 4)
        x_max = round(max(x0, x1) + margin, 4)
        y_max = round(max(y0, y1) + margin, 4)
        comp_layer = str(nc.get("layer") or binfo.get("side") or binfo.get("layer") or "F.Cu")
        category = str(nc.get("category") or "noisy")
        via_cost: Any = "block" if category in ("switching_regulator", "power_inductor") else 0

        for lyr in eff_layers:
            pen = int(same_layer_penalty if lyr == comp_layer else other_layer_penalty)
            if pen <= 0:
                continue
            zones.append(
                {
                    "ref": ref,
                    "category": category,
                    "x_min": x_min,
                    "y_min": y_min,
                    "x_max": x_max,
                    "y_max": y_max,
                    "min_x": x_min,
                    "min_y": y_min,
                    "max_x": x_max,
                    "max_y": y_max,
                    "layer": lyr,
                    "layers": [lyr],
                    "penalty": pen,
                    "track_cost": pen,
                    "via_cost": via_cost,
                    "owner_refs": [ref],
                    "exclude_refs": [ref],
                }
            )

    return zones


def build_per_net_emi_soft_zones(
    net_names: Sequence[str],
    body_infos: Sequence[dict[str, Any]],
    layers: Sequence[str],
    *,
    margin_mm: float = 0.8,
    same_layer_penalty: int = 8000,
    other_layer_penalty: int = 2500,
    extra_noisy_refs: Iterable[str] | None = None,
    exclude_noisy_refs: Iterable[str] | None = None,
    extra_sensitive_nets: Iterable[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Classify noisy components & sensitive nets and produce per-net EMI soft penalty zones.

    Non-sensitive nets receive no EMI soft zones (no unnecessary detours).
    Each sensitive net receives EMI soft zones for every noisy component EXCEPT components
    that actually have a pad on that sensitive net (so a regulator's own pins connect freely).

    Returns:
        `(per_net_zones, summary)` where:
          - `per_net_zones`: `{sensitive_net_name: [zone_dict, ...]}`
          - `summary`: `{"noisy_components": [...], "sensitive_nets": [...], "emi_soft_zones": int}`
    """
    noisy = classify_noisy_components(
        body_infos,
        extra_noisy_refs=extra_noisy_refs,
        exclude_noisy_refs=exclude_noisy_refs,
    )
    sensitive = classify_sensitive_nets(
        net_names,
        extra_sensitive_nets=extra_sensitive_nets,
    )

    # Map each net (lowercased) -> set of connected component refs
    net_to_refs: dict[str, set[str]] = {}
    for info in body_infos or []:
        ref = str(info.get("ref") or "").strip()
        if not ref:
            continue
        for n in _extract_fp_nets(info):
            net_to_refs.setdefault(n.lower(), set()).add(ref)

    per_net_zones: dict[str, list[dict[str, Any]]] = {}
    if noisy and sensitive:
        for snet in sensitive:
            own_refs = net_to_refs.get(snet.lower(), set())
            zones = build_emi_soft_penalty_zones(
                noisy,
                body_infos,
                layers,
                margin_mm=margin_mm,
                same_layer_penalty=same_layer_penalty,
                other_layer_penalty=other_layer_penalty,
                exclude_refs=own_refs,
            )
            if zones:
                per_net_zones[snet] = zones

    # Distinct noisy-component x layer soft zone count (for reporting)
    total_base_zones = (
        len(
            build_emi_soft_penalty_zones(
                noisy,
                body_infos,
                layers,
                margin_mm=margin_mm,
                same_layer_penalty=same_layer_penalty,
                other_layer_penalty=other_layer_penalty,
            )
        )
        if (noisy and sensitive)
        else 0
    )

    summary = {
        "noisy_components": [
            {"ref": nc["ref"], "category": nc["category"], "reason": nc["reason"]}
            for nc in noisy
        ],
        "sensitive_nets": sensitive,
        "emi_soft_zones": total_base_zones,
    }
    return per_net_zones, summary
