"""Headless file-backed Board adapter for parallel multi-board evals (zero GUI required).

Activated automatically when `KICAD_PILOT_HEADLESS_PCB=/path/to/work.kicad_pcb` is set.
Talks to a persistent KiCad `pcbnew` subprocess (`_pcbnew_headless_worker.py`) so every
`kicad-pilot` MCP tool sees real KiCad 9/10 geometry, pad transforms, bounding boxes, and
zone refills while returning standard `kipy` objects (`FootprintInstance`, `Track`, `Via`,
`Net`, `Zone`, `BoardShape`, `Box2`).
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

from kipy.board_types import (
    BoardLayer,
    BoardShape,
    FootprintInstance,
    Net,
    Track,
    Via,
    Zone,
    ZoneType,
)
from kipy.geometry import Angle, Box2, Vector2
from kipy.proto.board import board_types_pb2

_NAME_TO_BL: dict[str, int] = {
    "F.Cu": BoardLayer.BL_F_Cu,
    "B.Cu": BoardLayer.BL_B_Cu,
    "In1.Cu": BoardLayer.BL_In1_Cu,
    "In2.Cu": BoardLayer.BL_In2_Cu,
    "In3.Cu": BoardLayer.BL_In3_Cu,
    "In4.Cu": BoardLayer.BL_In4_Cu,
    "Edge.Cuts": BoardLayer.BL_Edge_Cuts,
    "F.SilkS": BoardLayer.BL_F_SilkS,
    "B.SilkS": BoardLayer.BL_B_SilkS,
    "F.CrtYd": BoardLayer.BL_F_CrtYd,
    "B.CrtYd": BoardLayer.BL_B_CrtYd,
}
_BL_TO_NAME: dict[int, str] = {int(v): k for k, v in _NAME_TO_BL.items()}


def _find_kicad_python() -> str:
    env_py = os.environ.get("KICAD_PYTHON", "").strip()
    if env_py and Path(env_py).exists():
        return env_py
    if sys.platform.startswith("win"):
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            r"C:\Program Files\KiCad\10.0\bin\python.exe",
            r"C:\Program Files\KiCad\9.0\bin\python.exe",
            *(
                [
                    os.path.join(local_app, r"Programs\KiCad\10.0\bin\python.exe"),
                    os.path.join(local_app, r"Programs\KiCad\9.0\bin\python.exe"),
                ]
                if local_app
                else []
            ),
        ]
    elif sys.platform == "darwin":
        candidates = [
            "/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3",
            "/Applications/KiCad 10/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3",
            "/Applications/KiCad 9/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3",
        ]
    else:
        candidates = ["/usr/bin/python3"]
    for c in candidates:
        if Path(c).exists():
            return c
    return shutil.which("python3") or shutil.which("python") or sys.executable


_PCBNEW_CHECK_CACHE: dict[str, bool] = {}


def has_kicad_pcbnew() -> bool:
    """Return True if the resolved KiCad Python interpreter can import `pcbnew`."""
    py = _find_kicad_python()
    cached = _PCBNEW_CHECK_CACHE.get(py)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [py, "-c", "import pcbnew"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        ok = proc.returncode == 0
    except Exception:
        ok = False
    _PCBNEW_CHECK_CACHE[py] = ok
    return ok


class HeadlessBoard:
    """Drop-in `kipy.board.Board` replacement backed by a persistent headless `pcbnew` worker."""

    def __init__(self, pcb_path: str | Path) -> None:
        self._path = Path(pcb_path).resolve()
        if not self._path.exists():
            raise FileNotFoundError(f"Headless PCB not found: {self._path}")
        self.name = self._path.name
        self._bboxes: dict[str, Box2] = {}
        self._selection: list[Any] = []
        self._state_cache: dict[str, Any] | None = None

        worker_script = Path(__file__).resolve().parent / "_pcbnew_headless_worker.py"
        kicad_py = _find_kicad_python()
        self._proc = subprocess.Popen(
            [kicad_py, str(worker_script), str(self._path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None and self._proc.stdin is not None
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            raise RuntimeError("Headless pcbnew worker exited before ready handshake.")
        ready = json.loads(ready_line)
        if not ready.get("ok"):
            raise RuntimeError(f"Headless pcbnew worker failed: {ready}")

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._call({"op": "quit"})
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("Headless pcbnew worker terminated unexpectedly.")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or "Headless pcbnew worker error")
        return resp

    def _state(self) -> dict[str, Any]:
        if self._state_cache is None:
            self._state_cache = self._call({"op": "get_state"})["state"]
        return self._state_cache

    def _invalidate(self) -> None:
        self._state_cache = None
        self._bboxes.clear()

    # --- Board metadata & transactions ---
    def get_project(self):
        pcb_path = self._path

        class _HeadlessProject:
            def __init__(self, p: Path) -> None:
                self.path = str(p.parent)
                self.name = p.stem
                self._pro_path = p.with_suffix(".kicad_pro")

            def _load_pro(self) -> dict[str, Any]:
                if self._pro_path.is_file():
                    try:
                        return json.loads(self._pro_path.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                return {}

            def get_net_classes(self) -> list[Any]:
                from kipy.project import NetClass
                from kipy.util.units import from_mm

                pro = self._load_pro()
                classes = ((pro.get("net_settings") or {}).get("classes")) or []
                out = []
                for c in classes:
                    nc = NetClass(None)
                    nc._proto.name = str(c.get("name") or "Default")
                    if c.get("track_width") is not None:
                        nc.track_width = from_mm(float(c["track_width"]))
                    if c.get("clearance") is not None:
                        nc.clearance = from_mm(float(c["clearance"]))
                    if c.get("via_diameter") is not None:
                        if not nc._proto.board.via_stack.copper_layers:
                            nc._proto.board.via_stack.copper_layers.add()
                        nc.via_diameter = from_mm(float(c["via_diameter"]))
                    if c.get("via_drill") is not None:
                        nc.via_drill = from_mm(float(c["via_drill"]))
                    if c.get("diff_pair_width") is not None:
                        nc.diff_pair_track_width = from_mm(float(c["diff_pair_width"]))
                    if c.get("diff_pair_gap") is not None:
                        nc.diff_pair_gap = from_mm(float(c["diff_pair_gap"]))
                    if c.get("diff_pair_via_gap") is not None:
                        nc.diff_pair_via_gap = from_mm(float(c["diff_pair_via_gap"]))
                    out.append(nc)
                return out

            def set_net_classes(self, net_classes: list[Any], merge_mode: Any = None) -> None:
                from kipy.util.units import to_mm

                pro = self._load_pro()
                ns = pro.setdefault("net_settings", {})
                classes = list(ns.get("classes") or [])
                by_name = {str(c.get("name")): c for c in classes if c.get("name")}
                for nc in net_classes:
                    entry = dict(by_name.get(nc.name) or {"name": nc.name})
                    if nc.track_width is not None:
                        entry["track_width"] = round(to_mm(nc.track_width), 4)
                    if nc.clearance is not None:
                        entry["clearance"] = round(to_mm(nc.clearance), 4)
                    if nc.via_diameter is not None:
                        entry["via_diameter"] = round(to_mm(nc.via_diameter), 4)
                    if nc.via_drill is not None:
                        entry["via_drill"] = round(to_mm(nc.via_drill), 4)
                    if nc.diff_pair_track_width is not None:
                        entry["diff_pair_width"] = round(to_mm(nc.diff_pair_track_width), 4)
                    if nc.diff_pair_gap is not None:
                        entry["diff_pair_gap"] = round(to_mm(nc.diff_pair_gap), 4)
                    if nc.diff_pair_via_gap is not None:
                        entry["diff_pair_via_gap"] = round(to_mm(nc.diff_pair_via_gap), 4)
                    by_name[nc.name] = entry
                ns["classes"] = list(by_name.values())
                with open(self._pro_path, "w", encoding="utf-8") as fh:
                    json.dump(pro, fh, indent=2)

        return _HeadlessProject(pcb_path)

    def get_copper_layer_count(self) -> int:
        return int(self._state()["copper_layer_count"])

    def get_layer_name(self, layer_id: int) -> str:
        return _BL_TO_NAME.get(int(layer_id), str(layer_id))

    def get_layer_by_name(self, name: str) -> int:
        return _NAME_TO_BL.get(name, BoardLayer.BL_F_Cu)

    def begin_commit(self):
        return SimpleNamespace(id="headless-commit")

    def push_commit(self, _commit, _msg: str = "") -> None:
        pass

    def drop_commit(self, _commit) -> None:
        pass

    def save(self) -> None:
        self._call({"op": "save"})

    def get_as_string(self) -> str:
        return str(self._call({"op": "get_as_string"})["text"])

    def refill_zones(self) -> None:
        self._call({"op": "refill_zones"})
        self._invalidate()

    # --- Read items as genuine kipy objects ---
    def get_nets(self) -> list[Net]:
        out: list[Net] = []
        for nd in self._state()["nets"]:
            pb = board_types_pb2.Net()
            pb.code.value = int(nd["code"])
            pb.name = str(nd["name"])
            out.append(Net(pb))
        return out

    def get_footprints(self) -> list[FootprintInstance]:
        out: list[FootprintInstance] = []
        for fd in self._state()["footprints"]:
            pb = board_types_pb2.FootprintInstance()
            pb.id.value = str(fd["id"])
            pb.position.x_nm = int(fd["x"])
            pb.position.y_nm = int(fd["y"])
            pb.orientation.value_degrees = float(fd["deg"])
            pb.layer = _NAME_TO_BL.get(fd["layer"], BoardLayer.BL_F_Cu)
            pb.locked = 1 if fd["locked"] else 0
            for pd in fd["pads"]:
                pad_pb = board_types_pb2.Pad()
                pad_pb.id.value = str(pd["id"])
                pad_pb.number = str(pd["number"])
                pad_pb.position.x_nm = int(pd["x"])
                pad_pb.position.y_nm = int(pd["y"])
                pad_pb.net.name = str(pd["net"])
                pad_pb.net.code.value = int(pd["net_code"])
                pad_pb.type = (
                    board_types_pb2.PadType.PT_PTH
                    if pd["is_pth"]
                    else board_types_pb2.PadType.PT_SMD
                )
                cl = pad_pb.pad_stack.copper_layers.add()
                cl.layer = _NAME_TO_BL.get(pd["layer"], BoardLayer.BL_F_Cu)
                cl.size.x_nm = int(pd["sx"])
                cl.size.y_nm = int(pd["sy"])
                any_item = pb.definition.items.add()
                any_item.Pack(pad_pb)
            fp = FootprintInstance(pb)
            fp.reference_field.text.value = str(fd["ref"])
            fp.value_field.text.value = str(fd["val"])
            if "ref_x" in fd and "ref_y" in fd:
                fp.reference_field.text.position = Vector2.from_xy(int(fd["ref_x"]), int(fd["ref_y"]))
            if "ref_deg" in fd:
                try:
                    fp.reference_field.text.attributes.angle = float(fd["ref_deg"])
                except Exception:
                    pass
            if "ref_visible" in fd:
                fp.reference_field.visible = bool(fd["ref_visible"])
            if "val_visible" in fd:
                fp.value_field.visible = bool(fd["val_visible"])
            bb = fd["bbox"]
            self._bboxes[str(fd["id"])] = Box2.from_xywh(bb["x"], bb["y"], bb["w"], bb["h"])
            out.append(fp)
        return out

    def get_tracks(self) -> list[Track]:
        out: list[Track] = []
        for td in self._state()["tracks"]:
            pb = board_types_pb2.Track()
            pb.id.value = str(td["id"])
            pb.start.x_nm = int(td["sx"])
            pb.start.y_nm = int(td["sy"])
            pb.end.x_nm = int(td["ex"])
            pb.end.y_nm = int(td["ey"])
            pb.width.value_nm = int(td["width"])
            pb.layer = _NAME_TO_BL.get(td["layer"], BoardLayer.BL_F_Cu)
            pb.net.name = str(td["net"])
            pb.net.code.value = int(td["net_code"])
            pb.locked = 1 if td["locked"] else 0
            out.append(Track(pb))
        return out

    def get_vias(self) -> list[Via]:
        out: list[Via] = []
        for vd in self._state()["vias"]:
            pb = board_types_pb2.Via()
            pb.id.value = str(vd["id"])
            pb.position.x_nm = int(vd["x"])
            pb.position.y_nm = int(vd["y"])
            pb.pad_stack.drill.diameter.x_nm = int(vd["drill"])
            pb.pad_stack.drill.diameter.y_nm = int(vd["drill"])
            cl = pb.pad_stack.copper_layers.add()
            cl.layer = BoardLayer.BL_F_Cu
            cl.size.x_nm = int(vd["diameter"])
            cl.size.y_nm = int(vd["diameter"])
            pb.net.name = str(vd["net"])
            pb.net.code.value = int(vd["net_code"])
            pb.locked = 1 if vd["locked"] else 0
            out.append(Via(pb))
        return out

    def get_zones(self) -> list[Zone]:
        out: list[Zone] = []
        for zd in self._state()["zones"]:
            pb = board_types_pb2.Zone()
            pb.id.value = str(zd["id"])
            pb.name = str(zd["name"])
            if zd["is_rule_area"]:
                pb.type = board_types_pb2.ZoneType.ZT_RULE_AREA
            elif zd["net"]:
                pb.type = board_types_pb2.ZoneType.ZT_COPPER
                pb.copper_settings.net.name = str(zd["net"])
                pb.copper_settings.net.code.value = int(zd["net_code"])
            for lname in zd["layers"]:
                if lname in _NAME_TO_BL:
                    pb.layers.append(_NAME_TO_BL[lname])
            z = Zone(pb)
            bb = zd["bbox"]
            self._bboxes[str(zd["id"])] = Box2.from_xywh(bb["x"], bb["y"], bb["w"], bb["h"])
            out.append(z)
        return out

    def get_shapes(self) -> list[BoardShape]:
        out: list[BoardShape] = []
        for sd in self._state()["shapes"]:
            pb = board_types_pb2.BoardGraphicShape()
            pb.id.value = str(sd["id"])
            pb.layer = _NAME_TO_BL.get(sd["layer"], BoardLayer.BL_Edge_Cuts)
            sh = BoardShape(pb)
            bb = sd["bbox"]
            self._bboxes[str(sd["id"])] = Box2.from_xywh(bb["x"], bb["y"], bb["w"], bb["h"])
            out.append(sh)
        return out

    def get_item_bounding_box(self, item) -> Box2 | None:
        uid = getattr(getattr(item, "id", None), "value", "")
        if uid and uid in self._bboxes:
            return self._bboxes[uid]
        # Refresh cache if not yet populated
        if isinstance(item, FootprintInstance):
            self.get_footprints()
        elif isinstance(item, Zone):
            self.get_zones()
        elif isinstance(item, BoardShape):
            self.get_shapes()
        return self._bboxes.get(uid)

    # --- Mutations ---
    def update_items(self, items: Sequence[Any]) -> list[Any]:
        payload = []
        for it in items:
            uid = getattr(getattr(it, "id", None), "value", "")
            if isinstance(it, FootprintInstance):
                rec: dict[str, Any] = {
                    "kind": "fp",
                    "id": uid,
                    "ref": it.reference_field.text.value if it.reference_field else "",
                    "x": int(it.position.x),
                    "y": int(it.position.y),
                    "deg": float(it.orientation.degrees),
                    "locked": bool(it.locked),
                }
                if it.reference_field:
                    rec["ref_x"] = int(it.reference_field.text.position.x)
                    rec["ref_y"] = int(it.reference_field.text.position.y)
                    raw_ang = getattr(it.reference_field.text.attributes, "angle", 0.0)
                    rec["ref_deg"] = float(raw_ang.degrees if hasattr(raw_ang, "degrees") else raw_ang)
                    rec["ref_visible"] = bool(it.reference_field.visible)
                if it.value_field:
                    rec["val_visible"] = bool(it.value_field.visible)
                if it.definition and it.definition.pads:
                    rec["pad_nets"] = {
                        str(p.number): (p.net.name if p.net and p.net.name else "")
                        for p in it.definition.pads
                    }
                payload.append(rec)
            elif isinstance(it, Track):
                payload.append({
                    "kind": "track",
                    "id": uid,
                    "sx": int(it.start.x),
                    "sy": int(it.start.y),
                    "ex": int(it.end.x),
                    "ey": int(it.end.y),
                    "width": int(it.width),
                    "layer": self.get_layer_name(int(it.layer)),
                })
            elif isinstance(it, Via):
                payload.append({
                    "kind": "via",
                    "id": uid,
                    "x": int(it.position.x),
                    "y": int(it.position.y),
                    "diameter": int(it.diameter),
                    "drill": int(it.drill_diameter),
                })
        if payload:
            self._call({"op": "update_items", "items": payload})
            self._invalidate()
        return list(items)

    def create_items(self, items: Sequence[Any]) -> list[Any]:
        payload = []
        for it in items:
            if isinstance(it, Track):
                payload.append({
                    "kind": "track",
                    "sx": int(it.start.x),
                    "sy": int(it.start.y),
                    "ex": int(it.end.x),
                    "ey": int(it.end.y),
                    "width": int(it.width),
                    "layer": self.get_layer_name(int(it.layer)),
                    "net": it.net.name if it.net else "",
                })
            elif isinstance(it, Via):
                payload.append({
                    "kind": "via",
                    "x": int(it.position.x),
                    "y": int(it.position.y),
                    "diameter": int(it.diameter),
                    "drill": int(it.drill_diameter),
                    "net": it.net.name if it.net else "",
                })
            elif isinstance(it, Zone):
                pts: list[list[int]] = []
                try:
                    ol = it.outline
                    if ol and hasattr(ol, "outline") and ol.outline:
                        for node in ol.outline.nodes:
                            pts.append([int(node.point.x), int(node.point.y)])
                except Exception:
                    pass
                lyrs = [self.get_layer_name(int(l)) for l in (it.layers or [])]
                is_rule = getattr(it, "type", None) == ZoneType.ZT_RULE_AREA
                zrec: dict[str, Any] = {
                    "kind": "zone",
                    "name": str(getattr(it, "name", "") or ""),
                    "is_rule_area": is_rule,
                    "net": it.net.name if (not is_rule and it.net) else "",
                    "layers": lyrs or ["F.Cu"],
                    "pts": pts,
                    "priority": int(getattr(it, "priority", 0) or 0),
                    "clearance": int(getattr(it, "clearance", 0) or 0),
                }
                if is_rule:
                    ras = getattr(it, "rule_area_settings", None)
                    zrec["keepout_copper"] = bool(getattr(ras, "keepout_copper", True))
                    zrec["keepout_vias"] = bool(getattr(ras, "keepout_vias", True))
                    zrec["keepout_tracks"] = bool(getattr(ras, "keepout_tracks", True))
                    zrec["keepout_footprints"] = bool(getattr(ras, "keepout_footprints", False))
                payload.append(zrec)
        if payload:
            self._call({"op": "create_items", "items": payload})
            self._invalidate()
        return list(items)

    def remove_items(self, items: Sequence[Any]) -> None:
        ids = [getattr(getattr(it, "id", None), "value", "") for it in items]
        ids = [i for i in ids if i]
        if ids:
            self._call({"op": "remove_items", "ids": ids})
            self._invalidate()

    def flip_items(self, items: Sequence[Any]) -> None:
        refs = [
            it.reference_field.text.value
            for it in items
            if isinstance(it, FootprintInstance) and it.reference_field
        ]
        if refs:
            self._call({"op": "flip_items", "refs": refs})
            self._invalidate()

    # --- Selection stubs (no GUI) ---
    def get_selection(self) -> list[Any]:
        return list(self._selection)

    def clear_selection(self) -> None:
        self._selection = []

    def add_to_selection(self, items: Sequence[Any]) -> None:
        self._selection.extend(items)


_HEADLESS_CACHE: dict[str, HeadlessBoard] = {}


def get_headless_board(pcb_path: str | Path) -> HeadlessBoard:
    key = str(Path(pcb_path).resolve())
    b = _HEADLESS_CACHE.get(key)
    if b is not None and b._proc.poll() is None:
        return b
    b = HeadlessBoard(key)
    _HEADLESS_CACHE[key] = b
    return b


def _close_all_headless() -> None:
    for b in list(_HEADLESS_CACHE.values()):
        b.close()
    _HEADLESS_CACHE.clear()


atexit.register(_close_all_headless)
