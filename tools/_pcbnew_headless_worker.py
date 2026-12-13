#!/usr/bin/env python3
"""Persistent headless KiCad pcbnew JSON-line worker (runs under KiCad's embedded Python).

Loads a `.kicad_pcb` once into RAM and executes read/mutate/refill/serialize commands over
stdin/stdout with zero GUI windows, enabling parallel multi-board evals.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

# Suppress wxWidgets assertions on headless load before importing pcbnew
os.environ.setdefault("WXSUPPRESS_SIZER_FLAGS_CHECK", "1")
import pcbnew  # noqa: E402


def _bbox_dict(bb) -> dict:
    return {
        "x": int(bb.GetX()),
        "y": int(bb.GetY()),
        "w": int(bb.GetWidth()),
        "h": int(bb.GetHeight()),
    }


def _layer_name(board, lid: int) -> str:
    try:
        return str(board.GetLayerName(int(lid)))
    except Exception:
        return str(lid)


def _layer_id(board, name: str) -> int:
    try:
        lid = board.GetLayerID(str(name))
        if lid >= 0:
            return int(lid)
    except Exception:
        pass
    return int(pcbnew.F_Cu)


def _serialize_state(board) -> dict:
    nets = []
    try:
        for code, ni in board.GetNetsByNetcode().items():
            if ni is not None:
                nets.append({"code": int(code), "name": str(ni.GetNetname())})
    except Exception:
        pass

    fps = []
    for fp in board.GetFootprints():
        bb = fp.GetBoundingBox(False, False)
        pads = []
        for p in fp.Pads():
            attr = int(p.GetAttribute())
            # 0=PTH, 1=SMD, 2=CONN, 3=NPTH
            is_pth = attr in (0, 3) or int(p.GetDrillSize().x) > 0
            pads.append({
                "id": str(p.m_Uuid.AsString()),
                "number": str(p.GetNumber()),
                "net": str(p.GetNetname()),
                "net_code": int(p.GetNetCode()),
                "x": int(p.GetPosition().x),
                "y": int(p.GetPosition().y),
                "sx": int(p.GetSize().x),
                "sy": int(p.GetSize().y),
                "is_pth": bool(is_pth),
                "layer": _layer_name(board, fp.GetLayer()),
            })
        ref_f = fp.Reference()
        val_f = fp.Value()
        fps.append({
            "id": str(fp.m_Uuid.AsString()),
            "ref": str(fp.GetReference()),
            "val": str(fp.GetValue()),
            "x": int(fp.GetPosition().x),
            "y": int(fp.GetPosition().y),
            "deg": float(fp.GetOrientationDegrees()),
            "layer": _layer_name(board, fp.GetLayer()),
            "locked": bool(fp.IsLocked()),
            "ref_x": int(ref_f.GetPosition().x),
            "ref_y": int(ref_f.GetPosition().y),
            "ref_deg": float(ref_f.GetTextAngleDegrees()),
            "ref_visible": bool(ref_f.IsVisible()),
            "val_visible": bool(val_f.IsVisible()),
            "bbox": _bbox_dict(bb),
            "pads": pads,
        })

    tracks = []
    vias = []
    for item in board.GetTracks():
        cls = item.GetClass()
        if cls == "PCB_TRACK":
            tracks.append({
                "id": str(item.m_Uuid.AsString()),
                "net": str(item.GetNetname()),
                "net_code": int(item.GetNetCode()),
                "layer": _layer_name(board, item.GetLayer()),
                "width": int(item.GetWidth()),
                "sx": int(item.GetStart().x),
                "sy": int(item.GetStart().y),
                "ex": int(item.GetEnd().x),
                "ey": int(item.GetEnd().y),
                "locked": bool(item.IsLocked()),
            })
        elif cls == "PCB_VIA":
            vias.append({
                "id": str(item.m_Uuid.AsString()),
                "net": str(item.GetNetname()),
                "net_code": int(item.GetNetCode()),
                "x": int(item.GetPosition().x),
                "y": int(item.GetPosition().y),
                "diameter": int(item.GetWidth()),
                "drill": int(item.GetDrillValue()),
                "locked": bool(item.IsLocked()),
            })

    zones = []
    for z in board.Zones():
        z_layers = []
        ls = z.GetLayerSet()
        for cname in ("F.Cu", "B.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu"):
            lid = board.GetLayerID(cname)
            if lid >= 0 and ls.Contains(lid):
                z_layers.append(cname)
        zones.append({
            "id": str(z.m_Uuid.AsString()),
            "name": str(z.GetZoneName()),
            "net": str(z.GetNetname()),
            "net_code": int(z.GetNetCode()),
            "layers": z_layers,
            "is_rule_area": bool(z.GetIsRuleArea()),
            "bbox": _bbox_dict(z.GetBoundingBox()),
        })

    shapes = []
    for d in board.GetDrawings():
        lname = _layer_name(board, d.GetLayer())
        if lname == "Edge.Cuts":
            shapes.append({
                "id": str(d.m_Uuid.AsString()),
                "layer": lname,
                "bbox": _bbox_dict(d.GetBoundingBox()),
            })

    return {
        "copper_layer_count": int(board.GetCopperLayerCount()),
        "nets": nets,
        "footprints": fps,
        "tracks": tracks,
        "vias": vias,
        "zones": zones,
        "shapes": shapes,
    }


def _find_net(board, name: str):
    if not name:
        return None
    return board.FindNet(str(name))


def _index_items(board):
    fps = {str(fp.m_Uuid.AsString()): fp for fp in board.GetFootprints()}
    trks = {str(t.m_Uuid.AsString()): t for t in board.GetTracks()}
    zones = {str(z.m_Uuid.AsString()): z for z in board.Zones()}
    return fps, trks, zones


def main() -> None:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: _pcbnew_headless_worker.py <board.kicad_pcb>\n")
        sys.exit(2)
    pcb_path = os.path.abspath(sys.argv[1])
    board = pcbnew.LoadBoard(pcb_path)

    # Ready handshake
    sys.stdout.write(json.dumps({"ok": True, "ready": True, "path": pcb_path}) + "\n")
    sys.stdout.flush()

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            op = req.get("op")
            if op == "ping":
                resp = {"ok": True}
            elif op == "get_state":
                resp = {"ok": True, "state": _serialize_state(board)}
            elif op == "update_items":
                fps, trks, _ = _index_items(board)
                updated = 0
                for it in req.get("items") or []:
                    kind = it.get("kind")
                    uid = str(it.get("id") or "")
                    if kind == "fp":
                        fp = fps.get(uid)
                        if fp is None and it.get("ref"):
                            fp = board.FindFootprintByReference(str(it["ref"]))
                        if fp is not None:
                            fp.SetPosition(pcbnew.VECTOR2I(int(it["x"]), int(it["y"])))
                            fp.SetOrientationDegrees(float(it["deg"]))
                            fp.SetLocked(bool(it.get("locked", False)))
                            if "ref_x" in it and "ref_y" in it:
                                try:
                                    rf = fp.Reference()
                                    rf.SetPosition(pcbnew.VECTOR2I(int(it["ref_x"]), int(it["ref_y"])))
                                    if "ref_deg" in it:
                                        rf.SetTextAngleDegrees(float(it["ref_deg"]))
                                    if "ref_visible" in it:
                                        rf.SetVisible(bool(it["ref_visible"]))
                                except Exception:
                                    pass
                            if "val_visible" in it:
                                try:
                                    fp.Value().SetVisible(bool(it["val_visible"]))
                                except Exception:
                                    pass
                            pad_nets = it.get("pad_nets")
                            if isinstance(pad_nets, dict):
                                for pad in fp.Pads():
                                    pnum = str(pad.GetNumber())
                                    if pnum in pad_nets:
                                        nn = str(pad_nets[pnum] or "")
                                        ni = board.FindNet(nn) if nn else board.FindNet(0)
                                        if ni is not None:
                                            pad.SetNet(ni)
                            updated += 1
                    elif kind == "track":
                        tr = trks.get(uid)
                        if tr is not None:
                            tr.SetStart(pcbnew.VECTOR2I(int(it["sx"]), int(it["sy"])))
                            tr.SetEnd(pcbnew.VECTOR2I(int(it["ex"]), int(it["ey"])))
                            tr.SetWidth(int(it["width"]))
                            if it.get("layer"):
                                tr.SetLayer(_layer_id(board, it["layer"]))
                            updated += 1
                    elif kind == "via":
                        v = trks.get(uid)
                        if v is not None:
                            v.SetPosition(pcbnew.VECTOR2I(int(it["x"]), int(it["y"])))
                            v.SetWidth(int(it["diameter"]))
                            v.SetDrill(int(it["drill"]))
                            updated += 1
                pcbnew.SaveBoard(pcb_path, board)
                resp = {"ok": True, "updated": updated}
            elif op == "create_items":
                created_ids = []
                for it in req.get("items") or []:
                    kind = it.get("kind")
                    if kind == "track":
                        tr = pcbnew.PCB_TRACK(board)
                        tr.SetStart(pcbnew.VECTOR2I(int(it["sx"]), int(it["sy"])))
                        tr.SetEnd(pcbnew.VECTOR2I(int(it["ex"]), int(it["ey"])))
                        tr.SetWidth(int(it["width"]))
                        tr.SetLayer(_layer_id(board, it.get("layer") or "F.Cu"))
                        ni = _find_net(board, it.get("net") or "")
                        if ni is not None:
                            tr.SetNet(ni)
                        board.Add(tr)
                        created_ids.append(str(tr.m_Uuid.AsString()))
                    elif kind == "via":
                        v = pcbnew.PCB_VIA(board)
                        v.SetPosition(pcbnew.VECTOR2I(int(it["x"]), int(it["y"])))
                        v.SetWidth(int(it["diameter"]))
                        v.SetDrill(int(it["drill"]))
                        v.SetViaType(pcbnew.VIATYPE_THROUGH)
                        if hasattr(v, "SetIsFree"):
                            try:
                                v.SetIsFree(True)
                            except Exception:
                                pass
                        board.Add(v)
                        ni = _find_net(board, it.get("net") or "")
                        if ni is not None:
                            v.SetNet(ni)
                        created_ids.append(str(v.m_Uuid.AsString()))
                    elif kind == "zone":
                        z = pcbnew.ZONE(board)
                        z.SetZoneName(str(it.get("name") or ""))
                        lset = pcbnew.LSET()
                        for ln in (it.get("layers") or ["F.Cu"]):
                            lset.AddLayer(_layer_id(board, ln))
                        z.SetLayerSet(lset)
                        pts = it.get("pts") or []
                        if len(pts) >= 3:
                            ol = z.Outline()
                            ol.NewOutline()
                            for px, py in pts:
                                ol.Append(int(px), int(py))
                        if it.get("is_rule_area"):
                            z.SetIsRuleArea(True)
                            z.SetDoNotAllowZoneFills(bool(it.get("keepout_copper", True)))
                            z.SetDoNotAllowVias(bool(it.get("keepout_vias", True)))
                            z.SetDoNotAllowTracks(bool(it.get("keepout_tracks", True)))
                            z.SetDoNotAllowFootprints(bool(it.get("keepout_footprints", False)))
                        else:
                            ni = _find_net(board, it.get("net") or "")
                            if ni is not None:
                                z.SetNet(ni)
                            z.SetAssignedPriority(int(it.get("priority", 0)))
                            clr = int(it.get("clearance", 0))
                            if clr > 0:
                                z.SetLocalClearance(clr)
                            z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
                        board.Add(z)
                        created_ids.append(str(z.m_Uuid.AsString()))
                pcbnew.SaveBoard(pcb_path, board)
                resp = {"ok": True, "created_ids": created_ids}
            elif op == "remove_items":
                _, trks, zones = _index_items(board)
                removed = 0
                for uid in req.get("ids") or []:
                    uid = str(uid)
                    if uid in trks:
                        board.Delete(trks[uid])
                        removed += 1
                    elif uid in zones:
                        board.Delete(zones[uid])
                        removed += 1
                pcbnew.SaveBoard(pcb_path, board)
                resp = {"ok": True, "removed": removed}
            elif op == "flip_items":
                flipped = 0
                for ref in req.get("refs") or []:
                    fp = board.FindFootprintByReference(str(ref))
                    if fp is not None:
                        fp.Flip(fp.GetPosition(), False)
                        flipped += 1
                pcbnew.SaveBoard(pcb_path, board)
                resp = {"ok": True, "flipped": flipped}
            elif op == "refill_zones":
                zlist = board.Zones()
                n_zones = len(zlist)
                if n_zones > 0:
                    filler = pcbnew.ZONE_FILLER(board)
                    filler.Fill(zlist)
                pcbnew.SaveBoard(pcb_path, board)
                resp = {"ok": True, "zone_count": n_zones}
            elif op == "get_as_string":
                with tempfile.NamedTemporaryFile(suffix=".kicad_pcb", delete=False) as tf:
                    tmp_p = tf.name
                try:
                    pcbnew.SaveBoard(tmp_p, board)
                    with open(tmp_p, "r", encoding="utf-8") as fh:
                        txt = fh.read()
                finally:
                    try:
                        os.remove(tmp_p)
                    except OSError:
                        pass
                resp = {"ok": True, "text": txt}
            elif op == "save":
                pcbnew.SaveBoard(pcb_path, board)
                resp = {"ok": True}
            elif op == "quit":
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                break
            else:
                resp = {"ok": False, "error": f"Unknown op: {op}"}
        except Exception as exc:
            import traceback
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
