"""Unified KiCad 10 Super-MCP Tool Suite: Live PCB IPC + Schematic Bridge + Spatial Vision + Rust A*."""

from __future__ import annotations

from tools.autoroute import AUTOROUTE_TOOLS
from tools.codesign import CODESIGN_TOOLS
from tools.datasheets import DATASHEET_TOOLS
from tools.design_review import DESIGN_REVIEW_TOOLS
from tools.design_rules import DESIGN_RULES_TOOLS
from tools.ipc_client import connect
from tools.library_lookup import LIBRARY_LOOKUP_TOOLS
from tools.parametric_solver import PARAMETRIC_SOLVER_TOOLS
from tools.pcb_advanced import PCB_ADVANCED_TOOLS
from tools.placement import PLACEMENT_TOOLS
from tools.placement_audit import PLACEMENT_AUDIT_TOOLS
from tools.planning import PLANNING_TOOLS
from tools.routing_and_rules import ROUTING_AND_RULES_TOOLS
from tools.schematic import SCHEMATIC_TOOLS
from tools.schematic_edit import SCHEMATIC_EDIT_TOOLS
from tools.schematic_quality import SCHEMATIC_QUALITY_TOOLS
from tools.snapshots import CHECKPOINT_TOOLS
from tools.spatial_and_vision import SPATIAL_AND_VISION_TOOLS
from tools.spatial_solvers import SPATIAL_SOLVER_TOOLS
from tools.split_plane import SPLIT_PLANE_TOOLS
from tools.stackup_and_si import STACKUP_SI_TOOLS
from tools.zones_and_3d import ZONES_AND_3D_TOOLS

ALL_TOOLS = (
    PLACEMENT_TOOLS
    + ROUTING_AND_RULES_TOOLS
    + AUTOROUTE_TOOLS
    + PCB_ADVANCED_TOOLS
    + ZONES_AND_3D_TOOLS
    + SPLIT_PLANE_TOOLS
    + STACKUP_SI_TOOLS
    + LIBRARY_LOOKUP_TOOLS
    + CHECKPOINT_TOOLS
    + SCHEMATIC_TOOLS
    + SCHEMATIC_EDIT_TOOLS
    + DESIGN_RULES_TOOLS
    + DESIGN_REVIEW_TOOLS
    + DATASHEET_TOOLS
    + CODESIGN_TOOLS
    + PLACEMENT_AUDIT_TOOLS
    + SCHEMATIC_QUALITY_TOOLS
    + PARAMETRIC_SOLVER_TOOLS
    + SPATIAL_SOLVER_TOOLS
    + SPATIAL_AND_VISION_TOOLS
    + PLANNING_TOOLS
)

__all__ = ["ALL_TOOLS", "connect"]
