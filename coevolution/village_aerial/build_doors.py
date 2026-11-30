#!/usr/bin/env python3
"""Build separate watertight hinged door GLBs in hinge-local coordinates + emit doors_manifest.json."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import BUTT, Kit, Graph, control, port

_COEVO_DIR = str(Path(__file__).resolve().parent.parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import REPO_ROOT as ROOT, resolve_pgm_bin

VDIR = Path(__file__).resolve().parent
PUB = ROOT / "public/village-aerial"
PGM = resolve_pgm_bin()
EMESH_TO_GLB = ROOT / "coevolution/emesh_to_glb.py"


def build_door_leaf(
    out_dir: Path,
    mod_name: str,
    width: float,
    height: float,
    thickness: float = 0.075,
    arched: bool = False,
    hinge_side: str = "left",  # "left" -> extends +X [0..width]; "right" -> extends -X [-width..0]
) -> Path:
    g = Graph()
    parts: list[str] = []
    sgn = 1.0 if hinge_side == "left" else -1.0
    cx = sgn * width * 0.5

    if arched:
        r = width * 0.5
        rect_h = height - r
        n_arc = 11
        pts = [[-r, 0.0], [r, 0.0], [r, rect_h]]
        for k in range(1, n_arc):
            ang = math.pi * k / n_arc
            pts.append([round(r * math.cos(ang), 6), round(rect_h + r * math.sin(ang), 6)])
        pts.append([-r, rect_h])
        g.n("leaf_ext", "extrude", profile=pts, depth=thickness)
        g.xf("leaf_x", "leaf_ext", r=[math.pi * 0.5, 0, 0], t=[cx, thickness * 0.5, 0.0])
        g.mat("leaf", "leaf_x", "timber")
        parts.append("leaf")
        bat_h = rect_h - 0.08
    else:
        g.box("leaf_r", [width, thickness, height], [cx, 0.0, height * 0.5])
        g.mat("leaf", "leaf_r", "timber")
        parts.append("leaf")
        bat_h = height - 0.10

    # Vertical timber plank battens on front (-Y) face
    y_front_face = -thickness * 0.5 - BUTT - 0.010
    for bi, frac in enumerate((0.20, 0.50, 0.80)):
        bx = sgn * width * frac
        g.box(f"bat_{bi}_r", [0.042, 0.020, bat_h], [bx, y_front_face, 0.05 + bat_h * 0.5])
        g.mat(f"bat_{bi}", f"bat_{bi}_r", "timber")
        parts.append(f"bat_{bi}")

    # Twin wrought-iron strap hinges on front (-Y) face extending from hinge pin
    strap_len = width * 0.78
    y_strap = y_front_face - 0.010 - BUTT - 0.009
    for si, z_frac in enumerate((0.22, 0.72)):
        sz = (height - (width * 0.5 if arched else 0.0)) * z_frac
        g.box(f"strap_{si}_r", [strap_len, 0.018, 0.055], [sgn * (0.04 + strap_len * 0.5), y_strap, sz])
        g.mat(f"strap_{si}", f"strap_{si}_r", "iron")
        parts.append(f"strap_{si}")

    # Iron ring handle near latch edge
    hx = sgn * (width - 0.14)
    g.box("handle_r", [0.04, 0.045, 0.14], [hx, y_strap - 0.022, min(1.02, height * 0.52)])
    g.mat("handle", "handle_r", "iron")
    parts.append("handle")

    g.join("door_leaf", *parts)
    kit = Kit(out_dir, f"recipes/village/doors/{mod_name}", mod_name)
    kit.module(mod_name, {"scale": control(1.0, 0.99, 1.01)}, g, "door_leaf", {"hinge": port([0, 0, 0], [0, 0, 1], "hinge")})
    kit.close()
    return out_dir / f"recipes/village/doors/{mod_name}/{mod_name}.json"


def export_door(doc_p: Path, out_glb: Path) -> int:
    chk = subprocess.run([str(PGM), "check", str(doc_p), "--intersections"], capture_output=True, text=True, check=True)
    res = json.loads(chk.stdout)
    if not res.get("passed"):
        raise RuntimeError(f"Door check failed for {doc_p}: {res}")
    emesh = doc_p.with_suffix(".emesh")
    subprocess.run([str(PGM), "export", str(doc_p), "--emesh", str(emesh)], capture_output=True, text=True, check=True)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    glb_res = subprocess.run(
        ["python3", str(EMESH_TO_GLB), "--emesh", str(emesh), "--glb", str(out_glb)],
        capture_output=True, text=True, check=True,
    )
    return int(json.loads(glb_res.stdout).get("triangles", 0))


def local_to_world_yup(b: dict, lx: float, ly: float, lz: float) -> list[float]:
    bx, by = float(b["world_pos_xy"][0]), float(b["world_pos_xy"][1])
    zg = float(b.get("z_ground", 0.0))
    yaw = math.radians(float(b["yaw_deg"]))
    ca, sa = math.cos(yaw), math.sin(yaw)
    wx = bx + lx * ca - ly * sa
    wy = by + lx * sa + ly * ca
    wz = zg + lz
    return [round(wx, 4), round(wz, 4), round(-wy, 4)]


def main():
    manifest = json.loads((PUB / "village_manifest.json").read_text())
    bmap = {b["id"]: b for b in manifest["buildings"]}

    # Ensure gen4_shell.glb copies exist for all 5 buildings
    for bid in ("chapel", "tavern", "granary", "barn"):
        src = PUB / "buildings" / bid / "gen4.glb"
        dst = PUB / "buildings" / bid / "gen4_shell.glb"
        if src.exists():
            shutil.copy2(src, dst)
    wh_src = PUB / "buildings/wellhouse/gen3.glb"
    wh_dst = PUB / "buildings/wellhouse/gen4_shell.glb"
    if wh_src.exists():
        shutil.copy2(wh_src, wh_dst)

    ws = VDIR / "workspace_doors"
    doors_specs = [
        {
            "id": "chapel_door",
            "building_id": "chapel",
            "label": "Chapel Portal",
            "glb_rel": "buildings/chapel/door.glb",
            "width": 1.20,
            "height": 2.06,
            "arched": True,
            "hinge_side": "left",
            "hinge_local": (-0.60, -3.48, 0.2805),
            "center_local": (0.0, -3.48, 0.2805 + 1.03),
            "local_yaw_rad": 0.0,
            "open_angle_rad": 1.65,
            "plinth_h": 0.28,
            "is_double_pair": False,
        },
        {
            "id": "tavern_door",
            "building_id": "tavern",
            "label": "Tavern Entrance",
            "glb_rel": "buildings/tavern/door.glb",
            "width": 1.10,
            "height": 1.96,
            "arched": False,
            "hinge_side": "left",
            "hinge_local": (-1.90, -3.99, 0.2405),
            "center_local": (-1.35, -3.99, 0.2405 + 0.98),
            "local_yaw_rad": 0.0,
            "open_angle_rad": 1.65,
            "plinth_h": 0.24,
            "is_double_pair": False,
        },
        {
            "id": "granary_door",
            "building_id": "granary",
            "label": "Granary West Portal",
            "glb_rel": "buildings/granary/door.glb",
            "width": 1.12,
            "height": 1.96,
            "arched": True,
            "hinge_side": "left",
            "hinge_local": (-2.40, -1.21, 0.2205),
            "center_local": (-2.40, -0.65, 0.2205 + 0.98),
            "local_yaw_rad": math.pi * 0.5,
            "open_angle_rad": -1.65,
            "plinth_h": 0.22,
            "is_double_pair": False,
        },
        {
            "id": "barn_door_l",
            "building_id": "barn",
            "label": "Barn Doors",
            "glb_rel": "buildings/barn/door_l.glb",
            "width": 1.10,
            "height": 1.96,
            "arched": False,
            "hinge_side": "left",
            "hinge_local": (-1.12, -3.90, 0.2005),
            "center_local": (-0.57, -3.90, 0.2005 + 0.98),
            "local_yaw_rad": 0.0,
            "open_angle_rad": 1.65,
            "plinth_h": 0.20,
            "is_double_pair": True,
        },
        {
            "id": "barn_door_r",
            "building_id": "barn",
            "label": "Barn Doors",
            "glb_rel": "buildings/barn/door_r.glb",
            "width": 1.10,
            "height": 1.96,
            "arched": False,
            "hinge_side": "right",
            "hinge_local": (1.12, -3.90, 0.2005),
            "center_local": (0.57, -3.90, 0.2005 + 0.98),
            "local_yaw_rad": 0.0,
            "open_angle_rad": -1.65,
            "plinth_h": 0.20,
            "is_double_pair": True,
        },
    ]

    manifest_doors = []
    for sp in doors_specs:
        doc_p = build_door_leaf(
            ws / sp["id"], sp["id"], sp["width"], sp["height"],
            arched=sp["arched"], hinge_side=sp["hinge_side"],
        )
        out_glb = PUB / sp["glb_rel"]
        tris = export_door(doc_p, out_glb)
        b = bmap[sp["building_id"]]
        base_yaw = round(math.radians(float(b["yaw_deg"])) + sp["local_yaw_rad"], 5)
        entry = {
            "id": sp["id"],
            "building_id": sp["building_id"],
            "label": sp["label"],
            "glb": f"/village-aerial/{sp['glb_rel']}",
            "hinge_world_yup": local_to_world_yup(b, *sp["hinge_local"]),
            "base_yaw_rad": base_yaw,
            "open_angle_rad": sp["open_angle_rad"],
            "door_center_world_yup": local_to_world_yup(b, *sp["center_local"]),
            "door_width_m": sp["width"],
            "door_height_m": sp["height"],
            "interior_floor_y_up": round(float(b.get("z_ground", 0.0)) + sp["plinth_h"], 4),
            "is_double_pair": sp["is_double_pair"],
        }
        manifest_doors.append(entry)
        print(f"  PASS door {sp['id']:14s}: tris={tris:4d} -> {out_glb.relative_to(ROOT)}")

    out_manifest = PUB / "doors_manifest.json"
    out_manifest.write_text(json.dumps({"doors": manifest_doors}, indent=2))
    print(f"Saved {len(manifest_doors)} doors -> {out_manifest}")


if __name__ == "__main__":
    main()
