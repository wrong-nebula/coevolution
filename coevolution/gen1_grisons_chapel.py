#!/usr/bin/env python3
"""Grisons chapel: hollow boolean masonry and alpine craftsmanship, generation 1."""
from __future__ import annotations
import math
import sys
from pathlib import Path
_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import resolve_procgen_recipes

PROCGEN_RECIPES = resolve_procgen_recipes()
if str(PROCGEN_RECIPES) not in sys.path:
    sys.path.insert(0, str(PROCGEN_RECIPES))
from kitlib import Kit, Graph, C, control, port
OUT_ROOT = Path(__file__).resolve().parent / 'workspace_chapel'
BUTT = 0.0005

def make_arch_cutter(g, cid, width, depth, rect_h, center_xy, z_base, axis='y'):
    r = width * 0.5
    n_arc = 9
    pts = [[-r, 0.0], [r, 0.0], [r, rect_h]]
    for k in range(1, n_arc):
        ang = math.pi * k / n_arc
        pts.append([round(r * math.cos(ang), 6), round(rect_h + r * math.sin(ang), 6)])
    pts.append([-r, rect_h])
    g.n(f'{cid}_ext', 'extrude', profile=pts, depth=depth)
    if axis == 'y':
        g.xf(cid, f'{cid}_ext', r=[math.pi * 0.5, 0, 0], t=[center_xy[0], center_xy[1] + depth * 0.5, z_base])
    else:
        g.xf(cid, f'{cid}_ext', r=[math.pi * 0.5, 0, math.pi * 0.5], t=[center_xy[0] - depth * 0.5, center_xy[1], z_base])
    return cid

def make_arched_wall_bay(g, bid, bay_w, wall_t, wall_h, arch_w, arch_rh, arch_z_rel, center_xyz, rot_z=0.0, cut_to_bottom=False):
    g.box(f'{bid}_sol', [bay_w, wall_t, wall_h], [0, 0, wall_h * 0.5])
    z_cut = -0.02 if cut_to_bottom else arch_z_rel
    make_arch_cutter(g, f'{bid}_ac', arch_w, wall_t + 0.24, arch_rh, [0, 0], z_cut, axis='y')
    g.n(f'{bid}_raw', 'meshBoolean', [f'{bid}_sol', f'{bid}_ac'], operation='difference')
    g.xf(f'{bid}_xf', f'{bid}_raw', r=[0, 0, rot_z] if rot_z else None, t=center_xyz)
    return f'{bid}_xf'

def build_grisons_chapel(kit):
    g = Graph()
    controls = {'width': control(5.6, 4.8, 6.8), 'length': control(8.0, 6.8, 9.6), 'eave_h': control(4.2, 3.6, 5.0)}
    W, L, EH = C('width'), C('length'), C('eave_h')
    plinth_h, wall_t, gable_rise = 0.56, 0.48, 2.45
    W2 = g.let('W2', W * 0.5)
    L2 = g.let('L2', L * 0.5)
    body_h = g.let('body_h', EH - plinth_h)
    z_body = g.let('z_body', plinth_h + BUTT)
    z_eave = g.let('z_eave', plinth_h + body_h + 2 * BUTT)
    inner_l = g.let('inner_l', L - 2 * wall_t - 2 * BUTT)
    inner_w = g.let('inner_w', W - 2 * wall_t - 2 * BUTT)
    parts = []
    def boxpart(name, size, at, slot):
        g.box(name + '_r', size, at)
        g.mat(name, name + '_r', slot)
        parts.append(name)
    boxpart('plinth', [W + 0.32, L + 0.32, plinth_h], [0, 0, plinth_h * 0.5], 'slate')
    boxpart('step_lo', [2.10, 0.72, plinth_h * 0.45], [0, -L2 - 0.16 - 0.36 - BUTT, plinth_h * 0.225], 'limestone')
    boxpart('step_hi', [1.74, 0.36, plinth_h * 0.45], [0, -L2 - 0.16 - 0.18 - BUTT, plinth_h * 0.45 + BUTT + plinth_h * 0.225], 'limestone')
    boxpart('dais', [inner_w - 0.20, 1.80, 0.24], [0, L2 - wall_t - 0.90 - BUTT, z_body + 0.12], 'limestone')
    boxpart('altar', [1.50, 0.72, 0.96], [0, L2 - wall_t - 0.90, z_body + 0.24 + BUTT + 0.48], 'timber')
    for pi, py in enumerate((-1.4, -0.3, 0.8)):
        for side, sx in (('l', -1), ('r', 1)):
            boxpart(f'pew_{pi}_{side}', [1.35, 0.44, 0.78], [sx * 1.15, py, z_body + 0.39], 'timber')
    y_front = g.let('y_front', -L2 + wall_t * 0.5)
    cut_d = wall_t + 0.24
    g.box('front_solid', [W, wall_t, body_h], [0, y_front, z_body + body_h * 0.5])
    make_arch_cutter(g, 'cut_portal', 1.38, cut_d, 1.66, [0, y_front], z_body - 0.02)
    g.n('front_cut', 'meshBoolean', ['front_solid', 'cut_portal'], operation='difference')
    g.mat('front_wall', 'front_cut', 'chipped-limestone')
    parts.append('front_wall')
    boxpart('portal_door', [1.34, 0.08, 1.64], [0, y_front + 0.08, z_body + 0.82 + BUTT], 'timber')
    def make_gable_prism(pid, yc, thickness, z0, rise, wh):
        y0, y1 = yc - thickness * 0.5, yc + thickness * 0.5
        vs = [[-wh,y0,z0],[wh,y0,z0],[0,y0,z0+rise],[-wh,y1,z0],[wh,y1,z0],[0,y1,z0+rise]]
        fs = [[0,1,2],[5,4,3],[0,3,4,1],[1,4,5,2],[2,5,3,0]]
        g.n(pid, 'surface', vertices=vs, faces=fs)
    make_gable_prism('front_gable_solid', y_front, wall_t, z_eave, gable_rise, W2)
    oc_z = g.let('oc_z', z_eave + 0.90)
    g.box('cut_gable_oc', [0.56, cut_d, 0.78], [0, y_front, oc_z])
    g.n('front_gable_cut', 'meshBoolean', ['front_gable_solid', 'cut_gable_oc'], operation='difference')
    g.mat('front_gable', 'front_gable_cut', 'chipped-limestone')
    boxpart('oc_glass', [0.557, 0.018, 0.777], [0, y_front + 0.04, oc_z], 'glass')
    parts.append('front_gable')
    y_rear = g.let('y_rear', L2 - wall_t * 0.5)
    g.box('rear_solid', [W, wall_t, body_h], [0, y_rear, z_body + body_h * 0.5])
    make_arch_cutter(g, 'cut_r_lancet', 0.78, cut_d, 1.38, [0, y_rear], z_body + 1.15)
    g.n('rear_cut', 'meshBoolean', ['rear_solid', 'cut_r_lancet'], operation='difference')
    g.mat('rear_wall', 'rear_cut', 'chipped-limestone')
    make_gable_prism('rear_gable_r', y_rear, wall_t, z_eave, gable_rise, W2)
    g.mat('rear_gable', 'rear_gable_r', 'chipped-limestone')
    parts.extend(['rear_wall', 'rear_gable'])
    def seat_arched_glass(tag, cx, cy, z_bot, w, rect_h, axis='x'):
        gw, gh = w - 0.004, rect_h - 0.002
        gr, n_arc = gw * 0.5, 12
        pts = [[-gr, 0.0], [gr, 0.0], [gr, gh]]
        for k in range(1, n_arc):
            ang = math.pi * k / n_arc
            pts.append([round(gr * math.cos(ang), 6), round(gh + gr * math.sin(ang), 6)])
        pts.append([-gr, gh])
        g.n(f'{tag}_ext', 'extrude', profile=pts, depth=0.020)
        if axis == 'y':
            g.xf(f'{tag}_x', f'{tag}_ext', r=[math.pi * 0.5,0,0], t=[cx,cy+0.010,z_bot+BUTT])
        else:
            g.xf(f'{tag}_x', f'{tag}_ext', r=[math.pi * 0.5,0,math.pi * 0.5], t=[cx-0.010,cy,z_bot+BUTT])
        g.mat(tag, f'{tag}_x', 'glass')
        parts.append(tag)
    seat_arched_glass('rear_lancet_gl', 0, y_rear - 0.04, z_body + 1.15, 0.78, 1.38, 'y')
    x_west = g.let('x_west', -W2 + wall_t * 0.5)
    x_east = g.let('x_east', W2 - wall_t * 0.5)
    lan_w, lan_rh = 0.74, 1.32
    lan_z = g.let('lan_z', z_body + 1.18)
    y_min_in = g.let('y_min_in', -L2 + wall_t + BUTT)
    y_max_in = g.let('y_max_in', L2 - wall_t - BUTT)
    w_bays = [('wb0', y_min_in, -0.60-BUTT), ('wb1', -0.60+BUTT, 1.35-BUTT), ('wb2', 1.35+BUTT, y_max_in)]
    e_bays = [('eb0', y_min_in, -0.60-BUTT), ('eb1', -0.60+BUTT, 1.35-BUTT)]
    for bays, xx in ((w_bays, x_west), (e_bays, x_east)):
        for bname, ya, yb in bays:
            cy = (ya + yb) * 0.5
            xf_id = make_arched_wall_bay(g, bname, yb-ya, wall_t, body_h, lan_w, lan_rh, 1.18, [xx,cy,z_body], rot_z=math.pi*0.5)
            g.mat(bname, xf_id, 'chipped-limestone')
            parts.append(bname)
            seat_arched_glass(f'{bname}_gl', xx + (0.04 if bname[0] == 'w' else -0.04), cy, lan_z, lan_w, lan_rh, 'x')
    boxpart('eb2', [wall_t, y_max_in-(1.35+BUTT), body_h], [x_east,(1.35+BUTT+y_max_in)*0.5,z_body+body_h*0.5], 'chipped-limestone')
    eave_oh, gable_oh, rt, tw_w, tw_t, tw_h = 0.54, 0.46, 0.22, 2.04, 0.34, 8.40
    tw_cx = g.let('tw_cx', W2 + tw_w * 0.5 + BUTT)
    tw_cy = g.let('tw_cy', L2 - tw_w * 0.5)
    tw_y_front = g.let('tw_y_front', tw_cy - tw_w * 0.5)
    def make_roof_slab(rid, sign_x, y0, y1, overhang):
        xr, xe = sign_x * BUTT, sign_x * (W2 + overhang)
        zr, ze = z_eave + gable_rise + rt, z_eave - gable_rise * overhang / W2 + rt
        if sign_x > 0:
            vs = [[xr,y0,zr],[xe,y0,ze],[xe,y1,ze],[xr,y1,zr],[xr,y0,zr-rt],[xe,y0,ze-rt],[xe,y1,ze-rt],[xr,y1,zr-rt]]
        else:
            vs = [[xe,y0,ze],[xr,y0,zr],[xr,y1,zr],[xe,y1,ze],[xe,y0,ze-rt],[xr,y0,zr-rt],[xr,y1,zr-rt],[xe,y1,ze-rt]]
        g.n(rid, 'surface', vertices=vs, faces=[[0,1,2,3],[7,6,5,4],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]])
    make_roof_slab('roof_l_r', -1., -L2-gable_oh, L2+gable_oh, eave_oh)
    make_roof_slab('roof_rf_r', 1., -L2-gable_oh, tw_y_front-BUTT, eave_oh)
    make_roof_slab('roof_rb_r', 1., tw_y_front+BUTT, L2+gable_oh, -BUTT)
    for name in ('roof_l','roof_rf','roof_rb'):
        g.mat(name, name+'_r', 'slate'); parts.append(name)
    tw_inner = tw_w - 2 * tw_t - 2 * BUTT
    tw_pl_x0 = g.let('tw_pl_x0', W2 + 0.16 + BUTT)
    tw_pl_x1 = g.let('tw_pl_x1', W2 + tw_w + 0.16)
    boxpart('tw_plinth', [tw_pl_x1-tw_pl_x0,tw_w+0.32,plinth_h], [(tw_pl_x0+tw_pl_x1)*0.5,tw_cy,plinth_h*0.5], 'slate')
    z_tw_mid = z_body + tw_h * 0.5
    bel_z = g.let('bel_z', z_body + tw_h - 1.95)
    bel_w, bel_rh, tcut_d = 0.72, 1.00, tw_t+0.24
    for tag, sy in (('s',-1),('n',1)):
        yy = tw_cy + sy * (tw_w*0.5-tw_t*0.5)
        g.box(f'tw_{tag}_sol', [tw_w,tw_t,tw_h], [tw_cx,yy,z_tw_mid])
        make_arch_cutter(g, f'cut_tw_{tag}', bel_w, tcut_d, bel_rh, [tw_cx,yy], bel_z)
        g.n(f'tw_{tag}_cut', 'meshBoolean', [f'tw_{tag}_sol',f'cut_tw_{tag}'], operation='difference')
        g.mat(f'tw_{tag}', f'tw_{tag}_cut', 'chipped-limestone'); parts.append(f'tw_{tag}')
    for tag, sx in (('e',1),('w',-1)):
        xf = make_arched_wall_bay(g, 'tw_'+tag, tw_inner, tw_t, tw_h, bel_w, bel_rh, tw_h-1.95, [tw_cx+sx*(tw_w*0.5-tw_t*0.5),tw_cy,z_body], rot_z=math.pi*0.5)
        g.mat('tw_'+tag, xf, 'chipped-limestone'); parts.append('tw_'+tag)
    boxpart('tw_belfloor', [tw_inner-2*BUTT,tw_inner-2*BUTT,0.16], [tw_cx,tw_cy,bel_z-0.08], 'timber')
    z_tw_top = g.let('z_tw_top', z_body + tw_h + BUTT)
    boxpart('tw_eave', [tw_w+0.24,tw_w+0.24,0.14], [tw_cx,tw_cy,z_tw_top+0.07], 'timber')
    sp_h, sp_hw = 3.20, tw_w*0.5+0.12
    z_sp0 = z_tw_top+0.14+BUTT
    svs = [[tw_cx-sp_hw,tw_cy-sp_hw,z_sp0],[tw_cx+sp_hw,tw_cy-sp_hw,z_sp0],[tw_cx+sp_hw,tw_cy+sp_hw,z_sp0],[tw_cx-sp_hw,tw_cy+sp_hw,z_sp0],[tw_cx,tw_cy,z_sp0+sp_h]]
    g.n('spire_r','surface',vertices=svs,faces=[[3,2,1,0],[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    g.mat('spire','spire_r','slate'); parts.append('spire')

    # Fine incised Engadin work follows rebuilt boolean masonry faces, not the cutters.
    g.courses('front_sgraffito', at=[0,-L2-0.02,z_body+body_h*0.5], r=[math.pi*0.5,0,0], size=[W-0.12,body_h-0.12], course=0.38, block=0.76)
    g.seam('front_dec','front_wall','front_sgraffito',width=0.007,depth=0.003,reach=1.0)
    parts[parts.index('front_wall')] = 'front_dec'
    for bays, side in ((w_bays,-1),(e_bays,1)):
        for name, ya, yb in bays:
            cy = (ya+yb)*0.5
            g.courses(name+'_joints', at=[side*(W2+0.02),cy,z_body+body_h*0.5], r=[math.pi*0.5,0,math.pi*0.5], size=[yb-ya-0.04,body_h-0.10], course=0.38, block=0.76)
            g.seam(name+'_dec',name,name+'_joints',width=0.007,depth=0.003,reach=0.60)
            parts[parts.index(name)] = name+'_dec'
    # Slate window sills, outside of the true openings; iron bars on the reveal side of glass.
    for bays, side in ((w_bays,-1),(e_bays,1)):
        for name, ya, yb in bays:
            cy = (ya+yb)*0.5
            boxpart(name+'_sill',[0.18,0.90,0.09],[side*(W2+BUTT+0.09),cy,lan_z-0.045],'slate')
            # bar is in front of the glass and butted to the masonry at the sill.
            bx = side*(W2-0.06)
            boxpart(name+'_mullion',[0.025,0.025,1.30],[bx,cy,lan_z+0.65+BUTT],'painted-iron')
    boxpart('rear_sill',[0.94,0.18,0.09],[0,L2+BUTT+0.09,z_body+1.15-0.045],'slate')
    boxpart('rear_mullion',[0.025,0.025,1.36],[0,L2-0.06,z_body+1.15+0.68+BUTT],'painted-iron')
    # Vordach: slate shed cap with weathered timber ledger and under-brackets.
    boxpart('porch_ledger',[2.02,0.10,0.12],[0,-L2-BUTT-0.05,z_body+2.58], 'timber')
    # sloping slab underside meets ledger top, the rear edge sits clear of wall.
    pback = -L2-BUTT-0.10
    pfront = -L2-0.88
    pz = z_body+2.64+BUTT
    vs = [[-1.12,pfront,pz-0.18], [1.12,pfront,pz-0.18], [1.12,pback,pz], [-1.12,pback,pz], [-1.12,pfront,pz-0.08], [1.12,pfront,pz-0.08], [1.12,pback,pz+0.10], [-1.12,pback,pz+0.10]]
    g.n('porch_slate_r','surface',vertices=vs,faces=[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    g.mat('porch_slate','porch_slate_r','slate'); parts.append('porch_slate')
    # diagonal triangular knee brackets are butt-seated on the wall and under the roof.
    for i, xx in enumerate((-0.85,0.85)):
        y0, y1 = -L2-BUTT, -L2-0.67
        z0, z1 = z_body+2.10, z_body+2.64-0.13-BUTT
        v = [[xx-0.055,y0,z0],[xx-0.055,y0,z1],[xx-0.055,y1,z1],[xx+0.055,y0,z0],[xx+0.055,y0,z1],[xx+0.055,y1,z1]]
        g.n(f'brace_{i}_raw','surface',vertices=v,faces=[[2,1,0],[3,4,5],[1,4,3,0],[2,5,4,1],[0,3,5,2]])
        g.chamfer(f'brace_{i}_ch',f'brace_{i}_raw',width=0.008,segments=2,profile=0.5,clampOverlap=1)
        g.smooth(f'brace_{i}_smooth',f'brace_{i}_ch',angle=55,weighting='areaSq')
        g.mat(f'brace_{i}',f'brace_{i}_smooth','timber'); parts.append(f'brace_{i}')
    # Projecting larch rafter ends under the snow-shedding eaves, clear of the campanile.
    tail_top = g.let('tail_top', z_eave - gable_rise*0.45/W2 - BUTT)
    for side in (-1, 1):
        for i in range(5):
            yy = (-L2+0.70) + (tw_y_front-0.30-(-L2+0.70))*(i/4.0)
            boxpart(f'rafter_{side}_{i}', [0.45,0.105,0.10], [side*(W2+BUTT+0.225),yy,tail_top-0.05], 'timber')
    # Engadin incised border and alternating small quoin marks stay on the facade.
    g.guide('sgraf_band',[-W2+0.10,-L2-0.02,z_body+body_h-0.25],[W2-0.10,-L2-0.02,z_body+body_h-0.25])
    g.stroke('front_band','front_dec','sgraf_band',profile='groove',width=0.012,depth=0.003,reach=0.25)
    parts[parts.index('front_dec')] = 'front_band'
    for side in (-1,1):
        g.guide(f'corner_line_{side}',[side*(W2-0.14),-L2-0.02,z_body+0.10],[side*(W2-0.14),-L2-0.02,z_body+body_h-0.35])
        src = 'front_band' if side == -1 else 'front_quoin_-1'
        g.stroke(f'front_quoin_{side}',src,f'corner_line_{side}',profile='groove',width=0.012,depth=0.003,reach=0.25,dash=[0.24,0.10])
    parts[parts.index('front_band')] = 'front_quoin_1'
    # Slate ridge at the peak; low-profile and seated at the roof apex.
    boxpart('ridge_cap',[0.08,L+2*gable_oh,0.06],[0,0,z_eave+gable_rise+rt+BUTT+0.03],'slate')
    # Four belfry arches remain open: yoke is above their crowns, bell hangs below it.
    boxpart('bell_yoke',[tw_inner-2*BUTT,0.18,0.16],[tw_cx,tw_cy,bel_z+1.52],'timber')
    g.lathe('bell_turn', [[0,0],[0.31,0],[0.33,0.035],[0.27,0.10],[0.23,0.25],[0.19,0.40],[0.12,0.49],[0,0.50]], sides=24, cap='quad')
    g.crease('bell_crease','bell_turn',sharpness=2.4,min_angle=35)
    g.subdivide('bell_sds','bell_crease',levels=2,creaseMethod='chaikin',limit=1,limit_normals=1,lodLevels=[2,1,0])
    g.xf('bell_place','bell_sds',t=[tw_cx,tw_cy,bel_z+1.52-0.08-BUTT-0.50])
    g.mat('bell','bell_place','bronze'); parts.append('bell')
    # Crown orb and forged cross are strictly above the tip of the pyramid.
    g.n('orb_raw','cylinder',radius=0.09,depth=0.18,sides=12,cap='quad')
    g.crease('orb_cr','orb_raw',sharpness=2.4,min_angle=35)
    g.subdivide('orb_sds','orb_cr',levels=2,creaseMethod='chaikin',limit=1,limit_normals=1,lodLevels=[2,1,0])
    g.xf('orb_place','orb_sds',t=[tw_cx,tw_cy,z_sp0+sp_h+BUTT+0.09])
    g.mat('orb','orb_place','bronze'); parts.append('orb')
    boxpart('cross_stem',[0.035,0.035,0.54],[tw_cx,tw_cy,z_sp0+sp_h+0.18+2*BUTT+0.27],'painted-iron')
    boxpart('cross_left',[0.18,0.035,0.035],[tw_cx-0.0175-BUTT-0.09,tw_cy,z_sp0+sp_h+0.18+2*BUTT+0.38],'painted-iron')
    boxpart('cross_right',[0.18,0.035,0.035],[tw_cx+0.0175+BUTT+0.09,tw_cy,z_sp0+sp_h+0.18+2*BUTT+0.38],'painted-iron')
    # Door strap hinges and surface rivets, on the outward face of the recessed door.
    for i, zz in enumerate((z_body+0.36,z_body+1.26)):
        yy = y_front+0.08-0.04-BUTT-0.012
        boxpart(f'door_strap_{i}',[0.52,0.024,0.065],[-0.36,yy,zz],'painted-iron')
        g.guide(f'strap_guide_{i}',[-0.59,yy-0.013,zz],[-0.13,yy-0.013,zz])
        g.rivets(f'strap_rivets_{i}',f'door_strap_{i}',f'strap_guide_{i}',pitch=0.09,radius=0.008,height=0.004,reach=0.10)
        parts[parts.index(f'door_strap_{i}')] = f'strap_rivets_{i}'
    # South clock face: incised ring and strokes on the tower wall itself.
    dial_y = tw_cy-tw_w*0.5-0.02
    dial_z = bel_z-0.55
    g.outline('clock_ring',at=[tw_cx,dial_y,dial_z],r=[math.pi*0.5,0,0],shape='circle',radius=0.25)
    g.seam('clock_dial','tw_s','clock_ring',width=0.012,depth=0.003,reach=0.25)
    g.guide('clock_hand_a',[tw_cx,dial_y,dial_z],[tw_cx,dial_y,dial_z+0.18])
    g.stroke('clock_hand_1','clock_dial','clock_hand_a',profile='groove',width=0.012,depth=0.003,reach=0.25)
    g.guide('clock_hand_b',[tw_cx,dial_y,dial_z],[tw_cx+0.14,dial_y,dial_z-0.08])
    g.stroke('clock_hand_2','clock_hand_1','clock_hand_b',profile='groove',width=0.012,depth=0.003,reach=0.25)
    parts[parts.index('tw_s')] = 'clock_hand_2'
    g.join('chapel',*parts)
    ports = {'base':port([0,0,0],[0,0,-1],'footing'),'front':port([0,-L2,0],[0,-1,0],'facade')}
    kit.module('grisons-chapel',controls,g,'chapel',ports)

def main():
    kit = Kit(OUT_ROOT, 'recipes/site/coevolution', 'site-coevolution')
    build_grisons_chapel(kit)
    kit.close()
    print('Built grisons-chapel Gen 1')
if __name__ == '__main__':
    main()
