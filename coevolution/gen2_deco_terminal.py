#!/usr/bin/env python3
"""Generation 2: parametric interwar ferry pavilion, with true openings and Deco details."""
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

OUT_ROOT = Path(__file__).resolve().parent / 'workspace_deco'
BUTT = 0.0005

def cut_openings(g, base_id, cutters, out_id):
    cur = base_id
    for idx, cid in enumerate(cutters):
        nxt = out_id if idx == len(cutters)-1 else f'{out_id}_c{idx}'
        g.n(nxt, 'meshBoolean', [cur, cid], operation='difference')
        cur = nxt
    return out_id

def build_deco_terminal(kit):
    g = Graph()
    controls = {'width': control(7.6, 6.4, 9.0), 'depth': control(4.6, 3.8, 5.6), 'height': control(4.8, 4.2, 5.8)}
    W, D, H = C('width'), C('depth'), C('height')
    plinth_h, wall_t, parapet_h = 0.44, 0.38, 0.48
    body_h = g.let('body_h', H-plinth_h)
    z_body = g.let('z_body', plinth_h+BUTT)
    z_roof = g.let('z_roof', plinth_h+body_h+2*BUTT)
    W2, D2 = g.let('W2', W*0.5), g.let('D2', D*0.5)
    inner_d = g.let('inner_d', D-2*wall_t-2*BUTT)
    parts = []
    def boxpart(tag, size, at, slot):
        g.box(tag+'_raw', size, at)
        g.mat(tag, tag+'_raw', slot)
        parts.append(tag)
    def wall_detail(tag, host, at, rotation, size):
        g.courses(tag+'_guide', at=[at[0], at[1], H-0.13], r=rotation, size=[size[0],0.18], course=0.09, block=0.76)
        g.seam(tag, host, tag+'_guide', width=0.009, depth=0.003, reach=0.25)
        parts.append(tag)
    # Joint tooling on all four exposed blue-stone plinth faces.
    g.box('plinth_raw',[W+0.30,D+0.30,plinth_h],[0,0,plinth_h*0.5])
    g.mat('plinth_base','plinth_raw','slate')
    pcur='plinth_base'
    for name,at,rot,size in [
        ('front',[0,-D2-0.17,0.22],[math.pi/2,0,0],[W+0.26,0.40]),
        ('back',[0,D2+0.17,0.22],[math.pi/2,0,0],[W+0.26,0.40]),
        ('west',[-W2-0.17,0,0.22],[math.pi/2,0,math.pi/2],[D+0.26,0.40]),
        ('east',[W2+0.17,0,0.22],[math.pi/2,0,math.pi/2],[D+0.26,0.40])]:
        guide='plinth_courses_'+name; out='plinth_joints_'+name
        g.courses(guide,at=at,r=rot,size=size,course=0.14,block=0.52)
        g.seam(out,pcur,guide,width=0.007,depth=0.003,reach=0.06)
        pcur=out
    parts.append(pcur)
    boxpart('entry_step',[3.0,0.72,plinth_h*0.5],[0,-D2-0.15-0.36-BUTT,plinth_h*0.25],'limestone')
    boxpart('counter',[2.6,0.72,1.04],[0,0.55,z_body+0.52],'timber')

    def seat_deco_glass(tag,cx,cy,z_bot,ow,oh,axis='y'):
        ft,fd=0.04,0.065
        sh=oh-2*ft-4*BUTT
        if axis=='y':
            g.box(tag+'_fb',[ow-2*BUTT,fd,ft],[cx,cy,z_bot+ft*0.5+BUTT])
            g.box(tag+'_ft',[ow-2*BUTT,fd,ft],[cx,cy,z_bot+oh-ft*0.5-BUTT])
            g.box(tag+'_fl',[ft,fd,sh],[cx-ow*0.5+ft*0.5+BUTT,cy,z_bot+oh*0.5])
            g.box(tag+'_fr',[ft,fd,sh],[cx+ow*0.5-ft*0.5-BUTT,cy,z_bot+oh*0.5])
            g.box(tag+'_gl',[ow-2*ft-0.004,0.018,oh-2*ft-0.004],[cx,cy,z_bot+oh*0.5])
        else:
            g.box(tag+'_fb',[fd,ow-2*BUTT,ft],[cx,cy,z_bot+ft*0.5+BUTT])
            g.box(tag+'_ft',[fd,ow-2*BUTT,ft],[cx,cy,z_bot+oh-ft*0.5-BUTT])
            g.box(tag+'_fl',[fd,ft,sh],[cx,cy-ow*0.5+ft*0.5+BUTT,z_bot+oh*0.5])
            g.box(tag+'_fr',[fd,ft,sh],[cx,cy+ow*0.5-ft*0.5-BUTT,z_bot+oh*0.5])
            g.box(tag+'_gl',[0.018,ow-2*ft-0.004,oh-2*ft-0.004],[cx,cy,z_bot+oh*0.5])
        g.join(tag+'_fj',tag+'_fb',tag+'_ft',tag+'_fl',tag+'_fr')
        g.mat(tag+'_frame',tag+'_fj','bronze')
        g.mat(tag+'_glass',tag+'_gl','glass')
        parts.extend([tag+'_frame',tag+'_glass'])
        if axis=='y':
            side=1 if tag.startswith('rw_') else -1
            boxpart(tag+'_transom',[ow-2*ft-0.002,0.020,0.025],[cx,cy+side*0.022,z_bot+oh*0.74],'bronze')
        else:
            side=1 if tag.startswith('ew_') else -1
            boxpart(tag+'_transom',[0.020,ow-2*ft-0.002,0.025],[cx+side*0.022,cy,z_bot+oh*0.74],'bronze')

    y_front=g.let('y_front',-D2+wall_t*0.5)
    cut_d=wall_t+0.18
    g.box('front_solid',[W,wall_t,body_h],[0,y_front,z_body+body_h*0.5])
    g.box('cut_door',[2.20,cut_d,2.78],[0,y_front,z_body+1.37])
    win_h=2.68
    win_z=g.let('win_z',z_body+0.72)
    wx_in=g.let('wx_in',W2-1.85)
    wx_out=g.let('wx_out',W2-0.88)
    for tag,x in [('fl1',-wx_in),('fl2',-wx_out),('fr1',wx_in),('fr2',wx_out)]:
        g.box('cut_'+tag,[0.68,cut_d,win_h],[x,y_front,win_z+win_h*0.5])
    cut_openings(g,'front_solid',['cut_door','cut_fl1','cut_fl2','cut_fr1','cut_fr2'],'front_cut')
    g.mat('front_wall','front_cut','limestone')
    wall_detail('front_ashlar','front_wall',[0,-D2-0.02,z_body+body_h*0.5],[math.pi/2,0,0],[W-0.08,body_h-0.08])
    seat_deco_glass('door_l',-0.54,y_front+0.05,z_body,1.06,2.74)
    seat_deco_glass('door_r',0.54,y_front+0.05,z_body,1.06,2.74)
    for tag,x in [('fw_l1',-wx_in),('fw_l2',-wx_out),('fw_r1',wx_in),('fw_r2',wx_out)]:
        seat_deco_glass(tag,x,y_front+0.05,win_z,0.68,win_h)
    # Brass grips sit forward of the glazing and are tied to the outside stile.
    # The glass front is y=-D2+.231; the bar back is y=-D2+.207.
    for side in (-1,1):
        x=side*0.54
        boxpart('pushbar_'+str(side),[0.035,0.034,0.80],[x,-D2+0.19,z_body+1.34],'bronze')
        for j,z in enumerate((1.05,1.63)):
            boxpart('pushmount_%s_%d'%(side,j),[0.471,0.034,0.018],[side*0.793,-D2+0.19,z_body+z],'bronze')

    can_z=g.let('can_z',z_body+2.98)
    g.box('canopy_raw',[3.40,1.48,0.28],[0,-D2-0.74-BUTT,can_z])
    g.mat('canopy_base','canopy_raw','painted-iron')
    g.text('canopy_letter','canopy_base',at=[0,-D2-1.48-BUTT-0.01,can_z],text='FERRY QUAI 7',size=0.12,direction=[1,0,0],align='center',profile='bead',height=0.005,slot='bronze',reach=0.10)
    g.guide('can_rivet_guide',[-1.60,-D2-1.48-BUTT-0.01,can_z-0.105],[1.60,-D2-1.48-BUTT-0.01,can_z-0.105])
    g.rivets('canopy','canopy_letter','can_rivet_guide',pitch=0.12,radius=0.008,height=0.004,reach=0.10)
    parts.append('canopy')
    for i,z in enumerate([-0.125,0.105,0.125]):
        boxpart('speedline_'+str(i),[3.36,0.016,0.012],[0,-D2-1.48-BUTT-0.008-BUTT,can_z+z],'bronze')
    for side in (-1,1):
        for i,z in enumerate([-0.125,0.105,0.125]):
            boxpart('speed_return_'+str(side)+'_'+str(i),[0.016,1.45,0.012],[side*(1.70+BUTT+0.008),-D2-0.74-BUTT,can_z+z],'bronze')
    for tag,x in [('l1',-wx_in),('l2',-wx_out),('r1',wx_in),('r2',wx_out)]:
        boxpart('sill_'+tag,[0.80,0.10,0.07],[x,-D2-BUTT-0.05,win_z-0.035-BUTT],'limestone')
        boxpart('spandrel_'+tag,[0.80,0.025,0.30],[x,-D2-BUTT-0.0125,z_body+0.40],'copper')
    for label,x in [('lo',-W2+0.17),('li',-W2+1.365),('ri',W2-1.365),('ro',W2-0.17)]:
        tag='pier_'+label
        g.box(tag+'_raw',[0.13,0.046,body_h-0.16],[x,-D2-0.023-BUTT,z_body+body_h*0.5])
        g.chamfer(tag+'_bevel',tag+'_raw',width=0.006,segments=2,profile=0.5,clampOverlap=1)
        g.smooth(tag+'_smooth',tag+'_bevel',angle=55,weighting='areaSq')
        g.mat(tag+'_base',tag+'_smooth','limestone')
        cur=tag+'_base'
        for j,dx in enumerate([-0.035,0,0.035]):
            guide=tag+'_line'+str(j); out=tag+'_flute'+str(j)
            g.guide(guide,[x+dx,-D2-0.055,z_body+0.12],[x+dx,-D2-0.055,z_body+body_h-0.12])
            g.seam(out,cur,guide,width=0.006,depth=0.002,reach=0.04)
            cur=out
        parts.append(cur)
    # Paired wall torchieres: fluted bronze back and independently subdivided glass.
    for label,x in [('left',-W2+1.365),('right',W2-1.365)]:
        z=z_body+2.00
        boxpart('sconce_back_'+label,[0.11,0.035,0.52],[x,-D2-0.047-BUTT-0.0175,z],'bronze')
        g.box('sconce_cage_'+label,[0.105,0.10,0.32],[x,-D2-0.0825-BUTT-0.05,z+0.075])
        g.crease('sconce_cr_'+label,'sconce_cage_'+label,sharpness=2.4,min_angle=35)
        g.subdivide('sconce_sds_'+label,'sconce_cr_'+label,levels=2,creaseMethod='chaikin',limit=1,limit_normals=1,lodLevels=[2,1,0])
        g.mat('sconce_glass_'+label,'sconce_sds_'+label,'glass')
        parts.append('sconce_glass_'+label)
        boxpart('sconce_foot_'+label,[0.105,0.10,0.075],[x,-D2-0.0825-BUTT-0.05,z-0.195],'bronze')
        cur='sconce_back_'+label
        for j,dx in enumerate((-0.035,0,0.035)):
            line='sconce_flute_guide_%s_%d'%(label,j); out='sconce_flute_%s_%d'%(label,j)
            g.guide(line,[x+dx,-D2-0.09,z-0.24],[x+dx,-D2-0.09,z+0.24])
            g.seam(out,cur,line,width=0.005,depth=0.002,reach=0.03)
            cur=out
        # Replace the emitted backplate node, preserving the other pieces.
        parts[parts.index('sconce_back_'+label)]=cur

    x_west=g.let('x_west',-W2+wall_t*0.5)
    x_east=g.let('x_east',W2-wall_t*0.5)
    y_rear=g.let('y_rear',D2-wall_t*0.5)
    for side,x in [('west',x_west),('east',x_east)]:
        g.box(side+'_solid',[wall_t,inner_d,body_h],[x,0,z_body+body_h*0.5])
        for i,y in enumerate([-0.78,0.78],1):
            g.box('cut_'+side+str(i),[cut_d,0.86,win_h],[x,y,win_z+win_h*0.5])
        cut_openings(g,side+'_solid',['cut_'+side+'1','cut_'+side+'2'],side+'_cut')
        g.mat(side+'_wall',side+'_cut','limestone')
        sgn=-1 if side=='west' else 1
        wall_detail(side+'_ashlar',side+'_wall',[sgn*(W2+0.02),0,z_body+body_h*0.5],[math.pi/2,0,math.pi/2],[inner_d-0.08,body_h-0.08])
        for i,y in enumerate([-0.78,0.78],1):
            seat_deco_glass(('ww_' if side=='west' else 'ew_')+str(i),x-sgn*0.05,y,win_z,0.86,win_h,'x')
        # Upper-elevation horizontal speedlines, clear of both window heads.
        for i,down in enumerate((0.12,0.20,0.28)):
            boxpart('wall_speed_%s_%d'%(side,i),[0.022,inner_d-0.12,0.022],[sgn*(W2+BUTT+0.011),0,z_body+body_h-down],'limestone')
    g.box('rear_solid',[W,wall_t,body_h],[0,y_rear,z_body+body_h*0.5])
    g.box('cut_rd',[1.30,cut_d,2.32],[0,y_rear,z_body+1.15])
    g.box('cut_rw_l',[0.82,cut_d,win_h],[-2.1,y_rear,win_z+win_h*0.5])
    g.box('cut_rw_r',[0.82,cut_d,win_h],[2.1,y_rear,win_z+win_h*0.5])
    cut_openings(g,'rear_solid',['cut_rd','cut_rw_l','cut_rw_r'],'rear_cut')
    g.mat('rear_wall','rear_cut','limestone')
    wall_detail('rear_ashlar','rear_wall',[0,D2+0.02,z_body+body_h*0.5],[math.pi/2,0,0],[W-0.08,body_h-0.08])
    boxpart('rear_door',[1.28,0.06,2.30],[0,y_rear-0.05,z_body+1.15+BUTT],'timber')
    seat_deco_glass('rw_l',-2.1,y_rear-0.05,win_z,0.82,win_h)
    seat_deco_glass('rw_r',2.1,y_rear-0.05,win_z,0.82,win_h)

    boxpart('roof_slab',[W+0.22,D+0.22,0.22],[0,0,z_roof+0.11],'limestone')
    z_par=g.let('z_par',z_roof+0.22+BUTT)
    pt=0.24
    boxpart('par_f',[W+0.10,pt,parapet_h],[0,-(D2+0.05-pt*0.5),z_par+parapet_h*0.5],'limestone')
    frieze='par_f'
    for i in range(30):
        x=-2.4+i*0.16
        for j in range(2):
            line='frieze_line_%d_%d'%(i,j); detail='frieze_cut_%d_%d'%(i,j)
            g.guide(line,[x+j*0.08,-D2-0.07,z_par+0.17+(0.06 if j else 0)],[x+(j+1)*0.08,-D2-0.07,z_par+0.17+(0 if j else 0.06)])
            g.seam(detail,frieze,line,width=0.008,depth=0.003,reach=0.05)
            frieze=detail
    # A second, smaller parallel zigzag makes a double-tooled frieze.
    for i in range(30):
        x=-2.4+i*0.16
        for j in range(2):
            line='frieze_inner_guide_%d_%d'%(i,j); detail='frieze_inner_%d_%d'%(i,j)
            g.guide(line,[x+j*0.08,-D2-0.07,z_par+0.09+(0.045 if j else 0)],[x+(j+1)*0.08,-D2-0.07,z_par+0.09+(0 if j else 0.045)])
            g.seam(detail,frieze,line,width=0.006,depth=0.002,reach=0.05)
            frieze=detail
    parts[-1]=frieze
    boxpart('par_b',[W+0.10,pt,parapet_h],[0,D2+0.05-pt*0.5,z_par+parapet_h*0.5],'limestone')
    par_sd=g.let('par_sd',D+0.10-2*pt-2*BUTT)
    boxpart('par_l',[pt,par_sd,parapet_h],[-(W2+0.05-pt*0.5),0,z_par+parapet_h*0.5],'limestone')
    boxpart('par_r',[pt,par_sd,parapet_h],[W2+0.05-pt*0.5,0,z_par+parapet_h*0.5],'limestone')
    # Two setbacks form a continuous coping ribbon on all four elevations.
    for i,(z,thick) in enumerate(((0.32,0.035),(0.41,0.022))):
        for side in (-1,1):
            boxpart('coping_fb_%d_%d'%(i,side),[W+0.08,thick,0.035],[0,side*(D2+0.05+BUTT+thick*0.5),z_par+z],'limestone')
            boxpart('coping_side_%d_%d'%(i,side),[thick,par_sd-0.02,0.035],[side*(W2+0.05+BUTT+thick*0.5),0,z_par+z],'limestone')
    z_zig0=g.let('z_zig0',z_par+parapet_h+BUTT)
    zig_w,zig_d,zig_h=2.60,0.72,1.68
    zig_y=g.let('zig_y',-(D2+0.05-zig_d*0.5))
    clk_r=0.52
    clk_z=g.let('clk_z',z_zig0+0.90)
    oc_pts=[[round(clk_r*math.cos(2*math.pi*(k+0.5)/8),6),round(clk_r*math.sin(2*math.pi*(k+0.5)/8),6)] for k in range(8)]
    g.box('zig_solid',[zig_w,zig_d,zig_h],[0,zig_y,z_zig0+zig_h*0.5])
    g.n('cut_clk_r','extrude',profile=oc_pts,depth=zig_d+0.24)
    g.xf('cut_clk','cut_clk_r',r=[math.pi*0.5,0,0],t=[0,zig_y+(zig_d+0.24)*0.5,clk_z])
    g.n('zig_cut','meshBoolean',['zig_solid','cut_clk'],operation='difference')
    g.mat('ziggurat','zig_cut','limestone')
    parts.append('ziggurat')
    g.n('clk_gl_r','cylinder',radius=clk_r-0.0015,depth=0.02,sides=24)
    g.xf('clk_gl_x','clk_gl_r',r=[math.pi*0.5,0,0],t=[0,zig_y-0.14,clk_z])
    g.mat('clk_glass','clk_gl_x','glass')
    g.guide('hour_hand_guide',[0,zig_y-0.18,clk_z],[0.17,zig_y-0.18,clk_z+0.12])
    g.stroke('clock_hour','clk_glass','hour_hand_guide',profile='bead',width=0.015,height=0.003,slot='bronze',reach=0.08)
    g.guide('minute_hand_guide',[0,zig_y-0.18,clk_z],[-0.10,zig_y-0.18,clk_z+0.33])
    g.stroke('clock_dial','clock_hour','minute_hand_guide',profile='bead',width=0.012,height=0.003,slot='bronze',reach=0.08)
    parts.append('clock_dial')
    g.annulus('bezel_raw',[[0.525,0],[0.60,0],[0.60,0.025],[0.525,0.025]],sides=8)
    g.xf('bezel_x','bezel_raw',r=[math.pi*0.5,0,0],t=[0,zig_y-zig_d*0.5-BUTT,clk_z])
    g.mat('bezel','bezel_x','bronze')
    parts.append('bezel')
    boxpart('zig_cap',[1.64,zig_d-0.06,0.54],[0,zig_y,z_zig0+zig_h+BUTT+0.27],'bronze')
    g.box('beacon_cage',[0.48,0.42,0.20],[0,zig_y,z_zig0+zig_h+0.54+BUTT+0.10])
    g.crease('beacon_crease','beacon_cage',sharpness=2.4,min_angle=35)
    g.subdivide('beacon_sds','beacon_crease',levels=2,creaseMethod='chaikin',limit=1,limit_normals=1,lodLevels=[2,1,0])
    g.mat('beacon','beacon_sds','glass')
    parts.append('beacon')
    g.join('terminal',*parts)
    ports={'base':port([0,0,0],[0,0,-1],'footing'),'front':port([0,-D2,0],[0,-1,0],'facade')}
    kit.module('deco-ferry-terminal',controls,g,'terminal',ports)

def main():
    kit=Kit(OUT_ROOT,'recipes/site/coevolution','site-coevolution')
    build_deco_terminal(kit)
    kit.close()
    print('Built deco-ferry-terminal (Gen 2)')

if __name__=='__main__':
    main()
