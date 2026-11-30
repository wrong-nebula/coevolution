#!/usr/bin/env python3
"""Parametric canal lock gatehouse with true hollow masonry openings and dressed ornament."""
from __future__ import annotations
import math, sys
from pathlib import Path
_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import resolve_procgen_recipes

PROCGEN_RECIPES = resolve_procgen_recipes()
if str(PROCGEN_RECIPES) not in sys.path: sys.path.insert(0, str(PROCGEN_RECIPES))
from kitlib import Kit, Graph, C, control, port
OUT_ROOT = Path(__file__).resolve().parent / 'workspace_gatehouse'
BUTT = 0.0005

def make_arch_cutter(g, cid, width, depth, rect_h, center_xy, z_base):
    r=width*0.5
    pts=[[-r,0],[r,0],[r,rect_h]]
    for k in range(1,16):
        a=math.pi*k/16
        pts.append([round(r*math.cos(a),6),round(rect_h+r*math.sin(a),6)])
    pts.append([-r,rect_h])
    g.n(cid+'_ext','extrude',profile=pts,depth=depth)
    g.xf(cid,cid+'_ext',r=[math.pi*0.5,0,0],t=[center_xy[0],center_xy[1]+depth*0.5,z_base])

def cut_openings(g, base, cutters, out):
    for i,c in enumerate(cutters):
        dst=out if i==len(cutters)-1 else out+'_cut'+str(i)
        g.n(dst,'meshBoolean',[base,c],operation='difference'); base=dst

def build_gatehouse(kit):
    g=Graph()
    controls={'width':control(6.8,5.8,8.2),'depth':control(4.8,4.0,5.8),'height':control(6.4,5.6,7.6)}
    W,D,H=C('width'),C('depth'),C('height')
    W2=g.let('W2',W*0.5); D2=g.let('D2',D*0.5)
    ph=0.50; wt=0.42; ch=0.24; pt=0.24; tw=2.30; td=2.45; th=2.05
    bh=g.let('body_h',H-ph-ch); zb=g.let('z_body',ph+BUTT)
    zm=g.let('z_mid',ph+bh*0.52); zc=g.let('z_cornice',ph+bh+2*BUTT); zp=g.let('z_parapet',zc+ch+BUTT)
    iw=g.let('inner_w',W-2*wt-2*BUTT); idep=g.let('inner_d',D-2*wt-2*BUTT)
    px=g.let('portal_x',-0.85); tx=g.let('tw_cx',W2-tw*0.5); ty=g.let('tw_y',-D2+td*0.5)
    lx=g.let('f_win_lx',-W2+1.05); yf=g.let('y_front',-D2+wt*0.5); yr=g.let('y_rear',D2-wt*0.5)
    xw=g.let('x_west',-W2+wt*0.5); xe=g.let('x_east',W2-wt*0.5)
    us=g.let('u_sill',zm+0.62); uh=1.64; cd=wt+0.16
    parts=[]
    def box(tag,size,at,slot):
        g.box(tag+'_r',size,at); g.mat(tag,tag+'_r',slot); parts.append(tag)
    box('plinth',[W+0.24,D+0.24,ph],[0,0,ph*0.5],'limestone')
    box('entry_step',[2.05,0.52,ph*0.5],[px,-D2-0.12-0.26-BUTT,ph*0.25],'limestone')
    box('mez_floor',[iw-2*BUTT,idep-2*BUTT,0.22],[0,0,zm],'timber')
    g.box('front_wall_solid',[W,wt,bh],[0,yf,zb+bh*0.5])
    make_arch_cutter(g,'cut_portal',1.46,cd,1.80,[px,yf],zb-0.02)
    for name,x,z,w,h in [('fg_l',lx,zb+1.68,0.98,1.68),('fg_r',tx,zb+1.68,0.96,1.68),('fu_l',lx,us+uh*0.5,0.98,uh),('fu_c',px,us+uh*0.5,1.36,uh),('fu_r',tx,us+uh*0.5,0.96,uh)]:
        g.box('cut_'+name,[w,cd,h],[x,yf,z])
    cut_openings(g,'front_wall_solid',['cut_portal','cut_fg_l','cut_fg_r','cut_fu_l','cut_fu_c','cut_fu_r'],'front_wall_cut')
    g.mat('front_wall','front_wall_cut','chipped-limestone')
    g.box('rear_wall_solid',[W,wt,bh],[0,yr,zb+bh*0.5])
    g.box('cut_r_door',[1.10,cd,2.22],[-0.9,yr,zb+1.10]); g.box('cut_r_win',[1.28,cd,uh],[0.8,yr,us+uh*0.5])
    cut_openings(g,'rear_wall_solid',['cut_r_door','cut_r_win'],'rear_wall_cut'); g.mat('rear_wall','rear_wall_cut','chipped-limestone')
    for side,x in [('west',xw),('east',xe)]:
        g.box(side+'_wall_solid',[wt,idep,bh],[x,0,zb+bh*0.5])
        ww=1.12 if side=='west' else 1.06
        g.box('cut_'+side+'_g',[cd,ww,1.68],[x,0,zb+1.68]); g.box('cut_'+side+'_u',[cd,ww,uh],[x,0,us+uh*0.5])
        cut_openings(g,side+'_wall_solid',['cut_'+side+'_g','cut_'+side+'_u'],side+'_wall_cut')
        g.mat(side+'_wall',side+'_wall_cut','chipped-limestone')
    # Surface details are attached only after the boolean rebuild.
    for name,host,at,rot,size in [
        ('fr','front_wall',[0,-D2-0.02,zb+2.75],[math.pi*0.5,0,0],[W-0.6,0.24]),
        ('rr','rear_wall',[0,D2+0.02,zb+2.75],[math.pi*0.5,0,0],[W-0.6,0.24]),
        ('ww','west_wall',[-W2-0.02,0,zb+2.75],[math.pi*0.5,0,math.pi*0.5],[D-0.6,0.24]),
        ('ee','east_wall',[W2+0.02,0,zb+2.75],[math.pi*0.5,0,math.pi*0.5],[D-0.6,0.24])]:
        g.courses(name+'_courses',at=at,r=rot,size=size,course=0.38,block=0.76)
        g.seam(name+'_ashlar',host,name+'_courses',width=0.012,depth=0.005,reach=0.25); parts.append(name+'_ashlar')
    # Four-sided frames with glass separate from rails and front-seated muntins.
    def window(tag,cx,cy,z,w,h,axis,front):
        ft=0.045; fd=0.07; sh=h-2*ft-4*BUTT
        if axis=='y':
            box(tag+'_bottom',[w-2*BUTT,fd,ft],[cx,cy,z+ft*0.5+BUTT],'painted-iron')
            box(tag+'_top',[w-2*BUTT,fd,ft],[cx,cy,z+h-ft*0.5-BUTT],'painted-iron')
            for sg in [-1,1]: box(tag+'_side'+str(sg),[ft,fd,sh],[cx+sg*(w*0.5-ft*0.5-BUTT),cy,z+h*0.5],'painted-iron')
            box(tag+'_glass',[w-2*ft-0.004,0.018,h-2*ft-0.004],[cx,cy,z+h*0.5],'glass')
            # Bar is in front of pane, with the ends seated against the frame.
            my=cy+front*0.031
            box(tag+'_mullion',[0.026,0.016,sh],[cx,my,z+h*0.5],'painted-iron')
            for sg in [-1,1]: box(tag+'_transom'+str(sg),[(w-2*ft-0.026-0.004)*0.5,0.016,0.024],[cx+sg*((w-2*ft+0.026)*0.25),my,z+h*0.58],'painted-iron')
        else:
            box(tag+'_bottom',[fd,w-2*BUTT,ft],[cx,cy,z+ft*0.5+BUTT],'painted-iron')
            box(tag+'_top',[fd,w-2*BUTT,ft],[cx,cy,z+h-ft*0.5-BUTT],'painted-iron')
            for sg in [-1,1]: box(tag+'_side'+str(sg),[fd,ft,sh],[cx,cy+sg*(w*0.5-ft*0.5-BUTT),z+h*0.5],'painted-iron')
            box(tag+'_glass',[0.018,w-2*ft-0.004,h-2*ft-0.004],[cx,cy,z+h*0.5],'glass')
            mx=cx+front*0.031
            box(tag+'_mullion',[0.016,0.026,sh],[mx,cy,z+h*0.5],'painted-iron')
            for sg in [-1,1]: box(tag+'_transom'+str(sg),[0.016,(w-2*ft-0.026-0.004)*0.5,0.024],[mx,cy+sg*((w-2*ft+0.026)*0.25),z+h*0.58],'painted-iron')
    box('portal_door',[1.44,0.06,1.79],[px,yf+0.08,zb+0.895+BUTT],'timber')
    box('portal_transom_bar',[1.45,0.07,0.05],[px,yf+0.08,zb+1.825],'painted-iron')
    for tag,x,z,w,h in [('fg_l',lx,zb+0.84,0.98,1.68),('fg_r',tx,zb+0.84,0.96,1.68),('fu_l',lx,us,0.98,uh),('fu_c',px,us,1.36,uh),('fu_r',tx,us,0.96,uh)]: window(tag,x,yf+0.06,z,w,h,'y',-1)
    box('rear_door',[1.08,0.06,2.20],[-0.9,yr-0.06,zb+1.10+BUTT],'timber')
    window('ru_w',0.8,yr-0.06,us,1.28,uh,'y',1)
    for tag,x,z,w,sg in [('wg_w',xw+0.06,zb+0.84,1.12,-1),('wu_w',xw+0.06,us,1.12,-1),('eg_w',xe-0.06,zb+0.84,1.06,1),('eu_w',xe-0.06,us,1.06,1)]: window(tag,x,0,z,w,1.68 if tag[1]=='g' else uh,'x',sg)
    box('cornice',[W+0.28,D+0.28,ch],[0,0,zc+ch*0.5],'limestone')
    rx0=g.let('main_roof_x0',-W2-0.05+pt+BUTT); rx1=g.let('main_roof_x1',W2-tw-BUTT)
    box('roof_deck',[rx1-rx0,D+0.10-2*pt-2*BUTT,0.14],[(rx0+rx1)*0.5,0,zp+0.07],'slate')
    plen=g.let('par_w_len',W-tw+0.05); pc=g.let('par_w_cx',-W2-0.05+plen*0.5)
    box('par_f',[plen,pt,0.42],[pc,-(D2+0.05-pt*0.5),zp+0.21],'limestone')
    box('par_b',[plen,pt,0.42],[pc,D2+0.05-pt*0.5,zp+0.21],'limestone')
    box('par_l',[pt,D+0.10-2*pt-2*BUTT,0.42],[-(W2+0.05-pt*0.5),0,zp+0.21],'limestone')
    tt=0.32; oz=g.let('oc_z',zp+th*0.54); rad=0.44; od=tt+0.24
    pts=[[round(rad*math.cos(2*math.pi*(k+0.5)/16),6),round(rad*math.sin(2*math.pi*(k+0.5)/16),6)] for k in range(16)]
    g.box('tw_f_solid',[tw,tt,th],[tx,-D2+tt*0.5,zp+th*0.5]); g.n('cut_oc_f_r','extrude',profile=pts,depth=od)
    g.xf('cut_oc_f','cut_oc_f_r',r=[math.pi*0.5,0,0],t=[tx,-D2+tt*0.5+od*0.5,oz]); g.n('tw_f_cut','meshBoolean',['tw_f_solid','cut_oc_f'],operation='difference'); g.mat('tw_f','tw_f_cut','chipped-limestone'); parts.append('tw_f')
    tid=td-2*tt-2*BUTT
    g.box('tw_e_solid',[tt,tid,th],[W2-tt*0.5,ty,zp+th*0.5]); g.n('cut_oc_e_r','extrude',profile=pts,depth=od)
    g.xf('cut_oc_e','cut_oc_e_r',r=[0,math.pi*0.5,0],t=[W2-tt*0.5-od*0.5,ty,oz]); g.n('tw_e_cut','meshBoolean',['tw_e_solid','cut_oc_e'],operation='difference'); g.mat('tw_e','tw_e_cut','chipped-limestone'); parts.append('tw_e')
    box('tw_b',[tw,tt,th],[tx,-D2+td-tt*0.5,zp+th*0.5],'chipped-limestone')
    box('tw_w',[tt,tid,th],[W2-tw+tt*0.5,ty,zp+th*0.5],'chipped-limestone')
    for tag,at,rot in [('f',[tx,-D2+tt*0.5+0.04,oz],[math.pi*0.5,0,0]),('e',[W2-tt*0.5-0.04,ty,oz],[0,math.pi*0.5,0])]:
        g.n('oc_gl_'+tag+'_r','cylinder',radius=rad-0.0015,depth=0.018,sides=24); g.xf('oc_gl_'+tag+'_x','oc_gl_'+tag+'_r',r=rot,t=at); g.mat('oc_gl_'+tag,'oc_gl_'+tag+'_x','glass'); parts.append('oc_gl_'+tag)
    ztop=g.let('z_tw_top',zp+th+BUTT)
    box('tw_cap',[tw+0.24,td+0.24,0.20],[tx,ty,ztop+0.10],'limestone')
    box('tw_roof',[tw-0.10,td-0.10,0.12],[tx,ty,ztop+0.20+BUTT+0.06],'slate')
    red=g.let('rear_e_d',D-td-0.05)
    box('par_er',[pt,red,0.42],[W2+0.05-pt*0.5,D2+0.05-red*0.5,zp+0.21],'limestone')
    box('par_eb',[tw-pt-BUTT,pt,0.42],[W2+0.05-pt-BUTT-(tw-pt-BUTT)*0.5,D2+0.05-pt*0.5,zp+0.21],'limestone')
    # Alternating chamfered quoins are stopped either side of the belt.
    g.corner_quoins('lower_quoins',W,D,z_base=zb,height=zm-zb+0.12,course_h=0.34,long_len=0.34,short_len=0.21,slot='limestone',gap=0.002); parts.append('lower_quoins')
    g.corner_quoins('upper_quoins',W,D,z_base=zm+0.28,height=zc-zm-0.28,course_h=0.34,long_len=0.34,short_len=0.21,slot='limestone',gap=0.002); parts.append('upper_quoins')
    g.corner_quoins('tower_quoins',tw,td,z_base=zp+0.43,height=th-0.43,at=[tx,ty],course_h=0.34,long_len=0.28,short_len=0.18,slot='limestone',gap=0.002); parts.append('tower_quoins')
    # The belt is a ring of four independent butt-seated strips; it never fills a window.
    for tag,y in [('f',-D2-0.045-BUTT),('b',D2+0.045+BUTT)]: box('belt_'+tag,[W+0.18,0.09,0.15],[0,y,zm+0.20],'limestone')
    for tag,x in [('w',-W2-0.045-BUTT),('e',W2+0.045+BUTT)]: box('belt_'+tag,[0.09,D-2*BUTT,0.15],[x,0,zm+0.20],'limestone')
    # Small projecting lintels and sills, outside the existing boolean openings.
    for tag,x,z,w,h in [('fg_l',lx,zb+0.84,0.98,1.68),('fg_r',tx,zb+0.84,0.96,1.68),('fu_l',lx,us,0.98,uh),('fu_c',px,us,1.36,uh),('fu_r',tx,us,0.96,uh)]:
        box(tag+'_sill',[w+0.16,0.10,0.075],[x,-D2-0.05-BUTT,z-0.038],'limestone')
        box(tag+'_lintel',[w+0.16,0.08,0.10],[x,-D2-0.04-BUTT,z+h+0.051],'limestone')
    # Four sides of machined, bevelled cornice dentils.
    for side in ['f','b','w','e']:
        for i in range(15 if side in ('f','b') else 9):
            count=15 if side in ('f','b') else 9
            u=(i+0.5)/count-0.5
            if side in ('f','b'): size=[0.15,0.12,0.13]; at=[u*(W-0.5),(-D2-0.06-BUTT if side=='f' else D2+0.06+BUTT),zc-0.065-BUTT]
            else: size=[0.12,0.15,0.13]; at=[(-W2-0.06-BUTT if side=='w' else W2+0.06+BUTT),u*(D-0.5),zc-0.065-BUTT]
            tag='dentil_'+side+str(i); g.box(tag+'_raw',size,at); g.chamfer(tag+'_ch',tag+'_raw',width=0.01,segments=2,profile=0.5,clampOverlap=1); g.smooth(tag+'_sm',tag+'_ch',angle=55,weighting='areaSq'); g.mat(tag,tag+'_sm','limestone'); parts.append(tag)
    # Bronze annular bezels remain clear of the hollow oculi.
    for tag,at,rot in [('f',[tx,-D2-BUTT,oz],[math.pi*0.5,0,0]),('e',[W2+BUTT,ty,oz],[0,math.pi*0.5,0])]:
        g.annulus('bezel_'+tag+'_r',[[0.445,0],[0.53,0],[0.53,0.045],[0.445,0.045]],sides=32)
        g.xf('bezel_'+tag+'_x','bezel_'+tag+'_r',r=rot,t=at); g.mat('bezel_'+tag,'bezel_'+tag+'_x','bronze'); parts.append('bezel_'+tag)
    # Cupola: faceted copper hip, with a turned bronze SDS finial above it.
    g.lathe('cupola_raw',[[0,0],[0.98,0],[0.98,0.06],[0.14,0.64],[0,0.64]],sides=8)
    g.xf('cupola_x','cupola_raw',t=[tx,ty,ztop+0.32+2*BUTT]); g.mat('cupola','cupola_x','copper'); parts.append('cupola')
    g.n('finial_raw','cylinder',radius=0.10,depth=0.30,sides=12,cap='quad'); g.crease('finial_cr','finial_raw',sharpness=2.4,min_angle=35); g.subdivide('finial_sds','finial_cr',levels=2,creaseMethod='chaikin',limit=1,limit_normals=1,lodLevels=[2,1,0]); g.xf('finial_x','finial_sds',t=[tx,ty,ztop+0.32+2*BUTT+0.64+BUTT+0.15]); g.mat('finial','finial_x','bronze'); parts.append('finial')
    # Cantilevered watch balcony: deck clears the moulded belt, with open iron railing.
    bl=g.let('bal_left',lx-0.50); br=g.let('bal_right',px+0.68); bw=g.let('bal_width',br-bl); bc=g.let('bal_centre',(bl+br)*0.5)
    box('balcony_deck',[bw,0.85,0.06],[bc,-D2-0.425-BUTT,zm+0.34],'painted-iron')
    for i in range(13):
        xx=bl+0.035+(bw-0.07)*(i/12)
        box('bal_post_'+str(i),[0.035,0.035,0.82],[xx,-D2-0.83,zm+0.37+BUTT+0.41],'painted-iron')
    box('bal_top_rail',[bw,0.05,0.05],[bc,-D2-0.83,zm+0.37+BUTT+0.82+BUTT+0.025],'painted-iron')
    # Continuous upper side rails with short upright returns at the wall.
    for sg,x in [('l',bl+0.02),('r',br-0.02)]:
        box('bal_side_post_'+sg,[0.035,0.035,0.82],[x,-D2-0.09,zm+0.37+BUTT+0.41],'painted-iron')
        box('bal_side_rail_'+sg,[0.035,0.714,0.05],[x,-D2-0.4475,zm+0.37+BUTT+0.82+BUTT+0.025],'painted-iron')
    # Two plate corbels, terminated at the belt face and deck underside.
    for i,x in enumerate([bl+0.35,br-0.35]):
        box('bal_bracket'+str(i),[0.07,0.70,0.07],[x,-D2-0.441,zm+0.275-BUTT],'painted-iron')
    # Stone arch ring and individually outlined front-only door panels.
    g.arch_ring('portal_arch',1.46,at=[px,-D2-0.0805,zb+1.78],depth=0.08,length=0.12,count=11,key=True,key_scale=1.0,gap=0.002,slot='limestone',controls=controls); parts.append('portal_arch')
    for i,dx in enumerate([-0.36,0.36]):
        for j,z in enumerate([0.52,1.28]):
            box('door_panel_'+str(i)+'_'+str(j),[0.49,0.014,0.56],[px+dx,yf+0.08-0.03-0.007-BUTT,zb+z],'timber')
    # Five open fanlight grille bars, seated on the transom and clear of the arch reveal.
    for i,k in enumerate([4,6,8,10,12]):
        dx=round(0.73*math.cos(math.pi*k/16),6)
        top=1.78+0.73*math.sin(math.pi*k/16)-0.025
        bot=1.85+BUTT
        box('fan_bar_'+str(i),[0.025,0.035,top-bot],[px+dx,yf+0.08,zb+(top+bot)*0.5],'painted-iron')
    # Surface inscription and fixing marks on a wall-seated bronze plaque.
    box('plaque_base',[0.75,0.035,0.22],[0.45,-D2-0.0175-BUTT,zb+1.4],'bronze')
    g.text('plaque_text','plaque_base',at=[0.45,-D2-0.04,zb+1.4],text='ECLUSE 4',size=0.095,direction=[1,0,0],profile='bead',height=0.006,slot='bronze',reach=0.25)
    g.guide('plaque_rivet_guide',[0.13,-D2-0.04,zb+1.48],[0.77,-D2-0.04,zb+1.48])
    g.rivets('plaque_rivets','plaque_text','plaque_rivet_guide',pitch=0.12,radius=0.008,height=0.004,reach=0.25,slot='bronze')
    parts.remove('plaque_base'); parts.append('plaque_rivets')
    # Gen 2: roof cresting is butt-seated on the parapet, with open ironwork.
    crest_z=g.let('crest_base',zp+0.42+BUTT)
    for i in range(13):
        xx=-W2+0.15+(plen-0.30)*i/12
        box('crest_post_'+str(i),[0.026,0.026,0.23],[xx,-D2-0.05+pt*0.5,crest_z+0.115],'painted-iron')
    box('crest_rail',[plen-0.27,0.035,0.035],[pc,-D2-0.05+pt*0.5,crest_z+0.23+BUTT+0.0175],'painted-iron')
    # Projecting dressed hood caps, separately seated on the original window heads.
    for tag,x,z,w,h in [('fg_l',lx,zb+0.84,0.98,1.68),('fg_r',tx,zb+0.84,0.96,1.68),('fu_l',lx,us,0.98,uh),('fu_c',px,us,1.36,uh),('fu_r',tx,us,0.96,uh)]:
        box(tag+'_hood_cap',[w+0.22,0.12,0.045],[x,-D2-0.06-BUTT,z+h+0.101+BUTT+0.0225],'limestone')
    # Paired harbour sconces: wall plate, projecting arm, turned SDS globe, flared hood.
    for name,x in [('west',px-0.87),('east',px+0.87)]:
        box('lamp_plate_'+name,[0.10,0.03,0.20],[x,-D2-0.015-BUTT,zb+1.37],'bronze')
        box('lamp_arm_'+name,[0.045,0.16,0.05],[x,-D2-0.111-2*BUTT,zb+1.35],'painted-iron')
        raw='lamp_globe_'+name
        g.n(raw+'_raw','cylinder',radius=0.075,depth=0.20,sides=12,cap='quad')
        g.crease(raw+'_cr',raw+'_raw',sharpness=2.4,min_angle=35)
        g.subdivide(raw+'_sds',raw+'_cr',levels=2,creaseMethod='chaikin',limit=1,limit_normals=1,lodLevels=[2,1,0])
        g.xf(raw+'_x',raw+'_sds',t=[x,-D2-0.18,zb+1.4755]); g.mat(raw,raw+'_x','glass'); parts.append(raw)
        g.lathe('lamp_hood_'+name+'_r',[[0,0],[0.11,0],[0.075,0.075],[0.025,0.095],[0,0.095]],sides=16)
        g.xf('lamp_hood_'+name+'_x','lamp_hood_'+name+'_r',t=[x,-D2-0.18,zb+1.576]); g.mat('lamp_hood_'+name,'lamp_hood_'+name+'_x','copper'); parts.append('lamp_hood_'+name)
    # Open-bore turned and smoothed knocker on the solid central door stile.
    box('door_knocker_lug',[0.06,0.06,0.11],[px,-D2+0.2295,zb+1.14],'bronze')
    g.annulus('door-knocker-ring_raw',[[0.082,-0.009],[0.108,-0.009],[0.108,0.009],[0.082,0.009]],sides=32)
    g.crease('door-knocker-ring_cr','door-knocker-ring_raw',sharpness=2.4,min_angle=35)
    g.subdivide('door-knocker-ring_sds','door-knocker-ring_cr',levels=2,creaseMethod='chaikin',limit=1,limit_normals=1,lodLevels=[2,1,0])
    g.xf('door-knocker-ring_x','door-knocker-ring_sds',r=[math.pi*0.5,0,0],t=[px,-D2+0.215,zb+0.9752])
    g.mat('door-knocker-ring','door-knocker-ring_x','bronze'); parts.append('door-knocker-ring')
    # Small dressed consoles bear each window head without intruding into the opening.
    for tag,x,z,w,h in [('fg_l',lx,zb+0.84,0.98,1.68),('fg_r',tx,zb+0.84,0.96,1.68),('fu_l',lx,us,0.98,uh),('fu_c',px,us,1.36,uh),('fu_r',tx,us,0.96,uh)]:
        for side in [-1,1]:
            nm=tag+'_console_'+str(side)
            g.box(nm+'_raw',[0.10,0.075,0.12],[x+side*(w*0.5+0.04),-D2-0.038-BUTT,z+h-0.06])
            g.chamfer(nm+'_ch',nm+'_raw',width=0.008,segments=2,profile=0.5,clampOverlap=1)
            g.smooth(nm+'_sm',nm+'_ch',angle=55,weighting='areaSq')
            g.mat(nm,nm+'_sm','limestone'); parts.append(nm)
    # Minute marks on the bronze bezel, projected onto the finished ring.
    g.guide('bezel_tick_guide',[tx-0.15,-D2-0.047,oz+0.49],[tx+0.15,-D2-0.047,oz+0.49])
    g.rivets('bezel_ticks','bezel_f','bezel_tick_guide',pitch=0.05,radius=0.006,height=0.003,reach=0.25,slot='bronze')
    parts.remove('bezel_f'); parts.append('bezel_ticks')
    # Discrete shallow tooling, carried on the finished host meshes.
    g.guide('plinth_tool_guide',[-W2+0.20,-D2-0.121,0.26],[W2-0.20,-D2-0.121,0.26])
    g.rivets('plinth_tool','plinth','plinth_tool_guide',pitch=0.24,radius=0.006,height=0.002,reach=0.25,slot='limestone')
    parts.remove('plinth'); parts.append('plinth_tool')
    for i in range(2):
        x=bl+0.35 if i==0 else br-0.35
        tag='bal_bracket'+str(i)
        g.guide(tag+'_guide',[x,-D2-0.78,zm+0.275-BUTT],[x,-D2-0.11,zm+0.275-BUTT])
        g.rivets(tag+'_rivets',tag,tag+'_guide',pitch=0.12,radius=0.007,height=0.003,reach=0.25,slot='painted-iron')
        parts.remove(tag); parts.append(tag+'_rivets')
    g.join('gatehouse',*parts)
    ports={'base':port([0,0,0],[0,0,-1],'footing'),'front':port([0,-D2,0],[0,-1,0],'facade')}
    kit.module('lock-gatehouse',controls,g,'gatehouse',ports)

def main():
    kit=Kit(OUT_ROOT,'recipes/site/coevolution','site-coevolution'); build_gatehouse(kit); kit.close(); print('Built lock-gatehouse Gen 1')
if __name__=='__main__': main()
